/***************************************************************************
 * Copyright 1998-2026 by authors (see AUTHORS.txt)                        *
 *                                                                         *
 *   This file is part of LuxCoreRender.                                   *
 *                                                                         *
 * Licensed under the Apache License, Version 2.0 (the "License");         *
 * you may not use this file except in compliance with the License.        *
 * You may obtain a copy of the License at                                 *
 *                                                                         *
 *     http://www.apache.org/licenses/LICENSE-2.0                          *
 *                                                                         *
 * Unless required by applicable law or agreed to in writing, software     *
 * distributed under the License is distributed on an "AS IS" BASIS,       *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.*
 * See the License for the specific language governing permissions and     *
 * limitations under the License.                                          *
 ***************************************************************************/

#include "luxrays/core/dataset.h"
#include "luxrays/core/intersectiondevice.h"
#include "slg/core/sdl.h"
#include "slg/scene/scene.h"
#include "slg/cameras/camera.h"
#if !defined(LUXRAYS_DISABLE_CUDA)
#include <unordered_map>
#include "luxrays/accelerators/optixaccel.h"
#include "luxrays/core/exttrianglemesh.h"
#include "slg/imagemap/resizepolicies/resizepolicies.h"
#include "slg/materials/material.h"
#include "slg/textures/imagemaptex.h"
#include "slg/textures/mapping/mapping.h"
#endif

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// Scene preprocess
//------------------------------------------------------------------------------

#if !defined(LUXRAYS_DISABLE_CUDA)
static bool HasZeroOpacityTexel(const OptixOpacityData::Map &map) {
	// With repeat and non-negative interpolation weights, all contributing
	// texels must be black for a zero result. Ignore the file alpha channel.
	const auto *p = static_cast<const unsigned char *>(map.pixels);
	const size_t count = size_t(map.width) * map.height;
	for (size_t i = 0; i < count; ++i, p += map.channels)
		if (!p[0] && (map.channels < 3 || (!p[1] && !p[2])))
			return true;
	return false;
}

static bool GetOptixOpacityMap(const SceneObject &obj, OptixOpacityData::Map &out) {
	const auto &mat = obj.GetMaterial();
	// Only these materials use the default transparency test in this trial.
	if ((mat.GetType() != GLOSSYTRANSLUCENT && mat.GetType() != DISNEY) ||
			obj.IsCameraInvisible() || mat.IsLightSource() || mat.IsShadowCatcher() ||
			mat.GetInteriorVolume() || mat.GetExteriorVolume() ||
			mat.GetPassThroughShadowTransparencyOverride() ||
			!mat.GetPassThroughShadowTransparency().Black())
		return false;

	const auto front = mat.GetFrontTransparencyTexture();
	if (!front || front.get() != mat.GetBackTransparencyTexture().get() ||
			front->GetType() != IMAGEMAP)
		return false;
	const auto &tex = static_cast<const ImageMapTexture &>(*front);
	if (tex.HasRandomizedTiling() || tex.GetTextureMapping().GetType() != UVMAPPING2D)
		return false;
	const auto &uv = static_cast<const UVMapping2D &>(tex.GetTextureMapping());
	const auto &mesh = obj.GetExtMesh();
	if ((mesh.GetType() != TYPE_EXT_TRIANGLE && mesh.GetType() != TYPE_EXT_TRIANGLE_INSTANCE) ||
			uv.GetDataIndex() >= EXTMESH_MAX_DATA_COUNT || !mesh.HasUVs(uv.GetDataIndex()) ||
			uv.uvRotation != 0.f || uv.centerrotation)
		return false;

	const auto &im = tex.GetImageMap();
	const auto &storage = im.GetStorage();
	if (storage.GetStorageType() != ImageMapStorage::BYTE ||
			storage.GetWrapType() != ImageMapStorage::REPEAT ||
			(storage.GetFilterType() != ImageMapStorage::LINEAR &&
			 storage.GetFilterType() != ImageMapStorage::NEAREST) ||
			!im.GetWidth() || !im.GetHeight() || !im.GetChannelCount() || im.GetChannelCount() > 4)
		return false;
	out = {storage.GetPixelsData(), im.GetWidth(), im.GetHeight(), im.GetChannelCount(),
			uv.GetDataIndex(), uv.uScale, uv.vScale, uv.uDelta, uv.vDelta, tex.GetGain(),
			storage.GetFilterType() == ImageMapStorage::NEAREST};
	return true;
}

static std::shared_ptr<const OptixOpacityData> BuildOptixOpacity(const SceneObjectDefinitions &objDefs) {
	auto data = std::make_shared<OptixOpacityData>();
	data->maps.resize(objDefs.GetSize());
	std::unordered_map<const void *, bool> hasZero;
	u_int count = 0;
	for (u_int i = 0; i < objDefs.GetSize(); ++i) {
		OptixOpacityData::Map map;
		if (!GetOptixOpacityMap(objDefs.GetSceneObject(i), map))
			continue;
		// Test once per storage, not once per instance. All-white
		// masks are common even on apparently transparent foliage.
		auto [it, inserted] = hasZero.try_emplace(map.pixels, false);
		if (inserted) {
			it->second = HasZeroOpacityTexel(map);
			if (it->second || map.gain == 0.f) {
				SDL_LOG("OptiX opacity mask: " << map.width << "x" << map.height);
			}
		}
		if (map.gain != 0.f && !it->second)
			continue;
		data->maps[i] = map;
		++count;
	}
	SDL_LOG("OptiX opacity candidates: " << count << "/" << objDefs.GetSize());
	if (!count) {
		SDL_LOG("OptiX opacity skipped because no instance has a supported mask with zero coverage.");
		return {};
	}
	return data;
}
#endif

void Scene::PreprocessCamera(const u_int filmWidth, const u_int filmHeight, const u_int *filmSubRegion) {
	camera->Update(filmWidth, filmHeight, filmSubRegion);
}

void Scene::Preprocess(Context& ctx, const u_int filmWidth, const u_int filmHeight,
		const u_int *filmSubRegion, const bool useRTMode) {
	//--------------------------------------------------------------------------
	// Check if I have to update geometry
	//--------------------------------------------------------------------------

	const bool useOpacity = ctx.GetConfig().Get(Property("pathocl.optix.opacity.enable")(false)).Get<bool>();
	// The OptiX instance flags and cached maps also depend on material edits.
	const bool rebuildOpacity = useOpacity && (editActions.Has(MATERIALS_EDIT) ||
			editActions.Has(MATERIAL_TYPES_EDIT) || editActions.Has(IMAGEMAPS_EDIT));
	const auto rebuildDataSet = [&](std::shared_ptr<const OptixOpacityData> opacity) {
		if (ctx.IsRunning())
			ctx.Stop();

		dataSet = std::make_unique<DataSet>(ctx);
		for (u_int i = 0; i < objDefs.GetSize(); ++i)
			dataSet->Add(objDefs.GetSceneObject(i).GetExtMesh());

		if (opacity)
			dataSet->SetOptixOpacity(std::move(opacity));
		dataSet->Preprocess();
		ctx.SetDataSet(dataSet);
		ctx.Start();
	};

#if !defined(LUXRAYS_DISABLE_CUDA)
	bool deferOpacity = false;
#endif
	if (!dataSet || rebuildOpacity || editActions.Has(GEOMETRY_EDIT) ||
			(editActions.Has(GEOMETRY_TRANS_EDIT) &&
				!dataSet->DoesAllAcceleratorsSupportUpdate())) {
		std::shared_ptr<const OptixOpacityData> opacity;
#if !defined(LUXRAYS_DISABLE_CUDA)
		if (useOpacity) {
			const auto policy = imgMapCache.GetImageResizePolicy()->GetType();
			if (HasDefaultWorldVolume()) {
				SDL_LOG("OptiX opacity skipped because the scene has a default world volume.");
			} else if (policy == POLICY_NONE) {
				opacity = BuildOptixOpacity(objDefs);
			} else if (policy == POLICY_MIPMAPMEM && !useRTMode) {
				SDL_LOG("OptiX opacity deferred until MIPMAPMEM finishes reloading masks.");
				deferOpacity = true;
			} else {
				SDL_LOG("OptiX opacity skipped because this image resize policy or render mode is unsupported.");
			}
		}
#endif
		rebuildDataSet(std::move(opacity));
	} else if(editActions.Has(GEOMETRY_TRANS_EDIT)) {
		// I have only to update the DataSet bounding boxes
		dataSet->UpdateBBoxes();
		ctx.UpdateDataSet();
	}
	
	// Only at this point I can safely trace rays

	//--------------------------------------------------------------------------
	// Check if I have to update the camera
	//--------------------------------------------------------------------------
	
	if (editActions.Has(CAMERA_EDIT))
		PreprocessCamera(filmWidth, filmHeight, filmSubRegion);

	// Update auto-focus and auto-volume
	camera->UpdateAuto(*this);

	// At this point, both the data set and the camera are updated
	const BBox sceneBBox = Union(dataSet->GetBBox(), camera->GetBBox());
	sceneBSphere = sceneBBox.BoundingSphere();		
	
	//--------------------------------------------------------------------------
	// Check if something has changed in light sources
	//--------------------------------------------------------------------------

	if (editActions.Has(GEOMETRY_EDIT) ||
			editActions.Has(GEOMETRY_TRANS_EDIT) ||
			editActions.Has(MATERIALS_EDIT) ||
			editActions.Has(MATERIAL_TYPES_EDIT) ||
			editActions.Has(LIGHTS_EDIT) ||
			editActions.Has(LIGHT_TYPES_EDIT) ||
			editActions.Has(IMAGEMAPS_EDIT)) {
		lightDefs.Preprocess(*this, useRTMode);
	}

	// And for visibility maps
	lightDefs.UpdateVisibilityMaps(*this, useRTMode);

	//--------------------------------------------------------------------------
	// Preprocess image maps according resize policy
	//--------------------------------------------------------------------------

	imgMapCache.Preprocess(*this, useRTMode);

#if !defined(LUXRAYS_DISABLE_CUDA)
	// MIPMAPMEM traces probes against the original geometry, then replaces
	// pixel storage. Only the final maps can be referenced by OptiX.
	if (deferOpacity) {
		if (auto opacity = BuildOptixOpacity(objDefs))
			rebuildDataSet(std::move(opacity));
	}
#endif

	//--------------------------------------------------------------------------
	// Reset the edit actions
	//--------------------------------------------------------------------------

	editActions.Reset();
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
