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

#ifndef _SLG_GAUSSIANSPLATCOLORTEX_H
#define	_SLG_GAUSSIANSPLATCOLORTEX_H

#include "slg/textures/texture.h"
#include "slg/imagemap/imagemap.h"

namespace slg {

//------------------------------------------------------------------------------
// Gaussian splat color texture
//
// View dependent color of a 3D Gaussian splat (3DGS), with spherical harmonics
// up to degree 3, as in the Cycles implementation (Blender 5.3):
//
//   color = srgb_to_linear(C0 * dc + sum(SH_lm(dir) * c_lm) + 0.5)
//
// where dir is the ray direction in the object space. To be used together
// with the gaussiansplat (transparency) texture on the same splat hulls.
//
// The DC term is stored in an RGB float image map (one pixel per splat, width
// 1), the 15 coefficients of the bands 1..3 (Blender attribute order
// radiance:sh_0..14) in an optional second RGB image map, one row per splat,
// usually with byte storage: value = 2 * texel - 1, the same 8 bit
// quantization of Cycles. The splat index is the triangle index divided by
// the number of hull triangles of a splat.
//------------------------------------------------------------------------------

class GaussianSplatColorTexture : public Texture {
public:
	GaussianSplatColorTexture(ImageMapConstRef dc, const ImageMap *sh, const u_int trisPerSplat) :
		dcMap(dc), shMap(sh), trianglesPerSplat(trisPerSplat) { }
	virtual ~GaussianSplatColorTexture() { }

	virtual TextureType GetType() const { return GAUSSIANSPLATCOLOR_TEX; }
	virtual float GetFloatValue(const HitPoint &hitPoint) const;
	virtual luxrays::Spectrum GetSpectrumValue(const HitPoint &hitPoint) const;
	virtual float Y() const { return .5f; }
	virtual float Filter() const { return .5f; }

	ImageMapConstRef GetDCImageMap() const { return dcMap; }
	const ImageMap *GetSHImageMap() const { return shMap; }
	u_int GetTrianglesPerSplat() const { return trianglesPerSplat; }

	virtual void AddReferencedImageMaps(std::unordered_set<const ImageMap *> &referencedImgMaps) const {
		referencedImgMaps.insert(&dcMap);
		if (shMap)
			referencedImgMaps.insert(shMap);
	}

	virtual luxrays::PropertiesUPtr ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const;

private:
	ImageMapConstRef dcMap;
	const ImageMap *shMap;
	const u_int trianglesPerSplat;
};

}

#endif	/* _SLG_GAUSSIANSPLATCOLORTEX_H */
