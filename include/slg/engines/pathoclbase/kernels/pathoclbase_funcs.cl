#line 2 "pathoclbase_funcs.cl"

/***************************************************************************
 * Copyright 1998-2020 by authors (see AUTHORS.txt)                        *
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

// List of symbols defined at compile time:
//  PARAM_RAY_EPSILON_MIN
//  PARAM_RAY_EPSILON_MAX

/*void MangleMemory(__global unsigned char *ptr, const size_t size) {
	Seed seed;
	Rnd_Init(7 + get_global_id(0), &seed);

	for (uint i = 0; i < size; ++i)
		*ptr++ = (unsigned char)(Rnd_UintValue(&seed) & 0xff);
}*/

//------------------------------------------------------------------------------
// Init functions
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE void InitSampleResult(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3,
		__global float *pixelFilterDistribution
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__global SampleResult *sampleResult = &sampleResultsBuff[gid];

	SampleResult_Init(&taskConfig->film, sampleResult);

	float filmX = Sampler_GetSample(taskConfig, IDX_SCREEN_X SAMPLER_PARAM);
	float filmY = Sampler_GetSample(taskConfig, IDX_SCREEN_Y SAMPLER_PARAM);

	// Metropolis return IDX_SCREEN_X and IDX_SCREEN_Y between [0.0, 1.0] instead
	// that in film pixels like RANDOM and SOBOL samplers
	if (taskConfig->sampler.type == METROPOLIS) {
		filmX = filmSubRegion0 + filmX * (filmSubRegion1 - filmSubRegion0 + 1);
		filmY = filmSubRegion2 + filmY * (filmSubRegion3 - filmSubRegion2 + 1);
	}

	const uint pixelX = min(Floor2UInt(filmX), filmSubRegion1);
	const uint pixelY = min(Floor2UInt(filmY), filmSubRegion3);
	const float uSubPixelX = filmX - pixelX;
	const float uSubPixelY = filmY - pixelY;

	sampleResult->pixelX = pixelX;
	sampleResult->pixelY = pixelY;

	// Sample according the pixel filter distribution
	float distX, distY;
	FilterDistribution_SampleContinuous(&taskConfig->pixelFilter, pixelFilterDistribution,
			uSubPixelX, uSubPixelY, &distX, &distY);

	sampleResult->filmX = pixelX + .5f + distX;
	sampleResult->filmY = pixelY + .5f + distY;

	sampleResult->directShadowMask = 1.f;
	sampleResult->indirectShadowMask = 1.f;

	sampleResult->lastPathVertex = (taskConfig->pathTracer.maxPathDepth.depth == 1);
}

OPENCL_FORCE_INLINE void GenerateEyePath(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global GPUTaskDirectLight *taskDirectLight,
		__global GPUTaskState *taskState,
		__global const Camera* restrict camera,
		__global const float* restrict cameraBokehDistribution,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3,
		__global float *pixelFilterDistribution,
		__global Ray *ray,
		__global EyePathInfo *pathInfo
#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL)
		// cameraFilmWidth/cameraFilmHeight and filmWidth/filmHeight are usually
		// the same. They are different when doing tile rendering
		, const uint cameraFilmWidth, const uint cameraFilmHeight,
		const uint tileStartX, const uint tileStartY
#endif
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__global SampleResult *sampleResult = &sampleResultsBuff[gid];

	EyePathInfo_Init(pathInfo);

	InitSampleResult(taskConfig,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1,
			filmSubRegion2, filmSubRegion3,
			pixelFilterDistribution
			SAMPLER_PARAM);

	// Generate the came ray
	const float timeSample = Sampler_GetSample(taskConfig, IDX_EYE_TIME SAMPLER_PARAM);

	const float dofSampleX = Sampler_GetSample(taskConfig, IDX_DOF_X SAMPLER_PARAM);
	const float dofSampleY = Sampler_GetSample(taskConfig, IDX_DOF_Y SAMPLER_PARAM);

#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL)
	Camera_GenerateRay(camera, cameraBokehDistribution, cameraFilmWidth, cameraFilmHeight,
			ray,
			&pathInfo->volume,
			sampleResult->filmX + tileStartX, sampleResult->filmY + tileStartY,
			timeSample,
			dofSampleX, dofSampleY);
#else
	Camera_GenerateRay(camera, cameraBokehDistribution, filmWidth, filmHeight,
			ray,
			&pathInfo->volume,
			sampleResult->filmX, sampleResult->filmY,
			timeSample,
			dofSampleX, dofSampleY);
#endif

	// Initialize the path state
	taskState->state = MK_RT_NEXT_VERTEX;
	VSTORE3F(WHITE, taskState->throughput.c);
	taskState->albedoToDo = true;
	VSTORE3F(BLACK, sampleResult->albedo.c);  // Just in case albedoToDo is never true
	VSTORE3F(BLACK, &sampleResult->shadingNormal.x);
	taskState->photonGICacheEnabledOnLastHit = false;
	taskState->photonGICausticCacheUsed = false;
	taskState->photonGIShowIndirectPathMixUsed = false;
	// Initialize the trough a shadow transparency flag used by Scene_Intersect()
	taskState->throughShadowTransparency = false;

	// Initialize the pass-through event seed
	//
	// Note: using the IDX_PASSTHROUGH of path depth 0
	const float passThroughEvent = Sampler_GetSample(taskConfig, IDX_BSDF_OFFSET + IDX_PASSTHROUGH SAMPLER_PARAM);
	Seed seedPassThroughEvent;
	Rnd_InitFloat(passThroughEvent, &seedPassThroughEvent);
	taskState->seedPassThroughEvent = seedPassThroughEvent;
}

//------------------------------------------------------------------------------
// Utility functions
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE bool CheckDirectHitVisibilityFlags(__global const LightSource* restrict lightSource,
		__global PathDepthInfo *depthInfo,
		const BSDFEvent lastBSDFEvent) {
	if (depthInfo->depth == 0)
		return true;

	if ((lastBSDFEvent & DIFFUSE) && (lightSource->visibility & DIFFUSE))
		return true;
	if ((lastBSDFEvent & GLOSSY) && (lightSource->visibility & GLOSSY))
		return true;
	if ((lastBSDFEvent & SPECULAR) && (lightSource->visibility & SPECULAR))
		return true;

	return false;
}

OPENCL_FORCE_INLINE void DirectHitInfiniteLight(__constant const Film* restrict film,
		__global EyePathInfo *pathInfo, __global const Spectrum* restrict pathThroughput,
		const __global Ray *ray, __global const BSDF *bsdf, __global SampleResult *sampleResult
		LIGHTS_PARAM_DECL) {
	// If the material is shadow transparent, Direct Light sampling
	// will take care of transporting all emitted light
	if (bsdf && bsdf->hitPoint.throughShadowTransparency)
		return;

	const float3 throughput = VLOAD3F(pathThroughput->c);

	for (uint i = 0; i < envLightCount; ++i) {
		__global const LightSource* restrict light = &lights[envLightIndices[i]];

		// Check if the light source is visible according the settings
		if (!CheckDirectHitVisibilityFlags(light, &pathInfo->depth, pathInfo->lastBSDFEvent))
			continue;

		float directPdfW;
		const float3 envRadiance = EnvLight_GetRadiance(light, bsdf,
				-VLOAD3F(&ray->d.x), &directPdfW
				LIGHTS_PARAM);

		if (!Spectrum_IsBlack(envRadiance)) {
			float weight;
			if (!(pathInfo->lastBSDFEvent & SPECULAR)) {
				const float lightPickProb = LightStrategy_SampleLightPdf(lightsDistribution,
						dlscAllEntries,
						dlscDistributions, dlscBVHNodes,
						dlscRadius2, dlscNormalCosAngle,
						VLOAD3F(&ray->o.x), VLOAD3F(&pathInfo->lastShadeN.x),
						pathInfo->lastFromVolume,
						light->lightSceneIndex);

				// MIS between BSDF sampling and direct light sampling
				weight = PowerHeuristic(pathInfo->lastBSDFPdfW, directPdfW * lightPickProb);
			} else
				weight = 1.f;
			
			SampleResult_AddEmission(film, sampleResult, light->lightID, throughput, weight * envRadiance);
		}
	}
}

OPENCL_FORCE_INLINE void DirectHitFiniteLight(__constant const Film* restrict film,
		__global EyePathInfo *pathInfo,
		__global const Spectrum* restrict pathThroughput, const __global Ray *ray,
		const float distance, __global const BSDF *bsdf,
		__global SampleResult *sampleResult
		LIGHTS_PARAM_DECL) {
	__global const LightSource* restrict light = &lights[bsdf->triangleLightSourceIndex];

	// Check if the light source is visible according the settings
	if (!CheckDirectHitVisibilityFlags(light, &pathInfo->depth, pathInfo->lastBSDFEvent) ||
			// If the material is shadow transparent, Direct Light sampling
			// will take care of transporting all emitted light
			bsdf->hitPoint.throughShadowTransparency)
		return;
	
	float directPdfA;
	const float3 emittedRadiance = BSDF_GetEmittedRadiance(bsdf, &directPdfA
			LIGHTS_PARAM);

	if (!Spectrum_IsBlack(emittedRadiance)) {
		// Add emitted radiance
		float weight = 1.f;
		if (!(pathInfo->lastBSDFEvent & SPECULAR)) {
			const float lightPickProb = LightStrategy_SampleLightPdf(lightsDistribution,
					dlscAllEntries,
					dlscDistributions, dlscBVHNodes,
					dlscRadius2, dlscNormalCosAngle,
					VLOAD3F(&ray->o.x), VLOAD3F(&pathInfo->lastShadeN.x),
					pathInfo->lastFromVolume,
					light->lightSceneIndex);

#if !defined(RENDER_ENGINE_RTPATHOCL)
			// This is a specific check to avoid fireflies with DLSC
			if ((lightPickProb == 0.f) && light->isDirectLightSamplingEnabled && dlscAllEntries)
				return;
#endif
			
			const float directPdfW = PdfAtoW(directPdfA, distance,
					fabs(dot(VLOAD3F(&bsdf->hitPoint.fixedDir.x), VLOAD3F(&bsdf->hitPoint.shadeN.x))));

			// MIS between BSDF sampling and direct light sampling
			//
			// Note: mats[bsdf->materialIndex].avgPassThroughTransparency = lightSource->GetAvgPassThroughTransparency()
			weight = PowerHeuristic(pathInfo->lastBSDFPdfW * Light_GetAvgPassThroughTransparency(light LIGHTS_PARAM), directPdfW * lightPickProb);
		}

		SampleResult_AddEmission(film, sampleResult, BSDF_GetLightID(bsdf
				MATERIALS_PARAM), VLOAD3F(pathThroughput->c), weight * emittedRadiance);
	}
}

OPENCL_FORCE_INLINE float RussianRouletteProb(const float importanceCap, const float3 color) {
	return clamp(Spectrum_Filter(color), importanceCap, 1.f);
}

OPENCL_FORCE_INLINE bool DirectLight_Illuminate(
		__global const BSDF *bsdf,
		__global Ray *shadowRay,
		const float worldCenterX,
		const float worldCenterY,
		const float worldCenterZ,
		const float worldRadius,
		__global HitPoint *tmpHitPoint,
		const float time, const float u0, const float u1, const float u2,
		const float lightPassThroughEvent,
		__global DirectLightIlluminateInfo *info
		LIGHTS_PARAM_DECL) {
	// Select the light strategy to use
	__global const float* restrict lightDist = BSDF_IsShadowCatcherOnlyInfiniteLights(bsdf MATERIALS_PARAM) ?
		infiniteLightSourcesDistribution : lightsDistribution;

	// Pick a light source to sample
	float lightPickPdf;
	const uint lightIndex = LightStrategy_SampleLights(lightDist,
			dlscAllEntries,
			dlscDistributions, dlscBVHNodes,
			dlscRadius2, dlscNormalCosAngle,
			VLOAD3F(&bsdf->hitPoint.p.x), BSDF_GetLandingGeometryN(bsdf), 
			bsdf->isVolume,
			u0, &lightPickPdf);
	if ((lightIndex == NULL_INDEX) || (lightPickPdf <= 0.f))
		return false;

	__global const LightSource* restrict light = &lights[lightIndex];

	info->lightIndex = lightIndex;
	info->lightID = light->lightID;
	info->pickPdf = lightPickPdf;

	// Illuminate the point
	float directPdfW;
	const float3 lightRadiance = Light_Illuminate(
			&lights[lightIndex],
			bsdf,
			time, u1, u2,
			lightPassThroughEvent,
			worldCenterX, worldCenterY, worldCenterZ, worldRadius,
			tmpHitPoint,		
			shadowRay, &directPdfW
			LIGHTS_PARAM);
	
	if (Spectrum_IsBlack(lightRadiance))
		return false;
	else {
		info->directPdfW = directPdfW;
		VSTORE3F(lightRadiance, info->lightRadiance.c);
		VSTORE3F(lightRadiance, info->lightIrradiance.c);
		return true;
	}
}

OPENCL_FORCE_INLINE bool DirectLight_BSDFSampling(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global DirectLightIlluminateInfo *info,
		const float time,
		const bool lastPathVertex,
		__global EyePathInfo *pathInfo,
		__global PathDepthInfo *tmpDepthInfo,
		__global const BSDF *bsdf,
		const float3 shadowRayDir
		LIGHTS_PARAM_DECL) {
	// Sample the BSDF
	BSDFEvent event;
	float bsdfPdfW;
	const float3 bsdfEval = BSDF_Evaluate(bsdf,
			shadowRayDir, &event, &bsdfPdfW
			MATERIALS_PARAM);

	if (Spectrum_IsBlack(bsdfEval) ||
			(taskConfig->pathTracer.hybridBackForward.enabled &&
			EyePathInfo_IsCausticPathWithEvent(pathInfo, event,
				BSDF_GetGlossiness(bsdf MATERIALS_PARAM),
				taskConfig->pathTracer.hybridBackForward.glossinessThreshold))
			)
		return false;

	// Create a new DepthInfo for the path to the light source
	//
	// Note: I was using a local variable before to save, use and than restore
	// the depthInfo variable but it was triggering a AMD OpenCL compiler bug.
	*tmpDepthInfo = pathInfo->depth;
	PathDepthInfo_IncDepths(tmpDepthInfo, event);

	const float directLightSamplingPdfW = info->directPdfW * info->pickPdf;
	const float factor = 1.f / directLightSamplingPdfW;

	// Russian Roulette
	bsdfPdfW *= (PathDepthInfo_GetRRDepth(tmpDepthInfo) >= taskConfig->pathTracer.rrDepth) ?
		RussianRouletteProb(taskConfig->pathTracer.rrImportanceCap, bsdfEval) :
		1.f;

	// Account for material transparency
	__global const LightSource* restrict light = &lights[info->lightIndex];
	bsdfPdfW *= Light_GetAvgPassThroughTransparency(light
			LIGHTS_PARAM);
	
	// MIS between direct light sampling and BSDF sampling
	//
	// Note: I have to avoiding MIS on the last path vertex

	const bool misEnabled = !lastPathVertex &&
			Light_IsEnvOrIntersectable(light) &&
			CheckDirectHitVisibilityFlags(light, tmpDepthInfo, event) &&
			!bsdf->hitPoint.throughShadowTransparency;

	const float weight = misEnabled ? PowerHeuristic(directLightSamplingPdfW, bsdfPdfW) : 1.f;

	const float3 lightRadiance = VLOAD3F(info->lightRadiance.c);
	VSTORE3F(bsdfEval * (weight * factor) * lightRadiance, info->lightRadiance.c);
	VSTORE3F(factor * lightRadiance, info->lightIrradiance.c);

	return true;
}

//------------------------------------------------------------------------------
// Kernel parameters
//------------------------------------------------------------------------------

#define KERNEL_ARGS_VOLUMES \
		, __global PathVolumeInfo *directLightVolInfos

#define KERNEL_ARGS_INFINITELIGHTS \
		, const float worldCenterX \
		, const float worldCenterY \
		, const float worldCenterZ \
		, const float worldRadius

#define KERNEL_ARGS_NORMALS_BUFFER \
		, __global const Normal* restrict vertNormals
#define KERNEL_ARGS_TRINORMALS_BUFFER \
		, __global const Normal* restrict triNormals
#define KERNEL_ARGS_UVS_BUFFER \
		, __global const UV* restrict vertUVs
#define KERNEL_ARGS_COLS_BUFFER \
		, __global const Spectrum* restrict vertCols
#define KERNEL_ARGS_ALPHAS_BUFFER \
		, __global const float* restrict vertAlphas
#define KERNEL_ARGS_VERTEXAOVS_BUFFER \
		, __global const float* restrict vertexAOVs
#define KERNEL_ARGS_TRIAOVS_BUFFER \
		, __global const float* restrict triAOVs

#define KERNEL_ARGS_ENVLIGHTS \
		, __global const uint* restrict envLightIndices \
		, const uint envLightCount

#define KERNEL_ARGS_INFINITELIGHT \
		, __global const float* restrict envLightDistribution

#define KERNEL_ARGS_IMAGEMAPS_PAGES \
		, __global const ImageMap* restrict imageMapDescs \
		, __global const float* restrict imageMapBuff0 \
		, __global const float* restrict imageMapBuff1 \
		, __global const float* restrict imageMapBuff2 \
		, __global const float* restrict imageMapBuff3 \
		, __global const float* restrict imageMapBuff4 \
		, __global const float* restrict imageMapBuff5 \
		, __global const float* restrict imageMapBuff6 \
		, __global const float* restrict imageMapBuff7

#define KERNEL_ARGS_FAST_PIXEL_FILTER \
		, __global float *pixelFilterDistribution

#define KERNEL_ARGS_PHOTONGI \
		, __global const RadiancePhoton* restrict pgicRadiancePhotons \
		, uint pgicLightGroupCounts \
		, __global const Spectrum* restrict pgicRadiancePhotonsValues \
		, __global const IndexBVHArrayNode* restrict pgicRadiancePhotonsBVHNodes \
		, __global const Photon* restrict pgicCausticPhotons \
		, __global const IndexBVHArrayNode* restrict pgicCausticPhotonsBVHNodes

#if defined(SLG_ADAPTIVE_CYCLES)
#define KERNEL_ARGS_ADAPTIVE_CYCLES \
		, __global const uint *adaptiveActivePixelsBuff \
		, __global uint *adaptiveStateBuff \
		, __global float *adaptiveAuxBuff \
		, __global uint *adaptiveClassACountBuff
#else
#define KERNEL_ARGS_ADAPTIVE_CYCLES
#endif

#define KERNEL_ARGS \
		__constant const GPUTaskConfiguration* restrict taskConfig \
		, __global GPUTask *tasks \
		, __global GPUTaskDirectLight *tasksDirectLight \
		, __global GPUTaskState *tasksState \
		, __global GPUTaskStats *taskStats \
		KERNEL_ARGS_FAST_PIXEL_FILTER \
		, __global void *samplerSharedDataBuff \
		, __global void *samplesBuff \
		, __global float *samplesDataBuff \
		, __global SampleResult *sampleResultsBuff \
		, __global EyePathInfo *eyePathInfos \
		KERNEL_ARGS_VOLUMES \
		, __global Ray *rays \
		, __global RayHit *rayHits \
		/* Film parameters */ \
		KERNEL_ARGS_FILM \
		/* Scene parameters */ \
		KERNEL_ARGS_INFINITELIGHTS \
		, __global const Material* restrict mats \
		, __global const MaterialEvalOp* restrict matEvalOps \
		, __global float *matEvalStacks \
		, const uint maxMaterialEvalStackSize \
		, __global const Texture* restrict texs \
		, __global const TextureEvalOp* restrict texEvalOps \
		, __global float *texEvalStacks \
		, const uint maxTextureEvalStackSize \
		, __global const SceneObject* restrict sceneObjs \
		, __global const ExtMesh* restrict meshDescs \
		, __global const Point* restrict vertices \
		KERNEL_ARGS_NORMALS_BUFFER \
		KERNEL_ARGS_TRINORMALS_BUFFER \
		KERNEL_ARGS_UVS_BUFFER \
		KERNEL_ARGS_COLS_BUFFER \
		KERNEL_ARGS_ALPHAS_BUFFER \
		KERNEL_ARGS_VERTEXAOVS_BUFFER \
		KERNEL_ARGS_TRIAOVS_BUFFER \
		, __global const Triangle* restrict triangles \
		, __global const InterpolatedTransform* restrict interpolatedTransforms \
		, __global const Camera* restrict camera \
		, __global const float* restrict cameraBokehDistribution \
		/* Lights */ \
		, __global const LightSource* restrict lights \
		KERNEL_ARGS_ENVLIGHTS \
		, __global const uint* restrict lightIndexOffsetByMeshIndex \
		, __global const uint* restrict lightIndexByTriIndex \
		KERNEL_ARGS_INFINITELIGHT \
		, __global const float* restrict lightsDistribution \
		, __global const float* restrict infiniteLightSourcesDistribution \
		, __global const DLSCacheEntry* restrict dlscAllEntries \
		, __global const float* restrict dlscDistributions \
		, __global const IndexBVHArrayNode* restrict dlscBVHNodes \
		, const float dlscRadius2 \
		, const float dlscNormalCosAngle \
		, __global const ELVCacheEntry* restrict elvcAllEntries \
		, __global const float* restrict elvcDistributions \
		, __global const uint* restrict elvcTileDistributionOffsets \
		, __global const IndexBVHArrayNode* restrict elvcBVHNodes \
		, const float elvcRadius2 \
		, const float elvcNormalCosAngle \
		, const uint elvcTilesXCount \
		, const uint elvcTilesYCount \
		/* Images */ \
		KERNEL_ARGS_IMAGEMAPS_PAGES \
		KERNEL_ARGS_PHOTONGI \
		KERNEL_ARGS_ADAPTIVE_CYCLES


//------------------------------------------------------------------------------
// To initialize image maps page pointer table
//------------------------------------------------------------------------------

#define INIT_IMAGEMAPS_PAGES \
	__global const float* restrict imageMapBuff[8]; \
	imageMapBuff[0] = imageMapBuff0; \
	imageMapBuff[1] = imageMapBuff1; \
	imageMapBuff[2] = imageMapBuff2; \
	imageMapBuff[3] = imageMapBuff3; \
	imageMapBuff[4] = imageMapBuff4; \
	imageMapBuff[5] = imageMapBuff5; \
	imageMapBuff[6] = imageMapBuff6; \
	imageMapBuff[7] = imageMapBuff7;

//------------------------------------------------------------------------------
// Init Kernels
//------------------------------------------------------------------------------

__kernel void InitSeed(__global GPUTask *tasks,
		const uint seedBase) {
	const size_t gid = get_global_id(0);

	// Initialize random number generator

	Seed seed;
	Rnd_Init(seedBase + gid, &seed);

	// Save the seed
	__global GPUTask *task = &tasks[gid];
	task->seed = seed;
}

__kernel void Init(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global GPUTask *tasks,
		__global GPUTaskDirectLight *tasksDirectLight,
		__global GPUTaskState *tasksState,
		__global GPUTaskStats *taskStats,
		__global void *samplerSharedDataBuff,
		__global void *samplesBuff,
		__global float *samplesDataBuff,
		__global SampleResult *sampleResultsBuff,
		__global EyePathInfo *eyePathInfos,
		__global float *pixelFilterDistribution,
		__global Ray *rays,
		__global Camera *camera,
		__global const float* restrict cameraBokehDistribution
		KERNEL_ARGS_FILM
		KERNEL_ARGS_ADAPTIVE_CYCLES
		) {
	const size_t gid = get_global_id(0);

	__global GPUTaskState *taskState = &tasksState[gid];

#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL)
	__global TilePathSamplerSharedData *samplerSharedData = (__global TilePathSamplerSharedData *)samplerSharedDataBuff;

	if (gid >= filmWidth * filmHeight * Sqr(samplerSharedData->aaSamples)) {
		taskState->state = MK_DONE;
		// Mark the ray like like one to NOT trace
		rays[gid].flags = RAY_FLAGS_MASKED;

		return;
	}
#endif

	// Initialize the task
	__global GPUTask *task = &tasks[gid];
	__global GPUTaskDirectLight *taskDirectLight = &tasksDirectLight[gid];

	// Read the seed
	Seed seedValue = task->seed;
	// This trick is required by Sampler_GetSample() macro
	Seed *seed = &seedValue;

	// Initialize the sample and path
	const bool validSample = Sampler_Init(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);

	if (validSample) {
#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL)
		__global TilePathSamplerSharedData *samplerSharedData = (__global TilePathSamplerSharedData *)samplerSharedDataBuff;
		const uint cameraFilmWidth = samplerSharedData->cameraFilmWidth;
		const uint cameraFilmHeight = samplerSharedData->cameraFilmHeight;
		const uint tileStartX = samplerSharedData->tileStartX;
		const uint tileStartY =  samplerSharedData->tileStartY;
#endif

		// Generate the eye path
		GenerateEyePath(taskConfig,
				taskDirectLight, taskState,
				camera,
				cameraBokehDistribution,
				filmWidth, filmHeight,
				filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3,
				pixelFilterDistribution,
				&rays[gid],
				&eyePathInfos[gid]
#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL)
				, cameraFilmWidth, cameraFilmHeight,
				tileStartX, tileStartY
#endif
				SAMPLER_PARAM);
	} else {
#if defined(RENDER_ENGINE_TILEPATHOCL) || defined(RENDER_ENGINE_RTPATHOCL) || defined(SLG_ADAPTIVE_CYCLES)
		taskState->state = MK_DONE;
#else
		taskState->state = MK_GENERATE_CAMERA_RAY;
#endif
		// Mark the ray like like one to NOT trace
		rays[gid].flags = RAY_FLAGS_MASKED;
	}

	// Save the seed
	task->seed = seedValue;

	__global GPUTaskStats *taskStat = &taskStats[gid];
	taskStat->sampleCount = 0;
}

#if defined(SLG_ADAPTIVE_CYCLES)
__kernel void Adaptive_Clear(
		const uint subRegionPixelCount,
		__global uint *adaptiveStateBuff,
		__global float *adaptiveAuxBuff,
		__global uint *adaptiveClassACountBuff,
		__global uchar *adaptiveCappedBuff) {
	const size_t gid = get_global_id(0);
	if (gid == 0)
		adaptiveStateBuff[ADAPTIVE_STATE_SAMPLES_SINCE_CHECK] = 0u;
	if (gid >= subRegionPixelCount)
		return;

	const size_t base = gid * 4u;
	adaptiveAuxBuff[base + 0u] = 0.f;
	adaptiveAuxBuff[base + 1u] = 0.f;
	adaptiveAuxBuff[base + 2u] = 0.f;
	adaptiveAuxBuff[base + 3u] = 0.f;
	adaptiveClassACountBuff[gid] = 0u;
	adaptiveCappedBuff[gid] = 0;
}

//------------------------------------------------------------------------------
// GPU step G3: convergence check, 3x3 neighbor filter and active pixel list
// compaction on the device (mirrors CyclesAdaptiveSampling::RunConvergencePass(),
// FilterX()/FilterY() and the Morton compaction of the host path).
//
// adaptiveCappedBuff: 0 = normal, 1 = paused at the sample cap L,
//                     2 = finished by the hard maxSamples limit.
// adaptiveCountersBuff: [0] active, [1] unconverged, [2] capped, [3] saturated,
//                       [4] compacted count, [5] exposure valid count,
//                       [6] exposure Y sum (float bits).
//------------------------------------------------------------------------------

#define ADAPTIVE_CNT_ACTIVE 0
#define ADAPTIVE_CNT_UNCONVERGED 1
#define ADAPTIVE_CNT_CAPPED 2
#define ADAPTIVE_CNT_SATURATED 3
#define ADAPTIVE_CNT_COMPACT 4
#define ADAPTIVE_CNT_EXP_VALID 5
#define ADAPTIVE_CNT_EXP_SUM 6

// Linear thread index (independent of the LUXCORE_SORT get_global_id() redirection)
#if defined(LUXRAYS_CUDA_DEVICE)
#define ADAPTIVE_GID ((uint)(blockIdx.x * blockDim.x + threadIdx.x))
#else
#define ADAPTIVE_GID ((uint)get_global_id(0))
#endif

// Adds the number of threads with flag set to *counter. Every thread of the
// kernel must reach it (no early return before it).
OPENCL_FORCE_INLINE void Adaptive_CountAdd(__global uint *counter, const bool flag) {
#if defined(LUXRAYS_CUDA_DEVICE)
	const uint am = __activemask();
	const uint m = __ballot_sync(am, flag);
	const uint lane = threadIdx.x & 31u;
	if ((lane == (uint)(__ffs(am) - 1)) && m)
		atomicAdd(counter, (uint)__popc(m));
#else
	if (flag)
		atomic_inc(counter);
#endif
}

#define ADAPTIVE_FILM_PARAM_DECL \
		const uint subRegionWidth, const uint subRegionHeight, \
		const uint filmWidth, const uint filmSubRegion0, const uint filmSubRegion2, \
		__global const float *g0, __global const float *g1, __global const float *g2, __global const float *g3, \
		__global const float *g4, __global const float *g5, __global const float *g6, __global const float *g7

// Sum of all radiance groups (unfiltered on the GPU: the weight .w is the sample count)
OPENCL_FORCE_INLINE float3 Adaptive_GetRadianceSum(const uint filmIdx, float *n,
		__global const float *g0, __global const float *g1, __global const float *g2, __global const float *g3,
		__global const float *g4, __global const float *g5, __global const float *g6, __global const float *g7) {
	const size_t b = (size_t)filmIdx * 4u;
	float r = 0.f, g = 0.f, bl = 0.f;
	*n = g0 ? g0[b + 3u] : 0.f;
#define ADAPTIVE_ADD_GROUP(G) if (G) { r += G[b + 0u]; g += G[b + 1u]; bl += G[b + 2u]; }
	ADAPTIVE_ADD_GROUP(g0)
	ADAPTIVE_ADD_GROUP(g1)
	ADAPTIVE_ADD_GROUP(g2)
	ADAPTIVE_ADD_GROUP(g3)
	ADAPTIVE_ADD_GROUP(g4)
	ADAPTIVE_ADD_GROUP(g5)
	ADAPTIVE_ADD_GROUP(g6)
	ADAPTIVE_ADD_GROUP(g7)
#undef ADAPTIVE_ADD_GROUP
	return MAKE_FLOAT3(r, g, bl);
}

// Average luminance of the unfiltered radiance for the exposure calibration
// (same as the host CalibrateExposure() from fullBuf). Run once.
__kernel void Adaptive_ExposureSum(
		ADAPTIVE_FILM_PARAM_DECL,
		__global uint *adaptiveCountersBuff) {
	const uint gid = ADAPTIVE_GID;
	const uint count = subRegionWidth * subRegionHeight;

	float y = 0.f;
	bool valid = false;
	if (gid < count) {
		const uint sx = gid % subRegionWidth;
		const uint sy = gid / subRegionWidth;
		const uint filmIdx = (filmSubRegion0 + sx) + (filmSubRegion2 + sy) * filmWidth;
		float n;
		const float3 sum = Adaptive_GetRadianceSum(filmIdx, &n, g0, g1, g2, g3, g4, g5, g6, g7);
		if (n > 0.f) {
			const float invN = 1.f / n;
			const float v = Spectrum_Y(MAKE_FLOAT3(sum.x * invN, sum.y * invN, sum.z * invN));
			if (!isnan(v) && !isinf(v) && (v > 0.f)) {
				y = v;
				valid = true;
			}
		}
	}

	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_EXP_VALID], valid);
#if defined(LUXRAYS_CUDA_DEVICE)
	const uint am = __activemask();
	if (am == 0xffffffffu) {
		for (int offset = 16; offset > 0; offset >>= 1)
			y += __shfl_down_sync(0xffffffffu, y, offset);
		if (((threadIdx.x & 31u) == 0u) && (y > 0.f))
			AtomicAdd((__global float *)&adaptiveCountersBuff[ADAPTIVE_CNT_EXP_SUM], y);
	} else if (valid)
		AtomicAdd((__global float *)&adaptiveCountersBuff[ADAPTIVE_CNT_EXP_SUM], y);
#else
	if (valid)
		AtomicAdd((__global float *)&adaptiveCountersBuff[ADAPTIVE_CNT_EXP_SUM], y);
#endif
}

// Per pixel convergence test, based on Blender Cycles (Apache-2.0),
// intern/cycles/kernel/film/adaptive_sampling.h. Writes the persistent converged
// flag (aux.w), the capped state and the active mask (input of the filter).
__kernel void Adaptive_ConvergenceCheck(
		ADAPTIVE_FILM_PARAM_DECL,
		__global float *adaptiveAuxBuff,
		__global const uint *adaptiveClassACountBuff,
		__global uchar *adaptiveCappedBuff,
		__global uchar *adaptiveMaskBuff,
		__global uint *adaptiveCountersBuff,
		__global void *samplerSharedDataBuff,
		__global float *filmNoise,
		const float effectiveThreshold,
		const float exposureScale,
		const uint minSamples,
		const uint sampleCap,
		const uint maxSamples,
		const uint resetConverged) {
	const uint gid = ADAPTIVE_GID;
	const uint count = subRegionWidth * subRegionHeight;
	const float invEffThreshold = (effectiveThreshold > 0.f) ? (1.f / effectiveThreshold) : 0.f;

	bool isActive = false;
	bool isUnconverged = false;
	bool isCapped = false;
	bool isSaturated = false;

	if (gid < count) {
		const size_t base = (size_t)gid * 4u;
		const uint sx = gid % subRegionWidth;
		const uint sy = gid / subRegionWidth;
		const uint filmIdx = (filmSubRegion0 + sx) + (filmSubRegion2 + sy) * filmWidth;

		float n;
		const float3 sum = Adaptive_GetRadianceSum(filmIdx, &n, g0, g1, g2, g3, g4, g5, g6, g7);

		// When the G3b sampler gate is enabled (samplerSharedDataBuff != nullptr), count started
		// Sobol passes as well so NaN-dropped or in-flight samples cannot deadlock sampleCap/maxSamples.
		float effN = n;
		if (samplerSharedDataBuff) {
			const uint startedPasses = SobolSampler_GetPassesPtr(
					(__global SobolSamplerSharedData *)samplerSharedDataBuff)[gid];
			if (startedPasses > SOBOL_STARTOFFSET)
				effN = fmax(n, (float)(startedPasses - SOBOL_STARTOFFSET));
		}

		if ((maxSamples > 0u) && (effN >= (float)maxSamples)) {
			// Hard per-pixel sample limit: permanently done
			adaptiveAuxBuff[base + 3u] = 1.f;
			adaptiveCappedBuff[gid] = 2;
			isSaturated = true;
			if (filmNoise)
				filmNoise[filmIdx] = 0.f;
		} else if (!resetConverged && (adaptiveAuxBuff[base + 3u] != 0.f)) {
			adaptiveCappedBuff[gid] = 0;
			if (filmNoise)
				filmNoise[filmIdx] = 0.f;
		} else {
			const uint nA = adaptiveClassACountBuff[gid];
			bool converged = false;
			float diagNoise = INFINITY;
			if ((n >= (float)minSamples) && (nA > 0u) && ((float)nA < n)) {
				const float invN = 1.f / n;
				const float invNA = 1.f / (float)nA;
				const float meanR = sum.x * invN;
				const float meanG = sum.y * invN;
				const float meanB = sum.z * invN;
				const float auxMeanR = adaptiveAuxBuff[base + 0u] * invNA;
				const float auxMeanG = adaptiveAuxBuff[base + 1u] * invNA;
				const float auxMeanB = adaptiveAuxBuff[base + 2u] * invNA;

				const float errorDiff = (fabs(meanR - auxMeanR) +
						fabs(meanG - auxMeanG) +
						fabs(meanB - auxMeanB)) * exposureScale;
				const float intensity = (meanR + meanG + meanB) * exposureScale;
				const float errorNorm = (intensity < 1.f) ? sqrt(fmax(0.f, intensity)) : intensity;
				const float error = errorDiff / (0.0001f + errorNorm);

				const bool finiteErr = !isnan(error) && !isinf(error);
				converged = finiteErr && (error < effectiveThreshold);
				diagNoise = converged ? 0.f : (finiteErr ? (error * invEffThreshold) : INFINITY);
			}

			adaptiveAuxBuff[base + 3u] = converged ? 1.f : 0.f;
			if (converged)
				adaptiveCappedBuff[gid] = 0;
			else {
				isUnconverged = true;
				isCapped = (sampleCap > 0u) && (effN >= (float)sampleCap);
				isActive = !isCapped;
				adaptiveCappedBuff[gid] = isCapped ? 1 : 0;
			}
			if (filmNoise)
				filmNoise[filmIdx] = diagNoise;
		}

		adaptiveMaskBuff[gid] = isActive ? 1 : 0;
	}

	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_ACTIVE], isActive);
	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_UNCONVERGED], isUnconverged);
	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_CAPPED], isCapped);
	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_SATURATED], isSaturated);
}

// Degenerate (zero variance) scenes in progressive mode: every pixel not finished
// by the hard limit becomes active again.
__kernel void Adaptive_ResetAll(
		const uint count,
		__global float *adaptiveAuxBuff,
		__global uchar *adaptiveCappedBuff,
		__global uchar *adaptiveMaskBuff,
		__global uint *adaptiveCountersBuff) {
	const uint gid = ADAPTIVE_GID;
	bool isActive = false;
	if (gid < count) {
		if (adaptiveCappedBuff[gid] != 2) {
			adaptiveAuxBuff[(size_t)gid * 4u + 3u] = 0.f;
			adaptiveCappedBuff[gid] = 0;
			isActive = true;
		}
		adaptiveMaskBuff[gid] = isActive ? 1 : 0;
	}
	Adaptive_CountAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_ACTIVE], isActive);
}

// 1-pixel dilation of the active pixels, identical to the host FilterX() followed
// by FilterY(): a pixel that is neither capped nor finished by maxSamples becomes
// active when a row neighbor is active (X pass), then when the pixel above or
// below is active after the X pass (Y pass).
OPENCL_FORCE_INLINE bool Adaptive_ActiveAfterX(const uint sx, const uint sy, const uint w,
		__global const uchar *capped, __global const uchar *mask) {
	const uint idx = sx + sy * w;
	if (mask[idx])
		return true;
	if (capped[idx] != 0)
		return false;
	return ((sx > 0u) && mask[idx - 1u]) || ((sx + 1u < w) && mask[idx + 1u]);
}

__kernel void Adaptive_Filter(
		const uint subRegionWidth, const uint subRegionHeight,
		__global const uchar *adaptiveCappedBuff,
		__global const uchar *adaptiveMaskBuff,
		__global uchar *adaptiveMask2Buff) {
	const uint gid = ADAPTIVE_GID;
	if (gid >= subRegionWidth * subRegionHeight)
		return;

	const uint sx = gid % subRegionWidth;
	const uint sy = gid / subRegionWidth;
	bool active = Adaptive_ActiveAfterX(sx, sy, subRegionWidth, adaptiveCappedBuff, adaptiveMaskBuff);
	if (!active && (adaptiveCappedBuff[gid] == 0)) {
		active = ((sy > 0u) && Adaptive_ActiveAfterX(sx, sy - 1u, subRegionWidth, adaptiveCappedBuff, adaptiveMaskBuff)) ||
				((sy + 1u < subRegionHeight) && Adaptive_ActiveAfterX(sx, sy + 1u, subRegionWidth, adaptiveCappedBuff, adaptiveMaskBuff));
	}
	adaptiveMask2Buff[gid] = active ? 1 : 0;
}

// Compacts the active pixels in Morton order (the order is kept inside each warp)
// and clears the converged flag of the pixels reactivated by the filter.
__kernel void Adaptive_Compact(
		const uint count,
		const uint subRegionWidth,
		const uint filmWidth,
		const uint filmSubRegion0,
		const uint filmSubRegion2,
		__global const uint *adaptiveMortonOrderBuff,
		__global const uchar *adaptiveFinalMaskBuff,
		__global float *adaptiveAuxBuff,
		__global uint *adaptiveCountersBuff,
		__global uint *adaptiveActivePixelsBuff,
		__global float *filmNoise) {
	const uint gid = ADAPTIVE_GID;
	uint pxIdx = 0u;
	bool isActive = false;
	if (gid < count) {
		pxIdx = adaptiveMortonOrderBuff[gid];
		isActive = (adaptiveFinalMaskBuff[pxIdx] != 0);
		if (isActive) {
			adaptiveAuxBuff[(size_t)pxIdx * 4u + 3u] = 0.f;
			if (filmNoise) {
				const uint sx = pxIdx % subRegionWidth;
				const uint sy = pxIdx / subRegionWidth;
				const uint filmIdx = (filmSubRegion0 + sx) + (filmSubRegion2 + sy) * filmWidth;
				if (filmNoise[filmIdx] == 0.f)
					filmNoise[filmIdx] = 1.f;
			}
		}
	}

#if defined(LUXRAYS_CUDA_DEVICE)
	const uint am = __activemask();
	const uint m = __ballot_sync(am, isActive);
	const uint lane = threadIdx.x & 31u;
	const int leader = __ffs(am) - 1;
	uint base = 0u;
	if ((lane == (uint)leader) && m)
		base = atomicAdd(&adaptiveCountersBuff[ADAPTIVE_CNT_COMPACT], (uint)__popc(m));
	base = __shfl_sync(am, base, leader);
	if (isActive)
		adaptiveActivePixelsBuff[base + (uint)__popc(m & ((1u << lane) - 1u))] = pxIdx;
#else
	if (isActive)
		adaptiveActivePixelsBuff[atomic_inc(&adaptiveCountersBuff[ADAPTIVE_CNT_COMPACT])] = pxIdx;
#endif
}

// G3b: wakes tasks put into MK_DONE by the per-pixel sampleCap sampler gate once a
// convergence check updates the active pixel list or raises sampleCap.
__kernel void Adaptive_WakeDoneTasks(
		const uint taskCount,
		__global GPUTaskState *tasksState) {
	const uint gid = ADAPTIVE_GID;
	if (gid >= taskCount)
		return;
	if (tasksState[gid].state == MK_DONE)
		tasksState[gid].state = MK_NEXT_SAMPLE;
}
#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
