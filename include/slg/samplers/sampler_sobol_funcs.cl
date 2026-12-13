#line 2 "sampler_sobol_funcs.cl"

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

//------------------------------------------------------------------------------
// Sobol Sequence
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE uint SobolSequence_SobolDimension(
		__global const uint* restrict sobolDirections,
		const uint index, const uint dimension) {
	const uint offset = dimension * SOBOL_BITS;
	uint result = 0;
	uint i = index;

	for (uint j = 0; i; i >>= 1, j++) {
		if (i & 1)
			result ^= sobolDirections[offset + j];
	}

	return result;
}

OPENCL_FORCE_INLINE float SobolSequence_GetSample(
		__global const uint* restrict sobolDirections,
		const uint pass, const uint rngPass, const float rng0, const float rng1,
		const uint index) {
	// I scramble pass too in order avoid correlations visible with LIGHTCPU and PATHCPU
	const uint iResult = SobolSequence_SobolDimension(sobolDirections, pass + rngPass, index);
	const float fResult = iResult * (1.f / 0xffffffffu);

	// Cranley-Patterson rotation to reduce visible regular patterns
	const float shift = (index & 1) ? rng0 : rng1;
	const float val = fResult + shift;

	return val - floor(val);
}

//------------------------------------------------------------------------------
// Sobol Sampler Kernel
//------------------------------------------------------------------------------

#define SOBOLSAMPLER_TOTAL_U_SIZE 2

OPENCL_FORCE_INLINE __global uint *SobolSampler_GetPassesPtr(__global SobolSamplerSharedData *samplerSharedData) {
	// Sobol pass array is appended at the end of slg::ocl::SobolSamplerSharedData
	return (__global uint *)(
			(__global char *)samplerSharedData +
			sizeof(SobolSamplerSharedData));
}

OPENCL_FORCE_INLINE __global const uint* restrict SobolSampler_GetSobolDirectionsPtr(__global SobolSamplerSharedData *samplerSharedData) {
	// Sobol directions array is appended at the end of slg::ocl::SobolSamplerSharedData + all pass values
	return (__global uint *)(
			(__global char *)samplerSharedData +
			sizeof(SobolSamplerSharedData) +
			sizeof(uint) * samplerSharedData->filmRegionPixelCount);
}

OPENCL_FORCE_INLINE float SobolSampler_GetSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		const uint index
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);

	switch (index) {
		case IDX_SCREEN_X: {
			__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];
			return samplesData[IDX_SCREEN_X];
		}
		case IDX_SCREEN_Y: {
			__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];
			return samplesData[IDX_SCREEN_Y];
		}
		default: {
			__global SobolSamplerSharedData *samplerSharedData = (__global SobolSamplerSharedData *)samplerSharedDataBuff;
			__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);

			__global SobolSample *samples = (__global SobolSample *)samplesBuff;
			__global SobolSample *sample = &samples[gid];

			return SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, index);	
		}
	}
}

#if defined(SLG_ADAPTIVE_CYCLES)
// Based on Blender Cycles (Apache-2.0), intern/cycles/kernel/sample/pattern.h:
// splits Sobol sample sequence into two well-stratified halves (class A vs class B).
OPENCL_FORCE_INLINE bool SobolSampler_SampleIsClassA(const uint sampleIndex) {
#if defined(LUXRAYS_CUDA_DEVICE)
	return (__popc(sampleIndex & 0xaaaaaaaau) & 1u) != 0u;
#else
	uint v = sampleIndex & 0xaaaaaaaau;
	v = v - ((v >> 1) & 0x55555555u);
	v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
	const uint count = (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
	return (count & 1u) != 0u;
#endif
}
#endif

OPENCL_FORCE_INLINE void SobolSampler_SplatSample(
		__constant const GPUTaskConfiguration* restrict taskConfig
		SAMPLER_PARAM_DECL
		FILM_PARAM_DECL
		) {
	const size_t gid = get_global_id(0);
	__global SampleResult *sampleResult = &sampleResultsBuff[gid];

	Film_AddSample(sampleResult->pixelX, sampleResult->pixelY,
			sampleResult, 1.f
			FILM_PARAM);

#if defined(SLG_ADAPTIVE_CYCLES)
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];
	if (sample->rngGeneratorSeed.s3 != 0u) {
		const uint px = sampleResult->pixelX;
		const uint py = sampleResult->pixelY;
		if ((px >= filmSubRegion0) && (px <= filmSubRegion1) &&
				(py >= filmSubRegion2) && (py <= filmSubRegion3)) {
			// Match Film_AddIfValidWeightedPixel4 NaN/Inf check; do not use filmRadianceGroupScale
			// because it is zero when the BCD denoiser is disabled.
			float sumR = 0.f;
			float sumG = 0.f;
			float sumB = 0.f;
			bool anyValid = false;
			if (!sampleResult->isHoldout) {
				for (uint g = 0u; g < FILM_MAX_RADIANCE_GROUP_COUNT; ++g) {
					if (filmRadianceGroup[g]) {
						const float r = sampleResult->radiancePerPixelNormalized[g].c[0];
						const float gr = sampleResult->radiancePerPixelNormalized[g].c[1];
						const float b = sampleResult->radiancePerPixelNormalized[g].c[2];
						if (!isnan(r) && !isinf(r) &&
								!isnan(gr) && !isinf(gr) &&
								!isnan(b) && !isinf(b)) {
							sumR += r;
							sumG += gr;
							sumB += b;
							anyValid = true;
						}
					}
				}
			} else {
				// Holdout radiance was already cleared to 0 before splatting; Film_AddSample added weight 1
				anyValid = true;
			}

			if (anyValid) {
				const uint sampleIdx = (sample->pass >= SOBOL_STARTOFFSET) ?
						(sample->pass - SOBOL_STARTOFFSET) : 0u;
				if (SobolSampler_SampleIsClassA(sampleIdx)) {
					const uint subRegionWidth = filmSubRegion1 - filmSubRegion0 + 1u;
					const uint idx = (px - filmSubRegion0) + (py - filmSubRegion2) * subRegionWidth;
					const size_t base = (size_t)idx * 4u;
					AtomicAdd(&adaptiveAuxBuff[base + 0u], sumR);
					AtomicAdd(&adaptiveAuxBuff[base + 1u], sumG);
					AtomicAdd(&adaptiveAuxBuff[base + 2u], sumB);
					atomic_inc(&adaptiveClassACountBuff[idx]);
				}
			}
		}

		// Increment samples-since-check counter (warp-aggregated on CUDA sm_70+ to cut atomic contention)
#if defined(LUXRAYS_CUDA_DEVICE) && (__CUDA_ARCH__ >= 700)
		const uint activeMask = __activemask();
		const uint leader = (uint)(__ffs((int)activeMask) - 1);
		if ((threadIdx.x & 31u) == leader)
			atomicAdd(&adaptiveStateBuff[ADAPTIVE_STATE_SAMPLES_SINCE_CHECK], (uint)__popc(activeMask));
#else
		atomic_inc(&adaptiveStateBuff[ADAPTIVE_STATE_SAMPLES_SINCE_CHECK]);
#endif
	}
#endif
}

OPENCL_FORCE_INLINE void SobolSamplerSharedData_GetNewBucket(__global SobolSamplerSharedData *samplerSharedData,
		const uint bucketCount, uint *newBucketIndex, uint *seed) {
	*newBucketIndex = atomic_inc(&samplerSharedData->bucketIndex) % bucketCount;

    *seed = (samplerSharedData->seedBase + *newBucketIndex) % (0xFFFFFFFFu - 1u) + 1u;
}

#if defined(SLG_ADAPTIVE_CYCLES)
OPENCL_FORCE_INLINE bool SobolSampler_InitNewSampleCycles(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__constant const Sampler *sampler = &taskConfig->sampler;
	__global SobolSamplerSharedData *samplerSharedData = (__global SobolSamplerSharedData *)samplerSharedDataBuff;
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];
	__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];

	const uint activeCount = adaptiveStateBuff[ADAPTIVE_STATE_ACTIVE_COUNT];
	if (activeCount == 0u) {
		sample->rngGeneratorSeed.s3 = 0u;
		return false;
	}

	const uint curGen = adaptiveStateBuff[ADAPTIVE_STATE_GENERATION];
	const uint sampleCap = adaptiveStateBuff[ADAPTIVE_STATE_SAMPLE_CAP];
	const uint bucketSize = sampler->sobol.bucketSize;
	const uint superSampling = sampler->sobol.superSampling;
	const uint overlapping = sampler->sobol.overlapping;

	// Reduce effective bucket size when few pixels remain active so threads spread across
	// distinct pixels instead of contending on the same pixelPasses entry.
	const uint effBucketSize = (activeCount >= 65536u) ?
			min(bucketSize, activeCount) :
			((activeCount >= 4096u) ? min(min(bucketSize, 4u), activeCount) : 1u);
	const uint activeBucketCount = overlapping * ((activeCount + effBucketSize - 1u) / effBucketSize);

	uint bucketIndex = sample->bucketIndex;
	uint pixelOffset = sample->pixelOffset;
	uint passOffset = sample->passOffset;

	// Detect active-list generation change (stored in unused rngGeneratorSeed.s1)
	if (sample->rngGeneratorSeed.s1 != curGen) {
		sample->rngGeneratorSeed.s1 = curGen;
		pixelOffset = effBucketSize;
		passOffset = superSampling;
	}

	passOffset++;
	if (passOffset >= superSampling) {
		pixelOffset++;
		passOffset = 0u;

		if (pixelOffset >= effBucketSize) {
			uint bucketSeed;
			SobolSamplerSharedData_GetNewBucket(samplerSharedData, activeBucketCount,
					&bucketIndex, &bucketSeed);
			sample->bucketIndex = bucketIndex;
			pixelOffset = 0u;
			passOffset = 0u;
		}
	}

	uint pos = (bucketIndex / overlapping) * effBucketSize + pixelOffset;
	if (pos >= activeCount) {
		uint bucketSeed;
		SobolSamplerSharedData_GetNewBucket(samplerSharedData, activeBucketCount,
				&bucketIndex, &bucketSeed);
		sample->bucketIndex = bucketIndex;
		pixelOffset = 0u;
		passOffset = 0u;
		pos = (bucketIndex / overlapping) * effBucketSize;
		if (pos >= activeCount)
			pos = pos % activeCount;
	}

	const uint subRegionWidth = filmSubRegion1 - filmSubRegion0 + 1u;
	__global uint *pixelPasses = SobolSampler_GetPassesPtr(samplerSharedData);
	uint subRegionPixelIdx = adaptiveActivePixelsBuff[pos];
	uint acquiredPass = 0u;

	if (sampleCap == 0u) {
		// Uncapped fast path (progressive default / gate disabled)
#if !defined(LUXCORE_AMD_OPENCL)
		acquiredPass = atomic_inc(&pixelPasses[subRegionPixelIdx]);
#else
		__global uint *pixelPass = pixelPasses + subRegionPixelIdx;
		uint oldVal, newVal;
		do {
			oldVal = *pixelPass;
			newVal = oldVal + 1u;
		} while (atomic_cmpxchg(pixelPass, oldVal, newVal) != oldVal);
		acquiredPass = oldVal;
#endif
	} else {
		// G3b sampler gate: enforce pixelPasses < SOBOL_STARTOFFSET + sampleCap without
		// creating gaps in the Sobol sequence when sampleCap is raised on a later check.
		const uint maxPass = (sampleCap <= (0xffffffffu - SOBOL_STARTOFFSET)) ?
				(SOBOL_STARTOFFSET + sampleCap) : 0xffffffffu;
		const uint maxRetries = min(8u, activeCount);
		const uint stride = (activeCount > maxRetries) ? ((activeCount / maxRetries) | 1u) : 1u;
		bool acquired = false;

		for (uint attempt = 0u; attempt < maxRetries; ++attempt) {
			if (attempt > 0u) {
				pos += stride;
				if (pos >= activeCount)
					pos -= activeCount;
				subRegionPixelIdx = adaptiveActivePixelsBuff[pos];
			}

			__global uint *pixelPass = pixelPasses + subRegionPixelIdx;
			uint oldPass = *pixelPass;
			while (oldPass < maxPass) {
				const uint prev = atomic_cmpxchg(pixelPass, oldPass, oldPass + 1u);
				if (prev == oldPass) {
					acquiredPass = oldPass;
					acquired = true;
					break;
				}
				oldPass = prev;
			}
			if (acquired)
				break;
		}

		if (!acquired) {
			sample->pixelOffset = pixelOffset;
			sample->passOffset = passOffset;
			sample->rngGeneratorSeed.s3 = 0u;
			return false;
		}
	}

	const uint subRegionPixelX = subRegionPixelIdx % subRegionWidth;
	const uint subRegionPixelY = subRegionPixelIdx / subRegionWidth;

	const uint pixelX = filmSubRegion0 + subRegionPixelX;
	const uint pixelY = filmSubRegion2 + subRegionPixelY;

	sample->pass = acquiredPass;
	sample->rngGeneratorSeed.s2 = subRegionPixelIdx;
	sample->rngGeneratorSeed.s3 = 1u;

	// Deterministic per-pixel Cranley-Patterson rotation independent of bucketIndex
	// so Sobol stratification and A/B half-sample pairing remain intact across compactions.
	uint h = subRegionPixelX * 374761393u + subRegionPixelY * 668265263u +
			samplerSharedData->seedBase * 2147483647u;
	h = (h ^ (h >> 13u)) * 1274126177u;
	h ^= (h >> 16u);
	Seed pixelSeed;
	Rnd_Init(h ? h : 1u, &pixelSeed);

	sample->rng0 = Rnd_FloatValue(&pixelSeed);
	sample->rng1 = Rnd_FloatValue(&pixelSeed);
	sample->rngPass = (uint)Rnd_UintValue(&pixelSeed);

	__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);
	samplesData[IDX_SCREEN_X] = pixelX + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_X);
	samplesData[IDX_SCREEN_Y] = pixelY + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_Y);

	sample->pixelOffset = pixelOffset;
	sample->passOffset = passOffset;
	return true;
}
#endif

OPENCL_FORCE_INLINE void SobolSampler_InitNewSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float * filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
#if defined(SLG_ADAPTIVE_CYCLES)
	SobolSampler_InitNewSampleCycles(taskConfig,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);
	return;
#else
	const size_t gid = get_global_id(0);
	__constant const Sampler *sampler = &taskConfig->sampler;
	__global SobolSamplerSharedData *samplerSharedData = (__global SobolSamplerSharedData *)samplerSharedDataBuff;
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];
	__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];

	const uint bucketSize = sampler->sobol.bucketSize;
	const uint tileSize = sampler->sobol.tileSize;
	const uint superSampling = sampler->sobol.superSampling;
	const uint overlapping = sampler->sobol.overlapping;
	
	const uint subRegionWidth = filmSubRegion1 - filmSubRegion0 + 1;
	const uint subRegionHeight = filmSubRegion3 - filmSubRegion2 + 1;

	const uint tiletWidthCount = (subRegionWidth + tileSize - 1) / tileSize;
	const uint tileHeightCount = (subRegionHeight + tileSize - 1) / tileSize;

	const uint bucketCount = overlapping * (tiletWidthCount * tileSize * tileHeightCount * tileSize + bucketSize - 1) / bucketSize;

	// Pick the pixel to render

	uint bucketIndex = sample->bucketIndex;
	uint pixelOffset = sample->pixelOffset;
	uint passOffset = sample->passOffset;

	Seed rngGeneratorSeed = sample->rngGeneratorSeed;
	for (;;) {
		passOffset++;
		if (passOffset >= superSampling) {
			pixelOffset++;
			passOffset = 0;

			if (pixelOffset >= bucketSize) {
				// Ask for a new bucket
				uint bucketSeed;
				SobolSamplerSharedData_GetNewBucket(samplerSharedData, bucketCount,
						&bucketIndex, &bucketSeed);

				sample->bucketIndex = bucketIndex;
				pixelOffset = 0;
				passOffset = 0;

				Rnd_Init(bucketSeed, &rngGeneratorSeed);
			}
		}

		// Transform the bucket index in a pixel coordinate

		const uint pixelBucketIndex = (bucketIndex / overlapping) * bucketSize + pixelOffset;
		const uint mortonCurveOffset = pixelBucketIndex % (tileSize * tileSize);
		const uint pixelTileIndex = pixelBucketIndex / (tileSize * tileSize);

		const uint subRegionPixelX = (pixelTileIndex % tiletWidthCount) * tileSize + DecodeMorton2X(mortonCurveOffset);
		const uint subRegionPixelY = (pixelTileIndex / tiletWidthCount) * tileSize + DecodeMorton2Y(mortonCurveOffset);
		if ((subRegionPixelX >= subRegionWidth) || (subRegionPixelY >= subRegionHeight)) {
			// Skip the pixels out of the film sub region
			continue;
		}

		const uint pixelX = filmSubRegion0 + subRegionPixelX;
		const uint pixelY = filmSubRegion2 + subRegionPixelY;

		if (filmNoise) {
			const float adaptiveStrength = sampler->sobol.adaptiveStrength;

			if (adaptiveStrength > 0.f) {
				// Pixels are sampled in accordance with how far from convergence they are
				const float noise = filmNoise[pixelX + pixelY * filmWidth];

				// Factor user driven importance sampling too
				float threshold;
				if (filmUserImportance) {
					const float userImportance = filmUserImportance[pixelX + pixelY * filmWidth];

					// Noise is initialized to INFINITY at start
					if (isinf(noise))
						threshold = userImportance;
					else
						threshold = (userImportance > 0.f) ? Lerp(sampler->sobol.adaptiveUserImportanceWeight, noise, userImportance) : 0.f;
				} else
					threshold = noise;

				// The floor for the pixel importance is given by the adaptiveness strength
				threshold = fmax(threshold, 1.f - adaptiveStrength);

				if (Rnd_FloatValue(seed) > threshold) {
					// Skip this pixel and try the next one

					// Workaround for preserving random number distribution behavior
					Rnd_UintValue(&rngGeneratorSeed);
					Rnd_FloatValue(&rngGeneratorSeed);
					Rnd_FloatValue(&rngGeneratorSeed);

					continue;
				}
			}
		}

		//----------------------------------------------------------------------
		// This code crashes the AMD OpenCL compiler:
		//
		// The array of fields is attached to the SamplerSharedData structure
#if !defined(LUXCORE_AMD_OPENCL)
		__global uint *pixelPasses = SobolSampler_GetPassesPtr(samplerSharedData);
		// Get the pass to do
		sample->pass = atomic_inc(&pixelPasses[subRegionPixelX + subRegionPixelY * subRegionWidth]);
#else   //----------------------------------------------------------------------
		// This one works:
		//
		// The array of fields is attached to the SamplerSharedData structure
		__global uint *pixelPass = SobolSampler_GetPassesPtr(samplerSharedData) + (subRegionPixelX + subRegionPixelY * subRegionWidth);
		// Get the pass to do
		uint oldVal, newVal;
		do {
				oldVal = *pixelPass;
				newVal = oldVal + 1;
		} while (atomic_cmpxchg(pixelPass, oldVal, newVal) != oldVal);
		sample->pass = oldVal;
#endif
		//----------------------------------------------------------------------

		// Initialize rng0 and rng1

		// Limit the number of pass skipped
		sample->rngPass = Rnd_UintValue(&rngGeneratorSeed);
		sample->rng0 = Rnd_FloatValue(&rngGeneratorSeed);
		sample->rng1 = Rnd_FloatValue(&rngGeneratorSeed);

		// Initialize IDX_SCREEN_X and IDX_SCREEN_Y sample

		__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);
		samplesData[IDX_SCREEN_X] = pixelX + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_X);
		samplesData[IDX_SCREEN_Y] = pixelY + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_Y);
		break;
	}
	
	sample->rngGeneratorSeed = rngGeneratorSeed;

	// Save the new values
	sample->pixelOffset = pixelOffset;
	sample->passOffset = passOffset;
#endif
}

OPENCL_FORCE_INLINE void SobolSampler_NextSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float *filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	SobolSampler_InitNewSample(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);
}

OPENCL_FORCE_INLINE bool SobolSampler_Init(__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float *filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__constant const Sampler *sampler = &taskConfig->sampler;
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];

	const uint bucketSize = sampler->sobol.bucketSize;
	sample->pixelOffset = bucketSize * bucketSize;
	sample->passOffset = sampler->sobol.superSampling;

#if defined(SLG_ADAPTIVE_CYCLES)
	sample->rngGeneratorSeed.s1 = 0u;
	sample->rngGeneratorSeed.s2 = 0u;
	sample->rngGeneratorSeed.s3 = 0u;
	return SobolSampler_InitNewSampleCycles(taskConfig,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);
#else
	SobolSampler_NextSample(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);

	return true;
#endif
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
