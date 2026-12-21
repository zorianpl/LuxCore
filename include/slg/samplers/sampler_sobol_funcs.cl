#line 2 "sampler_sobol_funcs.cl"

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
// Owen scrambled and blue noise patterns (GPU only)
//
// Adapted from Blender Cycles, kernel/sample/{pattern,sobol_burley,util}.h and
// util/hash.h, SPDX-License-Identifier: Apache-2.0,
// Copyright 2011-2022 Blender Foundation. Changed for the LuxCore dimensions.
//
// Based on "Practical Hash-based Owen Scrambling", Brent Burley, 2020, and
// https://psychopath.io/post/2022_07_24_owen_scrambling_based_dithered_blue_noise_sampling
//------------------------------------------------------------------------------

#define SOBOL_PATTERN_CLASSIC 0
#define SOBOL_PATTERN_PIXELSEED 1
#define SOBOL_PATTERN_OWEN 2
#define SOBOL_PATTERN_BLUENOISE 3

OPENCL_FORCE_INLINE uint SobolPattern_ReverseBits(uint x) {
#if defined(LUXRAYS_CUDA_DEVICE)
	return __brev(x);
#else
	x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
	x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
	x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
	x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
	return (x << 16) | (x >> 16);
#endif
}

OPENCL_FORCE_INLINE uint SobolPattern_Hash(uint i) {
	i ^= i >> 16;
	i *= 0x21f0aaadu;
	i ^= i >> 15;
	i *= 0xd35a2d97u;
	i ^= i >> 15;

	return i ^ 0xe6fe3bebu;
}

OPENCL_FORCE_INLINE uint SobolPattern_ReversedOwen(uint n, const uint seed) {
	n ^= n * 0x3d20adeau;
	n += seed;
	n *= (seed >> 16) | 1u;
	n ^= n * 0x05526c56u;
	n ^= n * 0x53a22864u;

	return n;
}

OPENCL_FORCE_INLINE uint SobolPattern_OwenBase4(const uint i, const uint seed) {
	uint n = SobolPattern_ReverseBits(i);

	n ^= n * 0x3d20adeau;
	n ^= (n >> 1) & (n << 1) & 0x55555555u;
	n += seed;
	n *= (seed >> 16) | 1u;
	n ^= (n >> 1) & (n << 1) & 0x55555555u;
	n ^= n * 0x05526c56u;
	n ^= n * 0x53a22864u;

	return SobolPattern_ReverseBits(n);
}

OPENCL_FORCE_INLINE uint SobolPattern_ExpandBits(uint x) {
	x &= 0x0000ffffu;
	x = (x ^ (x << 8)) & 0x00ff00ffu;
	x = (x ^ (x << 4)) & 0x0f0f0f0fu;
	x = (x ^ (x << 2)) & 0x33333333u;
	x = (x ^ (x << 1)) & 0x55555555u;

	return x;
}

// The value stored in SobolSample::rngPass for the OWEN and BLUENOISE patterns
OPENCL_FORCE_INLINE uint SobolPattern_PixelKey(const uint pattern,
		const uint pixelX, const uint pixelY, const uint seedBase) {
	const uint morton = (SobolPattern_ExpandBits(pixelX) << 1) | SobolPattern_ExpandBits(pixelY);

	return (pattern == SOBOL_PATTERN_BLUENOISE) ?
		SobolPattern_OwenBase4(morton, SobolPattern_Hash(seedBase)) :
		SobolPattern_Hash(morton ^ SobolPattern_Hash(seedBase));
}

OPENCL_FORCE_INLINE float SobolPattern_GetSample(
		__global const uint* restrict sobolDirections,
		const uint pattern, const uint patternLength, const uint seedBase,
		const uint samplePass, const uint pixelKey, const uint index) {
	// The scrambled sequences have to start from 0 to be well stratified
	const uint pass = samplePass - SOBOL_STARTOFFSET;

	// Dimensions used together share the same set: they are stratified together.
	// Different sets are not correlated.
	uint set = index;
	uint comp = 0;
	if (index < IDX_BSDF_OFFSET) {
		if ((index == IDX_SCREEN_Y) || (index == IDX_DOF_Y)) {
			set = index - 1;
			comp = 1;
		}
	} else {
		const uint rel = (index - IDX_BSDF_OFFSET) % VERTEX_SAMPLE_SIZE;
		if (rel == IDX_BSDF_Y) {
			set = index - 1;
			comp = 1;
		} else if ((rel == IDX_DIRECTLIGHT_Y) || (rel == IDX_DIRECTLIGHT_Z)) {
			comp = rel - IDX_DIRECTLIGHT_X;
			set = index - comp;
		}
	}

	uint sequenceIndex, seed, reversedMask;
	if (pattern == SOBOL_PATTERN_BLUENOISE) {
		// All pixels share a single sequence, each one receives a section of it.
		// Once the section is finished, a new sequence is started.
		sequenceIndex = pixelKey * patternLength + (pass & (patternLength - 1));
		seed = SobolPattern_Hash(seedBase + pass / patternLength);
		reversedMask = 0xffffffffu;
	} else {
		// One sequence for each pixel, up to 2^16 samples
		sequenceIndex = pass;
		seed = pixelKey;
		reversedMask = 0xffff0000u;
	}
	seed ^= SobolPattern_Hash(set);

	// Shuffle the sequence
	const uint reversedIndex = SobolPattern_ReversedOwen(SobolPattern_ReverseBits(sequenceIndex),
			seed ^ 0xcaa726acu) & reversedMask;

	uint reversedResult;
	if (comp == 0)
		// The first Sobol dimension is the van der Corput sequence
		reversedResult = SobolPattern_ReverseBits(reversedIndex);
	else
		reversedResult = SobolPattern_ReverseBits(SobolSequence_SobolDimension(
				sobolDirections, SobolPattern_ReverseBits(reversedIndex), comp));

	const uint result = SobolPattern_ReverseBits(SobolPattern_ReversedOwen(reversedResult,
			SobolPattern_Hash(seed + 0x9e3779b9u * (comp + 1))));

	return fmin(result * (1.f / 4294967296.f), 0.99999994f);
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

			const uint pattern = taskConfig->sampler.sobol.pattern;
			if (pattern >= SOBOL_PATTERN_OWEN)
				return SobolPattern_GetSample(sobolDirections, pattern, taskConfig->sampler.sobol.patternLength,
						samplerSharedData->seedBase, sample->pass, sample->rngPass, index);

			return SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, index);	
		}
	}
}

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
}

OPENCL_FORCE_INLINE void SobolSamplerSharedData_GetNewBucket(__global SobolSamplerSharedData *samplerSharedData,
		const uint bucketCount, uint *newBucketIndex, uint *seed) {
	*newBucketIndex = atomic_inc(&samplerSharedData->bucketIndex) % bucketCount;

    *seed = (samplerSharedData->seedBase + *newBucketIndex) % (0xFFFFFFFFu - 1u) + 1u;
}

OPENCL_FORCE_INLINE void SobolSampler_InitNewSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float * filmUserImportance,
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

		const uint pattern = sampler->sobol.pattern;
		if (pattern == SOBOL_PATTERN_PIXELSEED) {
			// The seed depends on the pixel only, so all buckets overlapping on
			// the same pixel continue the same sequence
			Seed pixelSeed;
			Rnd_Init((SobolPattern_Hash(samplerSharedData->seedBase) ^ (pixelX + pixelY * filmWidth)) % (0xFFFFFFFFu - 1u) + 1u, &pixelSeed);
			sample->rngPass = Rnd_UintValue(&pixelSeed);
			sample->rng0 = Rnd_FloatValue(&pixelSeed);
			sample->rng1 = Rnd_FloatValue(&pixelSeed);
		} else if (pattern >= SOBOL_PATTERN_OWEN)
			sample->rngPass = SobolPattern_PixelKey(pattern, pixelX, pixelY, samplerSharedData->seedBase);

		// Initialize IDX_SCREEN_X and IDX_SCREEN_Y sample

		__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);
		if (pattern >= SOBOL_PATTERN_OWEN) {
			samplesData[IDX_SCREEN_X] = pixelX + SobolPattern_GetSample(sobolDirections, pattern, sampler->sobol.patternLength,
					samplerSharedData->seedBase, sample->pass, sample->rngPass, IDX_SCREEN_X);
			samplesData[IDX_SCREEN_Y] = pixelY + SobolPattern_GetSample(sobolDirections, pattern, sampler->sobol.patternLength,
					samplerSharedData->seedBase, sample->pass, sample->rngPass, IDX_SCREEN_Y);
		} else {
			samplesData[IDX_SCREEN_X] = pixelX + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_X);
			samplesData[IDX_SCREEN_Y] = pixelY + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_Y);
		}
		break;
	}
	
	sample->rngGeneratorSeed = rngGeneratorSeed;

	// Save the new values
	sample->pixelOffset = pixelOffset;
	sample->passOffset = passOffset;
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

	SobolSampler_NextSample(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);

	return true;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
