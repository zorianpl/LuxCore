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

/*
 * Per-pixel adaptive sampling estimator modeled after Blender Cycles
 * (Apache-2.0 License):
 *   - intern/cycles/kernel/sample/pattern.h (sample_is_class_A)
 *   - intern/cycles/kernel/film/adaptive_sampling.h (convergence check & X/Y filter)
 *   - intern/cycles/scene/integrator.cpp (threshold * 5.0f, auto min_samples)
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "luxrays/utils/atomic.h"
#include "luxrays/utils/strutils.h"
#include "luxrays/utils/utils.h"
#include "slg/film/film.h"
#include "slg/film/imagepipeline/imagepipeline.h"
#include "slg/film/imagepipeline/plugins/tonemaps/autolinear.h"
#include "slg/film/imagepipeline/plugins/tonemaps/linear.h"
#include "slg/film/imagepipeline/plugins/tonemaps/luxlinear.h"
#include "slg/film/noiseestimation/cyclesadaptive.h"
#include "slg/utils/mortoncurve.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// Helper functions for environment configuration
//------------------------------------------------------------------------------

namespace {

constexpr u_int kMaxSampleCap = (1u << 29);

float ReadCapFracFromEnv() {
	float capFrac = 0.05f;
	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_CAP_FRAC")) {
		char *endPtr = nullptr;
		const float val = std::strtof(s, &endPtr);
		if ((endPtr != s) && std::isfinite(val) && (val >= 0.f) && (val <= 1.f))
			capFrac = val;
	}
	return capFrac;
}

string ToLowerTrim(const char *raw) {
	if (!raw)
		return "";
	string s(raw);
	size_t first = 0;
	while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])))
		++first;
	size_t last = s.size();
	while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])))
		--last;
	s = s.substr(first, last - first);
	for (char &ch : s)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	return s;
}

u_int CalcAutoMinSamples(const float threshold) {
	// Based on Blender Cycles adaptive_sampling_min_samples():
	//   threshold = 0.1   -> 32
	//   threshold = 0.01  -> 64
	//   threshold = 0.001 -> 128
	const float clamped = Clamp(threshold, 1e-6f, 1.f);
	const float est = std::ceil(16.f / std::pow(clamped, 0.3f));
	return Max(4u, static_cast<u_int>(est));
}

} // namespace

//------------------------------------------------------------------------------
// CyclesAdaptiveSampling
//------------------------------------------------------------------------------

bool CyclesAdaptiveSampling::IsCyclesModeEnabled() {
	const char *env = std::getenv("LUXCORE_ADAPTIVE_MODE");
	if (!env)
		return false;
	return ToLowerTrim(env) == "cycles";
}

CyclesAdaptiveSampling::Config CyclesAdaptiveSampling::ConfigFromEnv() {
	Config cfg;
	cfg.threshold = 0.01f;
	cfg.minSamples = 0u;
	cfg.adaptiveStep = 16u;
	cfg.filterEnable = true;
	cfg.progressive = false;
	cfg.capEnable = true;
	cfg.exposureOverride = 0.f;
	cfg.maxSamples = 0u;
	cfg.stopTailFrac = 0.f;

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_THRESHOLD")) {
		const float val = static_cast<float>(std::atof(s));
		if (std::isfinite(val) && val > 0.f)
			cfg.threshold = val;
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_MIN_SAMPLES")) {
		const int val = std::atoi(s);
		if (val >= 0)
			cfg.minSamples = static_cast<u_int>(val);
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_STEP")) {
		const int val = std::atoi(s);
		if (val >= 2)
			cfg.adaptiveStep = static_cast<u_int>(val);
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_FILTER")) {
		cfg.filterEnable = (std::atoi(s) != 0);
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_PROGRESSIVE")) {
		cfg.progressive = (std::atoi(s) != 0);
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_CAP")) {
		cfg.capEnable = (std::atoi(s) != 0);
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_EXPOSURE")) {
		const string low = ToLowerTrim(s);
		if (!low.empty() && low != "auto") {
			const float val = static_cast<float>(std::atof(s));
			if (std::isfinite(val) && val > 0.f)
				cfg.exposureOverride = val;
		}
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_MAX_SAMPLES")) {
		char *endPtr = nullptr;
		const long long val = std::strtoll(s, &endPtr, 10);
		if ((endPtr != s) && (val >= 0)) {
			const long long clamped = Min<long long>(val, static_cast<long long>(kMaxSampleCap));
			cfg.maxSamples = static_cast<u_int>(clamped);
		}
	}

	if (const char *s = std::getenv("LUXCORE_ADAPTIVE_STOP_TAIL")) {
		char *endPtr = nullptr;
		const float val = std::strtof(s, &endPtr);
		if ((endPtr != s) && std::isfinite(val) && (val >= 0.f) && (val <= 1.f))
			cfg.stopTailFrac = val;
	}

	return cfg;
}

CyclesAdaptiveSampling::CyclesAdaptiveSampling(const Film &film, const u_int tileSize, const Config &cfg) :
	config(cfg),
	subRegionWidth(0u),
	subRegionHeight(0u),
	subRegionPixelCount(0u),
	resolvedMinSamples(4u),
	tileSizeUsed(Max(1u, tileSize)),
	currentGeneration(0u),
	resetEpoch(0u),
	totalSamplesAccum(0u),
	nextCheckSamples(0u),
	fullyConverged(false),
	exposureCalibrated(false),
	exposureScale(1.f),
	currentThreshold(cfg.threshold),
	currentSampleCap(0u),
	checkCount(0u)
{
	checkInProgress.clear();
	deviceBackend = nullptr;
	deviceFinalActiveCount = 0u;
	subRegion[0] = subRegion[1] = subRegion[2] = subRegion[3] = 0u;
	Reset(film, tileSize);
}

CyclesAdaptiveSampling::~CyclesAdaptiveSampling() {
}

void CyclesAdaptiveSampling::InitMortonOrder(const u_int tileSize) {
	const u_int ts = Max(1u, tileSize);
	const u_int tileWidthCount = (subRegionWidth + ts - 1u) / ts;
	const u_int tileHeightCount = (subRegionHeight + ts - 1u) / ts;
	const u_int tilePixelCount = ts * ts;

	mortonOrder.clear();
	mortonOrder.reserve(subRegionPixelCount);

	for (u_int ty = 0; ty < tileHeightCount; ++ty) {
		for (u_int tx = 0; tx < tileWidthCount; ++tx) {
			for (u_int m = 0; m < tilePixelCount; ++m) {
				const u_int sx = tx * ts + DecodeMorton2X(m);
				const u_int sy = ty * ts + DecodeMorton2Y(m);
				if ((sx < subRegionWidth) && (sy < subRegionHeight))
					mortonOrder.push_back(sx + sy * subRegionWidth);
			}
		}
	}
}

void CyclesAdaptiveSampling::Reset(const Film &film, const u_int tileSize) {
	// Serialize Reset() against any in-flight RunConvergenceUpdate().
	// Note: For interactive/viewport edits, Reset() should still be called while worker threads
	// are paused; avoiding reallocation when dimensions match keeps buffer addresses stable.
	while (checkInProgress.test_and_set(std::memory_order_acquire)) {
		// Spin briefly until any running check completes
	}

	const u_int *sr = film.GetSubRegion();
	const u_int newSubW = sr[1] - sr[0] + 1u;
	const u_int newSubH = sr[3] - sr[2] + 1u;
	const u_int newPixelCount = newSubW * newSubH;
	const u_int newTileSize = Max(1u, tileSize);

	const size_t expectedFloatSize = static_cast<size_t>(newPixelCount) * 4u;
	const bool sameSize = (newSubW == subRegionWidth) && (newSubH == subRegionHeight) &&
			(fullBuf.size() == expectedFloatSize) && (auxBuf.size() == expectedFloatSize) &&
			(classACount.size() == newPixelCount) && (cappedFlags.size() == newPixelCount);
	const bool sameMorton = sameSize && (newTileSize == tileSizeUsed) &&
			(mortonOrder.size() == newPixelCount);

	subRegion[0] = sr[0];
	subRegion[1] = sr[1];
	subRegion[2] = sr[2];
	subRegion[3] = sr[3];

	subRegionWidth = newSubW;
	subRegionHeight = newSubH;
	subRegionPixelCount = newPixelCount;

	tileSizeUsed = newTileSize;
	resolvedMinSamples = (config.minSamples > 0u) ? config.minSamples : CalcAutoMinSamples(config.threshold);
	currentThreshold = config.threshold;
	currentSampleCap = config.capEnable ? (2u * resolvedMinSamples) : 0u;
	checkCount = 0u;

	if (sameSize) {
		std::fill(fullBuf.begin(), fullBuf.end(), 0.f);
		std::fill(auxBuf.begin(), auxBuf.end(), 0.f);
		std::fill(classACount.begin(), classACount.end(), 0u);
		std::fill(cappedFlags.begin(), cappedFlags.end(), static_cast<uint8_t>(0u));
	} else {
		fullBuf.assign(expectedFloatSize, 0.f);
		auxBuf.assign(expectedFloatSize, 0.f);
		classACount.assign(static_cast<size_t>(subRegionPixelCount), 0u);
		cappedFlags.assign(static_cast<size_t>(subRegionPixelCount), static_cast<uint8_t>(0u));
	}

	if (!sameMorton)
		InitMortonOrder(tileSizeUsed);

	if (config.exposureOverride > 0.f) {
		exposureScale = Clamp(config.exposureOverride, 1e-6f, 1e6f);
		exposureCalibrated = true;
	} else {
		exposureScale = 1.f;
		exposureCalibrated = false;
	}

	fullyConverged.store(false, std::memory_order_release);
	totalSamplesAccum.store(0u, std::memory_order_relaxed);
	nextCheckSamples.store(
			static_cast<uint64_t>(subRegionPixelCount) * static_cast<uint64_t>(resolvedMinSamples),
			std::memory_order_relaxed);
	resetEpoch.fetch_add(1u, std::memory_order_release);

	const u_int nextGen = currentGeneration.load(std::memory_order_relaxed) + 1u;
	std::vector<u_int> initialActive = mortonOrder;
	{
		std::lock_guard<std::mutex> lock(activeListMutex);
		activeList = std::make_shared<const ActivePixelList>(nextGen, std::move(initialActive));
		currentGeneration.store(nextGen, std::memory_order_release);
	}

	if (film.HasChannel(Film::NOISE) && film.channel_NOISE)
		film.channel_NOISE->Clear(std::numeric_limits<float>::infinity());

	const float capFrac = ReadCapFracFromEnv();
	const string msg = "[CyclesAdaptive] Enabled on CPU (subRegion=" +
			ToString(subRegionWidth) + "x" + ToString(subRegionHeight) +
			", threshold=" + ToString(config.threshold) +
			", effThreshold=" + ToString(config.threshold * 5.f) +
			", minSamples=" + ToString(resolvedMinSamples) +
			", step=" + ToString(config.adaptiveStep) +
			", filter=" + ToString(config.filterEnable ? 1 : 0) +
			", progressive=" + ToString(config.progressive ? 1 : 0) +
			", window=" + string(std::getenv("LUXCORE_ADAPTIVE_WINDOW") ? std::getenv("LUXCORE_ADAPTIVE_WINDOW") : "0") +
			", cap=" + (config.capEnable ? ToString(currentSampleCap) : string("off")) +
			", capFrac=" + ToString(capFrac) +
			", maxSamples=" + (config.maxSamples > 0u ? ToString(config.maxSamples) : string("off")) +
			", stopTail=" + (config.stopTailFrac > 0.f ? ToString(config.stopTailFrac) : string("off")) +
			", exposure=" + (exposureCalibrated ? ToString(exposureScale) : string("auto")) + ")";
	SLG_LOG(msg);
	std::cerr << msg << std::endl;

	checkInProgress.clear(std::memory_order_release);
}

std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> CyclesAdaptiveSampling::GetActivePixels() const {
	std::lock_guard<std::mutex> lock(activeListMutex);
	return activeList;
}

u_int CyclesAdaptiveSampling::GetEffectivePixelSampleCap() const {
	u_int cap = 0u;
	if (config.capEnable && (currentSampleCap > 0u) && (currentSampleCap < kMaxSampleCap))
		cap = currentSampleCap;
	if (config.maxSamples > 0u)
		cap = (cap > 0u) ? Min(cap, config.maxSamples) : config.maxSamples;
	return cap;
}

void CyclesAdaptiveSampling::AddSample(const u_int subRegionPixelIdx, const u_int sampleIndex,
		const Spectrum &radiance) {
	if (subRegionPixelIdx >= subRegionPixelCount)
		return;

	float r = radiance.c[0];
	float g = radiance.c[1];
	float b = radiance.c[2];
	if (!std::isfinite(r) || r < 0.f) r = 0.f;
	if (!std::isfinite(g) || g < 0.f) g = 0.f;
	if (!std::isfinite(b) || b < 0.f) b = 0.f;

	const size_t base = static_cast<size_t>(subRegionPixelIdx) * 4u;

	// Update RGB sums before their counters so a concurrent convergence check never sees
	// an incremented sample count ahead of its RGB contribution.
	AtomicAdd(&fullBuf[base + 0u], r);
	AtomicAdd(&fullBuf[base + 1u], g);
	AtomicAdd(&fullBuf[base + 2u], b);

	if (SampleIsClassA(sampleIndex)) {
		AtomicAdd(&auxBuf[base + 0u], r);
		AtomicAdd(&auxBuf[base + 1u], g);
		AtomicAdd(&auxBuf[base + 2u], b);
		AtomicInc(&classACount[subRegionPixelIdx]);
	}

	AtomicAdd(&fullBuf[base + 3u], 1.f);
}

void CyclesAdaptiveSampling::ReportSamples(const u_int sampleCount, Film &film) {
	if (sampleCount == 0u)
		return;

	const uint64_t total = totalSamplesAccum.fetch_add(
			static_cast<uint64_t>(sampleCount), std::memory_order_relaxed) +
			static_cast<uint64_t>(sampleCount);
	if (total >= nextCheckSamples.load(std::memory_order_relaxed)) {
		if (!checkInProgress.test_and_set(std::memory_order_acquire)) {
			// Double-check after acquiring the guard so back-to-back checks are avoided
			if (totalSamplesAccum.load(std::memory_order_relaxed) >=
					nextCheckSamples.load(std::memory_order_relaxed)) {
				RunConvergenceUpdate(film);
			}
			checkInProgress.clear(std::memory_order_release);
		}
	}
}

bool CyclesAdaptiveSampling::IsExternalCheckDue(const uint64_t totalSamples) {
	totalSamplesAccum.store(totalSamples, std::memory_order_relaxed);
	return !fullyConverged.load(std::memory_order_acquire) &&
			(totalSamples >= nextCheckSamples.load(std::memory_order_relaxed));
}

std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> CyclesAdaptiveSampling::RunExternalCheck(
		Film &film, const std::vector<const float *> &radianceGroups, const u_int filmWidth,
		const float *aux4, const u_int *classA) {
	while (checkInProgress.test_and_set(std::memory_order_acquire)) {
		// Reset() may be running
	}

	// Load device data into the same per-pixel layout used by the CPU path.
	// Note: the GPU film splat is unfiltered (pixel filter importance sampling, weight 1),
	// so the RADIANCE_PER_PIXEL_NORMALIZED weight is the sample count N.
	for (u_int sy = 0; sy < subRegionHeight; ++sy) {
		for (u_int sx = 0; sx < subRegionWidth; ++sx) {
			const size_t idx = static_cast<size_t>(sx) + static_cast<size_t>(sy) * subRegionWidth;
			const size_t filmIdx = static_cast<size_t>(subRegion[0] + sx) +
					static_cast<size_t>(subRegion[2] + sy) * filmWidth;
			const size_t base = idx * 4u;

			float r = 0.f, g = 0.f, b = 0.f;
			for (const float *grp : radianceGroups) {
				const float *p = &grp[filmIdx * 4u];
				r += p[0];
				g += p[1];
				b += p[2];
			}
			fullBuf[base + 0u] = r;
			fullBuf[base + 1u] = g;
			fullBuf[base + 2u] = b;
			fullBuf[base + 3u] = radianceGroups.empty() ? 0.f : radianceGroups[0][filmIdx * 4u + 3u];

			// auxBuf[base + 3] is the host-owned converged flag: keep it
			auxBuf[base + 0u] = aux4[base + 0u];
			auxBuf[base + 1u] = aux4[base + 1u];
			auxBuf[base + 2u] = aux4[base + 2u];
			classACount[idx] = classA[idx];
		}
	}

	RunConvergenceUpdate(film);
	checkInProgress.clear(std::memory_order_release);

	return GetActivePixels();
}

u_int CyclesAdaptiveSampling::RunDeviceCheck(Film &film, DeviceBackend &backend) {
	while (checkInProgress.test_and_set(std::memory_order_acquire)) {
		// Reset() may be running
	}

	deviceBackend = &backend;
	deviceFinalActiveCount = 0u;
	RunConvergenceUpdate(film);
	deviceBackend = nullptr;

	checkInProgress.clear(std::memory_order_release);

	return deviceFinalActiveCount;
}

bool CyclesAdaptiveSampling::ComputeAverageLuminance(float &avgY) {
	if (deviceBackend)
		return deviceBackend->AverageLuminance(avgY) && (avgY > 0.f);

	// Average luminance from unfiltered fullBuf (mirrors AutoLinearToneMap)
	double totalY = 0.0;
	u_int validCount = 0u;
	for (u_int i = 0; i < subRegionPixelCount; ++i) {
		const size_t base = static_cast<size_t>(i) * 4u;
		const float n = fullBuf[base + 3u];
		if (n > 0.f) {
			const float invN = 1.f / n;
			const Spectrum avg(fullBuf[base + 0u] * invN, fullBuf[base + 1u] * invN, fullBuf[base + 2u] * invN);
			const float y = avg.Y();
			if (std::isfinite(y) && y > 0.f) {
				totalY += static_cast<double>(y);
				++validCount;
			}
		}
	}

	avgY = (validCount > 0u) ? static_cast<float>(totalY / validCount) : 0.f;
	return (avgY > 0.f);
}

CyclesAdaptiveSampling::PassCounts CyclesAdaptiveSampling::DoConvergencePass(Film &film,
		const float effectiveThreshold, const bool resetConverged) {
	if (!deviceBackend)
		return RunConvergencePass(film, effectiveThreshold, resetConverged);

	const bool useCap = config.capEnable && (currentSampleCap > 0u) && (currentSampleCap < kMaxSampleCap);
	u_int c[4];
	deviceBackend->Pass(effectiveThreshold, resetConverged, useCap ? currentSampleCap : 0u,
			config.maxSamples, exposureScale, resolvedMinSamples, c);
	PassCounts counts{ c[0], c[1], c[2], c[3] };
	return counts;
}

void CyclesAdaptiveSampling::CalibrateExposure(const Film &film) {
	if (exposureCalibrated)
		return;

	bool hasAutoLinear = false;
	bool hasExplicitLinear = false;
	float explicitScale = 1.f;

	if (film.GetImagePipelineCount() > 0u) {
		const ImagePipeline *ip = film.GetImagePipeline(0u);
		if (ip) {
			const float gamma = ImagePipelinePlugin::GetGammaCorrectionValue(film, 0u);
			for (const ImagePipelinePlugin *plugin : ip->GetPlugins()) {
				if (dynamic_cast<const AutoLinearToneMap *>(plugin)) {
					hasAutoLinear = true;
				} else if (const LinearToneMap *lin = dynamic_cast<const LinearToneMap *>(plugin)) {
					if (std::isfinite(lin->scale) && lin->scale > 0.f) {
						explicitScale *= lin->scale;
						hasExplicitLinear = true;
					}
				} else if (const LuxLinearToneMap *lux = dynamic_cast<const LuxLinearToneMap *>(plugin)) {
					if (lux->fstop > 0.f) {
						const float s = lux->exposure / (lux->fstop * lux->fstop) *
								lux->sensitivity * 0.65f / 10.f * std::pow(118.f / 255.f, gamma);
						if (std::isfinite(s) && s > 0.f) {
							explicitScale *= s;
							hasExplicitLinear = true;
						}
					}
				}
			}
		}
	}

	float scale = 1.f;
	string source;
	if (!hasAutoLinear && hasExplicitLinear) {
		scale = explicitScale;
		source = "tonemap";
	} else {
		float avgY = 0.f;
		if (ComputeAverageLuminance(avgY)) {
			if (film.GetImagePipelineCount() > 0u)
				scale = AutoLinearToneMap::CalcLinearToneMapScale(film, 0u, avgY);
			else
				scale = (1.25f / avgY) * std::pow(118.f / 255.f, 2.2f);
			if (hasExplicitLinear)
				scale *= explicitScale;
			source = hasAutoLinear ? "autolinear+linear" : "auto-from-fullbuf";
		} else {
			scale = hasExplicitLinear ? explicitScale : 1.f;
			source = "fallback";
		}
	}

	exposureScale = Clamp(scale, 1e-6f, 1e6f);
	exposureCalibrated = true;

	const string msg = "[CyclesAdaptive] Calibrated exposureScale=" +
			ToString(exposureScale) + " (source=" + source + ")";
	SLG_LOG(msg);
	std::cerr << msg << std::endl;
}

CyclesAdaptiveSampling::PassCounts CyclesAdaptiveSampling::RunConvergencePass(Film &film,
		const float effectiveThreshold, const bool resetConverged) {
	const bool writeNoise = (film.HasChannel(Film::NOISE) && film.channel_NOISE);
	const float invEffThreshold = (effectiveThreshold > 0.f) ? (1.f / effectiveThreshold) : 0.f;
	const bool useCap = config.capEnable && (currentSampleCap > 0u) && (currentSampleCap < kMaxSampleCap);
	const float capFloat = static_cast<float>(currentSampleCap);
	const bool useMaxSamples = (config.maxSamples > 0u);
	const float maxSamplesFloat = static_cast<float>(config.maxSamples);
	static const u_int errorWindow = []() {
		const char *e = std::getenv("LUXCORE_ADAPTIVE_WINDOW");
		const int v = e ? std::atoi(e) : 0;
		return static_cast<u_int>((v > 0) ? Min(v, 4) : 0);
	}();

	PassCounts counts{ 0u, 0u, 0u, 0u };

	for (u_int sy = 0; sy < subRegionHeight; ++sy) {
		const u_int py = subRegion[2] + sy;
		for (u_int sx = 0; sx < subRegionWidth; ++sx) {
			const u_int idx = sx + sy * subRegionWidth;
			const size_t base = static_cast<size_t>(idx) * 4u;

			const float n = fullBuf[base + 3u];
			if (useMaxSamples && (n >= maxSamplesFloat)) {
				// Hard per-pixel sample limit (W1): permanently done regardless of resetConverged or L
				auxBuf[base + 3u] = 1.f;
				cappedFlags[idx] = static_cast<uint8_t>(0);
				++counts.saturatedCount;
				if (writeNoise) {
					const float zero = 0.f;
					film.channel_NOISE->SetPixel(subRegion[0] + sx, py, &zero);
				}
				continue;
			}

			const bool wasConverged = (auxBuf[base + 3u] != 0.f);
			if (!resetConverged && wasConverged) {
				cappedFlags[idx] = static_cast<uint8_t>(0);
				if (writeNoise) {
					const float zero = 0.f;
					film.channel_NOISE->SetPixel(subRegion[0] + sx, py, &zero);
				}
				continue;
			}

			const u_int nA = classACount[idx];
			if ((n < static_cast<float>(resolvedMinSamples)) || (nA == 0u) || (static_cast<float>(nA) >= n)) {
				auxBuf[base + 3u] = 0.f;
				const bool isCapped = useCap && (n >= capFloat);
				cappedFlags[idx] = static_cast<uint8_t>(isCapped ? 1 : 0);
				++counts.unconvergedCount;
				if (isCapped)
					++counts.cappedCount;
				else
					++counts.activeCount;
				if (writeNoise) {
					const float infVal = std::numeric_limits<float>::infinity();
					film.channel_NOISE->SetPixel(subRegion[0] + sx, py, &infVal);
				}
				continue;
			}

			// Based on Blender Cycles (Apache-2.0), intern/cycles/kernel/film/adaptive_sampling.h.
			// Using exact per-pixel nA matches Cycles' |I - A| / N identically when nA == N / 2,
			// while remaining unbiased when asynchronous CPU threads finish at N % 4 != 0.
			// Optional (LUXCORE_ADAPTIVE_WINDOW=r): estimate the error on the sums of a
			// (2r+1)x(2r+1) window instead of a single pixel. The per-pixel estimate at low
			// sample counts is itself very noisy, so smooth low-frequency noise (e.g. indirect
			// light on walls) lets single pixels "converge" too early.
			double sumR = fullBuf[base + 0u], sumG = fullBuf[base + 1u], sumB = fullBuf[base + 2u];
			double sumN = n;
			double aR = auxBuf[base + 0u], aG = auxBuf[base + 1u], aB = auxBuf[base + 2u];
			double aN = static_cast<double>(nA);
			if (errorWindow > 0u) {
				sumR = sumG = sumB = sumN = aR = aG = aB = aN = 0.0;
				const u_int x0 = (sx >= errorWindow) ? (sx - errorWindow) : 0u;
				const u_int x1 = Min(subRegionWidth - 1u, sx + errorWindow);
				const u_int y0 = (sy >= errorWindow) ? (sy - errorWindow) : 0u;
				const u_int y1 = Min(subRegionHeight - 1u, sy + errorWindow);
				for (u_int wy = y0; wy <= y1; ++wy) {
					for (u_int wx = x0; wx <= x1; ++wx) {
						const size_t wIdx = static_cast<size_t>(wx) + static_cast<size_t>(wy) * subRegionWidth;
						const size_t wBase = wIdx * 4u;
						const u_int wNA = classACount[wIdx];
						const float wN = fullBuf[wBase + 3u];
						if ((wNA == 0u) || (static_cast<float>(wNA) >= wN))
							continue;
						sumR += fullBuf[wBase + 0u];
						sumG += fullBuf[wBase + 1u];
						sumB += fullBuf[wBase + 2u];
						sumN += wN;
						aR += auxBuf[wBase + 0u];
						aG += auxBuf[wBase + 1u];
						aB += auxBuf[wBase + 2u];
						aN += static_cast<double>(wNA);
					}
				}
			}

			const float invN = static_cast<float>(1.0 / sumN);
			const float invNA = static_cast<float>(1.0 / aN);
			const float meanR = static_cast<float>(sumR) * invN;
			const float meanG = static_cast<float>(sumG) * invN;
			const float meanB = static_cast<float>(sumB) * invN;
			const float auxMeanR = static_cast<float>(aR) * invNA;
			const float auxMeanG = static_cast<float>(aG) * invNA;
			const float auxMeanB = static_cast<float>(aB) * invNA;

			const float errorDiff = (std::fabs(meanR - auxMeanR) +
					std::fabs(meanG - auxMeanG) +
					std::fabs(meanB - auxMeanB)) * exposureScale;
			const float intensity = (meanR + meanG + meanB) * exposureScale;
			const float errorNorm = (intensity < 1.f) ? std::sqrt(Max(0.f, intensity)) : intensity;
			const float error = errorDiff / (0.0001f + errorNorm);

			const bool converged = std::isfinite(error) && (error < effectiveThreshold);
			auxBuf[base + 3u] = converged ? 1.f : 0.f;

			if (converged) {
				cappedFlags[idx] = static_cast<uint8_t>(0);
			} else {
				++counts.unconvergedCount;
				// Sample cap pauses firefly/difficult pixels temporarily via cappedFlags without
				// touching the permanent converged flag in auxBuf[base + 3].
				if (useCap && (n >= capFloat)) {
					cappedFlags[idx] = static_cast<uint8_t>(1);
					++counts.cappedCount;
				} else {
					cappedFlags[idx] = static_cast<uint8_t>(0);
					++counts.activeCount;
				}
			}

			if (writeNoise) {
				const float diagVal = converged ? 0.f : (error * invEffThreshold);
				film.channel_NOISE->SetPixel(subRegion[0] + sx, py, &diagVal);
			}
		}
	}

	return counts;
}

void CyclesAdaptiveSampling::FilterX() {
	// Based on Blender Cycles (Apache-2.0), film_adaptive_sampling_filter_x:
	// In-place horizontal 1-pixel dilation of active pixels (!converged && !capped).
	// Converged neighbors are reactivated only if they are not paused at the sample cap L
	// and have not reached the hard maxSamples limit.
	const bool useMaxSamples = (config.maxSamples > 0u);
	const float maxSamplesFloat = static_cast<float>(config.maxSamples);
	for (u_int sy = 0; sy < subRegionHeight; ++sy) {
		bool prevInactive = true;
		const size_t rowStart = static_cast<size_t>(sy) * subRegionWidth;
		for (u_int sx = 0; sx < subRegionWidth; ++sx) {
			const size_t idx = rowStart + sx;
			const bool curInactive = (auxBuf[idx * 4u + 3u] != 0.f) || (cappedFlags[idx] != 0u);
			if (!curInactive) {
				if (prevInactive && (sx > 0u) && (cappedFlags[idx - 1u] == 0u) &&
						(!useMaxSamples || (fullBuf[(idx - 1u) * 4u + 3u] < maxSamplesFloat)))
					auxBuf[(idx - 1u) * 4u + 3u] = 0.f;
			} else {
				if (!prevInactive && (cappedFlags[idx] == 0u) &&
						(!useMaxSamples || (fullBuf[idx * 4u + 3u] < maxSamplesFloat)))
					auxBuf[idx * 4u + 3u] = 0.f;
			}
			prevInactive = curInactive;
		}
	}
}

void CyclesAdaptiveSampling::FilterY() {
	// Based on Blender Cycles (Apache-2.0), film_adaptive_sampling_filter_y:
	// In-place vertical 1-pixel dilation of active pixels (completes 3x3 dilation after FilterX).
	const bool useMaxSamples = (config.maxSamples > 0u);
	const float maxSamplesFloat = static_cast<float>(config.maxSamples);
	for (u_int sx = 0; sx < subRegionWidth; ++sx) {
		bool prevInactive = true;
		for (u_int sy = 0; sy < subRegionHeight; ++sy) {
			const size_t idx = static_cast<size_t>(sy) * subRegionWidth + sx;
			const bool curInactive = (auxBuf[idx * 4u + 3u] != 0.f) || (cappedFlags[idx] != 0u);
			if (!curInactive) {
				if (prevInactive && (sy > 0u) && (cappedFlags[idx - subRegionWidth] == 0u) &&
						(!useMaxSamples || (fullBuf[(idx - subRegionWidth) * 4u + 3u] < maxSamplesFloat)))
					auxBuf[(idx - subRegionWidth) * 4u + 3u] = 0.f;
			} else {
				if (!prevInactive && (cappedFlags[idx] == 0u) &&
						(!useMaxSamples || (fullBuf[idx * 4u + 3u] < maxSamplesFloat)))
					auxBuf[idx * 4u + 3u] = 0.f;
			}
			prevInactive = curInactive;
		}
	}
}

void CyclesAdaptiveSampling::RunConvergenceUpdate(Film &film) {
	if (!exposureCalibrated)
		CalibrateExposure(film);

	++checkCount;

	// Cycles multiplies user threshold by 5.0 internally (intern/cycles/scene/integrator.cpp:519)
	PassCounts counts = DoConvergencePass(film, currentThreshold * 5.f, false);

	const u_int minActiveThreshold = Max(1u, Min(16384u, subRegionPixelCount / 200u));
	const u_int maxCapLimit = (config.maxSamples > 0u) ? Min(kMaxSampleCap, config.maxSamples) : kMaxSampleCap;
	bool stopTailTriggered = false;
	bool allMaxSamplesReached = false;

	if (config.progressive) {
		// Progressive mode (for equal-time benchmarks):
		// When active list drops below 0.5%:
		//   1. If capped pixels exceed capFrac of the subRegion (large difficult area, not
		//      just isolated fireflies) and L < maxCapLimit: only double L with
		//      resetConverged=false (keep currentThreshold unchanged).
		//   2. Otherwise, if currentThreshold > 1e-5: only halve currentThreshold with
		//      resetConverged=true; pixels with N >= L remain paused at the cap so fireflies
		//      wait until enough of the image catches up to L (> capFrac).
		//   3. Fallback: if currentThreshold <= 1e-5 and capped pixels remain (L < maxCapLimit),
		//      double L with resetConverged=false so rendering cannot stall.
		const float capFrac = ReadCapFracFromEnv();
		const double capFracPixels = static_cast<double>(capFrac) * static_cast<double>(subRegionPixelCount);
		int advances = 0;
		while ((counts.activeCount < minActiveThreshold) && (advances < 12)) {
			if ((config.maxSamples > 0u) && (counts.saturatedCount >= subRegionPixelCount))
				break;
			const bool canRaiseCap = config.capEnable && (counts.cappedCount > 0u) &&
					(currentSampleCap > 0u) && (currentSampleCap < maxCapLimit);
			const bool manyCapped = canRaiseCap &&
					(static_cast<double>(counts.cappedCount) > capFracPixels);
			if (manyCapped) {
				currentSampleCap = Min(currentSampleCap * 2u, maxCapLimit);
				counts = DoConvergencePass(film, currentThreshold * 5.f, false);
			} else if (currentThreshold > 1e-5f) {
				currentThreshold *= 0.5f;
				counts = DoConvergencePass(film, currentThreshold * 5.f, true);
			} else if (canRaiseCap) {
				currentSampleCap = Min(currentSampleCap * 2u, maxCapLimit);
				counts = DoConvergencePass(film, currentThreshold * 5.f, false);
			} else {
				break;
			}
			++advances;
		}
		if (counts.activeCount == 0u) {
			if ((config.maxSamples > 0u) && (counts.saturatedCount >= subRegionPixelCount)) {
				allMaxSamplesReached = true;
			} else if (deviceBackend) {
				// Guard against degenerate zero-variance scenes (device: respects hard maxSamples)
				const u_int reactivated = deviceBackend->ResetAll();
				counts.activeCount = reactivated;
				counts.unconvergedCount = reactivated;
				counts.cappedCount = 0u;
				if (reactivated == 0u)
					allMaxSamplesReached = true;
			} else if (config.maxSamples > 0u) {
				// Guard against degenerate zero-variance scenes while respecting hard maxSamples
				const float maxSamplesFloat = static_cast<float>(config.maxSamples);
				u_int reactivated = 0u;
				for (u_int i = 0; i < subRegionPixelCount; ++i) {
					const size_t base = static_cast<size_t>(i) * 4u;
					if (fullBuf[base + 3u] < maxSamplesFloat) {
						auxBuf[base + 3u] = 0.f;
						cappedFlags[i] = static_cast<uint8_t>(0);
						++reactivated;
					}
				}
				counts.activeCount = reactivated;
				counts.unconvergedCount = reactivated;
				counts.cappedCount = 0u;
				if (reactivated == 0u)
					allMaxSamplesReached = true;
			} else {
				// Guard against degenerate zero-variance scenes (e.g. solid black): keep all pixels active
				for (u_int i = 0; i < subRegionPixelCount; ++i) {
					auxBuf[static_cast<size_t>(i) * 4u + 3u] = 0.f;
					cappedFlags[i] = static_cast<uint8_t>(0);
				}
				counts.activeCount = subRegionPixelCount;
				counts.unconvergedCount = subRegionPixelCount;
				counts.cappedCount = 0u;
			}
		}
	} else {
		// Non-progressive (stop) mode: optional stop-tail cutoff (W2) before raising L further
		const double stopTailPixels = (config.stopTailFrac > 0.f) ?
				(static_cast<double>(config.stopTailFrac) * static_cast<double>(subRegionPixelCount)) : 0.0;
		if ((config.stopTailFrac > 0.f) && config.capEnable &&
				(currentSampleCap >= 8u * resolvedMinSamples) &&
				(counts.unconvergedCount > 0u) &&
				(static_cast<double>(counts.unconvergedCount) < stopTailPixels)) {
			stopTailTriggered = true;
		} else if (config.capEnable && (counts.unconvergedCount > 0u) && (counts.cappedCount > 0u) &&
				(counts.activeCount < minActiveThreshold)) {
			// Raise sample cap L so capped unconverged pixels return and continue converging
			// toward the target threshold without modifying the threshold.
			int raises = 0;
			while ((counts.activeCount < minActiveThreshold) && (counts.cappedCount > 0u) &&
					(currentSampleCap < maxCapLimit) && (raises < 16)) {
				currentSampleCap = Min(currentSampleCap * 2u, maxCapLimit);
				counts = DoConvergencePass(film, currentThreshold * 5.f, false);
				++raises;
			}
		}
	}

	std::vector<u_int> newActive;
	if (deviceBackend) {
		// Filter and compaction on the device; the host active list is not used
		deviceFinalActiveCount = (!stopTailTriggered && !allMaxSamplesReached && (counts.activeCount > 0u)) ?
				deviceBackend->FilterAndCompact(config.filterEnable && (counts.activeCount < subRegionPixelCount)) : 0u;
	} else if (!stopTailTriggered && !allMaxSamplesReached) {
		if (config.filterEnable && (counts.activeCount > 0u) && (counts.activeCount < subRegionPixelCount)) {
			FilterX();
			FilterY();
		}

		// Compact active pixels (!converged && !capped) in fixed Morton traversal order
		newActive.reserve(counts.activeCount);
		for (const u_int idx : mortonOrder) {
			if ((auxBuf[static_cast<size_t>(idx) * 4u + 3u] == 0.f) && (cappedFlags[idx] == 0u))
				newActive.push_back(idx);
		}
	}
	const u_int finalActiveCount = deviceBackend ? deviceFinalActiveCount : static_cast<u_int>(newActive.size());

	// Update diagnostic NOISE channel for pixels re-activated by the 3x3 neighbor filter
	if (!stopTailTriggered && !allMaxSamplesReached &&
			config.filterEnable && film.HasChannel(Film::NOISE) && film.channel_NOISE) {
		for (const u_int idx : newActive) {
			const u_int sx = idx % subRegionWidth;
			const u_int sy = idx / subRegionWidth;
			const float curNoise = *(film.channel_NOISE->GetPixel(subRegion[0] + sx, subRegion[2] + sy));
			if (curNoise == 0.f) {
				const float reactivated = 1.f;
				film.channel_NOISE->SetPixel(subRegion[0] + sx, subRegion[2] + sy, &reactivated);
			}
		}
	}

	const u_int nextGen = currentGeneration.load(std::memory_order_relaxed) + 1u;
	{
		std::lock_guard<std::mutex> lock(activeListMutex);
		activeList = std::make_shared<const ActivePixelList>(nextGen, std::move(newActive));
		currentGeneration.store(nextGen, std::memory_order_release);
	}

	const uint64_t nowTotal = totalSamplesAccum.load(std::memory_order_relaxed);
	const double avgSpp = (subRegionPixelCount > 0u) ?
			(static_cast<double>(nowTotal) / static_cast<double>(subRegionPixelCount)) : 0.0;
	const double activePct = (subRegionPixelCount > 0u) ?
			(100.0 * static_cast<double>(finalActiveCount) / static_cast<double>(subRegionPixelCount)) : 0.0;
	const string capStr = config.capEnable ? ToString(currentSampleCap) : string("off");

	const bool isDone = stopTailTriggered || allMaxSamplesReached ||
			((counts.unconvergedCount == 0u) && (finalActiveCount == 0u) && !config.progressive);
	if (isDone) {
		fullyConverged.store(true, std::memory_order_release);
		nextCheckSamples.store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
		film.SetConvergence(1.f);

		const string doneReason = stopTailTriggered ?
				(" -> stop tail reached (unconverged=" + ToString(counts.unconvergedCount) + "), rendering done.") :
				(allMaxSamplesReached ?
						" -> maxSamples reached for all pixels, rendering done." :
						" -> 100% converged, rendering done.");
		const string msg = "[CyclesAdaptive] Check #" + ToString(checkCount) +
				": active=0/" + ToString(subRegionPixelCount) +
				" (0%), capped=" + ToString(counts.cappedCount) +
				", maxLimit=" + ToString(counts.saturatedCount) +
				", cap=" + capStr +
				", avgSpp=" + ToString(avgSpp) +
				", threshold=" + ToString(currentThreshold) +
				doneReason;
		SLG_LOG(msg);
		std::cerr << msg << std::endl;
	} else {
		const uint64_t stepSamples = static_cast<uint64_t>(Max(1u, finalActiveCount)) *
				static_cast<uint64_t>(config.adaptiveStep);
		nextCheckSamples.store(nowTotal + stepSamples, std::memory_order_relaxed);

		if (!config.progressive && (subRegionPixelCount > 0u)) {
			// Capped pixels are unconverged (!converged) and must never count toward convergence %
			const u_int finalUnconvergedCount = finalActiveCount + counts.cappedCount;
			const float conv = Clamp(
					1.f - static_cast<float>(finalUnconvergedCount) / static_cast<float>(subRegionPixelCount),
					0.f, 0.9999f);
			film.SetConvergence(conv);
		}

		const string msg = "[CyclesAdaptive] Check #" + ToString(checkCount) +
				": active=" + ToString(finalActiveCount) + "/" + ToString(subRegionPixelCount) +
				" (" + ToString(activePct) + "%), capped=" + ToString(counts.cappedCount) +
				", maxLimit=" + ToString(counts.saturatedCount) +
				", cap=" + capStr +
				", avgSpp=" + ToString(avgSpp) +
				", threshold=" + ToString(currentThreshold);
		SLG_LOG(msg);
		std::cerr << msg << std::endl;
	}
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
