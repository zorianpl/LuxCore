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

#ifndef _SLG_CYCLES_ADAPTIVE_H
#define _SLG_CYCLES_ADAPTIVE_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "luxrays/core/color/color.h"
#include "luxrays/usings.h"
#include "slg/slg.h"

namespace slg {

class Film;

//------------------------------------------------------------------------------
// CyclesAdaptiveSampling
//------------------------------------------------------------------------------

class CyclesAdaptiveSampling {
public:
	struct Config {
		float threshold;       // User-facing threshold (default 0.01; scaled by 5.0 internally like Cycles)
		u_int minSamples;      // Minimum samples per pixel before first convergence check (0 = auto)
		u_int adaptiveStep;    // Average samples per active pixel between convergence checks (default 16)
		bool filterEnable;     // Enable 2-pass 3x3 neighbor dilation filter (default true)
		bool progressive;      // Halve threshold & reset on full convergence instead of stopping (default false)
		bool capEnable;        // Enable per-pixel growing sample cap L (default true; prevents firefly starvation)
		float exposureOverride; // <= 0 means auto-calibrate from Film imagepipeline[0] or AutoLinear
		u_int maxSamples;      // Hard per-pixel sample limit (0 = disabled; pixels with N >= maxSamples stay done)
		float stopTailFrac;    // Stop-mode tail fraction (0 = disabled; stop when unconverged < frac * pixels and L >= 8 * minSamples)
	};

	// Immutable active pixel list shared lock-free across CPU render threads via shared_ptr.
	// Each compaction creates a new generation so workers can detect list changes and acquire
	// a fresh bucket valid for the new generation.
	// TODO(GPU/A5): On GPU, run active-pixel compaction strictly between kernel launches;
	// buckets must be valid only within a single list generation.
	struct ActivePixelList {
		u_int generation;
		std::vector<u_int> pixels; // subRegionPixelIdx (= sx + sy * subRegionWidth) in Morton order
		mutable std::atomic<u_int> nextBucket;

		ActivePixelList(const u_int gen, std::vector<u_int> &&pix) :
			generation(gen), pixels(std::move(pix)), nextBucket(0u) { }
	};

	// Returns true when LUXCORE_ADAPTIVE_MODE=cycles is set in the environment.
	// Default (unset or "legacy") returns false so legacy behavior is untouched.
	static bool IsCyclesModeEnabled();

	// Reads LUXCORE_ADAPTIVE_* environment variables into a Config struct.
	static Config ConfigFromEnv();

	// Based on Blender Cycles (Apache-2.0), intern/cycles/kernel/sample/pattern.h:
	// splits Sobol sample sequence into two well-stratified halves (class A vs class B).
	static inline bool SampleIsClassA(const u_int sampleIndex) {
		u_int v = sampleIndex & 0xaaaaaaaau;
		v = v - ((v >> 1) & 0x55555555u);
		v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
		const u_int count = (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
		return (count & 1u) != 0u;
	}

	CyclesAdaptiveSampling(const Film &film, const u_int tileSize, const Config &cfg);
	~CyclesAdaptiveSampling();

	// Resets all per-pixel buffers, calibration state, and active pixel list for the film's subRegion.
	void Reset(const Film &film, const u_int tileSize);

	// Accumulates one unfiltered eye sample into fullBuf/auxBuf for subRegionPixelIdx.
	// Note: Convergence is evaluated from unfiltered per-pixel fullBuf/auxBuf radiance,
	// while the final Film image continues to receive standard filtered (3x3) splats
	// (which may still contribute small filter tails from active neighbors into converged pixels).
	void AddSample(const u_int subRegionPixelIdx, const u_int sampleIndex,
			const luxrays::Spectrum &radiance);

	// Reports a thread-local batch of completed samples to the global counter (reduces atomic
	// contention on totalSamplesAccum) and triggers a convergence check when due.
	void ReportSamples(const u_int sampleCount, Film &film);

	// GPU path (PATHOCL): the render thread counts samples itself and asks when a check is due.
	bool IsExternalCheckDue(const uint64_t totalSamples);

	// GPU path (PATHOCL): runs one convergence check on buffers read back from the device.
	//   radianceGroups[g]: film-sized RADIANCE_PER_PIXEL_NORMALIZED (RGB sum + weight) of group g
	//   aux4:              subRegion-sized class-A RGB sums (stride 4, .w unused)
	//   classA:            subRegion-sized class-A sample counts
	// Returns the new active pixel list (subRegion indices in Morton order).
	std::shared_ptr<const ActivePixelList> RunExternalCheck(Film &film,
			const std::vector<const float *> &radianceGroups, const u_int filmWidth,
			const float *aux4, const u_int *classA);

	// GPU step G3 (PATHOCL): the per-pixel work (convergence pass, 3x3 filter, compaction
	// of the active list) runs on the device; this object keeps only the decision logic
	// (progressive/stop, sample cap L, maxSamples, stop tail, logs).
	class DeviceBackend {
	public:
		virtual ~DeviceBackend() { }
		// One convergence pass; counts[0..3] = active, unconverged, capped, saturated
		virtual void Pass(const float effectiveThreshold, const bool resetConverged,
				const u_int sampleCap, const u_int maxSamples, const float exposureScale,
				const u_int minSamples, u_int counts[4]) = 0;
		// Average luminance of the unfiltered radiance (exposure calibration)
		virtual bool AverageLuminance(float &avgY) = 0;
		// Makes every pixel not finished by maxSamples active again, returns their count
		virtual u_int ResetAll() = 0;
		// Optional 3x3 filter, then compaction; returns the final active pixel count
		virtual u_int FilterAndCompact(const bool filter) = 0;
	};

	// Runs one convergence check with the device backend; returns the final active count.
	u_int RunDeviceCheck(Film &film, DeviceBackend &backend);

	u_int GetGeneration() const {
		return currentGeneration.load(std::memory_order_acquire);
	}

	u_int GetResetEpoch() const {
		return resetEpoch.load(std::memory_order_acquire);
	}

	std::shared_ptr<const ActivePixelList> GetActivePixels() const;

	u_int GetSubRegionWidth() const { return subRegionWidth; }
	u_int GetSubRegionHeight() const { return subRegionHeight; }
	u_int GetSubRegionPixelCount() const { return subRegionPixelCount; }
	u_int GetTileSize() const { return tileSizeUsed; }
	bool IsProgressive() const { return config.progressive; }
	bool IsConverged() const { return fullyConverged.load(std::memory_order_acquire); }
	u_int GetMaxSamples() const { return config.maxSamples; }
	float GetStopTailFrac() const { return config.stopTailFrac; }
	u_int GetEffectivePixelSampleCap() const;

private:
	struct PassCounts {
		u_int activeCount;       // !converged && !capped
		u_int unconvergedCount;  // !converged (including capped)
		u_int cappedCount;       // !converged && capped (temporarily paused at sample cap L)
		u_int saturatedCount;    // permanently finished by hard maxSamples limit
	};

	void InitMortonOrder(const u_int tileSize);
	void CalibrateExposure(const Film &film);
	void RunConvergenceUpdate(Film &film);
	PassCounts RunConvergencePass(Film &film, const float effectiveThreshold, const bool resetConverged);
	PassCounts DoConvergencePass(Film &film, const float effectiveThreshold, const bool resetConverged);
	bool ComputeAverageLuminance(float &avgY);

	// Set only during RunDeviceCheck()
	DeviceBackend *deviceBackend;
	u_int deviceFinalActiveCount;
	void FilterX();
	void FilterY();

	Config config;
	u_int subRegion[4];
	u_int subRegionWidth, subRegionHeight, subRegionPixelCount;
	u_int resolvedMinSamples;
	u_int tileSizeUsed;

	// Per-pixel unfiltered accumulators indexed by subRegionPixelIdx (4 floats per pixel):
	//   fullBuf[idx*4 + 0..2]: sum of RGB radiance over all samples of this pixel
	//   fullBuf[idx*4 + 3]:    sample count N of this pixel
	//   auxBuf[idx*4 + 0..2]:  sum of RGB radiance over class-A samples only
	//   auxBuf[idx*4 + 3]:     converged flag (0.0f = unconverged, 1.0f = converged)
	//   classACount[idx]:      exact count nA of class-A samples (avoids bias when N % 4 != 0
	//                          due to asynchronous multi-threaded sample completion on CPU)
	//   cappedFlags[idx]:      separate temporary pause flag (1 = N >= L, does not modify converged)
	std::vector<float> fullBuf;
	std::vector<float> auxBuf;
	std::vector<u_int> classACount;
	std::vector<uint8_t> cappedFlags;

	// Fixed Morton traversal order over subRegion pixels (valid pixels only)
	std::vector<u_int> mortonOrder;

	// Current active pixel list (swapped atomically under activeListMutex)
	mutable std::mutex activeListMutex;
	std::shared_ptr<const ActivePixelList> activeList;
	std::atomic<u_int> currentGeneration;
	std::atomic<u_int> resetEpoch;

	// Scheduling and convergence state
	std::atomic<uint64_t> totalSamplesAccum;
	std::atomic<uint64_t> nextCheckSamples;
	std::atomic_flag checkInProgress;
	std::atomic<bool> fullyConverged;

	// Calibration, sample cap & progressive state (accessed only by the thread holding checkInProgress)
	bool exposureCalibrated;
	float exposureScale;
	float currentThreshold;
	u_int currentSampleCap;
	u_int checkCount;
};

}

#endif /* _SLG_CYCLES_ADAPTIVE_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
