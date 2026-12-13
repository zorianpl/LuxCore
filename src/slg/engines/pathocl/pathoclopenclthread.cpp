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

#if !defined(LUXRAYS_DISABLE_OPENCL)

#include <mutex>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <boost/lexical_cast.hpp>

#include "luxrays/core/geometry/transform.h"
#include "luxrays/core/randomgen.h"
#include "luxrays/utils/ocl.h"
#include "luxrays/devices/ocldevice.h"
#include "luxrays/kernels/kernels.h"

#include "slg/slg.h"
#include "slg/kernels/kernels.h"
#include "slg/renderconfig.h"
#include "slg/engines/pathocl/pathocl.h"
#include "slg/film/noiseestimation/cyclesadaptive.h"

using namespace std;
using namespace luxrays;
using namespace slg;
using namespace std::literals::chrono_literals;

//------------------------------------------------------------------------------
// PathOCLRenderThread
//------------------------------------------------------------------------------

PathOCLOpenCLRenderThread::PathOCLOpenCLRenderThread(const u_int index,
		HardwareIntersectionDevice *device, PathOCLRenderEngine *re) :
		PathOCLBaseOCLRenderThread(index, device, re) {
}

PathOCLOpenCLRenderThread::~PathOCLOpenCLRenderThread() {
}

void PathOCLOpenCLRenderThread::GetThreadFilmSize(u_int *filmWidth, u_int *filmHeight,
		u_int *filmSubRegion) {
	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;
	FilmConstRef engineFilm = engine->GetFilm();

	*filmWidth = engineFilm.GetWidth();
	*filmHeight = engineFilm.GetHeight();

	const u_int *subRegion = engineFilm.GetSubRegion();
	filmSubRegion[0] = subRegion[0];
	filmSubRegion[1] = subRegion[1];
	filmSubRegion[2] = subRegion[2];
	filmSubRegion[3] = subRegion[3];
}

void PathOCLOpenCLRenderThread::StartRenderThread() {
	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;

	// I have to load the start film otherwise it is overwritten at the first
	// merge of all thread films
	if (engine->hasStartFilm && (threadIndex == 0))
		threadFilms[0]->GetFilm().AddFilm(engine->GetFilm());

	PathOCLBaseOCLRenderThread::StartRenderThread();
}

static void PGICUpdateCallBack(CompiledScene *compiledScene) {
	compiledScene->RecompilePhotonGI();
}

// GPU step G3: forwards the convergence check work to the device kernels
namespace {
class G3DeviceBackend : public CyclesAdaptiveSampling::DeviceBackend {
public:
	void Pass(const float effectiveThreshold, const bool resetConverged,
			const u_int sampleCap, const u_int maxSamples, const float exposureScale,
			const u_int minSamples, u_int counts[4]) override {
		pass(effectiveThreshold, resetConverged, sampleCap, maxSamples, exposureScale, minSamples, counts);
	}
	bool AverageLuminance(float &y) override { return avgY(y); }
	u_int ResetAll() override { return resetAll(); }
	u_int FilterAndCompact(const bool filter) override { return filterAndCompact(filter); }

	std::function<void(const float, const bool, const u_int, const u_int, const float, const u_int, u_int *)> pass;
	std::function<bool(float &)> avgY;
	std::function<u_int()> resetAll;
	std::function<u_int(const bool)> filterAndCompact;
};
}

//------------------------------------------------------------------------------
// Test option LUXCORE_ADAPTIVE_MULTIGPU=1: one adaptive state for several GPUs
//------------------------------------------------------------------------------

// Sum of the samples of all devices (the shared check schedule counts all of them)
uint64_t PathOCLOpenCLRenderThread::MultiGPUTotal(const uint64_t mine) {
	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;
	PathOCLRenderEngine::CyclesMultiGPU &m = engine->cyclesMulti;
	std::unique_lock<std::mutex> lock(m.mtx);
	if (m.totalSamples.size() < engine->oclRenderThreadCount)
		m.totalSamples.resize(engine->oclRenderThreadCount, 0u);
	m.totalSamples[threadIndex] = mine;
	uint64_t sum = 0u;
	for (const uint64_t t : m.totalSamples)
		sum += t;
	return sum;
}

// Runs the convergence check on the sum of the last read-back of every device
std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> PathOCLOpenCLRenderThread::MultiGPUCheck(
		CyclesAdaptiveSampling *cyclesAdaptive, const std::vector<const float *> &groups,
		const std::vector<float> &aux, const std::vector<u_int> &classA, u_int &myGen) {
	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;
	PathOCLRenderEngine::CyclesMultiGPU &m = engine->cyclesMulti;
	Film &threadFilm = threadFilms[0]->GetFilm();
	const size_t filmPixels = static_cast<size_t>(threadFilm.GetWidth()) * threadFilm.GetHeight();
	const u_int devCount = engine->oclRenderThreadCount;

	std::unique_lock<std::mutex> lock(m.mtx);
	if (m.aux.size() < devCount) {
		m.aux.resize(devCount);
		m.classA.resize(devCount);
		m.groups.resize(devCount);
		m.hasData.resize(devCount, false);
	}
	// This device's snapshot
	m.aux[threadIndex] = aux;
	m.classA[threadIndex] = classA;
	m.groups[threadIndex].resize(groups.size());
	for (size_t g = 0; g < groups.size(); ++g)
		m.groups[threadIndex][g].assign(groups[g], groups[g] + filmPixels * 4u);
	m.hasData[threadIndex] = true;

	// Sum of all snapshots
	std::vector<float> auxSum(aux.size(), 0.f);
	std::vector<u_int> classASum(classA.size(), 0u);
	std::vector<std::vector<float> > groupSum(groups.size(), std::vector<float>(filmPixels * 4u, 0.f));
	for (u_int d = 0; d < devCount; ++d) {
		if (!m.hasData[d])
			continue;
		for (size_t i = 0; i < auxSum.size(); ++i)
			auxSum[i] += m.aux[d][i];
		for (size_t i = 0; i < classASum.size(); ++i)
			classASum[i] += m.classA[d][i];
		for (size_t g = 0; g < groupSum.size() && g < m.groups[d].size(); ++g) {
			const std::vector<float> &src = m.groups[d][g];
			std::vector<float> &dst = groupSum[g];
			for (size_t i = 0; i < dst.size(); ++i)
				dst[i] += src[i];
		}
	}
	std::vector<const float *> groupPtrs;
	for (const std::vector<float> &g : groupSum)
		groupPtrs.push_back(g.data());

	{
		std::unique_lock<std::mutex> filmLock(*(engine->filmMutex));
		m.active = cyclesAdaptive->RunExternalCheck(engine->GetFilm(), groupPtrs,
				threadFilm.GetWidth(), auxSum.data(), classASum.data());
	}
	++m.generation;
	myGen = m.generation;
	return m.active;
}

// Uploads the shared active list when another device ran a newer check. Returns true
// when a new list was sent to this device.
bool PathOCLOpenCLRenderThread::MultiGPUFollow(u_int &myGen) {
	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;
	PathOCLRenderEngine::CyclesMultiGPU &m = engine->cyclesMulti;
	std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> active;
	{
		std::unique_lock<std::mutex> lock(m.mtx);
		if (m.generation == myGen)
			return false;
		myGen = m.generation;
		active = m.active;
	}
	const u_int activeCount = active ? static_cast<u_int>(active->pixels.size()) : 0u;
	if (activeCount > 0u)
		intersectionDevice->EnqueueWriteBuffer(adaptiveActivePixelsBuff, CL_TRUE,
				sizeof(u_int) * activeCount, active->pixels.data());
	++adaptiveGeneration;
	const u_int newState[4] = { activeCount, adaptiveGeneration, 0u, 0u };
	intersectionDevice->EnqueueWriteBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, newState);
	return true;
}

void PathOCLOpenCLRenderThread::RenderThreadImpl(std::stop_token stop_token) {
	//SLG_LOG("[PathOCLRenderThread::" << threadIndex << "] Rendering thread started");

	PathOCLRenderEngine *engine = (PathOCLRenderEngine *)renderEngine;
	const u_int taskCount = engine->taskCount;

	intersectionDevice->PushThreadCurrentDevice();

	//----------------------------------------------------------------------
	// Execute initialization kernels
	//----------------------------------------------------------------------

	// Clear the frame buffer
	const u_int filmPixelCount = threadFilms[0]->GetFilm().GetWidth() * threadFilms[0]->GetFilm().GetHeight();
	intersectionDevice->EnqueueKernel(filmClearKernel,
		HardwareDeviceRange(RoundUp<u_int>(filmPixelCount, filmClearWorkGroupSize)),
		HardwareDeviceRange(filmClearWorkGroupSize));

	if (engine->IsCyclesAdaptiveGPUEnabled())
		ClearAdaptiveBuffers();

	// Initialize random number generator seeds
	intersectionDevice->EnqueueKernel(initSeedKernel,
			HardwareDeviceRange(engine->taskCount), HardwareDeviceRange(initWorkGroupSize));

	// Initialize the tasks buffer
	intersectionDevice->EnqueueKernel(initKernel,
			HardwareDeviceRange(engine->taskCount), HardwareDeviceRange(initWorkGroupSize));

	// Check if I have to load the start film
	if (engine->hasStartFilm && (threadIndex == 0))
		threadFilms[0]->SendFilm(intersectionDevice);

	//----------------------------------------------------------------------
	// Rendering loop
	//----------------------------------------------------------------------

	// The film refresh time target
	const double targetTime = 0.2; // 200ms

	u_int iterations = 4;
	u_int totalIterations = 0;

	double totalTransferTime = 0.0;
	double totalKernelTime = 0.0;

	const std::function<void()> pgicUpdateCallBack = std::bind(PGICUpdateCallBack, engine->compiledScene);

	// Cycles-style adaptive sampling (GPU step G2): convergence check on the host
	CyclesAdaptiveSampling *cyclesAdaptive = nullptr;
	uint64_t cyclesTotalSamples = 0u;
	double cyclesLastCheckTime = 0.0;
	double cyclesCheckInterval = 0.5;
	std::vector<float> cyclesAux;
	std::vector<u_int> cyclesClassA;
	// GPU step G3: convergence check on the device (LUXCORE_ADAPTIVE_GPU_HOST_CHECK=1 or
	// LUXCORE_ADAPTIVE_WINDOW>0 keep the G2 host check)
	bool cyclesG3 = false;
	bool cyclesMulti = false;
	u_int cyclesMultiGen = 0u;
	bool gpuGateEnabled = false;
	u_int gpuGateCap = 0u;
	u_int gpuGateStalledBatches = 0u;
	double cyclesMinInterval = 0.5;
	G3DeviceBackend cyclesG3Backend;
	adaptiveG3Active = false;
	adaptiveGpuGateActive = false;
	if (engine->IsCyclesAdaptiveGPUEnabled()) {
		cyclesAdaptive = engine->GetFilm().GetOrCreateCyclesAdaptive(
				Max(1u, engine->oclSampler->sobol.tileSize));

		const char *hostCheck = std::getenv("LUXCORE_ADAPTIVE_GPU_HOST_CHECK");
		const char *window = std::getenv("LUXCORE_ADAPTIVE_WINDOW");
		// G3 only on CUDA: the OpenCL kernels have no warp/work-group reduction for the
		// shared counters and the float sum, so every thread hits the same address
		const bool isCUDA = (intersectionDevice->GetDeviceDesc()->GetType() & DEVICE_TYPE_CUDA_ALL) != 0;
		// Several GPUs (LUXCORE_ADAPTIVE_MULTIGPU=1): one shared host check (G2) for all devices
		cyclesMulti = (engine->oclRenderThreadCount > 1);
		cyclesG3 = isCUDA && !cyclesMulti && IsAdaptiveG3Available() &&
				!(hostCheck && (std::atoi(hostCheck) != 0)) &&
				!(window && (std::atoi(window) > 0));
		if (!isCUDA)
			SLG_LOG("[CyclesAdaptive] OpenCL device: convergence check on the host (G2)");
		if (cyclesMulti) {
			SLG_LOG("[CyclesAdaptive] Multi-GPU: shared host check (G2) on " << engine->oclRenderThreadCount << " devices");
			std::cerr << "[CyclesAdaptive] Multi-GPU: shared host check (G2) on " << engine->oclRenderThreadCount << " devices" << std::endl;
		}
		adaptiveG3Active = cyclesG3;

		// G3b sampler gate: default on in stop mode (G3), default off in progressive mode.
		// Explicit LUXCORE_ADAPTIVE_GPU_GATE=0/1 overrides the default (G3 only).
		gpuGateEnabled = cyclesG3 && !cyclesAdaptive->IsProgressive();
		if (const char *s = std::getenv("LUXCORE_ADAPTIVE_GPU_GATE"))
			gpuGateEnabled = cyclesG3 && (std::atoi(s) != 0);
		adaptiveGpuGateActive = gpuGateEnabled;

		if (const char *s = std::getenv("LUXCORE_ADAPTIVE_GPU_MIN_INTERVAL")) {
			const double v = std::atof(s);
			if (v >= 0.0)
				cyclesMinInterval = v;
		}

		if (cyclesG3) {
			cyclesG3Backend.pass = [this](const float effectiveThreshold, const bool resetConverged,
					const u_int sampleCap, const u_int maxSamples, const float exposureScale,
					const u_int minSamples, u_int counts[4]) {
				AdaptiveG3Pass(effectiveThreshold, resetConverged, sampleCap, maxSamples,
						exposureScale, minSamples, counts);
			};
			cyclesG3Backend.avgY = [this](float &avgY) { return AdaptiveG3AvgY(avgY); };
			cyclesG3Backend.resetAll = [this]() { return AdaptiveG3ResetAll(); };
			cyclesG3Backend.filterAndCompact = [this](const bool filter) { return AdaptiveG3FilterAndCompact(filter); };

			// Wait until LUXCORE_SORT=auto finishes timing masks before engaging the gate
			if (gpuGateEnabled && !sortAuto) {
				gpuGateCap = cyclesAdaptive->GetEffectivePixelSampleCap();
				if (gpuGateCap > 0u) {
					const u_int initGateState[4] = { adaptiveSubRegionPixelCount, adaptiveGeneration, 0u, gpuGateCap };
					intersectionDevice->EnqueueWriteBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, initGateState);
				}
			}
		} else {
			cyclesAux.resize(static_cast<size_t>(adaptiveSubRegionPixelCount) * 4u);
			cyclesClassA.resize(adaptiveSubRegionPixelCount);
		}

		const std::string msg = std::string("[CyclesAdaptive] GPU convergence check: ") +
				(cyclesG3 ? "device (G3)" : "host (G2)") +
				", min interval " + ToString(cyclesMinInterval) + " s" +
				", sampler gate=" + (gpuGateEnabled ? "on" : "off");
		SLG_LOG(msg);
		std::cerr << msg << std::endl;
	}

	while (!stop_token.stop_requested()) {
		//if (threadIndex == 0)
		//	SLG_LOG("[DEBUG] =================================");

		// Check if we are in pause mode
		if (engine->pauseMode) {
			// Check every 100ms if I have to continue the rendering
			while (!stop_token.stop_requested() && engine->pauseMode)
				std::this_thread::sleep_for(100ms);

			if (stop_token.stop_requested())
				break;
		}

		//------------------------------------------------------------------

		const double timeTransferStart = WallClockTime();

		// Transfer the film only if I have already spent enough time running
		// rendering kernels. This is very important when rendering very high
		// resolution images (for instance at 4961x3508)

		if (totalTransferTime < totalKernelTime * (1.0 / 100.0)) {
			// Async. transfer of the Film buffers
			threadFilms[0]->RecvFilm(intersectionDevice);

			// Async. transfer of GPU task statistics
			intersectionDevice->EnqueueReadBuffer(
				taskStatsBuff,
				CL_FALSE,
				sizeof(slg::ocl::pathoclbase::GPUTaskStats) * taskCount,
				gpuTaskStats);

			intersectionDevice->FinishQueue();

			// I need to update the film samples count

			double totalCount = 0.0;
			for (size_t i = 0; i < taskCount; ++i)
				totalCount += gpuTaskStats[i].sampleCount;
			threadFilms[0]->GetFilm().SetSampleCount(totalCount, totalCount, 0.0);

			//SLG_LOG("[DEBUG] film transferred");
		}
		const double timeTransferEnd = WallClockTime();
		totalTransferTime += timeTransferEnd - timeTransferStart;

		//------------------------------------------------------------------

		const double timeKernelStart = WallClockTime();
		// LUXCORE_SORT=auto: WallClockTime() on Windows has ~15 ms resolution, too coarse to compare masks
		const auto sortAutoClockStart = std::chrono::steady_clock::now();

		// This is required for updating film denoiser parameter
		if (threadFilms[0]->GetFilm().GetDenoiser().IsEnabled()) {
			std::unique_lock<std::mutex> lock(engine->setKernelArgsMutex);
			SetAllAdvancePathsKernelArgs(0);
		}

		for (u_int i = 0; i < iterations; ++i) {
			// Trace rays
			intersectionDevice->EnqueueTraceRayBuffer(raysBuff, hitsBuff, taskCount);

			// Advance to next path state
			EnqueueAdvancePathsKernel();
		}
		totalIterations += iterations;

		intersectionDevice->FinishQueue();
		const double timeKernelEnd = WallClockTime();
		totalKernelTime += timeKernelEnd - timeKernelStart;

		// LUXCORE_SORT=auto: time the candidate masks, then keep the fastest
		SortAutoUpdate(std::chrono::duration<double>(std::chrono::steady_clock::now() - sortAutoClockStart).count(), iterations);

		/*if (threadIndex == 0)
			SLG_LOG("[DEBUG] transfer time: " << (timeTransferEnd - timeTransferStart) * 1000.0 << "ms "
					"kernel time: " << (timeKernelEnd - timeKernelStart) * 1000.0 << "ms "
					"iterations: " << iterations << " #"<< taskCount << ")");*/

		// Check if I have to adjust the number of kernel enqueued
		if (timeKernelEnd - timeKernelStart > targetTime)
			iterations = Max<u_int>(iterations - 1, 1);
		else
			iterations = Min<u_int>(iterations + 1, 128);

		if (cyclesAdaptive) {
			// Kernels are idle here (after FinishQueue): read and reset the sample counter
			u_int state[4];
			intersectionDevice->EnqueueReadBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, state);
			const u_int batchSamples = state[2];
			bool stateDirty = false;
			if (batchSamples > 0u) {
				cyclesTotalSamples += batchSamples;
				state[2] = 0u;
				stateDirty = true;
				gpuGateStalledBatches = 0u;
			} else if (gpuGateCap > 0u) {
				++gpuGateStalledBatches;
			}

			// Engage the gate right after LUXCORE_SORT=auto finishes timing masks
			if (gpuGateEnabled && !sortAuto && (gpuGateCap == 0u)) {
				const u_int initialCap = cyclesAdaptive->GetEffectivePixelSampleCap();
				if (initialCap > 0u) {
					gpuGateCap = initialCap;
					state[3] = gpuGateCap;
					stateDirty = true;
				}
			}

			if (stateDirty)
				intersectionDevice->EnqueueWriteBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, state);

			// In stop mode with gate or W1/W2 enabled, once active pixels drop below taskCount,
			// bypass cyclesCheckInterval so checks run after every batch to limit tail oversampling.
			const bool stopFastCheck = !cyclesAdaptive->IsProgressive() &&
					((gpuGateCap > 0u) || (cyclesAdaptive->GetMaxSamples() > 0u) || (cyclesAdaptive->GetStopTailFrac() > 0.f)) &&
					(state[0] < taskCount);
			// Deadlock guard: if the sampler gate put all tasks to MK_DONE before nextCheckSamples
			// was reached, force a check immediately so L can be raised or rendering can finish.
			const bool gateStalled = !sortAuto && (gpuGateCap > 0u) &&
					((gpuGateStalledBatches >= 2u) || ((gpuGateStalledBatches >= 1u) && (state[0] < taskCount)));
			const double now = WallClockTime();
			if (cyclesG3) {
				// G3: the check runs on the device; it waits while LUXCORE_SORT=auto times the masks
				if (!sortAuto && (gateStalled ||
						(cyclesAdaptive->IsExternalCheckDue(cyclesTotalSamples) &&
						(stopFastCheck || (now - cyclesLastCheckTime >= cyclesCheckInterval))))) {
					u_int activeCount;
					{
						std::unique_lock<std::mutex> lock(*(engine->filmMutex));
						activeCount = cyclesAdaptive->RunDeviceCheck(engine->GetFilm(), cyclesG3Backend);
					}

					gpuGateCap = gpuGateEnabled ? cyclesAdaptive->GetEffectivePixelSampleCap() : 0u;
					gpuGateStalledBatches = 0u;

					++adaptiveGeneration;
					const u_int newState[4] = { activeCount, adaptiveGeneration, 0u, gpuGateCap };
					intersectionDevice->EnqueueWriteBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, newState);
					if (gpuGateEnabled && (activeCount > 0u))
						AdaptiveG3WakeDoneTasks();

					cyclesLastCheckTime = WallClockTime();
					const double checkTime = cyclesLastCheckTime - now;
					cyclesCheckInterval = Max(cyclesMinInterval, 20.0 * checkTime);
					std::cerr << "[CyclesAdaptive] GPU check time: " << std::fixed << std::setprecision(2) <<
							(checkTime * 1000.0) << "ms, next check in >= " <<
							int(cyclesCheckInterval * 1000.0) << "ms, active=" << activeCount <<
							(gpuGateEnabled ? (", gateCap=" + ToString(gpuGateCap)) : std::string()) << std::endl;
					std::cerr.unsetf(std::ios_base::floatfield);
				}
			} else if (cyclesMulti && MultiGPUFollow(cyclesMultiGen)) {
				// Another device ran the shared check: this device now uses the new active list
			} else if (cyclesAdaptive->IsExternalCheckDue(cyclesMulti ? MultiGPUTotal(cyclesTotalSamples) : cyclesTotalSamples) &&
					(stopFastCheck || (now - cyclesLastCheckTime >= cyclesCheckInterval))) {
				const double timeCheckStart = now;

				threadFilms[0]->RecvFilm(intersectionDevice);
				intersectionDevice->EnqueueReadBuffer(taskStatsBuff, CL_FALSE,
						sizeof(slg::ocl::pathoclbase::GPUTaskStats) * taskCount, gpuTaskStats);
				intersectionDevice->EnqueueReadBuffer(adaptiveAuxBuff, CL_FALSE,
						sizeof(float) * cyclesAux.size(), cyclesAux.data());
				intersectionDevice->EnqueueReadBuffer(adaptiveClassACountBuff, CL_FALSE,
						sizeof(u_int) * cyclesClassA.size(), cyclesClassA.data());
				intersectionDevice->FinishQueue();

				// Keep the engine sample statistics up to date (the periodic film transfer
				// above may be skipped for a long time)
				double totalCount = 0.0;
				for (size_t i = 0; i < taskCount; ++i)
					totalCount += gpuTaskStats[i].sampleCount;
				threadFilms[0]->GetFilm().SetSampleCount(totalCount, totalCount, 0.0);

				Film &threadFilm = threadFilms[0]->GetFilm();
				std::vector<const float *> groups;
				for (u_int i = 0; i < threadFilm.GetRadianceGroupCount(); ++i)
					groups.push_back(threadFilm.channel_RADIANCE_PER_PIXEL_NORMALIZEDs[i]->GetPixels());

				std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> active;
				if (cyclesMulti)
					active = MultiGPUCheck(cyclesAdaptive, groups, cyclesAux, cyclesClassA, cyclesMultiGen);
				else {
					std::unique_lock<std::mutex> lock(*(engine->filmMutex));
					active = cyclesAdaptive->RunExternalCheck(engine->GetFilm(), groups,
							threadFilm.GetWidth(), cyclesAux.data(), cyclesClassA.data());
				}

				const u_int activeCount = active ? static_cast<u_int>(active->pixels.size()) : 0u;
				if (activeCount > 0u)
					intersectionDevice->EnqueueWriteBuffer(adaptiveActivePixelsBuff, CL_TRUE,
							sizeof(u_int) * activeCount, active->pixels.data());
				++adaptiveGeneration;
				const u_int newState[4] = { activeCount, adaptiveGeneration, 0u, 0u };
				intersectionDevice->EnqueueWriteBuffer(adaptiveStateBuff, CL_TRUE, sizeof(u_int) * 4u, newState);

				cyclesLastCheckTime = WallClockTime();
				// Keep the check cost at about 5% of the rendering time
				const double checkTime = cyclesLastCheckTime - timeCheckStart;
				cyclesCheckInterval = Max(0.5, 20.0 * checkTime);
				std::cerr << "[CyclesAdaptive] GPU check time: " << int(checkTime * 1000.0) << "ms, next check in >= " <<
						int(cyclesCheckInterval * 1000.0) << "ms, active=" << activeCount << std::endl;
			}
		}

		// Check halt conditions
		if (engine->GetFilm().GetConvergence() == 1.f)
			break;

		if (engine->photonGICache) {
                    if (engine->photonGICache->Update(threadIndex, engine->GetTotalEyeSPP(), pgicUpdateCallBack)) {
                            InitPhotonGI();
                            SetKernelArgs();
                    }
		}
	} // ~while

		//SLG_LOG("[PathOCLRenderThread::" << threadIndex << "] Rendering thread halted");
        if (stop_token.stop_requested())
		SLG_LOG("[PathOCLRenderThread::" << threadIndex << "] Rendering thread halted");

	threadFilms[0]->RecvFilm(intersectionDevice);
	intersectionDevice->FinishQueue();
	
	threadDone = true;

	// This is done to stop threads pending on barrier wait
	// inside engine->photonGICache->Update(). This can happen when an
	// halt condition is satisfied.
	if (engine->photonGICache)
		engine->photonGICache->FinishUpdate(threadIndex);
	
	intersectionDevice->PopThreadCurrentDevice();
}

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
