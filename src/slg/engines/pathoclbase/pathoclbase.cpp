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

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <stdexcept>
#include <memory>

#include <boost/lexical_cast.hpp>

#include "luxrays/core/geometry/transform.h"
#include "luxrays/devices/ocldevice.h"

#include "slg/slg.h"
#include "slg/engines/pathoclbase/pathoclbase.h"
#include "slg/engines/caches/photongi/photongicache.h"
#include "slg/kernels/kernels.h"
#include "slg/renderconfig.h"
#include "slg/film/filters/filter.h"
#include "slg/film/noiseestimation/cyclesadaptive.h"
#include "slg/film/imagepipeline/imagepipeline.h"
#include "slg/scene/scene.h"

#include "luxcore/cfg.h"

using namespace luxrays;
using namespace slg;
using namespace std;

//------------------------------------------------------------------------------
// PathOCLBaseRenderEngine
//------------------------------------------------------------------------------

PathOCLBaseRenderEngine::PathOCLBaseRenderEngine(RenderConfigRef rcfg,
		const bool supportsNativeThreads) :	OCLRenderEngine(rcfg, supportsNativeThreads),
		compiledScene(nullptr), pixelFilterDistribution(nullptr), oclSampler(nullptr),
		oclPixelFilter(nullptr), photonGICache(nullptr), lightSamplerSharedData(nullptr) {
	writeKernelsToFile = false;
	cyclesAdaptiveGPUEnabled = false;

	//--------------------------------------------------------------------------
	// Allocate all devices
	//--------------------------------------------------------------------------
	
	vector<IntersectionDevice *> devs = ctx->AddIntersectionDevices(selectedDeviceDescs);

	//--------------------------------------------------------------------------
	// Add CUDA devices
	//--------------------------------------------------------------------------

#if !defined(LUXRAYS_DISABLE_CUDA)
	SLG_LOG("CUDA devices used:");
	for (size_t i = 0; i < devs.size(); ++i) {
		if (devs[i]->GetDeviceDesc()->GetType() & DEVICE_TYPE_CUDA_ALL) {
			const CUDADeviceDescription *cudaDesc = dynamic_cast<const CUDADeviceDescription *>(devs[i]->GetDeviceDesc());
			SLG_LOG("[" << devs[i]->GetName() << " (Optix enabled: " << cudaDesc->GetCUDAUseOptix() << ")]");
			intersectionDevices.push_back(devs[i]);

			// Suggested compiler options: --use_fast_math
			HardwareDevice *hwDev = dynamic_cast<HardwareDevice *>(devs[i]);

			vector<string> compileOpts;
			compileOpts.push_back("--use_fast_math");

			// Test option: extra NVRTC options from the environment, separated by spaces
			// (for example LUXCORE_CUDA_OPTS="--maxrregcount=168"). Used only for performance measurements.
			if (const char *extraOpts = std::getenv("LUXCORE_CUDA_OPTS")) {
				std::istringstream extraStream(extraOpts);
				std::string opt;
				while (extraStream >> opt) {
					compileOpts.push_back(opt);
					SLG_LOG("[" << devs[i]->GetName() << "] Extra CUDA compile option: " << opt);
				}
			}

			// Test option: LUXCORE_SORT=<bit mask> compacts the paths before selected micro-kernels
			// (bits listed in pathoclbase_kernels_micro.cl). Used only for performance measurements.
			// The define only adds the sort kernels; the mask itself is read at run time, so one
			// compiled program (one kernel cache entry) serves every mask.
			if (const char *sortMode = std::getenv("LUXCORE_SORT")) {
				compileOpts.push_back("-DSLG_SORT_MODE=1");
				SLG_LOG("[" << devs[i]->GetName() << "] Path sort mode: " << sortMode);
			}

			hwDev->SetAdditionalCompileOpts(compileOpts);
		}
	}
#endif

	//--------------------------------------------------------------------------
	// Add OpenCL devices
	//--------------------------------------------------------------------------

	SLG_LOG("OpenCL devices used:");
	for (size_t i = 0; i < devs.size(); ++i) {
		if (devs[i]->GetDeviceDesc()->GetType() & DEVICE_TYPE_OPENCL_ALL) {
			SLG_LOG("[" << devs[i]->GetName() << "]");
			intersectionDevices.push_back(devs[i]);

			OpenCLIntersectionDevice *oclIntersectionDevice = (OpenCLIntersectionDevice *)(devs[i]);
			OpenCLDeviceDescription *oclDeviceDesc = (OpenCLDeviceDescription *)oclIntersectionDevice->GetDeviceDesc();

			// Check if OpenCL 1.1 is available
			SLG_LOG("  Device OpenCL version: " << oclDeviceDesc->GetOpenCLVersion());
			if (!oclDeviceDesc->IsOpenCL_1_1()) {
				// NVIDIA drivers report OpenCL 1.0 even if they are 1.1 so I just
				// print a warning instead of throwing an exception
				SLG_LOG("WARNING: OpenCL version 1.1 or better is required. Device " + devs[i]->GetName() + " may not work.");
			}

			// Suggested compiler options: -cl-fast-relaxed-math -cl-mad-enable
			HardwareDevice *hwDev = dynamic_cast<HardwareDevice *>(devs[i]);

			vector<string> compileOpts;
			compileOpts.push_back("-cl-fast-relaxed-math");
			compileOpts.push_back("-cl-mad-enable");

			hwDev->SetAdditionalCompileOpts(compileOpts);
		}
	}

	//--------------------------------------------------------------------------
	// Add Native devices
	//--------------------------------------------------------------------------

	SLG_LOG("Native devices used: " << nativeRenderThreadCount);
	for (size_t i = 0; i < devs.size(); ++i) {
		if (devs[i]->GetDeviceDesc()->GetType() & DEVICE_TYPE_NATIVE)
			intersectionDevices.push_back(devs[i]);
	}
	
	//--------------------------------------------------------------------------
	// Setup render threads array
	//--------------------------------------------------------------------------

	SLG_LOG("Configuring " << oclRenderThreadCount << " OpenCL render threads");
	renderOCLThreads.resize(oclRenderThreadCount, NULL);

	SLG_LOG("Configuring " << nativeRenderThreadCount << " native render threads");
	renderNativeThreads.resize(nativeRenderThreadCount, NULL);
}

PathOCLBaseRenderEngine::~PathOCLBaseRenderEngine() {
	if (editMode)
		EndSceneEdit(EditActionList());
	if (started)
		Stop();

	for (size_t i = 0; i < renderOCLThreads.size(); ++i)
		delete renderOCLThreads[i];
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		delete renderNativeThreads[i];

	delete compiledScene;
	delete photonGICache;
	delete[] pixelFilterDistribution;
	delete oclSampler;
	delete oclPixelFilter;
}

void PathOCLBaseRenderEngine::InitGPUTaskConfiguration() {
	// Scene configuration
	taskConfig.scene.defaultVolumeIndex = compiledScene->defaultWorldVolumeIndex;

	// Sampler configuration
	taskConfig.sampler = *oclSampler;

	// Path Tracer configuration
	taskConfig.pathTracer = compiledScene->compiledPathTracer;

	// Pixel filter configuration
	taskConfig.pixelFilter = *oclPixelFilter;

	// Film configuration
	CompiledScene::CompileFilm(*film, taskConfig.film);
	taskConfig.film.usePixelAtomics = renderConfig.GetProperty("pathocl.pixelatomics.enable").Get<bool>();
	if ((taskConfig.sampler.type == slg::ocl::SOBOL) && (taskConfig.sampler.sobol.overlapping > 1)) {
		// I need to use atomics in this case
		taskConfig.film.usePixelAtomics = true;
	}
	if (cyclesAdaptiveGPUEnabled) {
		// Multiple GPU threads may concurrently splat into the same active pixel
		taskConfig.film.usePixelAtomics = true;
	}
}

void PathOCLBaseRenderEngine::InitPixelFilterDistribution() {
	std::unique_ptr<Filter> pixelFilter(renderConfig.AllocPixelFilter());

	// Compile sample distribution
	delete[] pixelFilterDistribution;
	const FilterDistribution filterDistribution(pixelFilter, 64);
	pixelFilterDistribution = CompiledScene::CompileDistribution2D(
			filterDistribution.GetDistribution2D(), &pixelFilterDistributionSize);
}

void PathOCLBaseRenderEngine::InitFilm() {
	if (ctx->GetUseOutOfCoreBuffers() || useFilmOutOfCoreMemory) {
		// If out-of-core rendering is enabled, I disable Film GPU image pipeline
		// in order to save more GPU memory
		GetFilm().hwEnable = false;
	}

	GetFilm().AddChannel(Film::RADIANCE_PER_PIXEL_NORMALIZED);

	// pathTracer has not yet been initialized
	const bool hybridBackForwardEnable = renderConfig.GetConfig().Get(PathTracer::GetDefaultProps()->
			Get("path.hybridbackforward.enable")).Get<bool>();
	if (hybridBackForwardEnable)
		GetFilm().AddChannel(Film::RADIANCE_PER_SCREEN_NORMALIZED);
		lightSamplerSharedData = MetropolisSamplerSharedData::FromProperties(Properties(), seedBaseGenerator, GetFilm());

	GetFilm().SetRadianceGroupCount(renderConfig.GetScene().GetLightSources().GetLightGroupCount());
	GetFilm().Init();
}

string PathOCLBaseRenderEngine::GetCachedKernelsHash(const RenderConfig &renderConfig) {
	const string renderEngineType = renderConfig.GetProperty("renderengine.type").Get<string>();

	const float epsilonMin = renderConfig.GetProperty("scene.epsilon.min").Get<double>();
	const float epsilonMax = renderConfig.GetProperty("scene.epsilon.max").Get<double>();
		
	auto& cfg = renderConfig.GetConfig();
	const bool useCPUs = cfg.Get(GetDefaultProps()->Get("opencl.cpu.use")).Get<bool>();
	const bool useGPUs = cfg.Get(GetDefaultProps()->Get("opencl.gpu.use")).Get<bool>();
	const string oclDeviceConfig = cfg.Get(GetDefaultProps()->Get("opencl.devices.select")).Get<string>();

	stringstream ssParams;
	ssParams.precision(6);
	ssParams << scientific <<
			renderEngineType << "##" <<
			epsilonMin << "##" <<
			epsilonMax << "##" <<
			useCPUs << "##" <<
			useGPUs << "##" <<
			oclDeviceConfig;
	if (CyclesAdaptiveSampling::IsCyclesModeEnabled() && (renderEngineType == "PATHOCL"))
		ssParams << "##cycles_gpu";

	const string kernelSource = PathOCLBaseOCLRenderThread::GetKernelSources();

	return oclKernelPersistentCache::HashString(ssParams.str()) + "-" + oclKernelPersistentCache::HashString(kernelSource);
}

void PathOCLBaseRenderEngine::SetCachedKernels(const RenderConfig &renderConfig) {
	const string kernelHash = GetCachedKernelsHash(renderConfig);

	const std::filesystem::path dirPath = oclKernelPersistentCache::GetCacheDir("LUXCORE_" LUXCORE_VERSION);
	const std::filesystem::path filePath = dirPath / (kernelHash + ".ck");
	const string fileName = filePath.generic_string();

	if (!std::filesystem::exists(filePath)) {
		// Create an empty file
		std::filesystem::create_directories(dirPath);

		// The use of std::filesystem::path is required for UNICODE support: fileName
		// is supposed to be UTF-8 encoded.
		std::ofstream file(std::filesystem::path(fileName),
				std::ofstream::out |
				std::ofstream::binary |
				std::ofstream::trunc);

		file.close();
	}
}

bool PathOCLBaseRenderEngine::HasCachedKernels(const RenderConfig &renderConfig) {
	const string kernelHash = GetCachedKernelsHash(renderConfig);

	const std::filesystem::path dirPath = oclKernelPersistentCache::GetCacheDir("LUXCORE_" LUXCORE_VERSION);
	const std::filesystem::path filePath = dirPath / (kernelHash + ".ck");

	return std::filesystem::exists(filePath);
}

// True when every radiance group of the first image pipeline has the same scale
// (the GPU convergence check sums the groups with weight 1)
static bool HasUniformRadianceScales(const Film &film) {
	if (film.GetImagePipelineCount() == 0u)
		return true;
	const vector<RadianceChannelScale> &scales = film.GetImagePipeline(0u)->radianceChannelScales;
	for (size_t i = 1; i < scales.size(); ++i) {
		if (scales[i].GetScale() != scales[0].GetScale())
			return false;
	}
	return true;
}

void PathOCLBaseRenderEngine::StartLockLess() {
	auto& cfg = renderConfig.GetConfig();

	//--------------------------------------------------------------------------
	// Sampler
	//--------------------------------------------------------------------------

	oclSampler = Sampler::FromPropertiesOCL(cfg);

	// Enable Cycles-style adaptive sampling on GPU only for single-GPU PATHOCL + SOBOL
	// with adaptiveStrength > 0 and no hybrid CPU native threads.
	cyclesAdaptiveGPUEnabled = false;
	if (CyclesAdaptiveSampling::IsCyclesModeEnabled()) {
		string disableReason;
		if (GetType() != PATHOCL)
			disableReason = "unsupported render engine " + RenderEngineType2String(GetType()) + " (only PATHOCL)";
		else if (!oclSampler || (oclSampler->type != slg::ocl::SOBOL))
			disableReason = "unsupported sampler (only SOBOL)";
		else if (oclSampler->sobol.adaptiveStrength <= 0.f)
			disableReason = "adaptive.strength == 0";
		else if ((oclRenderThreadCount != 1) &&
				!(std::getenv("LUXCORE_ADAPTIVE_MULTIGPU") && (std::atoi(std::getenv("LUXCORE_ADAPTIVE_MULTIGPU")) != 0)))
			disableReason = "requires single GPU device (found " + ToString(oclRenderThreadCount) + ")";
		else if (nativeRenderThreadCount > 0)
			disableReason = "hybrid CPU+GPU rendering not supported yet";
		else if (startFilm)
			// The per-pixel class A buffers are not saved in the render state
			disableReason = "resumed rendering not supported yet";
		else if (!HasUniformRadianceScales(GetFilm()))
			// The device sums the light groups with weight 1 (the CPU sampler applies the scales)
			disableReason = "light groups with different scales not supported yet";

		if (disableReason.empty()) {
			cyclesAdaptiveGPUEnabled = true;
			GetFilm().DisableNoiseEstimation();
		} else {
			const string msg = "[CyclesAdaptive] GPU disabled: " + disableReason;
			SLG_LOG(msg);
			std::cerr << msg << std::endl;
		}
	}

	//--------------------------------------------------------------------------
	// Filter
	//--------------------------------------------------------------------------

	oclPixelFilter = Filter::FromPropertiesOCL(cfg);

	InitPixelFilterDistribution();

	//--------------------------------------------------------------------------
	// Rendering parameters
	//--------------------------------------------------------------------------

	if (cfg.IsDefined("opencl.memory.maxpagesize"))
		maxMemPageSize = cfg.Get(Property("opencl.memory.maxpagesize")(512 * 1024 * 1024)).Get<u_longlong>();
	else {
		// Look for the max. page size allowed
		maxMemPageSize = std::numeric_limits<size_t>::max();
		for (u_int i = 0; i < intersectionDevices.size(); ++i) {
			if (intersectionDevices[i]->GetDeviceDesc()->GetType() & DEVICE_TYPE_OPENCL_ALL)
				maxMemPageSize = Min(maxMemPageSize, ((OpenCLIntersectionDevice *)(intersectionDevices[i]))->GetDeviceDesc()->GetMaxMemoryAllocSize());
		}
	}
	SLG_LOG("[PathOCLBaseRenderEngine] OpenCL max. page memory size: " << maxMemPageSize / 1024 << "Kbytes");

	writeKernelsToFile = cfg.Get(Property("opencl.kernel.writetofile")(false)).Get<bool>();

	//--------------------------------------------------------------------------
	// Allocate PhotonGICache if enabled
	//--------------------------------------------------------------------------

	// note: photonGICache could have been restored from the render state
	if ((GetType() != RTPATHOCL) && !photonGICache) {
		delete photonGICache;
		photonGICache = PhotonGICache::FromProperties(renderConfig.GetScene(), cfg);

		// photonGICache will be nullptr if the cache is disabled
		if (photonGICache)
			photonGICache->Preprocess(renderNativeThreads.size() + renderOCLThreads.size());
	}

	pathTracer.SetPhotonGICache(photonGICache);

	//--------------------------------------------------------------------------
	// Compile the scene
	//--------------------------------------------------------------------------

	compiledScene = new CompiledScene(renderConfig.GetScene(), &pathTracer);
	compiledScene->SetMaxMemPageSize(maxMemPageSize);
	compiledScene->EnableCode(cfg.Get(Property("opencl.code.alwaysenabled")("")).Get<string>());
	compiledScene->Compile();

	//--------------------------------------------------------------------------
	// Compile the configuration
	//--------------------------------------------------------------------------

	InitGPUTaskConfiguration();
	
	//--------------------------------------------------------------------------
	// Start OpenCL render threads
	//--------------------------------------------------------------------------

	SLG_LOG("Starting "<< oclRenderThreadCount << " OpenCL render threads");
	for (size_t i = 0; i < oclRenderThreadCount; ++i) {
		if (!renderOCLThreads[i]) {
			renderOCLThreads[i] = CreateOCLThread(i,
					(HardwareIntersectionDevice *)(intersectionDevices[i]));
		}
	}

	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		renderOCLThreads[i]->intersectionDevice->PushThreadCurrentDevice();
		renderOCLThreads[i]->Start();
		renderOCLThreads[i]->intersectionDevice->PopThreadCurrentDevice();
	}

	// I know kernels has been compiled at this point
	SetCachedKernels(renderConfig);

	//--------------------------------------------------------------------------
	// Start native render threads
	//--------------------------------------------------------------------------

	SLG_LOG("Starting "<< nativeRenderThreadCount << " native render threads");
	for (size_t i = 0; i < nativeRenderThreadCount; ++i) {
		if (!renderNativeThreads[i]) {
			renderNativeThreads[i] = CreateNativeThread(i,
					(NativeIntersectionDevice *)(intersectionDevices[i + oclRenderThreadCount]));
		}
	}

	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->Start();
}

void PathOCLBaseRenderEngine::StopLockLess() {
	for (size_t i = 0; i < renderNativeThreads.size(); ++i) {
        if (renderNativeThreads[i])
            renderNativeThreads[i]->Interrupt();
    }
	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
        if (renderOCLThreads[i])
            renderOCLThreads[i]->Interrupt();
    }

	for (size_t i = 0; i < renderNativeThreads.size(); ++i) {
        if (renderNativeThreads[i])
            renderNativeThreads[i]->Stop();
    }
	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
        if (renderOCLThreads[i]) {
			renderOCLThreads[i]->intersectionDevice->PushThreadCurrentDevice();
            renderOCLThreads[i]->Stop();
			renderOCLThreads[i]->intersectionDevice->PopThreadCurrentDevice();
		}
    }

	delete compiledScene;
	compiledScene = nullptr;
	delete photonGICache;
	photonGICache = nullptr;
	delete[] pixelFilterDistribution;
	pixelFilterDistribution = nullptr;
	cyclesAdaptiveGPUEnabled = false;
}

void PathOCLBaseRenderEngine::BeginSceneEditLockLess() {
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->Interrupt();
	for (size_t i = 0; i < renderOCLThreads.size(); ++i)
		renderOCLThreads[i]->Interrupt();

	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->BeginSceneEdit();
	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		renderOCLThreads[i]->intersectionDevice->PushThreadCurrentDevice();
		renderOCLThreads[i]->BeginSceneEdit();
		renderOCLThreads[i]->intersectionDevice->PopThreadCurrentDevice();
	}
}

void PathOCLBaseRenderEngine::EndSceneEditLockLess(const EditActionList &editActions) {
	if (lightSamplerSharedData)
		lightSamplerSharedData->Reset();
	compiledScene->Recompile(editActions);

	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		renderOCLThreads[i]->intersectionDevice->PushThreadCurrentDevice();
		renderOCLThreads[i]->EndSceneEdit(editActions);
		renderOCLThreads[i]->intersectionDevice->PopThreadCurrentDevice();
	}
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->EndSceneEdit(editActions);
}

bool PathOCLBaseRenderEngine::HasDone() const {
	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		if (!renderOCLThreads[i]->HasDone())
			return false;
	}
	for (size_t i = 0; i < renderNativeThreads.size(); ++i) {
		if (!renderNativeThreads[i]->HasDone())
			return false;
	}

	return true;
}

void PathOCLBaseRenderEngine::WaitForDone() const {
	for (size_t i = 0; i < renderOCLThreads.size(); ++i)
		renderOCLThreads[i]->WaitForDone();
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->WaitForDone();
}

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
