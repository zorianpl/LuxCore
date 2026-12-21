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

#include "luxrays/core/device.h"
#include "luxrays/core/hardwareintersectiondevice.h"
#include "luxrays/core/intersectiondevice.h"
#include <functional>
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
#include <map>
#include <mutex>
#include <cmath>

#include <boost/lexical_cast.hpp>

#include "luxrays/usings.h"
#include "luxrays/devices/cudadevice.h"
#include "luxrays/core/geometry/transform.h"
#include "luxrays/devices/ocldevice.h"

#include "slg/slg.h"
#include "slg/engines/pathoclbase/pathoclbase.h"
#include "slg/engines/caches/photongi/photongicache.h"
#include "slg/kernels/kernels.h"
#include "slg/renderconfig.h"
#include "slg/film/filters/filter.h"
#include "slg/scene/scene.h"

#include "luxcore/cfg.h"

using namespace luxrays;
using namespace slg;
using namespace std;

// Set by luxcore::KernelCacheFill() in order to compile the kernels
// without rendering anything
bool slg::compileOnlyMode = false;

//------------------------------------------------------------------------------
// PathOCLBaseRenderEngine
//------------------------------------------------------------------------------

PathOCLBaseRenderEngine::PathOCLBaseRenderEngine(RenderConfigRef rcfg,
		const bool supportsNativeThreads) :	OCLRenderEngine(rcfg, supportsNativeThreads),
		compiledScene(nullptr), oclSampler(nullptr),
		oclPixelFilter(nullptr), photonGICache(nullptr), lightSamplerSharedData(nullptr) {
	writeKernelsToFile = false;
	compileOnly = false;
	multiGPUSplit = false;
	multiGPUSplitManual = false;

	//--------------------------------------------------------------------------
	// Allocate all devices
	//--------------------------------------------------------------------------
	
	auto devs = ctx->AddIntersectionDevices(selectedDeviceDescs);

	//--------------------------------------------------------------------------
	// Add CUDA devices
	//--------------------------------------------------------------------------

#if !defined(LUXRAYS_DISABLE_CUDA)
	SLG_LOG("CUDA devices used:");
	for (IntersectionDeviceRef dev : devs) {
		DeviceDescriptionConstRef desc = dev.GetDeviceDesc();
		if (desc.GetType() & DEVICE_TYPE_CUDA_ALL) {
			CUDADeviceDescriptionConstRef cudaDesc =
				dynamic_cast<CUDADeviceDescriptionConstRef>(desc);
			SLG_LOG(
				"[" << dev.GetName()
				<< " (Optix enabled: "
				<< cudaDesc.GetCUDAUseOptix()
				<< ")]"
			);
			intersectionDevices.push_back(dev);

			// Suggested compiler options: --use_fast_math
			auto& hwDev = dynamic_cast<HardwareDeviceRef>(dev);

			std::vector<std::string> compileOpts;
			compileOpts.push_back("--use_fast_math");

			hwDev.SetAdditionalCompileOpts(compileOpts);
		}
	}
#endif

	//--------------------------------------------------------------------------
	// Add OpenCL devices
	//--------------------------------------------------------------------------

	SLG_LOG("OpenCL devices used:");
	for (IntersectionDeviceRef dev : devs) {
		if (dev.GetDeviceDesc().GetType() & DEVICE_TYPE_OPENCL_ALL) {
			SLG_LOG("[" << dev.GetName() << "]");
			intersectionDevices.push_back(dev);

			auto& oclIntersectionDevice = dynamic_cast<OpenCLIntersectionDeviceRef>(dev);
			auto& oclDeviceDesc =
				dynamic_cast<OpenCLDeviceDescriptionConstRef>(
					oclIntersectionDevice.GetDeviceDesc()
				);

			// Check if OpenCL 1.1 is available
			SLG_LOG("  Device OpenCL version: " << oclDeviceDesc.GetOpenCLVersion());
			if (!oclDeviceDesc.IsOpenCL_1_1()) {
				// NVIDIA drivers report OpenCL 1.0 even if they are 1.1 so I just
				// print a warning instead of throwing an exception
				SLG_LOG(
					"WARNING: OpenCL version 1.1 or better is required. Device "
					+ dev.GetName() + " may not work."
				);
			}

			// Suggested compiler options: -cl-fast-relaxed-math -cl-mad-enable
			auto& hwDev = dynamic_cast<HardwareDeviceRef>(dev);

			std::vector<std::string> compileOpts;
			compileOpts.push_back("-cl-fast-relaxed-math");
			compileOpts.push_back("-cl-mad-enable");

			hwDev.SetAdditionalCompileOpts(compileOpts);
		}
	}

	//--------------------------------------------------------------------------
	// Add Native devices
	//--------------------------------------------------------------------------

	SLG_LOG("Native devices used: " << nativeRenderThreadCount);
	for (IntersectionDeviceRef dev : devs) {
		if (dev.GetDeviceDesc().GetType() & DEVICE_TYPE_NATIVE)
			intersectionDevices.push_back(dev);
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
}

void PathOCLBaseRenderEngine::InitPixelFilterDistribution() {
	std::unique_ptr<Filter> pixelFilter(renderConfig.AllocPixelFilter());

	// Compile sample distribution
	const FilterDistribution filterDistribution(pixelFilter, 64);
	std::tie(pixelFilterDistribution, pixelFilterDistributionSize) =
		CompiledScene::CompileDistribution2D(*filterDistribution.GetDistribution2D()
	);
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

void PathOCLBaseRenderEngine::StartLockLess() {
	auto& cfg = renderConfig.GetConfig();

	//--------------------------------------------------------------------------
	// Sampler
	//--------------------------------------------------------------------------

	oclSampler = Sampler::FromPropertiesOCL(cfg);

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
		for (IntersectionDeviceRef idev : intersectionDevices) {
			if (idev.GetDeviceDesc().GetType() & DEVICE_TYPE_OPENCL_ALL) {
				auto& desc =
					dynamic_cast<OpenCLIntersectionDeviceRef>(idev).GetDeviceDesc();

				maxMemPageSize = Min(
					maxMemPageSize,
					desc.GetMaxMemoryAllocSize()
				);
			}
		}
	}
	SLG_LOG("[PathOCLBaseRenderEngine] OpenCL max. page memory size: " << maxMemPageSize / 1024 << "Kbytes");

	writeKernelsToFile = cfg.Get(Property("opencl.kernel.writetofile")(false)).Get<bool>();

	// Set by luxcore::KernelCacheFill() in order to compile the kernels
	// without rendering anything
	compileOnly = compileOnlyMode;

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

	InitMultiGPUSplit();

	//--------------------------------------------------------------------------
	// Start OpenCL render threads
	//--------------------------------------------------------------------------

	SLG_LOG("Starting "<< oclRenderThreadCount << " OpenCL render threads");
	// A device whose kernels fail to compile (e.g. an OpenCL device without
	// real double-precision support) must not abort the whole render: skip it
	std::vector<PathOCLBaseOCLRenderThread *> compiledThreads;
	std::vector<std::reference_wrapper<luxrays::IntersectionDevice>> compiledIntersectionDevices;
	for (size_t i = 0; i < oclRenderThreadCount; ++i) {
		if (!renderOCLThreads[i]) {
			IntersectionDeviceRef idev = intersectionDevices[i];
			try {
				renderOCLThreads[i] = CreateOCLThread(
					compiledThreads.size(), dynamic_cast<HardwareIntersectionDeviceRef>(idev)
				);
				auto& hwIdev = dynamic_cast<HardwareIntersectionDeviceRef>(idev);
				hwIdev.PushThreadCurrentDevice();
				renderOCLThreads[i]->Start();
				hwIdev.PopThreadCurrentDevice();
			} catch (std::exception &e) {
				SLG_LOG("WARNING: skipping OpenCL device '" << idev.GetName()
					<< "': kernel compilation failed (" << e.what() << ")");
				delete renderOCLThreads[i];
				renderOCLThreads[i] = nullptr;
				continue;
			}
		}
		if (renderOCLThreads[i]) {
			compiledThreads.push_back(renderOCLThreads[i]);
			compiledIntersectionDevices.push_back(intersectionDevices[i]);
		}
	}
	// Keep the native intersection devices (they follow the OpenCL ones)
	for (size_t i = oclRenderThreadCount; i < intersectionDevices.size(); ++i)
		compiledIntersectionDevices.push_back(intersectionDevices[i]);
	if (compiledThreads.empty() && compiledIntersectionDevices.empty())
		throw runtime_error("No device could compile the render kernels");
	renderOCLThreads = compiledThreads;
	intersectionDevices = compiledIntersectionDevices;
	oclRenderThreadCount = renderOCLThreads.size();

	// The bands of the skipped devices would stay empty
	if (multiGPUSplit && (multiGPUSplitWeights.size() != oclRenderThreadCount))
		throw runtime_error("Multi-GPU split: not all the selected devices can be used");

	for (auto thread : renderOCLThreads) {
		if (thread->started)
			continue;
		auto& idev = thread->intersectionDevice;
		idev.PushThreadCurrentDevice();
		thread->Start();
		idev.PopThreadCurrentDevice();
	}

	// I know kernels has been compiled at this point
	SetCachedKernels(renderConfig);

	//--------------------------------------------------------------------------
	// Start native render threads
	//--------------------------------------------------------------------------

	SLG_LOG("Starting "<< nativeRenderThreadCount << " native render threads");
	for (size_t i = 0; i < nativeRenderThreadCount; ++i) {
		if (!renderNativeThreads[i]) {
			IntersectionDeviceRef idev = intersectionDevices[i + oclRenderThreadCount];
			renderNativeThreads[i] = CreateNativeThread(
				i,
				dynamic_cast<NativeIntersectionDeviceRef>(idev));
		}
	}

	for (auto thread : renderNativeThreads)
		thread->Start();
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
			auto& idev = renderOCLThreads[i]->intersectionDevice;
			idev.PushThreadCurrentDevice();
            renderOCLThreads[i]->Stop();
			idev.PopThreadCurrentDevice();
		}
    }

	if (multiGPUSplit)
		UpdateMultiGPUSplitWeights();

	delete compiledScene;
	compiledScene = nullptr;
	delete photonGICache;
	photonGICache = nullptr;
}

void PathOCLBaseRenderEngine::BeginSceneEditLockLess() {
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->Interrupt();
	for (size_t i = 0; i < renderOCLThreads.size(); ++i)
		renderOCLThreads[i]->Interrupt();

	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->BeginSceneEdit();
	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		renderOCLThreads[i]->intersectionDevice.PushThreadCurrentDevice();
		renderOCLThreads[i]->BeginSceneEdit();
		renderOCLThreads[i]->intersectionDevice.PopThreadCurrentDevice();
	}
}

void PathOCLBaseRenderEngine::EndSceneEditLockLess(const EditActionList &editActions) {
	if (lightSamplerSharedData)
		lightSamplerSharedData->Reset();
	compiledScene->Recompile(editActions);

	if (multiGPUSplit)
		multiGPUSplitState.Reset(oclRenderThreadCount);

	for (size_t i = 0; i < renderOCLThreads.size(); ++i) {
		renderOCLThreads[i]->intersectionDevice.PushThreadCurrentDevice();
		renderOCLThreads[i]->EndSceneEdit(editActions);
		renderOCLThreads[i]->intersectionDevice.PopThreadCurrentDevice();
	}
	for (size_t i = 0; i < renderNativeThreads.size(); ++i)
		renderNativeThreads[i]->EndSceneEdit(editActions);
}

//------------------------------------------------------------------------------
// Multi-GPU split: every GPU renders its own band of rows
//
// pathocl.multigpu.split.weights is "AUTO" or one weight for each GPU, for
// example "0.64 0.36". In AUTO mode, the first rendering uses an estimate from
// the GPU type, the next ones the time needed by each GPU (kept while the
// process runs).
//------------------------------------------------------------------------------

namespace {

std::mutex splitStoreMutex;
std::map<std::string, std::vector<double> > splitStore;

void NormalizeWeights(std::vector<double> &w) {
	double sum = 0.0;
	for (const double v : w)
		sum += v;
	for (double &v : w)
		v = (sum > 0.0) ? (v / sum) : (1.0 / w.size());
}

}

void PathOCLBaseRenderEngine::MultiGPUSplitState::Reset(const u_int count) {
	std::unique_lock<std::mutex> lock(mtx);
	spp.assign(count, 0.0);
	activeTime.assign(count, 0.0);
	done.assign(count, false);
	haltPass.assign(count, -1);
}

std::string PathOCLBaseRenderEngine::GetMultiGPUSplitKey() const {
	std::string key;
	for (size_t i = 0; i < multiGPUSplitWeights.size(); ++i)
		key += intersectionDevices[i].get().GetName() + "|";
	return key;
}

void PathOCLBaseRenderEngine::InitMultiGPUSplit() {
	multiGPUSplit = false;
	multiGPUSplitManual = false;

	auto& cfg = renderConfig.GetConfig();
	if (compileOnly || !cfg.Get(Property("pathocl.multigpu.split.enable")(false)).Get<bool>())
		return;

	const u_int *subRegion = GetFilm().GetSubRegion();
	const u_int height = subRegion[3] - subRegion[2] + 1u;
	string reason;
	if (GetType() != PATHOCL)
		reason = "it requires PATHOCL";
	else if (oclRenderThreadCount < 2)
		reason = "it requires at least 2 GPUs";
	else if (height < 16u * oclRenderThreadCount)
		reason = "the image is too small";
	if (!reason.empty()) {
		SLG_LOG("[MultiGPUSplit] Disabled: " << reason);
		return;
	}

	multiGPUSplit = true;
	multiGPUSplitWeights.assign(oclRenderThreadCount, 1.0);

	// Weights: from the user, from an earlier rendering or an estimate
	std::vector<double> weights;
	string source = "manual";
	const string cfgWeights = cfg.Get(Property("pathocl.multigpu.split.weights")("AUTO")).Get<string>();
	if (cfgWeights != "AUTO") {
		std::istringstream ss(cfgWeights);
		double v;
		while (ss >> v)
			weights.push_back(Max(v, 0.0));
		multiGPUSplitManual = (weights.size() == oclRenderThreadCount);
		if (!multiGPUSplitManual) {
			SLG_LOG("[MultiGPUSplit] One weight for each GPU is required, using AUTO");
			weights.clear();
		}
	}
	if (weights.empty()) {
		std::unique_lock<std::mutex> lock(splitStoreMutex);
		const auto it = splitStore.find(GetMultiGPUSplitKey());
		if (it != splitStore.end()) {
			weights = it->second;
			source = "measured in the last rendering";
		}
	}
	if (weights.empty()) {
		source = "estimate from the GPU type";
		for (size_t i = 0; i < oclRenderThreadCount; ++i) {
			const DeviceDescription &desc = intersectionDevices[i].get().GetDeviceDesc();
			double w = Max(1, desc.GetComputeUnits());
#if !defined(LUXRAYS_DISABLE_CUDA)
			if (const CUDADeviceDescription *cudaDesc = dynamic_cast<const CUDADeviceDescription *>(&desc)) {
				// GetComputeUnits() is not the number of streaming multiprocessors
				int smCount = 0;
				if ((cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
						const_cast<CUDADeviceDescription *>(cudaDesc)->GetCUDADevice()) == CUDA_SUCCESS) && (smCount > 0))
					w = smCount;
				// About 1.5x faster for each SM from Ampere on (measured, RTX 3090 / 2080 Ti)
				if (cudaDesc->GetCUDAComputeCapabilityMajor() >= 8)
					w *= 1.5;
			}
#endif
			weights.push_back(w);
		}
	}

	NormalizeWeights(weights);
	multiGPUSplitWeights = weights;
	SLG_LOG("[MultiGPUSplit] Enabled, weights: " << source);
	ComputeMultiGPUSplitRows();
	multiGPUSplitState.Reset(oclRenderThreadCount);
}

void PathOCLBaseRenderEngine::ComputeMultiGPUSplitRows() {
	const u_int *subRegion = GetFilm().GetSubRegion();
	const u_int height = subRegion[3] - subRegion[2] + 1u;
	const u_int count = multiGPUSplitWeights.size();
	const u_int minRows = 8u;

	multiGPUSplitRows.assign(count + 1u, 0u);
	double acc = 0.0;
	for (u_int i = 1; i < count; ++i) {
		acc += multiGPUSplitWeights[i - 1u];
		multiGPUSplitRows[i] = Min(Max(static_cast<u_int>(std::lround(acc * height)),
				multiGPUSplitRows[i - 1u] + minRows), height - (count - i) * minRows);
	}
	multiGPUSplitRows[count] = height;

	for (u_int i = 0; i < count; ++i)
		SLG_LOG("[MultiGPUSplit] " << intersectionDevices[i].get().GetName() << ": rows " <<
				(subRegion[2] + multiGPUSplitRows[i]) << "-" << (subRegion[2] + multiGPUSplitRows[i + 1u] - 1u));
}

void PathOCLBaseRenderEngine::GetGPUSubRegion(const u_int index, u_int region[4]) const {
	const u_int *subRegion = GetFilm().GetSubRegion();
	copy(subRegion, subRegion + 4, region);
	if (multiGPUSplit) {
		region[2] = subRegion[2] + multiGPUSplitRows.at(index);
		region[3] = subRegion[2] + multiGPUSplitRows.at(index + 1u) - 1u;
	}
}

void PathOCLBaseRenderEngine::UpdateMultiGPUSplitWeights() {
	std::vector<double> times;
	{
		std::unique_lock<std::mutex> lock(multiGPUSplitState.mtx);
		times = multiGPUSplitState.activeTime;
	}
	if (multiGPUSplitManual || (times.size() != multiGPUSplitWeights.size()))
		return;

	std::vector<double> weights(times.size());
	for (size_t i = 0; i < times.size(); ++i) {
		SLG_LOG("[MultiGPUSplit] " << intersectionDevices[i].get().GetName() << ": weight " <<
				multiGPUSplitWeights[i] << ", rendering time " << times[i] << " secs");
		// Too short to be measured
		if (times[i] < 5.0)
			return;
		weights[i] = multiGPUSplitWeights[i] / times[i];
	}
	NormalizeWeights(weights);
	// The content of the bands changes with their size: move only a part of the way
	for (size_t i = 0; i < times.size(); ++i)
		weights[i] = 0.3 * multiGPUSplitWeights[i] + 0.7 * weights[i];

	std::unique_lock<std::mutex> lock(splitStoreMutex);
	splitStore[GetMultiGPUSplitKey()] = weights;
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
