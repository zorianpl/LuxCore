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
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <boost/lexical_cast.hpp>
#include <boost/algorithm/string/replace.hpp>

#include "luxrays/core/geometry/transform.h"
#include "luxrays/utils/ocl.h"
#include "luxrays/devices/ocldevice.h"
#include "luxrays/kernels/kernels.h"

#include "luxcore/cfg.h"

#include "slg/slg.h"
#include "slg/kernels/kernels.h"
#include "slg/renderconfig.h"
#include "slg/engines/pathoclbase/pathoclbase.h"
#include "slg/samplers/sobol.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// PathOCLBaseOCLRenderThread kernels related methods
//------------------------------------------------------------------------------

void PathOCLBaseOCLRenderThread::CompileKernel(HardwareIntersectionDevice *device,
			HardwareDeviceProgram *program,
			HardwareDeviceKernel **kernel,
			size_t *workGroupSize, const std::string &name) {
	delete *kernel;
	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Compiling " << name << " Kernel");
	device->GetKernel(program, kernel, name.c_str());

	if (device->GetDeviceDesc()->GetForceWorkGroupSize() > 0)
		*workGroupSize = device->GetDeviceDesc()->GetForceWorkGroupSize();
	else {
		*workGroupSize = device->GetKernelWorkGroupSize(*kernel); 
		SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] " << name << " workgroup size: " << *workGroupSize);
	}
}

void PathOCLBaseOCLRenderThread::GetKernelParamters(
		vector<string> &params,
		HardwareIntersectionDevice *intersectionDevice,
		const string renderEngineType,
		const float epsilonMin, const float epsilonMax) {
	params.push_back("-D LUXRAYS_OPENCL_KERNEL");
	params.push_back("-D SLG_OPENCL_KERNEL");
	params.push_back("-D RENDER_ENGINE_" + renderEngineType);
	params.push_back("-D PARAM_RAY_EPSILON_MIN=" + ToString(epsilonMin) + "f");
	params.push_back("-D PARAM_RAY_EPSILON_MAX=" + ToString(epsilonMax) + "f");

	const OpenCLDeviceDescription *oclDeviceDesc = dynamic_cast<const OpenCLDeviceDescription *>(intersectionDevice->GetDeviceDesc());
	if (oclDeviceDesc) {
		if (oclDeviceDesc->IsAMDPlatform())
			params.push_back("-D LUXCORE_AMD_OPENCL");
		else if (oclDeviceDesc->IsNVIDIAPlatform())
			params.push_back("-D LUXCORE_NVIDIA_OPENCL");
		else
			params.push_back("-D LUXCORE_GENERIC_OPENCL");
	}
}

string PathOCLBaseOCLRenderThread::GetKernelSources() {
	// Compile sources
	stringstream ssKernel;
	ssKernel <<
			// OpenCL LuxRays Types
			luxrays::ocl::KernelSource_luxrays_types <<
			luxrays::ocl::KernelSource_bvhbuild_types <<
			luxrays::ocl::KernelSource_randomgen_types <<
			luxrays::ocl::KernelSource_uv_types <<
			luxrays::ocl::KernelSource_point_types <<
			luxrays::ocl::KernelSource_vector_types <<
			luxrays::ocl::KernelSource_normal_types <<
			luxrays::ocl::KernelSource_triangle_types <<
			luxrays::ocl::KernelSource_ray_types <<
			luxrays::ocl::KernelSource_bbox_types <<
			luxrays::ocl::KernelSource_epsilon_types <<
			luxrays::ocl::KernelSource_color_types <<
			luxrays::ocl::KernelSource_frame_types <<
			luxrays::ocl::KernelSource_matrix4x4_types <<
			luxrays::ocl::KernelSource_quaternion_types <<
			luxrays::ocl::KernelSource_transform_types <<
			luxrays::ocl::KernelSource_motionsystem_types <<
			luxrays::ocl::KernelSource_trianglemesh_types <<
			luxrays::ocl::KernelSource_exttrianglemesh_types <<
			// OpenCL LuxRays Funcs
			luxrays::ocl::KernelSource_randomgen_funcs <<
			luxrays::ocl::KernelSource_atomic_funcs <<
			luxrays::ocl::KernelSource_epsilon_funcs <<
			luxrays::ocl::KernelSource_utils_funcs <<
			luxrays::ocl::KernelSource_mc_funcs <<
			luxrays::ocl::KernelSource_vector_funcs <<
			luxrays::ocl::KernelSource_ray_funcs <<
			luxrays::ocl::KernelSource_bbox_funcs <<
			luxrays::ocl::KernelSource_color_funcs <<
			luxrays::ocl::KernelSource_frame_funcs <<
			luxrays::ocl::KernelSource_matrix4x4_funcs <<
			luxrays::ocl::KernelSource_quaternion_funcs <<
			luxrays::ocl::KernelSource_transform_funcs <<
			luxrays::ocl::KernelSource_motionsystem_funcs <<
			luxrays::ocl::KernelSource_triangle_funcs <<
			luxrays::ocl::KernelSource_exttrianglemesh_funcs <<
			// OpenCL SLG Types
			slg::ocl::KernelSource_sceneobject_types <<
			slg::ocl::KernelSource_scene_types <<
			slg::ocl::KernelSource_hitpoint_types <<
			slg::ocl::KernelSource_imagemap_types <<
			slg::ocl::KernelSource_mapping_types <<
			slg::ocl::KernelSource_texture_types <<
			slg::ocl::KernelSource_bsdf_types <<
			slg::ocl::KernelSource_material_types <<
			slg::ocl::KernelSource_volume_types <<
			slg::ocl::KernelSource_sampleresult_types <<
			slg::ocl::KernelSource_film_types <<
			slg::ocl::KernelSource_filter_types <<
			slg::ocl::KernelSource_sampler_types <<
			slg::ocl::KernelSource_camera_types <<
			slg::ocl::KernelSource_light_types <<
			slg::ocl::KernelSource_dlsc_types <<
			slg::ocl::KernelSource_elvc_types <<
			slg::ocl::KernelSource_pgic_types <<
			// OpenCL SLG Funcs
			slg::ocl::KernelSource_mortoncurve_funcs <<
			slg::ocl::KernelSource_evalstack_funcs <<
			slg::ocl::KernelSource_hitpoint_funcs << // Required by mapping funcs
			slg::ocl::KernelSource_mapping_funcs <<
			slg::ocl::KernelSource_imagemap_funcs <<
			slg::ocl::KernelSource_texture_bump_funcs <<
			slg::ocl::KernelSource_texture_noise_funcs <<
			slg::ocl::KernelSource_texture_blender_noise_funcs <<
			slg::ocl::KernelSource_texture_blender_noise_funcs2 <<
			slg::ocl::KernelSource_texture_blender_funcs <<
			slg::ocl::KernelSource_texture_abs_funcs <<
			slg::ocl::KernelSource_texture_bilerp_funcs <<
			slg::ocl::KernelSource_texture_blackbody_funcs <<
			slg::ocl::KernelSource_texture_bombing_funcs <<
			slg::ocl::KernelSource_texture_brick_funcs <<
			slg::ocl::KernelSource_texture_clamp_funcs <<
			slg::ocl::KernelSource_texture_colordepth_funcs <<
			slg::ocl::KernelSource_texture_densitygrid_funcs <<
			slg::ocl::KernelSource_texture_distort_funcs <<
			slg::ocl::KernelSource_texture_fresnelcolor_funcs <<
			slg::ocl::KernelSource_texture_fresnelconst_funcs <<
			slg::ocl::KernelSource_texture_hitpoint_funcs <<
			slg::ocl::KernelSource_texture_hsv_funcs <<
			slg::ocl::KernelSource_texture_irregulardata_funcs <<
			slg::ocl::KernelSource_texture_triplanar_funcs <<
			slg::ocl::KernelSource_texture_imagemap_funcs <<
			slg::ocl::KernelSource_texture_others_funcs <<
			slg::ocl::KernelSource_texture_random_funcs <<
			slg::ocl::KernelSource_texture_funcs_evalops <<
			slg::ocl::KernelSource_texture_funcs;

	ssKernel <<
			slg::ocl::KernelSource_materialdefs_funcs_generic <<
			slg::ocl::KernelSource_materialdefs_funcs_default <<
			slg::ocl::KernelSource_materialdefs_funcs_thinfilmcoating <<
			slg::ocl::KernelSource_materialdefs_funcs_archglass <<
			slg::ocl::KernelSource_materialdefs_funcs_carpaint <<
			slg::ocl::KernelSource_materialdefs_funcs_clearvol <<
			slg::ocl::KernelSource_materialdefs_funcs_cloth <<
			slg::ocl::KernelSource_materialdefs_funcs_disney <<
			slg::ocl::KernelSource_materialdefs_funcs_glass <<
			slg::ocl::KernelSource_materialdefs_funcs_glossy2 <<
			slg::ocl::KernelSource_materialdefs_funcs_glossycoating <<
			slg::ocl::KernelSource_materialdefs_funcs_glossytranslucent <<
			slg::ocl::KernelSource_materialdefs_funcs_heterogeneousvol <<
			slg::ocl::KernelSource_materialdefs_funcs_homogeneousvol <<
			slg::ocl::KernelSource_materialdefs_funcs_matte <<
			slg::ocl::KernelSource_materialdefs_funcs_matte_translucent <<
			slg::ocl::KernelSource_materialdefs_funcs_metal2 <<
			slg::ocl::KernelSource_materialdefs_funcs_mirror <<
			slg::ocl::KernelSource_materialdefs_funcs_mix <<
			slg::ocl::KernelSource_materialdefs_funcs_null <<
			slg::ocl::KernelSource_materialdefs_funcs_roughglass <<
			slg::ocl::KernelSource_materialdefs_funcs_roughmatte_translucent <<
			slg::ocl::KernelSource_materialdefs_funcs_twosided <<
			slg::ocl::KernelSource_materialdefs_funcs_velvet <<
			slg::ocl::KernelSource_material_funcs_evalops <<
			slg::ocl::KernelSource_material_funcs;

	ssKernel <<
			slg::ocl::KernelSource_pathdepthinfo_types <<
			slg::ocl::KernelSource_pathvolumeinfo_types <<
			slg::ocl::KernelSource_pathinfo_types <<
			slg::ocl::KernelSource_pathtracer_types <<
			// PathOCL types
			slg::ocl::KernelSource_pathoclbase_datatypes;

	ssKernel <<
			slg::ocl::KernelSource_bsdfutils_funcs << // Must be before volumeinfo_funcs
			slg::ocl::KernelSource_volume_funcs <<
			slg::ocl::KernelSource_pathdepthinfo_funcs <<
			slg::ocl::KernelSource_pathvolumeinfo_funcs <<
			slg::ocl::KernelSource_pathinfo_funcs <<
			slg::ocl::KernelSource_camera_funcs <<
			slg::ocl::KernelSource_dlsc_funcs <<
			slg::ocl::KernelSource_elvc_funcs <<
			slg::ocl::KernelSource_lightstrategy_funcs <<
			slg::ocl::KernelSource_light_funcs <<
			slg::ocl::KernelSource_filter_funcs <<
			slg::ocl::KernelSource_sampleresult_funcs <<
			slg::ocl::KernelSource_filmdenoiser_funcs <<
			slg::ocl::KernelSource_film_funcs <<
			slg::ocl::KernelSource_varianceclamping_funcs <<
			slg::ocl::KernelSource_sampler_random_funcs <<
			slg::ocl::KernelSource_sampler_sobol_funcs <<
			slg::ocl::KernelSource_sampler_metropolis_funcs <<
			slg::ocl::KernelSource_sampler_tilepath_funcs <<
			slg::ocl::KernelSource_sampler_funcs <<
			slg::ocl::KernelSource_bsdf_funcs <<
			slg::ocl::KernelSource_scene_funcs <<
			slg::ocl::KernelSource_pgic_funcs <<
			// PathOCL Funcs
			slg::ocl::KernelSource_pathoclbase_funcs <<
			slg::ocl::KernelSource_pathoclbase_kernels_micro;

	return ssKernel.str();
}

void PathOCLBaseOCLRenderThread::InitKernels() {
	//--------------------------------------------------------------------------
	// Compile kernels
	//--------------------------------------------------------------------------

	const double tStart = WallClockTime();

	// A safety check
	switch (intersectionDevice->GetAccelerator()->GetType()) {
		case ACCEL_BVH:
			break;
		case ACCEL_MBVH:
			break;
		case ACCEL_EMBREE:
		throw runtime_error("EMBREE accelerator is not supported in PathOCLBaseRenderThread::InitKernels()");
		case ACCEL_OPTIX:
			break;
		default:
			throw runtime_error("Unknown accelerator in PathOCLBaseRenderThread::InitKernels()");
	}

	vector<string> kernelsParameters;
	GetKernelParamters(kernelsParameters, intersectionDevice,
			RenderEngine::RenderEngineType2String(renderEngine->GetType()),
			MachineEpsilon::GetMin(), MachineEpsilon::GetMax());

	if (renderEngine->IsCyclesAdaptiveGPUEnabled())
		kernelsParameters.push_back("-D SLG_ADAPTIVE_CYCLES=1");

	const string kernelSource = GetKernelSources();

	if (renderEngine->writeKernelsToFile) {
		// Some debug code to write the OpenCL kernel source to a file
		const string kernelFileName = "kernel_source_device_" + ToString(threadIndex) + ".cl";
		ofstream kernelFile(kernelFileName.c_str());
		string kernelDefs = oclKernelPersistentCache::ToOptsString(kernelsParameters);
		boost::replace_all(kernelDefs, "-D", "\n#define");
		boost::replace_all(kernelDefs, "=", " ");
		kernelFile << kernelDefs << endl << endl << kernelSource << endl;
		kernelFile.close();
	}

	if ((renderEngine->additionalOpenCLKernelOptions.size() > 0) &&
			(intersectionDevice->GetDeviceDesc()->GetType() & DEVICE_TYPE_OPENCL_ALL))
		kernelsParameters.insert(kernelsParameters.end(), renderEngine->additionalOpenCLKernelOptions.begin(), renderEngine->additionalOpenCLKernelOptions.end());
	if ((renderEngine->additionalCUDAKernelOptions.size() > 0) &&
			(intersectionDevice->GetDeviceDesc()->GetType() & DEVICE_TYPE_CUDA_ALL))
		kernelsParameters.insert(kernelsParameters.end(), renderEngine->additionalCUDAKernelOptions.begin(), renderEngine->additionalCUDAKernelOptions.end());

	// Build the kernel source/parameters hash
	// The path sort buffer has a fixed size (SLG_SORT_MAX): include the sort limit
	// in the hash so a task count change across it (RTPATHOCL film resize) runs
	// the check below again
	const string newKernelSrcHash = oclKernelPersistentCache::HashString(oclKernelPersistentCache::ToOptsString(kernelsParameters))
			+ "-" +
			oclKernelPersistentCache::HashString(kernelSource) +
			((renderEngine->taskCount > 4194304u) ? "-nosort" : "");
	if (newKernelSrcHash == kernelSrcHash) {
		// There is no need to re-compile the kernel
		return;
	} else
		kernelSrcHash = newKernelSrcHash;

	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Compiling kernels ");

	HardwareDeviceProgram *program = nullptr;
	intersectionDevice->CompileProgram(&program, kernelsParameters, kernelSource, "PathOCL kernel");

	// Film clear kernel
	CompileKernel(intersectionDevice, program, &filmClearKernel, &filmClearWorkGroupSize, "Film_Clear");

	if (renderEngine->IsCyclesAdaptiveGPUEnabled()) {
		CompileKernel(intersectionDevice, program, &adaptiveClearKernel, &adaptiveClearWorkGroupSize, "Adaptive_Clear");
		// G3: convergence check on the device
		CompileKernel(intersectionDevice, program, &adaptiveExposureKernel, &adaptiveExposureWorkGroupSize, "Adaptive_ExposureSum");
		CompileKernel(intersectionDevice, program, &adaptiveConvergenceKernel, &adaptiveConvergenceWorkGroupSize, "Adaptive_ConvergenceCheck");
		CompileKernel(intersectionDevice, program, &adaptiveResetAllKernel, &adaptiveResetAllWorkGroupSize, "Adaptive_ResetAll");
		CompileKernel(intersectionDevice, program, &adaptiveFilterKernel, &adaptiveFilterWorkGroupSize, "Adaptive_Filter");
		CompileKernel(intersectionDevice, program, &adaptiveCompactKernel, &adaptiveCompactWorkGroupSize, "Adaptive_Compact");
		CompileKernel(intersectionDevice, program, &adaptiveWakeDoneKernel, &adaptiveWakeDoneWorkGroupSize, "Adaptive_WakeDoneTasks");
	} else {
		delete adaptiveClearKernel;
		adaptiveClearKernel = nullptr;
		delete adaptiveExposureKernel;
		adaptiveExposureKernel = nullptr;
		delete adaptiveConvergenceKernel;
		adaptiveConvergenceKernel = nullptr;
		delete adaptiveResetAllKernel;
		adaptiveResetAllKernel = nullptr;
		delete adaptiveFilterKernel;
		adaptiveFilterKernel = nullptr;
		delete adaptiveCompactKernel;
		adaptiveCompactKernel = nullptr;
		delete adaptiveWakeDoneKernel;
		adaptiveWakeDoneKernel = nullptr;
	}

	// Init kernel

	CompileKernel(intersectionDevice, program, &initSeedKernel, &initWorkGroupSize, "InitSeed");
	CompileKernel(intersectionDevice, program, &initKernel, &initWorkGroupSize, "Init");

	// AdvancePaths kernel (Micro-Kernels)

	size_t workGroupSize;
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_RT_NEXT_VERTEX, &advancePathsWorkGroupSize,
			"AdvancePaths_MK_RT_NEXT_VERTEX");
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_HIT_NOTHING, &workGroupSize,
			"AdvancePaths_MK_HIT_NOTHING");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_HIT_OBJECT, &workGroupSize,
			"AdvancePaths_MK_HIT_OBJECT");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_RT_DL, &workGroupSize,
			"AdvancePaths_MK_RT_DL");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_DL_ILLUMINATE, &workGroupSize,
			"AdvancePaths_MK_DL_ILLUMINATE");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_DL_SAMPLE_BSDF, &workGroupSize,
			"AdvancePaths_MK_DL_SAMPLE_BSDF");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY, &workGroupSize,
			"AdvancePaths_MK_GENERATE_NEXT_VERTEX_RAY");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_SPLAT_SAMPLE, &workGroupSize,
			"AdvancePaths_MK_SPLAT_SAMPLE");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_NEXT_SAMPLE, &workGroupSize,
			"AdvancePaths_MK_NEXT_SAMPLE");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	CompileKernel(intersectionDevice, program, &advancePathsKernel_MK_GENERATE_CAMERA_RAY, &workGroupSize,
			"AdvancePaths_MK_GENERATE_CAMERA_RAY");
	advancePathsWorkGroupSize = Min(advancePathsWorkGroupSize, workGroupSize);
	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] AdvancePaths_MK_* workgroup size: " << advancePathsWorkGroupSize);

	// Test option LUXCORE_SORT (CUDA only, performance measurements): the kernels
	// exist only when the program was compiled with -DSLG_SORT_MODE
	if (std::getenv("LUXCORE_SORT") && (intersectionDevice->GetDeviceDesc()->GetType() & DEVICE_TYPE_CUDA_ALL)) {
		if (renderEngine->GetType() != PATHOCL) {
			// TILEPATHOCL and RTPATHOCL never call SortAutoUpdate() and RTPATHOCL changes
			// the task count with the film size: keep them on the unsorted path
			SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort disabled: only PATHOCL is supported");
		} else if (renderEngine->taskCount > 4194304u) {
			SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort disabled: task count above 4194304");
		} else {
			static const char *sortNames[6] = { "GENERATE_NEXT_VERTEX_RAY", "RT_NEXT_VERTEX",
				"DL_SAMPLE_BSDF", "RT_DL", "DL_ILLUMINATE", "HIT_OBJECT" };
			// All sort kernels are always taken from the program, so the mask can change at run
			// time (EnqueueSortBefore/After check the mask bit) without a new compilation
			const std::string sortEnv = std::getenv("LUXCORE_SORT");
			sortTraceLimit = std::getenv("LUXCORE_SORT_TRACE") ? std::atof(std::getenv("LUXCORE_SORT_TRACE")) : 0.0;
			if (sortEnv == "auto")
				SortAutoInit(std::getenv("LUXCORE_SORT_CANDIDATES") ? std::getenv("LUXCORE_SORT_CANDIDATES") : "0,53,63,52,49,37,21");
			else {
				sortAuto = false;
				sortMask = (u_int)std::strtoul(sortEnv.c_str(), nullptr, 10) & 63u;
			}
			for (u_int i = 0; i < 6; ++i) {
				CompileKernel(intersectionDevice, program, &sortKernel_HIST[i], &workGroupSize,
						std::string("AdvancePaths_SORT_HIST_") + sortNames[i]);
				CompileKernel(intersectionDevice, program, &sortKernel_SCATTER[i], &workGroupSize,
						std::string("AdvancePaths_SORT_SCATTER_") + sortNames[i]);
			}
			CompileKernel(intersectionDevice, program, &sortKernel_SCAN, &workGroupSize, "AdvancePaths_SORT_SCAN");
			CompileKernel(intersectionDevice, program, &sortKernel_OFF, &workGroupSize, "AdvancePaths_SORT_OFF");
			if (sortAuto) {
				// SortAutoInit() already logged the candidates
			} else if (sortMask) {
				SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort kernels enabled, mask " << sortMask);
			} else {
				SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort kernels compiled, mask 0 (no sorting)");
			}
		}
	}

	const double tEnd = WallClockTime();
	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Kernels compilation time: " << int((tEnd - tStart) * 1000.0) << "ms");

	delete program;
}

void PathOCLBaseOCLRenderThread::SetInitKernelArgs(const u_int filmIndex) {
	// initSeedKernel kernel
	u_int argIndex = 0;
	intersectionDevice->SetKernelArg(initSeedKernel, argIndex++, tasksBuff);
	intersectionDevice->SetKernelArg(initSeedKernel, argIndex++, renderEngine->seedBase + threadIndex * renderEngine->taskCount);

	// initKernel kernel
	argIndex = 0;
	intersectionDevice->SetKernelArg(initKernel, argIndex++, taskConfigBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, tasksBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, tasksDirectLightBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, tasksStateBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, taskStatsBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, samplerSharedDataBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, samplesBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, sampleDataBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, sampleResultsBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, eyePathInfosBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, pixelFilterBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, raysBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, cameraBuff);
	intersectionDevice->SetKernelArg(initKernel, argIndex++, cameraBokehDistributionBuff);

	// Film parameters
	argIndex = threadFilms[filmIndex]->SetFilmKernelArgs(intersectionDevice, initKernel, argIndex);

	if (renderEngine->IsCyclesAdaptiveGPUEnabled()) {
		intersectionDevice->SetKernelArg(initKernel, argIndex++, adaptiveActivePixelsBuff);
		intersectionDevice->SetKernelArg(initKernel, argIndex++, adaptiveStateBuff);
		intersectionDevice->SetKernelArg(initKernel, argIndex++, adaptiveAuxBuff);
		intersectionDevice->SetKernelArg(initKernel, argIndex++, adaptiveClassACountBuff);
	}

	initKernelArgsCount = argIndex;
}

void PathOCLBaseOCLRenderThread::SetAdvancePathsKernelArgs(HardwareDeviceKernel *advancePathsKernel, const u_int filmIndex) {
	CompiledScene *cscene = renderEngine->compiledScene;

	u_int argIndex = 0;
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, taskConfigBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, tasksBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, tasksDirectLightBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, tasksStateBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, taskStatsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pixelFilterBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, samplerSharedDataBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, samplesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, sampleDataBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, sampleResultsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, eyePathInfosBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, directLightVolInfosBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, raysBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, hitsBuff);

	// Film parameters
	argIndex = threadFilms[filmIndex]->SetFilmKernelArgs(intersectionDevice, advancePathsKernel, argIndex);

	// Scene parameters
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->worldBSphere.center.x);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->worldBSphere.center.y);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->worldBSphere.center.z);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->worldBSphere.rad);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, materialsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, materialEvalOpsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, materialEvalStackBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->maxMaterialEvalStackSize);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, texturesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, textureEvalOpsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, textureEvalStackBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->maxTextureEvalStackSize);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, scnObjsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, meshDescsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, vertsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, normalsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, triNormalsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, uvsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, colsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, alphasBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, vertexAOVBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, triAOVBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, trianglesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, interpolatedTransformsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cameraBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cameraBokehDistributionBuff);
	// Lights
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, lightsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, envLightIndicesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, (u_int)cscene->envLightIndices.size());
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, lightIndexOffsetByMeshIndexBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, lightIndexByTriIndexBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, envLightDistributionsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, lightsDistributionBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, infiniteLightSourcesDistributionBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, dlscAllEntriesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, dlscDistributionsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, dlscBVHNodesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->dlscRadius2);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->dlscNormalCosAngle);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, elvcAllEntriesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, elvcDistributionsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, elvcTileDistributionOffsetsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, elvcBVHNodesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->elvcRadius2);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->elvcNormalCosAngle);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->elvcTilesXCount);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->elvcTilesYCount);

	// Images
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, imageMapDescsBuff);
	for (u_int i = 0; i < 8; ++i) {
		if (i < imageMapsBuff.size())
			intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, imageMapsBuff[i]);
		else
			intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, nullptr);
	}

	// PhotonGI cache
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pgicRadiancePhotonsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, cscene->pgicLightGroupCounts);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pgicRadiancePhotonsValuesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pgicRadiancePhotonsBVHNodesBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pgicCausticPhotonsBuff);
	intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, pgicCausticPhotonsBVHNodesBuff);

	// Cycles-style adaptive sampling buffers (only present when compiled with -D SLG_ADAPTIVE_CYCLES=1)
	if (renderEngine->IsCyclesAdaptiveGPUEnabled()) {
		intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, adaptiveActivePixelsBuff);
		intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, adaptiveStateBuff);
		intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, adaptiveAuxBuff);
		intersectionDevice->SetKernelArg(advancePathsKernel, argIndex++, adaptiveClassACountBuff);
	}
}

void PathOCLBaseOCLRenderThread::SetAllAdvancePathsKernelArgs(const u_int filmIndex) {
	if (advancePathsKernel_MK_RT_NEXT_VERTEX)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_RT_NEXT_VERTEX, filmIndex);
	if (advancePathsKernel_MK_HIT_NOTHING)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_HIT_NOTHING, filmIndex);
	if (advancePathsKernel_MK_HIT_OBJECT)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_HIT_OBJECT, filmIndex);
	if (advancePathsKernel_MK_RT_DL)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_RT_DL, filmIndex);
	if (advancePathsKernel_MK_DL_ILLUMINATE)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_DL_ILLUMINATE, filmIndex);
	if (advancePathsKernel_MK_DL_SAMPLE_BSDF)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_DL_SAMPLE_BSDF, filmIndex);
	if (advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY, filmIndex);
	if (advancePathsKernel_MK_SPLAT_SAMPLE)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_SPLAT_SAMPLE, filmIndex);
	if (advancePathsKernel_MK_NEXT_SAMPLE)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_NEXT_SAMPLE, filmIndex);
	if (advancePathsKernel_MK_GENERATE_CAMERA_RAY)
		SetAdvancePathsKernelArgs(advancePathsKernel_MK_GENERATE_CAMERA_RAY, filmIndex);
	for (u_int i = 0; i < 6; ++i) {
		if (sortKernel_HIST[i]) {
			SetAdvancePathsKernelArgs(sortKernel_HIST[i], filmIndex);
			SetAdvancePathsKernelArgs(sortKernel_SCATTER[i], filmIndex);
		}
	}
	if (sortKernel_SCAN) {
		SetAdvancePathsKernelArgs(sortKernel_SCAN, filmIndex);
		SetAdvancePathsKernelArgs(sortKernel_OFF, filmIndex);
	}
}

void PathOCLBaseOCLRenderThread::SetKernelArgs() {
	// Set OpenCL kernel arguments

	// OpenCL kernel setArg() is the only non thread safe function in OpenCL 1.1 so
	// I need to use a mutex here

	std::unique_lock<std::mutex> lock(renderEngine->setKernelArgsMutex);

	//--------------------------------------------------------------------------
	// advancePathsKernels
	//--------------------------------------------------------------------------

	SetAllAdvancePathsKernelArgs(0);

	//--------------------------------------------------------------------------
	// initKernel
	//--------------------------------------------------------------------------

	SetInitKernelArgs(0);

	if (renderEngine->IsCyclesAdaptiveGPUEnabled() && adaptiveClearKernel) {
		u_int clearArgIndex = 0;
		intersectionDevice->SetKernelArg(adaptiveClearKernel, clearArgIndex++, adaptiveSubRegionPixelCount);
		intersectionDevice->SetKernelArg(adaptiveClearKernel, clearArgIndex++, adaptiveStateBuff);
		intersectionDevice->SetKernelArg(adaptiveClearKernel, clearArgIndex++, adaptiveAuxBuff);
		intersectionDevice->SetKernelArg(adaptiveClearKernel, clearArgIndex++, adaptiveClassACountBuff);
		intersectionDevice->SetKernelArg(adaptiveClearKernel, clearArgIndex++, adaptiveCappedBuff);
	}
}

//------------------------------------------------------------------------------
// GPU step G3: convergence check, filter and compaction on the device. Called by
// the render thread after FinishQueue() (kernels idle); all arguments are set
// here because the pass parameters change at every call.
//------------------------------------------------------------------------------

u_int PathOCLBaseOCLRenderThread::AdaptiveG3Range(const size_t wgSize) const {
	return RoundUp<u_int>(adaptiveSubRegionPixelCount, Max<u_int>(1u, static_cast<u_int>(wgSize)));
}

u_int PathOCLBaseOCLRenderThread::AdaptiveG3SetFilmArgs(HardwareDeviceKernel *kernel, u_int argIndex) {
	const Film &film = threadFilms[0]->GetFilm();
	const u_int *subRegion = film.GetSubRegion();
	intersectionDevice->SetKernelArg(kernel, argIndex++, adaptiveSubRegionWidth);
	intersectionDevice->SetKernelArg(kernel, argIndex++, adaptiveSubRegionHeight);
	intersectionDevice->SetKernelArg(kernel, argIndex++, film.GetWidth());
	intersectionDevice->SetKernelArg(kernel, argIndex++, subRegion[0]);
	intersectionDevice->SetKernelArg(kernel, argIndex++, subRegion[2]);
	const std::vector<HardwareDeviceBuffer *> &groups = threadFilms[0]->channel_RADIANCE_PER_PIXEL_NORMALIZEDs_Buff;
	for (u_int i = 0; i < 8u; ++i) {
		if (i < groups.size())
			intersectionDevice->SetKernelArg(kernel, argIndex++, groups[i]);
		else
			intersectionDevice->SetKernelArg(kernel, argIndex++, nullptr);
	}
	return argIndex;
}

void PathOCLBaseOCLRenderThread::AdaptiveG3ClearCounters() {
	static const u_int zero[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
	intersectionDevice->EnqueueWriteBuffer(adaptiveCountersBuff, CL_TRUE, sizeof(u_int) * 8u, zero);
}

bool PathOCLBaseOCLRenderThread::AdaptiveG3AvgY(float &avgY) {
	AdaptiveG3ClearCounters();

	u_int argIndex = AdaptiveG3SetFilmArgs(adaptiveExposureKernel, 0);
	intersectionDevice->SetKernelArg(adaptiveExposureKernel, argIndex++, adaptiveCountersBuff);
	intersectionDevice->EnqueueKernel(adaptiveExposureKernel,
			HardwareDeviceRange(AdaptiveG3Range(adaptiveExposureWorkGroupSize)),
			HardwareDeviceRange(Max<size_t>(1, adaptiveExposureWorkGroupSize)));

	u_int counters[8];
	intersectionDevice->EnqueueReadBuffer(adaptiveCountersBuff, CL_TRUE, sizeof(u_int) * 8u, counters);
	float sumY;
	memcpy(&sumY, &counters[6], sizeof(float));
	const u_int validCount = counters[5];

	avgY = (validCount > 0u) ? (sumY / static_cast<float>(validCount)) : 0.f;
	return (validCount > 0u);
}

void PathOCLBaseOCLRenderThread::AdaptiveG3Pass(const float effectiveThreshold, const bool resetConverged,
		const u_int sampleCap, const u_int maxSamples, const float exposureScale,
		const u_int minSamples, u_int counters[4]) {
	AdaptiveG3ClearCounters();

	u_int argIndex = AdaptiveG3SetFilmArgs(adaptiveConvergenceKernel, 0);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, adaptiveAuxBuff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, adaptiveClassACountBuff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, adaptiveCappedBuff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, adaptiveMaskBuff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, adaptiveCountersBuff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++,
			adaptiveGpuGateActive ? samplerSharedDataBuff : nullptr);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, threadFilms[0]->channel_NOISE_Buff);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, effectiveThreshold);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, exposureScale);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, minSamples);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, sampleCap);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, maxSamples);
	intersectionDevice->SetKernelArg(adaptiveConvergenceKernel, argIndex++, resetConverged ? 1u : 0u);
	intersectionDevice->EnqueueKernel(adaptiveConvergenceKernel,
			HardwareDeviceRange(AdaptiveG3Range(adaptiveConvergenceWorkGroupSize)),
			HardwareDeviceRange(Max<size_t>(1, adaptiveConvergenceWorkGroupSize)));

	u_int all[8];
	intersectionDevice->EnqueueReadBuffer(adaptiveCountersBuff, CL_TRUE, sizeof(u_int) * 8u, all);
	for (u_int i = 0; i < 4u; ++i)
		counters[i] = all[i];
}

u_int PathOCLBaseOCLRenderThread::AdaptiveG3ResetAll() {
	AdaptiveG3ClearCounters();

	u_int argIndex = 0;
	intersectionDevice->SetKernelArg(adaptiveResetAllKernel, argIndex++, adaptiveSubRegionPixelCount);
	intersectionDevice->SetKernelArg(adaptiveResetAllKernel, argIndex++, adaptiveAuxBuff);
	intersectionDevice->SetKernelArg(adaptiveResetAllKernel, argIndex++, adaptiveCappedBuff);
	intersectionDevice->SetKernelArg(adaptiveResetAllKernel, argIndex++, adaptiveMaskBuff);
	intersectionDevice->SetKernelArg(adaptiveResetAllKernel, argIndex++, adaptiveCountersBuff);
	intersectionDevice->EnqueueKernel(adaptiveResetAllKernel,
			HardwareDeviceRange(AdaptiveG3Range(adaptiveResetAllWorkGroupSize)),
			HardwareDeviceRange(Max<size_t>(1, adaptiveResetAllWorkGroupSize)));

	u_int all[8];
	intersectionDevice->EnqueueReadBuffer(adaptiveCountersBuff, CL_TRUE, sizeof(u_int) * 8u, all);
	return all[0];
}

u_int PathOCLBaseOCLRenderThread::AdaptiveG3FilterAndCompact(const bool filter) {
	AdaptiveG3ClearCounters();

	HardwareDeviceBuffer *finalMask = adaptiveMaskBuff;
	if (filter) {
		u_int argIndex = 0;
		intersectionDevice->SetKernelArg(adaptiveFilterKernel, argIndex++, adaptiveSubRegionWidth);
		intersectionDevice->SetKernelArg(adaptiveFilterKernel, argIndex++, adaptiveSubRegionHeight);
		intersectionDevice->SetKernelArg(adaptiveFilterKernel, argIndex++, adaptiveCappedBuff);
		intersectionDevice->SetKernelArg(adaptiveFilterKernel, argIndex++, adaptiveMaskBuff);
		intersectionDevice->SetKernelArg(adaptiveFilterKernel, argIndex++, adaptiveMask2Buff);
		intersectionDevice->EnqueueKernel(adaptiveFilterKernel,
				HardwareDeviceRange(AdaptiveG3Range(adaptiveFilterWorkGroupSize)),
				HardwareDeviceRange(Max<size_t>(1, adaptiveFilterWorkGroupSize)));
		finalMask = adaptiveMask2Buff;
	}

	const Film &film = threadFilms[0]->GetFilm();
	const u_int *subRegion = film.GetSubRegion();
	u_int argIndex = 0;
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveSubRegionPixelCount);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveSubRegionWidth);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, film.GetWidth());
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, subRegion[0]);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, subRegion[2]);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveMortonOrderBuff);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, finalMask);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveAuxBuff);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveCountersBuff);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++, adaptiveActivePixelsBuff);
	intersectionDevice->SetKernelArg(adaptiveCompactKernel, argIndex++,
			filter ? threadFilms[0]->channel_NOISE_Buff : nullptr);
	intersectionDevice->EnqueueKernel(adaptiveCompactKernel,
			HardwareDeviceRange(AdaptiveG3Range(adaptiveCompactWorkGroupSize)),
			HardwareDeviceRange(Max<size_t>(1, adaptiveCompactWorkGroupSize)));

	u_int all[8];
	intersectionDevice->EnqueueReadBuffer(adaptiveCountersBuff, CL_TRUE, sizeof(u_int) * 8u, all);
	return all[4];
}

void PathOCLBaseOCLRenderThread::AdaptiveG3WakeDoneTasks() {
	if (!adaptiveWakeDoneKernel)
		return;

	const u_int taskCount = renderEngine->taskCount;
	const u_int wgSize = Max<u_int>(1u, static_cast<u_int>(adaptiveWakeDoneWorkGroupSize));
	u_int argIndex = 0;
	intersectionDevice->SetKernelArg(adaptiveWakeDoneKernel, argIndex++, taskCount);
	intersectionDevice->SetKernelArg(adaptiveWakeDoneKernel, argIndex++, tasksStateBuff);
	intersectionDevice->EnqueueKernel(adaptiveWakeDoneKernel,
			HardwareDeviceRange(RoundUp<u_int>(taskCount, wgSize)),
			HardwareDeviceRange(wgSize));
}

// LUXCORE_SORT=auto: parse the candidate list ("0,53,63") and the optional timing settings
void PathOCLBaseOCLRenderThread::SortAutoInit(const std::string &cfg) {
	sortAutoCandidates.clear();
	if (cfg == "all") {
		// Every combination of the 6 sort points (0 = no sorting)
		for (u_int m = 0; m < 64; ++m)
			sortAutoCandidates.push_back(m);
	} else {
		std::istringstream ss(cfg);
		std::string item;
		while (std::getline(ss, item, ','))
			if (!item.empty())
				sortAutoCandidates.push_back((u_int)std::strtoul(item.c_str(), nullptr, 10) & 63u);
	}
	if (sortAutoCandidates.empty())
		sortAutoCandidates.push_back(0u);

	if (const char *s = std::getenv("LUXCORE_SORT_AUTO_WARMUP")) sortAutoWarmup = std::atof(s);
	if (const char *s = std::getenv("LUXCORE_SORT_AUTO_WARMUP_ITERS")) sortAutoWarmupIters = (u_int)std::atoi(s);
	if (const char *s = std::getenv("LUXCORE_SORT_AUTO_SLICE")) sortAutoSlice = std::atof(s);
	if (const char *s = std::getenv("LUXCORE_SORT_AUTO_ROUNDS")) sortAutoRounds = Max<u_int>(1u, (u_int)std::atoi(s));

	sortAutoTime.assign(sortAutoCandidates.size(), 0.0);
	sortAutoIters.assign(sortAutoCandidates.size(), 0u);
	sortAutoRoundTime.assign(sortAutoCandidates.size(), 0.0);
	sortAutoRoundIters.assign(sortAutoCandidates.size(), 0u);
	sortAutoIndex = 0;
	sortAutoRound = 0;
	sortAutoWarmupDone = 0.0;
	sortAutoWarmupItersDone = 0;
	sortAutoSliceDone = 0.0;
	sortAuto = (sortAutoCandidates.size() > 1);
	sortMask = sortAutoCandidates[0];

	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: " << sortAutoCandidates.size() <<
			" candidates (" << cfg << "), warmup " << sortAutoWarmup << " s and " << sortAutoWarmupIters << " iterations, slice " << sortAutoSlice <<
			" s, rounds " << sortAutoRounds);
}

// Candidate timed at the current position: odd rounds go in reverse order, so no mask always
// sits at the same place in the sequence
u_int PathOCLBaseOCLRenderThread::SortAutoCandidate() const {
	return (sortAutoRound % 2 == 0) ? sortAutoIndex : (u_int)sortAutoCandidates.size() - 1 - sortAutoIndex;
}

// Called after each batch of iterations (kernel time measured with FinishQueue, so the whole
// batch ran with one mask). Warmup first, then each candidate for one slice, round robin.
// LUXCORE_SORT_TRACE also works with a fixed mask.
void PathOCLBaseOCLRenderThread::SortAutoUpdate(const double kernelTime, const u_int iterations) {
	if (sortTraceTime < sortTraceLimit) {
		sortTraceTime += kernelTime;
		sortTraceIters += iterations;
		std::cerr << "[PathOCLBaseRenderThread::" << threadIndex << "] Path sort trace: iteration " << sortTraceIters <<
				" t " << std::fixed << std::setprecision(3) << sortTraceTime << " s mask " << sortMask <<
				" batch " << iterations << " ms/iteration " << kernelTime * 1000.0 / Max<u_int>(iterations, 1u) << std::endl;
	}

	if (!sortAuto)
		return;

	if ((sortAutoWarmupDone < sortAutoWarmup) || (sortAutoWarmupItersDone < sortAutoWarmupIters)) {
		sortAutoWarmupDone += kernelTime;
		sortAutoWarmupItersDone += iterations;
		return;
	}

	const u_int c = SortAutoCandidate();
	sortAutoTime[c] += kernelTime;
	sortAutoIters[c] += iterations;
	sortAutoRoundTime[c] += kernelTime;
	sortAutoRoundIters[c] += iterations;
	sortAutoSliceDone += kernelTime;
	if (sortAutoSliceDone < sortAutoSlice)
		return;
	sortAutoSliceDone = 0.0;

	if (++sortAutoIndex >= sortAutoCandidates.size()) {
		// One line per round on stderr, to see how much the timing of one mask varies
		std::ostringstream r;
		for (u_int i = 0; i < sortAutoCandidates.size(); ++i)
			r << " " << sortAutoCandidates[i] << "=" << std::fixed << std::setprecision(3) <<
					sortAutoRoundTime[i] * 1000.0 / Max<u_int>(sortAutoRoundIters[i], 1u) << "ms/" << sortAutoRoundIters[i];
		std::cerr << "[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: round " << sortAutoRound <<
				" ms/iteration/iterations" << r.str() << std::endl;
		sortAutoRoundTime.assign(sortAutoCandidates.size(), 0.0);
		sortAutoRoundIters.assign(sortAutoCandidates.size(), 0u);

		sortAutoIndex = 0;
		++sortAutoRound;
	}
	if (sortAutoRound < sortAutoRounds) {
		sortMask = sortAutoCandidates[SortAutoCandidate()];
		return;
	}

	// Done: keep the mask with the lowest time per iteration
	u_int best = 0;
	std::ostringstream res;
	for (u_int i = 0; i < sortAutoCandidates.size(); ++i) {
		const double t = sortAutoTime[i] * 1000.0 / Max<u_int>(sortAutoIters[i], 1u);
		res << " " << sortAutoCandidates[i] << "=" << std::fixed << std::setprecision(3) << t << "ms";
		if (t < sortAutoTime[best] * 1000.0 / Max<u_int>(sortAutoIters[best], 1u))
			best = i;
	}
	sortMask = sortAutoCandidates[best];
	sortAuto = false;
	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: ms/iteration" << res.str());
	SLG_LOG("[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: chosen mask " << sortMask);
	// Log messages from the render thread do not always reach the host application: print them too
	std::cerr << "[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: ms/iteration" << res.str() << std::endl;
	std::cerr << "[PathOCLBaseRenderThread::" << threadIndex << "] Path sort auto: chosen mask " << sortMask << std::endl;
}

// Test option LUXCORE_SORT (CUDA only, performance measurements)
void PathOCLBaseOCLRenderThread::EnqueueSortBefore(const u_int index) {
	if (!(sortMask & (1u << index)) || !sortKernel_HIST[index])
		return;
	const u_int taskCount = renderEngine->taskCount;
	intersectionDevice->EnqueueKernel(sortKernel_HIST[index],
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	intersectionDevice->EnqueueKernel(sortKernel_SCAN,
			HardwareDeviceRange(advancePathsWorkGroupSize), HardwareDeviceRange(advancePathsWorkGroupSize));
	intersectionDevice->EnqueueKernel(sortKernel_SCATTER[index],
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
}

void PathOCLBaseOCLRenderThread::EnqueueSortAfter(const u_int index) {
	if (!(sortMask & (1u << index)) || !sortKernel_HIST[index])
		return;
	intersectionDevice->EnqueueKernel(sortKernel_OFF,
			HardwareDeviceRange(advancePathsWorkGroupSize), HardwareDeviceRange(advancePathsWorkGroupSize));
}

void PathOCLBaseOCLRenderThread::EnqueueAdvancePathsKernel() {
	const u_int taskCount = renderEngine->taskCount;

	// Micro kernels version
	EnqueueSortBefore(1);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_RT_NEXT_VERTEX,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(1);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_HIT_NOTHING,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortBefore(5);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_HIT_OBJECT,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(5);
	EnqueueSortBefore(3);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_RT_DL,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(3);
	EnqueueSortBefore(4);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_DL_ILLUMINATE,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(4);
	EnqueueSortBefore(2);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_DL_SAMPLE_BSDF,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(2);
	EnqueueSortBefore(0);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	EnqueueSortAfter(0);
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_SPLAT_SAMPLE,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_NEXT_SAMPLE,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
	intersectionDevice->EnqueueKernel(advancePathsKernel_MK_GENERATE_CAMERA_RAY,
			HardwareDeviceRange(taskCount), HardwareDeviceRange(advancePathsWorkGroupSize));
}

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
