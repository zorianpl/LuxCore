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

#if !defined(LUXRAYS_DISABLE_CUDA)

#include <iostream>
#include <fstream>
#include <string.h>
#include <algorithm>
#include <sstream>

#include <boost/algorithm/string/replace.hpp>
#include <boost/algorithm/string/trim.hpp>

#include "luxrays/core/context.h"
#include "luxrays/luxrays.h"
#include "luxrays/utils/utils.h"
#include "luxrays/utils/config.h"
#include "luxrays/utils/cudacache.h"
#include "luxrays/utils/oclcache.h"

#include <optix_function_table_definition.h>

using namespace std;
using namespace luxrays;

// Test option: architecture forced while compiling CUBIN files for other GPUs
// (LUXCORE_CUDA_CUBIN_ARCHS), empty = the architecture of the current device
static string forcedCudaArchitecture;

static string GetCuda10Architecture() {
	if (!forcedCudaArchitecture.empty())
		return forcedCudaArchitecture;

	CUdevice device;
	int major, minor;
	CHECK_CUDA_ERROR(cuCtxGetDevice(&device));
	CHECK_CUDA_ERROR(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
	CHECK_CUDA_ERROR(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));

        // v2.10: as nvrtc has been updated, the below code should not still be necessary...
        // we keep it "just-in-case"
        //
	//if ((major >= 7) && (minor >= 5)) {
		//// NVIDIA driver doesn't include NVIDA RTC (Run Time Compiler) so we ship
		//// CUDA 10 NRTC with LuxCore however it supports only up to Turing architecture
		//// (Ampere 8.0 architecture is not supported). So I have to bound the required
		//// architecture in order to not get an error.

		//major = 7;
		//minor = 5;
	//}

	return to_string(major) + to_string(minor);
}

// Test option: LUXCORE_CUDA_CUBIN=1 compiles the render kernels with NVRTC directly
// to the device machine code (CUBIN, --gpu-architecture=sm_XX) instead of PTX. The
// kernel cache then stores ready machine code and the driver has no PTX JIT step
// at load time (it does not depend on the driver JIT cache either). Falls back to
// PTX if NVRTC can not do it (older NVRTC library or unknown architecture).
static bool UseCubin() {
	static const bool enabled = []() {
		const char *env = getenv("LUXCORE_CUDA_CUBIN");
		return env && (string(env) == "1");
	}();

	return enabled && nvrtcGetCUBINSize && nvrtcGetCUBIN;
}

// CUBIN cache file name: the same on every OS for the same kernel code, so ready
// CUBIN files can be copied to other machines. The OS define is not used by the
// kernels and the source line endings depend on the git checkout (CRLF on Windows).
static string GetCubinCacheName(const vector<string> &kernelsParameters, const string &kernelSource) {
	vector<string> params;
	for (auto const &p : kernelsParameters) {
		if ((p != "-D LUXRAYS_OS_WINDOWS") && (p != "-D LUXRAYS_OS_LINUX") && (p != "-D LUXRAYS_OS_APPLE"))
			params.push_back(p);
	}

	string source = kernelSource;
	source.erase(remove(source.begin(), source.end(), '\r'), source.end());

	return oclKernelPersistentCache::HashString(oclKernelPersistentCache::ToOptsString(params)) +
			"-" + oclKernelPersistentCache::HashString(source) +
			"_sm_" + GetCuda10Architecture() + ".cubin";
}

//------------------------------------------------------------------------------
// cudaKernelCache
//------------------------------------------------------------------------------

bool cudaKernelCache::ForcedCompilePTX(const vector<string> &kernelsParameters, const string &kernelSource,
		 const string &programName, char **ptx, size_t *ptxSize, string *error, const bool cubin) {
	if (error)
		*error = "";

	nvrtcProgram prog;
	CHECK_NVRTC_ERROR(nvrtcCreateProgram(&prog, kernelSource.c_str(), programName.c_str(), 0, nullptr, nullptr));
  
	vector<const char *> cudaOpts;
	cudaOpts.push_back("--device-as-default-execution-space");
	//cudaOpts.push_back("--disable-warnings");
       
        // Set target architecture, based on current device's capability
        // (real architecture sm_XX for CUBIN output, virtual compute_XX for PTX)
        string targetArch = (cubin ? "--gpu-architecture=sm_" : "--gpu-architecture=compute_") + GetCuda10Architecture();
        cudaOpts.push_back(targetArch.c_str());

	// To display warning numbers
	cudaOpts.push_back("-Xcudafe");
	cudaOpts.push_back("--display_error_number");
	
	// To suppress warning: warning #550-D: variable "xyz" was set but never used
	cudaOpts.push_back("-Xcudafe");
	cudaOpts.push_back("--diag_suppress=550");
	
	// To suppress warning: warning #1055-D: types cannot be declared in anonymous unions
	cudaOpts.push_back("-Xcudafe");
	cudaOpts.push_back("--diag_suppress=1055");

	// To suppress warning: warning #68-D: integer conversion resulted in a change of sign
	cudaOpts.push_back("-Xcudafe");
	cudaOpts.push_back("--diag_suppress=68");

	// Accelerate compilation
	//cudaOpts.push_back("--Ofast-compile=min"); # Only 12.9+
	cudaOpts.push_back("--split-compile=0");

	// Enable pre-compiled headers
	cudaOpts.push_back("--pch");

	// Enable debug info
	//cudaOpts.push_back("-G");
	// Enable only debug line info
	//cudaOpts.push_back("--generate-line-info");

	for	(auto const &p : kernelsParameters)
		cudaOpts.push_back(p.c_str());

	// For some debug
	//for (uint i = 0; i < cudaOpts.size(); ++i)
	//	cout << "Opt #" << i <<" : [" << cudaOpts[i] << "]\n";

	const nvrtcResult compilationResult = nvrtcCompileProgram(prog,
			cudaOpts.size(),
			(cudaOpts.size() > 0) ? &cudaOpts[0] : nullptr);

	size_t logSize;
	CHECK_NVRTC_ERROR(nvrtcGetProgramLogSize(prog, &logSize));
	auto log = std::make_unique<char[]>(logSize);
	CHECK_NVRTC_ERROR(nvrtcGetProgramLog(prog, log.get()));

	*error = string(log.get());

	if (compilationResult != NVRTC_SUCCESS)
		return false;

	if (cubin) {
		// Obtain the device machine code from the program
		CHECK_NVRTC_ERROR(nvrtcGetCUBINSize(prog, ptxSize));
		*ptx = new char[*ptxSize];
		CHECK_NVRTC_ERROR(nvrtcGetCUBIN(prog, *ptx));
	} else {
		// Obtain PTX from the program.
		CHECK_NVRTC_ERROR(nvrtcGetPTXSize(prog, ptxSize));
		*ptx = new char[*ptxSize];
		CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, *ptx));
	}

	CHECK_NVRTC_ERROR(nvrtcDestroyProgram(&prog));

	return true;
}

//------------------------------------------------------------------------------
// cudaKernelPersistentCache
//------------------------------------------------------------------------------

std::filesystem::path cudaKernelPersistentCache::GetCacheDir(const string &applicationName) {
	return luxrays::GetCacheDir() / "cuda_kernel_cache" / SanitizeFileName(applicationName);
}

cudaKernelPersistentCache::cudaKernelPersistentCache(const string &applicationName) {
	appName = applicationName;

	// Crate the cache directory
	std::filesystem::create_directories(GetCacheDir(appName));
}

cudaKernelPersistentCache::~cudaKernelPersistentCache() {
}

bool cudaKernelPersistentCache::CompilePTX(const vector<string> &kernelsParameters,
		const string &kernelSource, const string &programName,
		char **ptx, size_t *ptxSize, bool *cached, string *error, const bool cubin) {
	if (error)
		*error = "";

	// Check if the kernel is available in the cache

	const string kernelName = cubin ? GetCubinCacheName(kernelsParameters, kernelSource) :
			(oclKernelPersistentCache::HashString(oclKernelPersistentCache::ToOptsString(kernelsParameters))
			+ "-" +
			oclKernelPersistentCache::HashString(kernelSource) +
			"_compute_" + GetCuda10Architecture() + ".ptx");
	const std::filesystem::path dirPath = GetCacheDir(appName);
	const std::filesystem::path filePath = dirPath / kernelName;
	const string fileName = filePath.generic_string();

	*cached = false;
	if (!std::filesystem::exists(filePath)) {
		// It isn't available, compile the source

		// Create the file only if the binaries include something
		if (ForcedCompilePTX(kernelsParameters, kernelSource, programName, ptx, ptxSize, error, cubin)) {
			// Add the kernel to the cache
			std::filesystem::create_directories(dirPath);

			// The use of std::filesystem::path is required for UNICODE support: fileName
			// is supposed to be UTF-8 encoded.
			std::ofstream file(std::filesystem::path(fileName),
					std::ofstream::out |
					std::ofstream::binary |
					std::ofstream::trunc);

			// Write the binary hash
			const u_int hashBin = oclKernelPersistentCache::HashBin(*ptx, *ptxSize);
			file.write((char *)&hashBin, sizeof(int));

			file.write(*ptx, *ptxSize);
			// Check for errors
			char buf[512];
			if (file.fail()) {
				sprintf(buf, "Unable to write kernel file cache %s", fileName.c_str());
				throw runtime_error(buf);
			}

			file.close();

			return true;
		} else
			return false;
	} else {
		const size_t fileSize = std::filesystem::file_size(filePath);

		if (fileSize > 4) {
			*ptxSize = fileSize - 4;

			*ptx = new char[*ptxSize];

			// The use of std::filesystem::path is required for UNICODE support: fileName
			// is supposed to be UTF-8 encoded.
			std::ifstream file(std::filesystem::path(fileName),
					std::ifstream::in | std::ifstream::binary);

			// Read the binary hash
			u_int hashBin;
			file.read((char *)&hashBin, sizeof(int));

			file.read(*ptx, *ptxSize);
			// Check for errors
			char buf[512];
			if (file.fail()) {
				sprintf(buf, "Unable to read kernel file cache %s", fileName.c_str());
				throw runtime_error(buf);
			}

			file.close();

			// Check the binary hash
			if (hashBin != oclKernelPersistentCache::HashBin(*ptx, *ptxSize)) {
				// Something wrong in the file, remove the file and retry
				std::filesystem::remove(filePath);
				return CompilePTX(kernelsParameters, kernelSource, programName, ptx, ptxSize, cached, error, cubin);
			} else {
				*cached = true;

				return true;
			}
		} else {
			// Something wrong in the file, remove the file and retry
			std::filesystem::remove(filePath);
			return CompilePTX(kernelsParameters, kernelSource, programName, ptx, ptxSize, cached, error, cubin);
		}
	}
}

CUmodule cudaKernelPersistentCache::Compile(const vector<string> &kernelsParameters,
		const string &kernelSource, const string &programName,
		bool *cached, string *error) {
	char *ptx;
	size_t ptxSize;
	// CUBIN first (if enabled), PTX as fallback
	if ((UseCubin() && CompilePTX(kernelsParameters, kernelSource, programName, &ptx, &ptxSize, cached, error, true)) ||
			CompilePTX(kernelsParameters, kernelSource, programName, &ptx, &ptxSize, cached, error)) {
		CUmodule module;
		CHECK_CUDA_ERROR(cuModuleLoadDataEx(&module, ptx, 0, 0, 0));

		delete[] ptx;

		// Test option: LUXCORE_CUDA_CUBIN_ARCHS=75,89,120 also compiles and stores (without
		// loading) the CUBIN files of the listed architectures, to copy them to other machines
		const char *extraArchs = getenv("LUXCORE_CUDA_CUBIN_ARCHS");
		if (UseCubin() && extraArchs) {
			std::istringstream archStream(extraArchs);
			string arch;
			while (getline(archStream, arch, ',')) {
				boost::trim(arch);
				if (arch.empty() || (arch == GetCuda10Architecture()))
					continue;

				forcedCudaArchitecture = arch;
				char *otherBin = nullptr;
				size_t otherBinSize;
				bool otherCached;
				string otherError;
				const bool done = CompilePTX(kernelsParameters, kernelSource, programName,
						&otherBin, &otherBinSize, &otherCached, &otherError, true);
				forcedCudaArchitecture.clear();
				delete[] otherBin;
				cout << "[CUDA CUBIN] " << programName << " sm_" << arch << ": " <<
						(done ? (otherCached ? "already cached" : "compiled") : ("failed: " + otherError)) << endl;
			}
		}

		return module;
	} else
		return nullptr;
}

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
