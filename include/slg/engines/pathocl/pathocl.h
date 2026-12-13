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

#ifndef _SLG_PATHOCL_H
#define	_SLG_PATHOCL_H

#include <functional>
#if !defined(LUXRAYS_DISABLE_OPENCL)

#include <mutex>
#include <vector>
#include <memory>

#include "slg/engines/pathoclbase/pathoclbase.h"
#include "slg/film/noiseestimation/cyclesadaptive.h"

namespace slg {

class PathOCLRenderEngine;

//------------------------------------------------------------------------------
// Path Tracing OpenCL render threads
//------------------------------------------------------------------------------

class PathOCLOpenCLRenderThread : public PathOCLBaseOCLRenderThread {
public:
	PathOCLOpenCLRenderThread(const u_int index, luxrays::HardwareIntersectionDevice *device,
			PathOCLRenderEngine *re);
	virtual ~PathOCLOpenCLRenderThread();

	virtual void StartRenderThread();

	friend class PathOCLRenderEngine;

protected:
	virtual void GetThreadFilmSize(u_int *filmWidth, u_int *filmHeight, u_int *filmSubRegion);
	virtual void RenderThreadImpl(std::stop_token stop_token);

	// Test option LUXCORE_ADAPTIVE_MULTIGPU=1 (shared adaptive state for several GPUs)
	uint64_t MultiGPUTotal(const uint64_t mine);
	std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> MultiGPUCheck(
			CyclesAdaptiveSampling *cyclesAdaptive, const std::vector<const float *> &groups,
			const std::vector<float> &aux, const std::vector<u_int> &classA, u_int &myGen);
	bool MultiGPUFollow(u_int &myGen);
};

//------------------------------------------------------------------------------
// Path Tracing native render threads
//------------------------------------------------------------------------------

class PathOCLNativeRenderThread : public PathOCLBaseNativeRenderThread {
public:
	PathOCLNativeRenderThread(const u_int index, luxrays::NativeIntersectionDevice *device,
			PathOCLRenderEngine *re);
	virtual ~PathOCLNativeRenderThread();

	virtual void Start();

	FilmRef GetThreadFilm();
	FilmPtr GetThreadFilmPtr();

	friend class PathOCLRenderEngine;

protected:
	virtual void StartRenderThread();
	virtual void RenderThreadImpl(std::stop_token stop_token);

	// Only the first thread allocate a film. It is then used by all
	// other threads too.
	FilmUPtr threadFilm;
};

//------------------------------------------------------------------------------
// Path Tracing 100% OpenCL render engine
//------------------------------------------------------------------------------

class PathOCLRenderEngine : public PathOCLBaseRenderEngine {
public:
	PathOCLRenderEngine(RenderConfigRef cfg);
	virtual ~PathOCLRenderEngine();

	virtual RenderEngineType GetType() const { return GetObjectType(); }
	virtual std::string GetTag() const { return GetObjectTag(); }

	virtual RenderStateSPtr GetRenderState();

	//--------------------------------------------------------------------------
	// Static methods used by RenderEngineRegistry
	//--------------------------------------------------------------------------

	static RenderEngineType GetObjectType() { return PATHOCL; }
	static std::string GetObjectTag() { return "PATHOCL"; }
	static luxrays::PropertiesUPtr ToProperties(const luxrays::Properties &cfg);
	static RenderEngine *FromProperties(RenderConfigRef rcfg);

	friend class PathOCLOpenCLRenderThread;
	friend class PathOCLNativeRenderThread;

protected:
	static luxrays::PropertiesUPtr GetDefaultProps();

	virtual PathOCLBaseOCLRenderThread *CreateOCLThread(const u_int index,
			luxrays::HardwareIntersectionDevice *device);
	virtual PathOCLBaseNativeRenderThread *CreateNativeThread(const u_int index,
			luxrays::NativeIntersectionDevice *device);

	virtual void StartLockLess();
	virtual void StopLockLess();

	void MergeThreadFilms();
	virtual void UpdateFilmLockLess();
	virtual void UpdateCounters();
	void UpdateTaskCount();

	u_int GetTotalEyeSPP() const;

	FilmSampleSplatterUPtr lightSampleSplatter;
	std::shared_ptr<SamplerSharedData> eyeSamplerSharedData;

	bool hasStartFilm, allRenderingThreadsStarted;

	// Test option LUXCORE_ADAPTIVE_MULTIGPU=1: one Cycles-style adaptive state shared by
	// several GPUs (host check, G2). Every device leaves its last read-back here; the check
	// runs on the sum and all devices follow the same active pixel list.
	struct CyclesMultiGPU {
		std::mutex mtx;
		std::vector<std::vector<float> > aux;
		std::vector<std::vector<u_int> > classA;
		std::vector<std::vector<std::vector<float> > > groups;
		std::vector<uint64_t> totalSamples;
		std::vector<bool> hasData;
		std::shared_ptr<const CyclesAdaptiveSampling::ActivePixelList> active;
		u_int generation = 0;
	};
	CyclesMultiGPU cyclesMulti;
};

}

#endif

#endif	/* _SLG_PATHOCL_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
