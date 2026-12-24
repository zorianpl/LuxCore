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

#if !defined(LUXRAYS_DISABLE_CUDA)

#ifndef _LUXRAYS_OPTIXACCEL_H
#define	_LUXRAYS_OPTIXACCEL_H

#include <memory>
#include <vector>
#include "luxrays/luxrays.h"
#include "luxrays/core/accelerator.h"

namespace luxrays {

// Optional scene-owned byte maps, indexed by instance ID, not by base mesh.
// As with vertex data, the device copies the pixels when building the accelerator.
struct OptixOpacityData {
	struct Map {
		const void *pixels = nullptr;
		unsigned int width, height, channels, uvIndex;
		float uScale, vScale, uDelta, vDelta, gain;
		bool nearest;

		// 3D Gaussian splats (kind = 1): one hull of vertsPerSplat vertices per
		// splat, 12 floats per splat (center, 1 / scale, rotation w x y z, opacity,
		// unused), worldToObject as the first 3 rows of the matrix
		unsigned int kind = 0;
		unsigned int vertsPerSplat = 0;
		std::vector<float> splats;
		float worldToObject[12] = {};
	};
	std::vector<Map> maps;
};

class OptixAccel : public Accelerator {
public:
	OptixAccel(const Context &context, std::shared_ptr<const OptixOpacityData> opacity = {});
	virtual ~OptixAccel();

	virtual AcceleratorType GetType() const { return ACCEL_OPTIX; }

	virtual bool HasNativeSupport(const IntersectionDevice &device) const;
	virtual bool HasHWSupport(const IntersectionDevice &device) const;

	virtual HardwareIntersectionKernelUPtr NewHardwareIntersectionKernel(HardwareIntersectionDevice &device) const override;

	virtual void Init(const std::deque<const Mesh * > &meshes,
		const u_longlong totalVertexCount,
		const u_longlong totalTriangleCount);

	virtual bool Intersect(const Ray *ray, RayHit *hit) const;

	friend class OptixKernel;

private:
	const Context & ctx;
	std::shared_ptr<const OptixOpacityData> opacity;
	std::deque<const Mesh * > meshes;
	u_longlong totalVertexCount, totalTriangleCount;

	bool initialized;
};

}

#endif

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
