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

#ifndef _SLG_GAUSSIANSPLATTEX_H
#define	_SLG_GAUSSIANSPLATTEX_H

#include "slg/textures/texture.h"

namespace slg {

//------------------------------------------------------------------------------
// Gaussian splat texture
//
// Evaluates the response of a 3D Gaussian splat (3DGS) along the current ray.
// Meant to be used as the transparency texture of a material applied to a
// proxy mesh (one closed, outward facing hull per splat, for instance an
// icosahedron enclosing the k-sigma ellipsoid). The pass-through test of the
// material then performs the stochastic alpha test of:
//
//   Xin Sun, Iliyan Georgiev, Yun Fei, Milos Hasan
//   "Stochastic ray tracing of transparent 3D Gaussians" (EGSR 2025)
//
// with the particle response evaluated at the maximum density point along the
// ray, as in:
//
//   Nicolas Moenne-Loccoz et al.
//   "3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes" (2024)
//
// This follows the approach of the Cycles implementation (Blender 5.3).
//
// Splat parameters are read (in object space) from 6 consecutive UV sets
// starting at uvIndex, constant over all vertices of a splat hull:
//   uvIndex + 0: (center.x, center.y)
//   uvIndex + 1: (center.z, opacity)
//   uvIndex + 2: (1 / scale.x, 1 / scale.y)
//   uvIndex + 3: (1 / scale.z, rotation.w)
//   uvIndex + 4: (rotation.x, rotation.y)
//   uvIndex + 5: (rotation.z, unused)
//
// Back faces of the hull return 0 (always pass through), so each splat is
// tested only once per ray.
//------------------------------------------------------------------------------

class GaussianSplatTexture : public Texture {
public:
	GaussianSplatTexture(const u_int index) : uvIndex(index) { }
	virtual ~GaussianSplatTexture() { }

	virtual TextureType GetType() const { return GAUSSIANSPLAT_TEX; }
	virtual float GetFloatValue(const HitPoint &hitPoint) const;
	virtual luxrays::Spectrum GetSpectrumValue(const HitPoint &hitPoint) const;
	virtual float Y() const { return .5f; }
	virtual float Filter() const { return .5f; }

	u_int GetUVIndex() const { return uvIndex; }

	// Set by the scene preprocessing when the OptiX any-hit program already
	// performs the stochastic test on the GPU (the CPU code path ignores it)
	void SetOptixAnyHit(const bool v) const { optixAnyHit = v; }
	bool IsOptixAnyHit() const { return optixAnyHit; }

	virtual luxrays::PropertiesUPtr ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const;

private:
	const u_int uvIndex;
	mutable bool optixAnyHit = false;
};

}

#endif	/* _SLG_GAUSSIANSPLATTEX_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
