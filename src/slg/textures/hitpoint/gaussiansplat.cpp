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

#include <cmath>

#include "slg/textures/hitpoint/gaussiansplat.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// Gaussian splat texture
//------------------------------------------------------------------------------

// Rotate v by the inverse (conjugate) of the unit quaternion (w, qv)
static inline Vector RotateInverse(const float w, const Vector &qv, const Vector &v) {
	const Vector u = -qv;
	const Vector t = 2.f * Cross(u, v);
	return v + w * t + Cross(u, t);
}

float GaussianSplatTexture::GetFloatValue(const HitPoint &hitPoint) const {
	// Only the front face of the hull is tested: one test per splat and ray
	if (!hitPoint.intoObject || !hitPoint.mesh)
		return 0.f;

	const UV d0 = hitPoint.GetUV(uvIndex);
	const UV d1 = hitPoint.GetUV(uvIndex + 1);
	const UV d2 = hitPoint.GetUV(uvIndex + 2);
	const UV d3 = hitPoint.GetUV(uvIndex + 3);
	const UV d4 = hitPoint.GetUV(uvIndex + 4);
	const UV d5 = hitPoint.GetUV(uvIndex + 5);

	const Point mu(d0.u, d0.v, d1.u);
	const float opacity = d1.v;
	const Vector invScale(d2.u, d2.v, d3.u);
	float qw = d3.v;
	Vector qv(d4.u, d4.v, d5.u);
	const float qLen2 = qw * qw + qv.LengthSquared();
	if (!(qLen2 > 0.f))
		return 0.f;
	const float qInvLen = 1.f / sqrtf(qLen2);
	qw *= qInvLen;
	qv *= qInvLen;

	// Ray in the object space
	const Point p = Inverse(hitPoint.localToWorld) * hitPoint.p;
	const Vector dir = Inverse(hitPoint.localToWorld) * hitPoint.fixedDir;

	// Ray in the unit Gaussian space: S^-1 R^T (x - mu), [3dgrt2024] Eq. (8)
	const Vector og = RotateInverse(qw, qv, p - mu);
	const Vector dg = RotateInverse(qw, qv, dir);
	const Vector o(og.x * invScale.x, og.y * invScale.y, og.z * invScale.z);
	const Vector d(dg.x * invScale.x, dg.y * invScale.y, dg.z * invScale.z);

	const float dd = Dot(d, d);
	if (!(dd > 0.f))
		return 0.f;

	// Point of maximum response along the ray
	const float t = -Dot(o, d) / dd;
	const Vector x = o + t * d;
	const float e = Dot(x, x);

	const float response = opacity * expf(-.5f * e);

	return isfinite(response) ? Clamp(response, 0.f, 1.f) : 0.f;
}

Spectrum GaussianSplatTexture::GetSpectrumValue(const HitPoint &hitPoint) const {
	return Spectrum(GetFloatValue(hitPoint));
}

PropertiesUPtr GaussianSplatTexture::ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const {
	auto props = std::make_unique<Properties>();

	const string name = GetName();
	props->Set(Property("scene.textures." + name + ".type")("gaussiansplat"));
	props->Set(Property("scene.textures." + name + ".uvindex")(uvIndex));

	return props;
}

// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
