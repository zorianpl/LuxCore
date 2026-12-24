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

#include "slg/textures/hitpoint/gaussiansplatcolor.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// Gaussian splat color texture
//------------------------------------------------------------------------------

static inline float SRGBToLinear(const float c) {
	if (c < .04045f)
		return (c < 0.f) ? 0.f : c * (1.f / 12.92f);
	return powf((c + .055f) * (1.f / 1.055f), 2.4f);
}

Spectrum GaussianSplatColorTexture::GetSpectrumValue(const HitPoint &hitPoint) const {
	if (!hitPoint.mesh || (trianglesPerSplat == 0))
		return Spectrum();

	const ImageMapStorage &dcStorage = dcMap.GetStorage();
	const u_int splat = hitPoint.triangleIndex / trianglesPerSplat;
	if (splat >= dcStorage.GetHeight())
		return Spectrum();

	// Ray direction in the object space
	Vector v = Inverse(hitPoint.localToWorld) * (-hitPoint.fixedDir);
	const float len = v.Length();
	if (!(len > 0.f))
		v = Vector(0.f, 0.f, 1.f);
	else
		v /= len;
	const float x = v.x, y = v.y, z = v.z;

	// Polynomial forms of the spherical harmonics [sloan2010], same order and
	// signs as Cycles util/math_spherical_harmonics.h
	float sh[16];
	sh[0] = .282094792f;
	sh[1] = -.488602512f * y;
	sh[2] = .488602512f * z;
	sh[3] = -.488602512f * x;
	sh[4] = 1.092548431f * x * y;
	sh[5] = -1.092548431f * y * z;
	sh[6] = .315391565f * (3.f * z * z - 1.f);
	sh[7] = -1.092548431f * x * z;
	sh[8] = .546274215f * (x * x - y * y);
	sh[9] = -.590043589f * y * (3.f * x * x - y * y);
	sh[10] = 2.890611442f * y * x * z;
	sh[11] = -.457045799f * y * (-1.f + 5.f * z * z);
	sh[12] = .373176332f * z * (5.f * z * z - 3.f);
	sh[13] = -.457045799f * x * (-1.f + 5.f * z * z);
	sh[14] = 1.445305721f * z * (x * x - y * y);
	sh[15] = -.5900435899f * x * (x * x - 3.f * y * y);

	Spectrum c = sh[0] * dcStorage.GetSpectrum(splat * dcStorage.GetWidth());
	if (shMap) {
		const ImageMapStorage &shStorage = shMap->GetStorage();
		if (splat < shStorage.GetHeight()) {
			const u_int count = Min<u_int>(shStorage.GetWidth(), 15);
			const u_int base = splat * shStorage.GetWidth();
			for (u_int i = 0; i < count; ++i)
				c += sh[i + 1] * (2.f * shStorage.GetSpectrum(base + i) - Spectrum(1.f));
		}
	}

	// Add the 1/2 offset of [3dgs2023] and convert to linear
	const Spectrum result(SRGBToLinear(c.c[0] + .5f), SRGBToLinear(c.c[1] + .5f), SRGBToLinear(c.c[2] + .5f));

	return result.IsValid() ? result : Spectrum();
}

float GaussianSplatColorTexture::GetFloatValue(const HitPoint &hitPoint) const {
	return GetSpectrumValue(hitPoint).Y();
}

PropertiesUPtr GaussianSplatColorTexture::ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const {
	auto props = std::make_unique<Properties>();

	const string name = GetName();
	props->Set(Property("scene.textures." + name + ".type")("gaussiansplatcolor"));
	props->Set(Property("scene.textures." + name + ".file")(useRealFileName ?
		dcMap.GetName() : imgMapCache.GetSequenceFileName(dcMap)));
	if (shMap)
		props->Set(Property("scene.textures." + name + ".shfile")(useRealFileName ?
			shMap->GetName() : imgMapCache.GetSequenceFileName(*shMap)));
	props->Set(Property("scene.textures." + name + ".trianglespersplat")(trianglesPerSplat));

	return props;
}

// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
