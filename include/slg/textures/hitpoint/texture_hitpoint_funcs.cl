#line 2 "texture_hitpoint_funcs.cl"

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

//------------------------------------------------------------------------------
// HitPointColor texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float HitPointColorTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	return Spectrum_Y(HitPoint_GetColor(hitPoint, dataIndex EXTMESH_PARAM));
}

OPENCL_FORCE_INLINE float3 HitPointColorTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	return HitPoint_GetColor(hitPoint, dataIndex EXTMESH_PARAM);
}

OPENCL_FORCE_NOT_INLINE void HitPointColorTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = HitPointColorTexture_ConstEvaluateFloat(hitPoint,
					texture->hitPointColor.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = HitPointColorTexture_ConstEvaluateSpectrum(hitPoint,
					texture->hitPointColor.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// HitPointAlpha texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float HitPointAlphaTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	return HitPoint_GetAlpha(hitPoint, dataIndex EXTMESH_PARAM);
}

OPENCL_FORCE_INLINE float3 HitPointAlphaTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	const float alpha = HitPoint_GetAlpha(hitPoint, dataIndex EXTMESH_PARAM);
	return MAKE_FLOAT3(alpha, alpha, alpha);
}

OPENCL_FORCE_NOT_INLINE void HitPointAlphaTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = HitPointAlphaTexture_ConstEvaluateFloat(hitPoint,
					texture->hitPointAlpha.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = HitPointAlphaTexture_ConstEvaluateSpectrum(hitPoint,
					texture->hitPointAlpha.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// HitPointGrey texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float HitPointGreyTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint dataIndex, const uint channel
		TEXTURES_PARAM_DECL) {
	const float3 col = HitPoint_GetColor(hitPoint, dataIndex EXTMESH_PARAM);

	switch (channel) {
		case 0:
			return col.x;
		case 1:
			return col.y;
		case 2:
			return col.z;
		default:
			return Spectrum_Y(col);
	}
}

OPENCL_FORCE_INLINE float3 HitPointGreyTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dataIndex, const uint channel
		TEXTURES_PARAM_DECL) {
	const float3 col = HitPoint_GetColor(hitPoint, dataIndex EXTMESH_PARAM);

	float v;
	switch (channel) {
		case 0:
			v = col.x;
			break;
		case 1:
			v = col.y;
			break;
		case 2:
			v = col.z;
			break;
		default:
			v = Spectrum_Y(col);
			break;
	}

	return TO_FLOAT3(v);
}

OPENCL_FORCE_NOT_INLINE void HitPointGreyTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = HitPointGreyTexture_ConstEvaluateFloat(hitPoint,
					texture->hitPointGrey.dataIndex, texture->hitPointGrey.channelIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = HitPointGreyTexture_ConstEvaluateSpectrum(hitPoint,
					texture->hitPointGrey.dataIndex, texture->hitPointGrey.channelIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// HitPointVertexAOV texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float HitPointVertexAOVTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	return HitPoint_GetVertexAOV(hitPoint, dataIndex EXTMESH_PARAM);
}

OPENCL_FORCE_INLINE float3 HitPointVertexAOVTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	const float v = HitPoint_GetVertexAOV(hitPoint, dataIndex EXTMESH_PARAM);
	return TO_FLOAT3(v);
}

OPENCL_FORCE_NOT_INLINE void HitPointVertexAOVTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = HitPointVertexAOVTexture_ConstEvaluateFloat(hitPoint,
					texture->hitPointVertexAOV.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = HitPointVertexAOVTexture_ConstEvaluateSpectrum(hitPoint,
					texture->hitPointVertexAOV.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// HitPointTriangleAOV texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float HitPointTriangleAOVTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	return HitPoint_GetTriAOV(hitPoint, dataIndex EXTMESH_PARAM);
}

OPENCL_FORCE_INLINE float3 HitPointTriangleAOVTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dataIndex
		TEXTURES_PARAM_DECL) {
	const float t = HitPoint_GetTriAOV(hitPoint, dataIndex EXTMESH_PARAM);
	return MAKE_FLOAT3(t, t, t);
}

OPENCL_FORCE_NOT_INLINE void HitPointTriangleAOVTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = HitPointTriangleAOVTexture_ConstEvaluateFloat(hitPoint,
					texture->hitPointTriangleAOV.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = HitPointTriangleAOVTexture_ConstEvaluateSpectrum(hitPoint,
					texture->hitPointTriangleAOV.dataIndex
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// Shading Normal texture
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float ShadingNormalTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint) {
	// This method doesn't really make sense for a vector - just return the first element
	return hitPoint->shadeN.x;
}

OPENCL_FORCE_INLINE float3 ShadingNormalTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint) {
	return MAKE_FLOAT3(hitPoint->shadeN.x, hitPoint->shadeN.y, hitPoint->shadeN.z);
}

OPENCL_FORCE_NOT_INLINE void ShadingNormalTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = ShadingNormalTexture_ConstEvaluateFloat(hitPoint);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = ShadingNormalTexture_ConstEvaluateSpectrum(hitPoint);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}
//------------------------------------------------------------------------------
// GaussianSplat texture
//
// See slg/textures/hitpoint/gaussiansplat.h for the data layout
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float3 GaussianSplatTexture_RotateInverse(const float w, const float3 qv, const float3 v) {
	const float3 u = -qv;
	const float3 t = 2.f * cross(u, v);
	return v + w * t + cross(u, t);
}

OPENCL_FORCE_INLINE float GaussianSplatTexture_ConstEvaluateFloat(__global const HitPoint *hitPoint,
		const uint uvIndex, const uint optixAnyHit
		TEXTURES_PARAM_DECL) {
	// Only the front face of the hull is tested: one test per splat and ray
	if (!hitPoint->intoObject || (hitPoint->meshIndex == NULL_INDEX))
		return 0.f;
	// The OptiX any-hit program only reports accepted splats
	if (optixAnyHit)
		return 1.f;

	const float2 d0 = HitPoint_GetUV(hitPoint, uvIndex EXTMESH_PARAM);
	const float2 d1 = HitPoint_GetUV(hitPoint, uvIndex + 1 EXTMESH_PARAM);
	const float2 d2 = HitPoint_GetUV(hitPoint, uvIndex + 2 EXTMESH_PARAM);
	const float2 d3 = HitPoint_GetUV(hitPoint, uvIndex + 3 EXTMESH_PARAM);
	const float2 d4 = HitPoint_GetUV(hitPoint, uvIndex + 4 EXTMESH_PARAM);
	const float2 d5 = HitPoint_GetUV(hitPoint, uvIndex + 5 EXTMESH_PARAM);

	const float3 mu = MAKE_FLOAT3(d0.x, d0.y, d1.x);
	const float opacity = d1.y;
	const float3 invScale = MAKE_FLOAT3(d2.x, d2.y, d3.x);
	float qw = d3.y;
	float3 qv = MAKE_FLOAT3(d4.x, d4.y, d5.x);
	const float qLen2 = qw * qw + dot(qv, qv);
	if (!(qLen2 > 0.f))
		return 0.f;
	const float qInvLen = 1.f / sqrt(qLen2);
	qw *= qInvLen;
	qv *= qInvLen;

	// Ray in the object space
	const float3 p = Transform_InvApplyPoint(&hitPoint->localToWorld, VLOAD3F(&hitPoint->p.x));
	const float3 dir = Transform_InvApplyVector(&hitPoint->localToWorld, VLOAD3F(&hitPoint->fixedDir.x));

	// Ray in the unit Gaussian space: S^-1 R^T (x - mu)
	const float3 o = GaussianSplatTexture_RotateInverse(qw, qv, p - mu) * invScale;
	const float3 d = GaussianSplatTexture_RotateInverse(qw, qv, dir) * invScale;

	const float dd = dot(d, d);
	if (!(dd > 0.f))
		return 0.f;

	// Point of maximum response along the ray
	const float t = -dot(o, d) / dd;
	const float3 x = o + t * d;
	const float e = dot(x, x);

	const float response = opacity * exp(-.5f * e);

	return isfinite(response) ? clamp(response, 0.f, 1.f) : 0.f;
}

OPENCL_FORCE_NOT_INLINE void GaussianSplatTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float eval = GaussianSplatTexture_ConstEvaluateFloat(hitPoint,
					texture->gaussianSplat.uvIndex, texture->gaussianSplat.optixAnyHit
					TEXTURES_PARAM);
			EvalStack_PushFloat(eval);
			break;
		}
		case EVAL_SPECTRUM: {
			const float eval = GaussianSplatTexture_ConstEvaluateFloat(hitPoint,
					texture->gaussianSplat.uvIndex, texture->gaussianSplat.optixAnyHit
					TEXTURES_PARAM);
			EvalStack_PushFloat3(MAKE_FLOAT3(eval, eval, eval));
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

//------------------------------------------------------------------------------
// GaussianSplatColor texture
//
// See slg/textures/hitpoint/gaussiansplatcolor.h for the data layout
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE float GaussianSplatColorTexture_SRGBToLinear(const float c) {
	if (c < .04045f)
		return (c < 0.f) ? 0.f : c * (1.f / 12.92f);
	return pow((c + .055f) * (1.f / 1.055f), 2.4f);
}

OPENCL_FORCE_INLINE float3 GaussianSplatColorTexture_ConstEvaluateSpectrum(__global const HitPoint *hitPoint,
		const uint dcImageMapIndex, const uint shImageMapIndex, const uint trianglesPerSplat
		TEXTURES_PARAM_DECL) {
	if ((hitPoint->meshIndex == NULL_INDEX) || (trianglesPerSplat == 0))
		return BLACK;

	__global const ImageMap *dcMap = &imageMapDescs[dcImageMapIndex];
	const uint splat = hitPoint->triangleIndex / trianglesPerSplat;
	if (splat >= dcMap->height)
		return BLACK;

	// Ray direction in the object space
	float3 v = Transform_InvApplyVector(&hitPoint->localToWorld, -VLOAD3F(&hitPoint->fixedDir.x));
	const float len = length(v);
	v = (len > 0.f) ? (v / len) : MAKE_FLOAT3(0.f, 0.f, 1.f);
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

	float3 c = sh[0] * ImageMapStorage_GetSpectrum(dcMap, 0, splat IMAGEMAPS_PARAM);
	if (shImageMapIndex != NULL_INDEX) {
		__global const ImageMap *shMap = &imageMapDescs[shImageMapIndex];
		if (splat < shMap->height) {
			const uint count = min(shMap->width, 15u);
			for (uint i = 0; i < count; ++i)
				c += sh[i + 1] * (2.f * ImageMapStorage_GetSpectrum(shMap, i, splat IMAGEMAPS_PARAM) - 1.f);
		}
	}

	// Add the 1/2 offset of [3dgs2023] and convert to linear
	const float3 result = MAKE_FLOAT3(
			GaussianSplatColorTexture_SRGBToLinear(c.x + .5f),
			GaussianSplatColorTexture_SRGBToLinear(c.y + .5f),
			GaussianSplatColorTexture_SRGBToLinear(c.z + .5f));

	return (isfinite(result.x) && isfinite(result.y) && isfinite(result.z)) ? result : BLACK;
}

OPENCL_FORCE_NOT_INLINE void GaussianSplatColorTexture_EvalOp(
		__global const Texture* restrict texture,
		const TextureEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint,
		const float sampleDistance
		TEXTURES_PARAM_DECL) {
	switch (evalType) {
		case EVAL_FLOAT: {
			const float3 eval = GaussianSplatColorTexture_ConstEvaluateSpectrum(hitPoint,
					texture->gaussianSplatColor.dcImageMapIndex, texture->gaussianSplatColor.shImageMapIndex,
					texture->gaussianSplatColor.trianglesPerSplat
					TEXTURES_PARAM);
			EvalStack_PushFloat(Spectrum_Y(eval));
			break;
		}
		case EVAL_SPECTRUM: {
			const float3 eval = GaussianSplatColorTexture_ConstEvaluateSpectrum(hitPoint,
					texture->gaussianSplatColor.dcImageMapIndex, texture->gaussianSplatColor.shImageMapIndex,
					texture->gaussianSplatColor.trianglesPerSplat
					TEXTURES_PARAM);
			EvalStack_PushFloat3(eval);
			break;
		}
		case EVAL_BUMP_GENERIC_OFFSET_U:
			Texture_EvalOpGenericBumpOffsetU(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP_GENERIC_OFFSET_V:
			Texture_EvalOpGenericBumpOffsetV(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		case EVAL_BUMP:
			Texture_EvalOpGenericBump(evalStack, evalStackOffset,
					hitPoint, sampleDistance);
			break;
		default:
			// Something wrong here
			break;
	}
}

// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
