#line 2 "optixaccel.cl"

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

typedef unsigned long long CUdeviceptr;

typedef unsigned long long OptixTraversableHandle;
typedef unsigned int OptixVisibilityMask;

//------------------------------------------------------------------------------

static __forceinline__ __device__ uint3 optixGetLaunchIndex()
{
    unsigned int u0, u1, u2;
    asm( "call (%0), _optix_get_launch_index_x, ();" : "=r"( u0 ) : );
    asm( "call (%0), _optix_get_launch_index_y, ();" : "=r"( u1 ) : );
    asm( "call (%0), _optix_get_launch_index_z, ();" : "=r"( u2 ) : );
    return make_uint3( u0, u1, u2 );
}

static __forceinline__ __device__ void optixTrace( OptixTraversableHandle handle,
                                                   float3                 rayOrigin,
                                                   float3                 rayDirection,
                                                   float                  tmin,
                                                   float                  tmax,
                                                   float                  rayTime,
                                                   OptixVisibilityMask    visibilityMask,
                                                   unsigned int           rayFlags,
                                                   unsigned int           SBToffset,
                                                   unsigned int           SBTstride,
                                                   unsigned int           missSBTIndex )
{
    float ox = rayOrigin.x, oy = rayOrigin.y, oz = rayOrigin.z;
    float dx = rayDirection.x, dy = rayDirection.y, dz = rayDirection.z;
    asm volatile(
        "call _optix_trace_0"
        ", (%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14"
        ");"
        :
        /* no return value */
        : "l"( handle ), "f"( ox ), "f"( oy ), "f"( oz ), "f"( dx ), "f"( dy ), "f"( dz ), "f"( tmin ), "f"( tmax ),
          "f"( rayTime ), "r"( visibilityMask ), "r"( rayFlags ), "r"( SBToffset ), "r"( SBTstride ), "r"( missSBTIndex )
        : );
}

static __forceinline__ __device__ float optixGetRayTmax()
{
    float f0;
    asm( "call (%0), _optix_get_ray_tmax, ();" : "=f"( f0 ) : );
    return f0;
}

static __forceinline__ __device__ float2 optixGetTriangleBarycentrics()
{
    float f0, f1;
    asm( "call (%0, %1), _optix_get_triangle_barycentrics, ();" : "=f"( f0 ), "=f"( f1 ) : );
    return make_float2( f0, f1 );
}

static __forceinline__ __device__ unsigned int optixGetPrimitiveIndex()
{
    unsigned int u0;
    asm( "call (%0), _optix_read_primitive_idx, ();" : "=r"( u0 ) : );
    return u0;
}

static __forceinline__ __device__ CUdeviceptr optixGetSbtDataPointer()
{
    unsigned long long ptr;
    asm( "call (%0), _optix_get_sbt_data_ptr_64, ();" : "=l"( ptr ) : );
    return (CUdeviceptr)ptr;
}

static __forceinline__ __device__ unsigned int optixGetInstanceId()
{
    unsigned int u0;
    asm( "call (%0), _optix_read_instance_id, ();" : "=r"( u0 ) : );
    return u0;
}

static __forceinline__ __device__ unsigned int optixGetInstanceIndex()
{
    unsigned int u0;
    asm( "call (%0), _optix_read_instance_idx, ();" : "=r"( u0 ) : );
    return u0;
}

//------------------------------------------------------------------------------
// This must match the definition in optixaccelhw.cpp

typedef struct Params {
	OptixTraversableHandle optixHandle;
	CUdeviceptr rayBuff;
	CUdeviceptr rayHitBuff;
	CUdeviceptr opacityMaps;
} OptixAccelParams;

//------------------------------------------------------------------------------

extern "C" {
__constant__ OptixAccelParams optixAccelParams;
}

extern "C" __global__ void __raygen__OptixAccel() {
	const uint3 launchIndex = optixGetLaunchIndex();

	Ray *rayBuff = (Ray *)optixAccelParams.rayBuff;
	Ray *ray = &rayBuff[launchIndex.x];

	if (ray->flags & RAY_FLAGS_MASKED)
		return;

	optixTrace(
            optixAccelParams.optixHandle,
            make_float3(ray->o.x, ray->o.y, ray->o.z),
            make_float3(ray->d.x, ray->d.y, ray->d.z),
            ray->mint,
            ray->maxt,
            ray->time,
            OptixVisibilityMask(1),
            0,
            0, 1, 0);
}

#if defined(LUXRAYS_OPTIX_OPACITY)
struct OptixOpacityRecord {
	CUdeviceptr triangles, uvs, pixels;
	unsigned int width, height, channels, nearest;
	float uScale, vScale, uDelta, vDelta, gain;
};
static_assert(sizeof(OptixOpacityRecord) == 64, "Invalid opacity record layout");

static __forceinline__ __device__ void optixIgnoreIntersection() {
	asm volatile("call _optix_ignore_intersection, ();" : : : "memory");
}

static __forceinline__ __device__ unsigned int OpacityRepeat(int x, const int size) {
	if ((unsigned int)x < (unsigned int)size)
		return x;
	x %= size;
	return x < 0 ? x + size : x;
}

// ImageMap_GetTexel_FloatValue for BYTE storage. A scalar texture uses
// luminance for RGB(A), not the file's fourth channel.
static __forceinline__ __device__ float OpacityTexel(const OptixOpacityRecord &map,
		const unsigned int x, const unsigned int y) {
	const unsigned char *p = (const unsigned char *)map.pixels +
			((unsigned long long)y * map.width + x) * map.channels;
	const float inv = 1.f / 255.f;
	if (map.channels <= 2)
		return p[0] * inv;
	return .212671f * (p[0] * inv) + .715160f * (p[1] * inv) + .072169f * (p[2] * inv);
}

static __forceinline__ __device__ float OpacityLookup(const OptixOpacityRecord &map,
		const float u, const float v) {
	// Match ImageMap_GetFloat, including the half texel shift for linear filtering.
	const float shift = map.nearest ? 0.f : .5f;
	const float s = u * map.width - shift;
	const float t = v * map.height - shift;
	// Defer invalid coordinates to the regular material path.
	if (!(fabsf(s) < 2147483648.f && fabsf(t) < 2147483648.f))
		return 1.f;
	const int s0 = (int)floorf(s), t0 = (int)floorf(t);
	const unsigned int x = OpacityRepeat(s0, map.width), y = OpacityRepeat(t0, map.height);
	const float c0 = OpacityTexel(map, x, y);
	if (map.nearest)
		return map.gain * c0;
	const unsigned int x1 = x + 1 == map.width ? 0 : x + 1;
	const unsigned int y1 = y + 1 == map.height ? 0 : y + 1;
	const float ds = s - s0, dt = t - t0;
	const float ids = 1.f - ds, idt = 1.f - dt;
	const float c1 = OpacityTexel(map, x, y1);
	const float c2 = OpacityTexel(map, x1, y);
	const float c3 = OpacityTexel(map, x1, y1);
	return map.gain * (ids * idt * c0 + ids * dt * c1 + ds * idt * c2 + ds * dt * c3);
}

// Both eye and shadow rays use this hit group. Partial coverage must still
// consume the path's pass-through event in LuxCore, in closest-hit order.
extern "C" __global__ void __anyhit__OptixOpacity() {
	const OptixOpacityRecord &map =
			((const OptixOpacityRecord *)optixAccelParams.opacityMaps)[optixGetInstanceId()];
	const uint3 tri = ((const uint3 *)map.triangles)[optixGetPrimitiveIndex()];
	const float2 *uv = (const float2 *)map.uvs;
	const float2 a = uv[tri.x], b = uv[tri.y], c = uv[tri.z];
	const float2 bary = optixGetTriangleBarycentrics();
	const float b0 = 1.f - bary.x - bary.y;
	const float u = (b0 * a.x + bary.x * b.x + bary.y * c.x) * map.uScale + map.uDelta;
	const float v = (b0 * a.y + bary.x * b.y + bary.y * c.y) * map.vScale + map.vDelta;
	if (OpacityLookup(map, u, v) == 0.f)
		optixIgnoreIntersection();
}
#endif

extern "C" __global__ void __closesthit__OptixAccel() {
	const uint3 launchIndex = optixGetLaunchIndex();

	RayHit *rayHitBuff = (RayHit *)optixAccelParams.rayHitBuff;
	RayHit *rayHit = &rayHitBuff[launchIndex.x];

	const uint triangleIndex = optixGetPrimitiveIndex();

	if (triangleIndex == NULL_INDEX) {
		rayHit->meshIndex = NULL_INDEX;
		rayHit->triangleIndex = NULL_INDEX;
	} else {
		rayHit->t = optixGetRayTmax();

		const float2 barycentrics = optixGetTriangleBarycentrics();
		rayHit->b1 = barycentrics.x;
		rayHit->b2 = barycentrics.y;

		rayHit->meshIndex = optixGetInstanceId();
		rayHit->triangleIndex = triangleIndex;
	}
}

extern "C" __global__ void __miss__OptixAccel() {
	const uint3 launchIndex = optixGetLaunchIndex();

	RayHit *rayHitBuff = (RayHit *)optixAccelParams.rayHitBuff;
	RayHit *rayHit = &rayHitBuff[launchIndex.x];
	
	rayHit->meshIndex = NULL_INDEX;
	rayHit->triangleIndex = NULL_INDEX;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
