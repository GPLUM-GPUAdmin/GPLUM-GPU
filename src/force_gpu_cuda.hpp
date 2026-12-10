#pragma once

#include <particle_simulator.hpp>

#ifdef __CUDACC__
#include <cmath>
#include <cstring>   // memcpy (bit-exact int extraction in unpack_epj_id_rank)
#include <cstddef>   // offsetof (layout asserts and unpack_epj_id_rank)
#include <string>
#include <vector>

#ifndef S32_MAX
constexpr PS::S64 S32_MAX = (1LL<<31);
#endif
#ifndef MY_PI
constexpr PS::F64 MY_PI = 3.14159265358979323846;
#endif
#ifndef L_MKS
constexpr PS::F64 L_MKS = 149597870700.0;
constexpr PS::F64 L_CGS = 14959787070000.0;
constexpr PS::F64 M_MKS = 1.9884e30;
constexpr PS::F64 M_CGS = 1.9884e33;
constexpr PS::F64 T_MKS = 365.25*24.*60.*60./(2.*MY_PI);
constexpr PS::F64 T_CGS = 365.25*24.*60.*60./(2.*MY_PI);
#endif

inline PS::F64 pow2(PS::S32 x) {
    if (x == 0) return 1.;
    else if (x > 0) return 2.*pow2(x-1);
    else return 0.5*pow2(x+1);
}

inline PS::F64 getvalue(std::string value, PS::F64 MKS_UNIT, PS::F64 CGS_UNIT) {
    (void)MKS_UNIT; (void)CGS_UNIT;
    return std::atof(value.c_str());
}

inline void errorMessage(std::string) {}
inline void errorMessage(std::string, std::string) {}
inline void successMessage(std::string) {}
inline void successMessage(std::string, std::string) {}

#endif // __CUDACC__

//----------------------------------------------------------------------
//  Include particle definitions
//----------------------------------------------------------------------
#include "particle.h"

//----------------------------------------------------------------------
//  N_WALK_LIMIT -- available to both host (g++) and device (nvcc)
//----------------------------------------------------------------------
enum { N_WALK_LIMIT = 1024 };

//----------------------------------------------------------------------
//  GPU precision, data structures, and constants -- only for nvcc
//----------------------------------------------------------------------
#ifdef __CUDACC__

// GPU precision control
#ifdef GPU_USE_DOUBLE
using gpu_real  = double;
using gpu_real2 = double2;
using gpu_real3 = double3;
using gpu_real4 = double4;
#define GPU_EPS_TINY 1e-300
#define MAKE_GPU_REAL4(x,y,z,w) make_double4((x),(y),(z),(w))
#define GPU_RSQRT(x) rsqrt(x)
#define GPU_SQRT(x)  sqrt(x)
#define GPU_ZERO  0.0
#define GPU_HALF  0.5
#else
using gpu_real  = float;
using gpu_real2 = float2;
using gpu_real3 = float3;
using gpu_real4 = float4;
#define GPU_EPS_TINY 1e-30f
#define MAKE_GPU_REAL4(x,y,z,w) make_float4((x),(y),(z),(w))
#define GPU_RSQRT(x) rsqrtf(x)
#define GPU_SQRT(x)  sqrtf(x)
#define GPU_ZERO  0.0f
#define GPU_HALF  0.5f
#endif

// GPU data structures

// EpiGPU -- i-particle on GPU
struct EpiGPU {
    gpu_real3 pos;        // Cartesian position
    gpu_real  r_out;      // individual cutoff radius
    gpu_real3 dummy1;     // padding
    gpu_real  r_search;   // individual search radius
    int       id_local;   // local particle ID
    int       id_walk;    // walk index (set during dispatch)
    int       myrank;     // MPI rank
    int       pad;        // padding (48B float / 80B double; accessed member-wise only)
};

// EpjGPU -- j-particle for EP-EP interaction
struct EpjGPU {
    gpu_real4 posm;       // (x, y, z, mass)
    gpu_real  r_out;      // individual cutoff radius
    gpu_real  r_search;   // individual search radius
    int       id_local;   // local particle ID (for neighbor tracking)
    int       myrank;     // MPI rank (for neighbor tracking)
};

// SpjMonoGPU -- SPJ monopole for EP-SP interaction
struct SpjMonoGPU {
    gpu_real4 posm;       // (x, y, z, mass)
};

// SpjQuadGPU -- SPJ quadrupole for EP-SP interaction
struct SpjQuadGPU {
    gpu_real4 posm;       // (x, y, z, mass)
    gpu_real4 quad1;      // (qxx, qxy, qxz, qyy)
    gpu_real4 quad2;      // (qyz, qzz, trace, 0)
};

// ForceGPU -- force output from GPU
struct ForceGPU {
    gpu_real4 accp;       // (ax, ay, az, phi)
    int       ngb_num;    // neighbor count
    int       id_min;     // min neighbor ID
    int       id_max;     // max neighbor ID
    int       rank_sum;   // sum of rank differences for neighbor tracking
    int       ngb_adr[NGB_LIST_MAX];  // epj-array indices of the first
                                      // min(ngb_num, NGB_LIST_MAX) neighbors
                                      // (-1 in unused slots)
};
static_assert(NGB_LIST_MAX % 4 == 0,
    "NGB_LIST_MAX must be a multiple of 4 to keep ForceGPU padding-free "
    "in both float and double GPU builds.");
static_assert(offsetof(ForceGPU, ngb_adr) == sizeof(gpu_real4) + 4 * sizeof(int),
    "ForceGPU::ngb_adr must directly follow the four int counters.");
static_assert(sizeof(ForceGPU) == sizeof(gpu_real4) + (4 + NGB_LIST_MAX) * sizeof(int),
    "ForceGPU must stay padding-free (dtoh copies rely on the packed size).");

static_assert(sizeof(gpu_real4) == 4 * sizeof(gpu_real),
    "gpu_real4 must be 4 packed gpu_real lanes.");
static_assert(sizeof(EpjGPU) == 2 * sizeof(gpu_real4),
    "EpjGPU is reinterpreted as 2 x gpu_real4 in the EP cooperative load.");
static_assert(sizeof(SpjQuadGPU) == 3 * sizeof(gpu_real4),
    "SpjQuadGPU is reinterpreted as 3 x gpu_real4 in the SP cooperative load.");
static_assert(offsetof(EpjGPU, id_local) >= sizeof(gpu_real4) &&
              offsetof(EpjGPU, myrank) + sizeof(int) <= 2 * sizeof(gpu_real4),
    "EpjGPU id_local/myrank must both lie inside the second gpu_real4 word "
    "(they are extracted from the shared copy of src[1]).");
static_assert(offsetof(EpjGPU, myrank) == offsetof(EpjGPU, id_local) + sizeof(int),
    "EpjGPU id_local and myrank must be adjacent ints.");


__device__ __forceinline__ void unpack_epj_id_rank(const gpu_real4 &jp2,
                                                   int &id, int &rank)
{
    const char *base = reinterpret_cast<const char*>(&jp2);
    constexpr std::size_t off_id   = offsetof(EpjGPU, id_local) - sizeof(gpu_real4);
    constexpr std::size_t off_rank = offsetof(EpjGPU, myrank)   - sizeof(gpu_real4);
    memcpy(&id,   base + off_id,   sizeof(int));
    memcpy(&rank, base + off_rank, sizeof(int));
}

// Constants (GPU-only)
enum {
    N_THREAD_GPU  = 128,
    NI_LIMIT      = N_WALK_LIMIT * 1000,
    NJ_LIMIT      = N_WALK_LIMIT * 20000,
};

#endif // __CUDACC__

//----------------------------------------------------------------------
//  Function declarations
//----------------------------------------------------------------------

#ifdef USE_QUAD
PS::S32 DispatchKernelIndex(
    const PS::S32              tag,
    const PS::S32              n_walk,
    const EPIGrav            **epi,
    const PS::S32             *n_epi,
    const PS::S32            **id_epj,
    const PS::S32             *n_epj,
    const PS::S32            **id_spj,
    const PS::S32             *n_spj,
    const EPJGrav             *epj,
    const PS::S32              n_epj_tot,
    const MySPJQuadrupole     *spj,
    const PS::S32              n_spj_tot,
    const bool                 send_flag
);
#else
PS::S32 DispatchKernelIndex(
    const PS::S32              tag,
    const PS::S32              n_walk,
    const EPIGrav            **epi,
    const PS::S32             *n_epi,
    const PS::S32            **id_epj,
    const PS::S32             *n_epj,
    const PS::S32            **id_spj,
    const PS::S32             *n_spj,
    const EPJGrav             *epj,
    const PS::S32              n_epj_tot,
    const MySPJMonopole       *spj,
    const PS::S32              n_spj_tot,
    const bool                 send_flag
);
#endif

// RetrieveKernel: retrieve force results from GPU
PS::S32 RetrieveKernel(
    const PS::S32    tag,
    const PS::S32    n_walk,
    const PS::S32   *ni,
    ForceGrav      **force
);

const EPJGrav * GetEpjSortedBase(PS::S32 & n_epj_tot);

void getGpuKernelTime(double & t_ep, double & t_sp, double & t_bat);


void getGpuMemInfo(double & used_GB, double & total_GB);
