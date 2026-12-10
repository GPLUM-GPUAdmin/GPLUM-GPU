// GPU CUDA kernel for GPLUM: QUADRUPOLE gravity (EP-EP + EP-SP with quadrupole moments)
// Phase 1: ForceKernel_EP   -- EP-EP gravity with distance clamping + neighbor tracking
// Phase 2: ForceKernel_SP_Quad -- EP-SP gravity with quadrupole tensor corrections


#include <particle_simulator.hpp>
#include "cuda_pointer.h"
#include "force_gpu_cuda.hpp"


//======================================================================
//  __device__  EP-EP gravity with cutoff clamping + neighbor detection
//======================================================================
__device__ void dev_gravity_epep(
    const gpu_real   eps2,
    const gpu_real3  ipos,
    const gpu_real   i_r_out,
    const gpu_real   i_r_search,
    const int        i_id,
    const int        i_rank,
    const gpu_real4  jposm,
    const gpu_real   j_r_out,
    const gpu_real   j_r_search,
    const int        j_id,
    const int        j_rank,
    const int        j_adr,     // index of this j in the epj entity array
    gpu_real4       &accp,
    int             &ngb_num,
    int             &id_min,
    int             &id_max,
    int             &rank_sum,
    int            (&ngb_adr)[NGB_LIST_MAX])
{
    gpu_real dx = ipos.x - jposm.x;
    gpu_real dy = ipos.y - jposm.y;
    gpu_real dz = ipos.z - jposm.z;

    // r_out = max(r_out_i, r_out_j)
    gpu_real rout = (i_r_out > j_r_out) ? i_r_out : j_r_out;
    gpu_real rout2 = rout * rout;
    // r_search = max(r_search_i, r_search_j), scaled by 1.0201 = 1.01^2
    gpu_real rsearch = (i_r_search > j_r_search) ? i_r_search : j_r_search;
    gpu_real rsearch2 = rsearch * rsearch * (gpu_real)1.0201;

    gpu_real r2_real = dx*dx + dy*dy + dz*dz + eps2;
    gpu_real r2 = (r2_real > rout2) ? r2_real : rout2;  // distance clamping

    gpu_real r_inv = GPU_RSQRT(r2 + GPU_EPS_TINY);
    // One Newton-Raphson refinement
    gpu_real tmp = (gpu_real)3.0 - r2 * r_inv * r_inv;
    r_inv *= tmp * (gpu_real)0.5;

    gpu_real r2_inv = r_inv * r_inv;
    gpu_real pot = r_inv * jposm.w;

    accp.x += pot * r2_inv * dx;
    accp.y += pot * r2_inv * dy;
    accp.z += pot * r2_inv * dz;
    accp.w += pot;

    // Neighbor detection
    if (r2_real < rsearch2) {
        if (i_id != j_id || i_rank != j_rank) {
            // Record the epj index of the first NGB_LIST_MAX neighbors
            // (consumed by the CPU fast path in correctForceLong; beyond
            // NGB_LIST_MAX only the count matters -- tree re-search runs)
            if (ngb_num < NGB_LIST_MAX) ngb_adr[ngb_num] = j_adr;
            ngb_num += 1;
            int abs_rank_diff = (i_rank > j_rank) ? (i_rank - j_rank) : (j_rank - i_rank);
            rank_sum += abs_rank_diff;
            id_max = (j_id > id_max) ? j_id : id_max;
            id_min = (j_id < id_min) ? j_id : id_min;
        }
    }
}

//======================================================================
//  __device__  EP-SP quadrupole gravity
//======================================================================
__device__ void dev_gravity_epsp_quad(
    const gpu_real   eps2,
    const gpu_real3  ipos,
    const gpu_real4  jposm,
    const gpu_real4  jquad1,
    const gpu_real4  jquad2,
    gpu_real4       &accp)
{
    // rij = j - i (matching CPU EPSP convention)
    gpu_real rijx = jposm.x - ipos.x;
    gpu_real rijy = jposm.y - ipos.y;
    gpu_real rijz = jposm.z - ipos.z;

    gpu_real r2 = rijx*rijx + rijy*rijy + rijz*rijz + eps2 + GPU_EPS_TINY;
    gpu_real r_inv = GPU_RSQRT(r2);
    // One Newton-Raphson refinement
    gpu_real tmp2 = (gpu_real)3.0 - r2 * r_inv * r_inv;
    r_inv *= tmp2 * (gpu_real)0.5;

    gpu_real r2_inv = r_inv * r_inv;
    gpu_real r3_inv = r2_inv * r_inv;
    gpu_real r4_inv = r2_inv * r2_inv;
    gpu_real r5_inv = r2_inv * r3_inv;

    gpu_real mass = jposm.w;
    gpu_real qjxx = jquad1.x, qjxy = jquad1.y, qjxz = jquad1.z, qjyy = jquad1.w;
    gpu_real qjyz = jquad2.x, qjzz = jquad2.y;
    gpu_real tr   = jquad2.z;  // pre-computed trace = xx + yy + zz (CORRECT)

    // Q.r products: inline 3*qj - tr diagonal terms to eliminate 6 intermediate registers
    gpu_real qrx = ((gpu_real)3.0*qjxx - tr)*rijx + (gpu_real)3.0*qjxy*rijy + (gpu_real)3.0*qjxz*rijz;
    gpu_real qry = ((gpu_real)3.0*qjyy - tr)*rijy + (gpu_real)3.0*qjyz*rijz + (gpu_real)3.0*qjxy*rijx;
    gpu_real qrz = ((gpu_real)3.0*qjzz - tr)*rijz + (gpu_real)3.0*qjxz*rijx + (gpu_real)3.0*qjyz*rijy;
    gpu_real rqr = -(eps2 * tr) + qrx*rijx + qry*rijy + qrz*rijz;
    gpu_real rqr_r4_inv = rqr * r4_inv;

    gpu_real meff  = mass + (gpu_real)0.5 * rqr_r4_inv;
    gpu_real meff3 = (mass + (gpu_real)2.5 * rqr_r4_inv) * r3_inv;

    // For EPEP: accp += pot*r2_inv*(i-j), negate => pot*r2_inv*(j-i) toward j  OK
    // For EPSP: accp += (r5_inv*qrx - meff3*rijx), negate => -(r5_inv*qrx - meff3*rijx) OK
    accp.x += r5_inv * qrx - meff3 * rijx;
    accp.y += r5_inv * qry - meff3 * rijy;
    accp.z += r5_inv * qrz - meff3 * rijz;
    accp.w += meff * r_inv;
}

//======================================================================
//  EP-EP kernel variants (Index-based dispatch)
//======================================================================

// ---- 1-walk variant (shared memory optimized) ----
__device__ void ForceKernel_EP_1walk(
    gpu_real4       *jpsh,     // shared memory buffer [N_THREAD_GPU]
    gpu_real4       *jpsh2,    // shared memory buffer [N_THREAD_GPU] for extra fields
    int             *adrsh,    // shared memory buffer [N_THREAD_GPU]: epj index of each tile entry
    const gpu_real3  ipos,
    const gpu_real   i_r_out,
    const gpu_real   i_r_search,
    const int        i_id,
    const int        i_rank,
    const int        id_walk,
    const int2      *ij_disp,
    const EpjGPU    *epj,
    const int       *id_epj,
    gpu_real4       &accp,
    int             &ngb_num,
    int             &id_min,
    int             &id_max,
    int             &rank_sum,
    int            (&ngb_adr)[NGB_LIST_MAX],
    const gpu_real   eps2)
{
    const int tid = threadIdx.x;
    const int j_head = ij_disp[id_walk].y;
    const int j_tail = ij_disp[id_walk + 1].y;

    for (int j = j_head; j < j_tail; j += N_THREAD_GPU) {
        // Load j-particle data into shared memory via index lookup
        int adr = (j + tid < j_tail) ? id_epj[j + tid] : id_epj[j_tail - 1];

        // EpjGPU = 2 x gpu_real4.  Load as two gpu_real4 words.
        const gpu_real4 *src = (const gpu_real4 *)(epj + adr);
        jpsh[tid]  = src[0];  // posm
        jpsh2[tid] = src[1];  // second word: r_out, r_search, packed id/rank bits
        adrsh[tid] = adr;     // epj index (tail-clamp duplicates never iterated)
        __syncthreads();

        int nj_this = j_tail - j;
        int nj_loop = (nj_this < N_THREAD_GPU) ? nj_this : N_THREAD_GPU;

        if (nj_this < N_THREAD_GPU) {
            for (int jj = 0; jj < nj_loop; jj++) {
                gpu_real4 jp  = jpsh[jj];
                gpu_real4 jp2 = jpsh2[jj];
                int j_id_local, j_rank_local;
                // Extract the int id/rank fields from the second gpu_real4
                // word (precision-agnostic; see force_gpu_cuda.hpp)
                unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                 jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[jj],
                                 accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                gpu_real4 jp  = jpsh[jj];
                gpu_real4 jp2 = jpsh2[jj];
                int j_id_local, j_rank_local;
                unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                 jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[jj],
                                 accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
            }
        }
        __syncthreads();
    }
}

// ---- 2-walk variant ----
__device__ void ForceKernel_EP_2walk(
    gpu_real4        jpsh[2][N_THREAD_GPU],
    gpu_real4        jpsh2[2][N_THREAD_GPU],
    int              adrsh[2][N_THREAD_GPU],   // epj index of each tile entry
    const gpu_real3  ipos,
    const gpu_real   i_r_out,
    const gpu_real   i_r_search,
    const int        i_id,
    const int        i_rank,
    const int        id_walk,
    const int        iwalk0,
    const int        iwalk1,
    const int2      *ij_disp,
    const EpjGPU    *epj,
    const int       *id_epj,
    gpu_real4       &accp,
    int             &ngb_num,
    int             &id_min,
    int             &id_max,
    int             &rank_sum,
    int            (&ngb_adr)[NGB_LIST_MAX],
    const gpu_real   eps2)
{
    const int jbeg0 = ij_disp[iwalk0].y;
    const int jbeg1 = ij_disp[iwalk1].y;
    const int jend0 = ij_disp[iwalk0 + 1].y;
    const int jend1 = ij_disp[iwalk1 + 1].y;
    const int nj0   = jend0 - jbeg0;
    const int nj1   = jend1 - jbeg1;

    const int nj_longer  = nj0 > nj1 ? nj0 : nj1;
    const int nj_shorter = nj0 > nj1 ? nj1 : nj0;
    const int walk_longer = nj0 > nj1 ? 0 : 1;
    const int jbeg_longer = nj0 > nj1 ? jbeg0 : jbeg1;
    const int mywalk = (id_walk == iwalk0) ? 0 : 1;

    const int tid = threadIdx.x;

    // Phase 1: both walks overlap
    for (int j = 0; j < nj_shorter; j += N_THREAD_GPU) {
        const int j_tmp = (j + tid < nj_shorter) ? j + tid : nj_shorter - 1;
        int adr0 = id_epj[jbeg0 + j_tmp];
        int adr1 = id_epj[jbeg1 + j_tmp];
        const gpu_real4 *src0 = (const gpu_real4 *)(epj + adr0);
        const gpu_real4 *src1 = (const gpu_real4 *)(epj + adr1);
        jpsh[0][tid]  = src0[0];  jpsh2[0][tid] = src0[1];
        jpsh[1][tid]  = src1[0];  jpsh2[1][tid] = src1[1];
        adrsh[0][tid] = adr0;     adrsh[1][tid] = adr1;
        __syncthreads();

        int nj_this = nj_shorter - j;
        int nj_loop = (nj_this < N_THREAD_GPU) ? nj_this : N_THREAD_GPU;

        if (nj_this < N_THREAD_GPU) {
            for (int jj = 0; jj < nj_loop; jj++) {
                gpu_real4 jp  = jpsh[mywalk][jj];
                gpu_real4 jp2 = jpsh2[mywalk][jj];
                int j_id_local, j_rank_local;
                unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                 jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[mywalk][jj],
                                 accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                gpu_real4 jp  = jpsh[mywalk][jj];
                gpu_real4 jp2 = jpsh2[mywalk][jj];
                int j_id_local, j_rank_local;
                unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                 jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[mywalk][jj],
                                 accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
            }
        }
        __syncthreads();
    }

    // Phase 2: only the longer walk remains
    for (int j = nj_shorter; j < nj_longer; j += N_THREAD_GPU) {
        const int j_tmp = (j + tid < nj_longer) ? j + tid : nj_longer - 1;
        int adr = id_epj[jbeg_longer + j_tmp];
        const gpu_real4 *src = (const gpu_real4 *)(epj + adr);
        jpsh[0][tid]  = src[0];  jpsh2[0][tid] = src[1];
        adrsh[0][tid] = adr;
        __syncthreads();

        int jrem = nj_longer - j;
        if (jrem < N_THREAD_GPU) {
            for (int jj = 0; jj < jrem; jj++) {
                if (mywalk == walk_longer) {
                    gpu_real4 jp  = jpsh[0][jj];
                    gpu_real4 jp2 = jpsh2[0][jj];
                    int j_id_local, j_rank_local;
                    unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                    dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                     jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[0][jj],
                                     accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
                }
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                if (mywalk == walk_longer) {
                    gpu_real4 jp  = jpsh[0][jj];
                    gpu_real4 jp2 = jpsh2[0][jj];
                    int j_id_local, j_rank_local;
                    unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                    dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                                     jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[0][jj],
                                     accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
                }
            }
        }
        __syncthreads();
    }
}

// ---- multi-walk fallback (no shared memory) ----
__device__ void ForceKernel_EP_multiwalk(
    const gpu_real3  ipos,
    const gpu_real   i_r_out,
    const gpu_real   i_r_search,
    const int        i_id,
    const int        i_rank,
    const int        id_walk,
    const int2      *ij_disp,
    const EpjGPU    *epj,
    const int       *id_epj,
    gpu_real4       &accp,
    int             &ngb_num,
    int             &id_min,
    int             &id_max,
    int             &rank_sum,
    int            (&ngb_adr)[NGB_LIST_MAX],
    const gpu_real   eps2)
{
    const int j_head = ij_disp[id_walk].y;
    const int j_tail = ij_disp[id_walk + 1].y;

    for (int j = j_head; j < j_tail; j++) {
        int adr = id_epj[j];
        dev_gravity_epep(eps2, ipos, i_r_out, i_r_search, i_id, i_rank,
                         epj[adr].posm, epj[adr].r_out, epj[adr].r_search,
                         epj[adr].id_local, epj[adr].myrank, adr,
                         accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
    }
}

//======================================================================
//  __global__  ForceKernel_EP  (Phase 1: EP-EP, initializes ForceGPU)
//======================================================================
__global__ void ForceKernel_EP(
    const int2      *ij_disp,
    const EpiGPU    *epi,
    const EpjGPU    *epj,
    const int       *id_epj,
    ForceGPU        *force,
    const gpu_real   eps2)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;

    gpu_real3 ipos       = epi[tid].pos;
    gpu_real  i_r_out    = epi[tid].r_out;
    gpu_real  i_r_search = epi[tid].r_search;
    int       i_id       = epi[tid].id_local;
    int       i_rank     = epi[tid].myrank;
    int       id_walk    = epi[tid].id_walk;

    // Initialize accumulation
    gpu_real4 accp = MAKE_GPU_REAL4((gpu_real)0, (gpu_real)0, (gpu_real)0, (gpu_real)0);
    int ngb_num  = 0;
    int id_min   = 0x7FFFFFFF;  // INT_MAX
    int id_max   = -1;
    int rank_sum = 0;
    int ngb_adr[NGB_LIST_MAX];
#pragma unroll
    for (int k = 0; k < NGB_LIST_MAX; k++) ngb_adr[k] = -1;

    // Select optimal kernel variant based on how many walks share this block
    int t_head = blockDim.x * blockIdx.x;
    int t_tail = t_head + N_THREAD_GPU - 1;
    int nwalk_in_block = 1 + (epi[t_tail].id_walk - epi[t_head].id_walk);

    __shared__ gpu_real4 jpsh[2][N_THREAD_GPU];
    __shared__ gpu_real4 jpsh2[2][N_THREAD_GPU];
    __shared__ int       adrsh[2][N_THREAD_GPU];

    if (1 == nwalk_in_block) {
        ForceKernel_EP_1walk(jpsh[0], jpsh2[0], adrsh[0],
                             ipos, i_r_out, i_r_search, i_id, i_rank,
                             id_walk, ij_disp, epj, id_epj,
                             accp, ngb_num, id_min, id_max, rank_sum, ngb_adr, eps2);
    } else if (2 == nwalk_in_block) {
        int iwalk0 = epi[t_head].id_walk;
        int iwalk1 = epi[t_tail].id_walk;
        ForceKernel_EP_2walk(jpsh, jpsh2, adrsh,
                             ipos, i_r_out, i_r_search, i_id, i_rank,
                             id_walk, iwalk0, iwalk1,
                             ij_disp, epj, id_epj,
                             accp, ngb_num, id_min, id_max, rank_sum, ngb_adr, eps2);
    } else {
        ForceKernel_EP_multiwalk(ipos, i_r_out, i_r_search, i_id, i_rank,
                                 id_walk, ij_disp, epj, id_epj,
                                 accp, ngb_num, id_min, id_max, rank_sum, ngb_adr, eps2);
    }

    // Write results (Phase 1 initializes ForceGPU)
    force[tid].accp     = accp;
    force[tid].ngb_num  = ngb_num;
    force[tid].id_min   = id_min;
    force[tid].id_max   = id_max;
    force[tid].rank_sum = rank_sum;
#pragma unroll
    for (int k = 0; k < NGB_LIST_MAX; k++) force[tid].ngb_adr[k] = ngb_adr[k];
}

//======================================================================
//  SP Quadrupole kernel variants (Index-based dispatch)
//======================================================================


// ---- 1-walk variant ----
__device__ void ForceKernel_SP_1walk(
    gpu_real4       *spsh0,    // shared: posm  [N_THREAD_GPU]
    gpu_real4       *spsh1,    // shared: quad1 [N_THREAD_GPU]
    gpu_real4       *spsh2,    // shared: quad2 [N_THREAD_GPU]
    const gpu_real3  ipos,
    const int        id_walk,
    const int2      *ij_disp,
    const SpjQuadGPU *spj,
    const int       *id_spj,
    gpu_real4       &accp,
    const gpu_real   eps2)
{
    const int tid = threadIdx.x;
    const int j_head = ij_disp[id_walk].y;
    const int j_tail = ij_disp[id_walk + 1].y;

    for (int j = j_head; j < j_tail; j += N_THREAD_GPU) {
        int adr = (j + tid < j_tail) ? id_spj[j + tid] : id_spj[j_tail - 1];

        // Load SpjQuadGPU as 3 x gpu_real4
        const gpu_real4 *src = (const gpu_real4 *)(spj + adr);
        spsh0[tid] = src[0];  // posm
        spsh1[tid] = src[1];  // quad1
        spsh2[tid] = src[2];  // quad2
        __syncthreads();

        int nj_this = j_tail - j;
        if (nj_this < N_THREAD_GPU) {
            for (int jj = 0; jj < nj_this; jj++) {
                dev_gravity_epsp_quad(eps2, ipos, spsh0[jj], spsh1[jj], spsh2[jj], accp);
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                dev_gravity_epsp_quad(eps2, ipos, spsh0[jj], spsh1[jj], spsh2[jj], accp);
            }
        }
        __syncthreads();
    }
}

// ---- 2-walk variant ----
__device__ void ForceKernel_SP_2walk(
    gpu_real4        spsh0[2][N_THREAD_GPU],
    gpu_real4        spsh1[2][N_THREAD_GPU],
    gpu_real4        spsh2[2][N_THREAD_GPU],
    const gpu_real3  ipos,
    const int        id_walk,
    const int        iwalk0,
    const int        iwalk1,
    const int2      *ij_disp,
    const SpjQuadGPU *spj,
    const int       *id_spj,
    gpu_real4       &accp,
    const gpu_real   eps2)
{
    const int jbeg0 = ij_disp[iwalk0].y;
    const int jbeg1 = ij_disp[iwalk1].y;
    const int jend0 = ij_disp[iwalk0 + 1].y;
    const int jend1 = ij_disp[iwalk1 + 1].y;
    const int nj0   = jend0 - jbeg0;
    const int nj1   = jend1 - jbeg1;

    const int nj_longer  = nj0 > nj1 ? nj0 : nj1;
    const int nj_shorter = nj0 > nj1 ? nj1 : nj0;
    const int walk_longer = nj0 > nj1 ? 0 : 1;
    const int jbeg_longer = nj0 > nj1 ? jbeg0 : jbeg1;
    const int mywalk = (id_walk == iwalk0) ? 0 : 1;

    const int tid = threadIdx.x;

    // Phase 1: both walks overlap
    for (int j = 0; j < nj_shorter; j += N_THREAD_GPU) {
        const int j_tmp = (j + tid < nj_shorter) ? j + tid : nj_shorter - 1;
        int adr0 = id_spj[jbeg0 + j_tmp];
        int adr1 = id_spj[jbeg1 + j_tmp];
        const gpu_real4 *src0 = (const gpu_real4 *)(spj + adr0);
        const gpu_real4 *src1 = (const gpu_real4 *)(spj + adr1);
        spsh0[0][tid] = src0[0];  spsh1[0][tid] = src0[1];  spsh2[0][tid] = src0[2];
        spsh0[1][tid] = src1[0];  spsh1[1][tid] = src1[1];  spsh2[1][tid] = src1[2];
        __syncthreads();

        int nj_this = nj_shorter - j;
        if (nj_this < N_THREAD_GPU) {
            for (int jj = 0; jj < nj_this; jj++) {
                dev_gravity_epsp_quad(eps2, ipos,
                                      spsh0[mywalk][jj], spsh1[mywalk][jj], spsh2[mywalk][jj],
                                      accp);
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                dev_gravity_epsp_quad(eps2, ipos,
                                      spsh0[mywalk][jj], spsh1[mywalk][jj], spsh2[mywalk][jj],
                                      accp);
            }
        }
        __syncthreads();
    }

    // Phase 2: only the longer walk remains
    for (int j = nj_shorter; j < nj_longer; j += N_THREAD_GPU) {
        const int j_tmp = (j + tid < nj_longer) ? j + tid : nj_longer - 1;
        int adr = id_spj[jbeg_longer + j_tmp];
        const gpu_real4 *src = (const gpu_real4 *)(spj + adr);
        spsh0[0][tid] = src[0];  spsh1[0][tid] = src[1];  spsh2[0][tid] = src[2];
        __syncthreads();

        int jrem = nj_longer - j;
        if (jrem < N_THREAD_GPU) {
            for (int jj = 0; jj < jrem; jj++) {
                if (mywalk == walk_longer)
                    dev_gravity_epsp_quad(eps2, ipos,
                                          spsh0[0][jj], spsh1[0][jj], spsh2[0][jj],
                                          accp);
            }
        } else {
#pragma unroll 32
            for (int jj = 0; jj < N_THREAD_GPU; jj++) {
                if (mywalk == walk_longer)
                    dev_gravity_epsp_quad(eps2, ipos,
                                          spsh0[0][jj], spsh1[0][jj], spsh2[0][jj],
                                          accp);
            }
        }
        __syncthreads();
    }
}

// ---- multi-walk fallback ----
__device__ void ForceKernel_SP_multiwalk(
    const gpu_real3    ipos,
    const int          id_walk,
    const int2        *ij_disp,
    const SpjQuadGPU  *spj,
    const int         *id_spj,
    gpu_real4         &accp,
    const gpu_real     eps2)
{
    const int j_head = ij_disp[id_walk].y;
    const int j_tail = ij_disp[id_walk + 1].y;

    for (int j = j_head; j < j_tail; j++) {
        int adr = id_spj[j];
        dev_gravity_epsp_quad(eps2, ipos,
                              spj[adr].posm, spj[adr].quad1, spj[adr].quad2,
                              accp);
    }
}

//======================================================================
//  __global__  ForceKernel_SP_Quad  (Phase 2: accumulates onto existing ForceGPU)
//======================================================================
__global__ void ForceKernel_SP_Quad(
    const int2         *ij_disp,
    const EpiGPU       *epi,
    const SpjQuadGPU   *spj,
    const int          *id_spj,
    ForceGPU           *force,
    const gpu_real      eps2)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;

    gpu_real3 ipos    = epi[tid].pos;
    int       id_walk = epi[tid].id_walk;

    // Read existing accumulated force from Phase 1 (EP-EP)
    gpu_real4 accp = force[tid].accp;

    // Select optimal kernel variant
    int t_head = blockDim.x * blockIdx.x;
    int t_tail = t_head + N_THREAD_GPU - 1;
    int nwalk_in_block = 1 + (epi[t_tail].id_walk - epi[t_head].id_walk);

    // SpjQuadGPU = 3 x gpu_real4.  Need 3 shared memory arrays.
    __shared__ gpu_real4 spsh0[2][N_THREAD_GPU];
    __shared__ gpu_real4 spsh1[2][N_THREAD_GPU];
    __shared__ gpu_real4 spsh2[2][N_THREAD_GPU];

    if (1 == nwalk_in_block) {
        ForceKernel_SP_1walk(spsh0[0], spsh1[0], spsh2[0],
                             ipos, id_walk, ij_disp, spj, id_spj,
                             accp, eps2);
    } else if (2 == nwalk_in_block) {
        int iwalk0 = epi[t_head].id_walk;
        int iwalk1 = epi[t_tail].id_walk;
        ForceKernel_SP_2walk(spsh0, spsh1, spsh2,
                             ipos, id_walk, iwalk0, iwalk1,
                             ij_disp, spj, id_spj,
                             accp, eps2);
    } else {
        ForceKernel_SP_multiwalk(ipos, id_walk, ij_disp, spj, id_spj,
                                 accp, eps2);
    }

    // Write back accumulated accp (ngb fields untouched -- already set by Phase 1)
    force[tid].accp = accp;
}

//======================================================================
//  Static GPU memory
//======================================================================
static cudaPointer<EpiGPU>      dev_epi;
static cudaPointer<EpjGPU>      dev_epj;
static cudaPointer<SpjQuadGPU>  dev_spj;
static cudaPointer<ForceGPU>    dev_force;
static cudaPointer<int2>        ij_disp_ep;
static cudaPointer<int2>        ij_disp_sp;
static cudaPointer<int>         dev_id_epj;
static cudaPointer<int>         dev_id_spj;
static bool init_call = true;


static double g_ref_pos[3] = {0., 0., 0.};
static const EPJGrav *g_epj_base  = nullptr;
static PS::S32        g_n_epj_tot = 0;

// CUDA streams for overlapping EP and SP data transfers / kernels
static cudaStream_t stream_ep     = nullptr;
static cudaStream_t stream_sp     = nullptr;
static cudaEvent_t  event_ep_done = nullptr;

static cudaEvent_t ev_ep_beg = nullptr, ev_ep_end = nullptr;
static cudaEvent_t ev_sp_beg = nullptr, ev_sp_end = nullptr;

static cudaEvent_t ev_bat_beg = nullptr, ev_bat_end = nullptr;
static double gpu_time_ep = 0.0, gpu_time_sp = 0.0;   // cumulative seconds (this rank)
static double gpu_time_bat = 0.0;                     // cumulative dispatch->retrieve span

//======================================================================
//  DispatchKernelIndex  (Quadrupole version)
//======================================================================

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
    const bool                 send_flag)
{
    assert(n_walk <= N_WALK_LIMIT);

    if (init_call) {
        dev_epi.allocate(NI_LIMIT);
        dev_force.allocate(NI_LIMIT);
        ij_disp_ep.allocate(N_WALK_LIMIT + 2);
        ij_disp_sp.allocate(N_WALK_LIMIT + 2);
        dev_epj.allocate(NJ_LIMIT);
        dev_spj.allocate(NJ_LIMIT);
        dev_id_epj.allocate(NJ_LIMIT);
        dev_id_spj.allocate(NJ_LIMIT);
        CUDA_SAFE_CALL(cudaStreamCreate(&stream_ep));
        CUDA_SAFE_CALL(cudaStreamCreate(&stream_sp));
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&event_ep_done, cudaEventDisableTiming));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_ep_beg));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_ep_end));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_sp_beg));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_sp_end));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_bat_beg));
        CUDA_SAFE_CALL(cudaEventCreate(&ev_bat_end));
        init_call = false;
    }

    //------------------------------------------------------------------
    //  send_flag == true:  Pack and transfer the global EPJ/SPJ arrays
    //------------------------------------------------------------------
    if (send_flag) {
        assert(n_epj_tot < NJ_LIMIT);
        assert(n_spj_tot < NJ_LIMIT);

        // Stash for GetEpjSortedBase (refreshed on every force call)
        g_epj_base  = epj;
        g_n_epj_tot = n_epj_tot;

        // Reference position = mean of the EPJ positions (double precision)
        {
            double sx = 0., sy = 0., sz = 0.;
#pragma omp parallel for reduction(+:sx,sy,sz)
            for (int i = 0; i < n_epj_tot; i++) {
                sx += epj[i].pos.x;  sy += epj[i].pos.y;  sz += epj[i].pos.z;
            }
            const double ninv = (n_epj_tot > 0) ? 1.0 / n_epj_tot : 0.0;
            g_ref_pos[0] = sx * ninv;  g_ref_pos[1] = sy * ninv;  g_ref_pos[2] = sz * ninv;
        }
        const double rx = g_ref_pos[0], ry = g_ref_pos[1], rz = g_ref_pos[2];

        // Pack EPJ (flat array of all EP j-particles)
#pragma omp parallel for
        for (int i = 0; i < n_epj_tot; i++) {
            dev_epj[i].posm.x    = (gpu_real)(epj[i].pos.x - rx);
            dev_epj[i].posm.y    = (gpu_real)(epj[i].pos.y - ry);
            dev_epj[i].posm.z    = (gpu_real)(epj[i].pos.z - rz);
            dev_epj[i].posm.w    = (gpu_real)epj[i].mass;
#ifdef USE_INDIVIDUAL_CUTOFF
            dev_epj[i].r_out     = (gpu_real)epj[i].r_out;
            dev_epj[i].r_search  = (gpu_real)epj[i].r_search;
#else
            dev_epj[i].r_out     = (gpu_real)EPIGrav::r_out;
            dev_epj[i].r_search  = (gpu_real)EPIGrav::r_search;
#endif
            dev_epj[i].id_local  = (int)epj[i].id_local;
            dev_epj[i].myrank    = (int)epj[i].myrank;
        }

        // Pack SPJ quadrupole (flat array of all SP j-particles)
#pragma omp parallel for
        for (int i = 0; i < n_spj_tot; i++) {
#ifdef USE_POLAR_COORDINATE
            dev_spj[i].posm.x  = (gpu_real)(spj[i].pos_car.x - rx);
            dev_spj[i].posm.y  = (gpu_real)(spj[i].pos_car.y - ry);
            dev_spj[i].posm.z  = (gpu_real)(spj[i].pos_car.z - rz);
#else
            dev_spj[i].posm.x  = (gpu_real)(spj[i].pos.x - rx);
            dev_spj[i].posm.y  = (gpu_real)(spj[i].pos.y - ry);
            dev_spj[i].posm.z  = (gpu_real)(spj[i].pos.z - rz);
#endif
            dev_spj[i].posm.w  = (gpu_real)spj[i].mass;
            dev_spj[i].quad1.x = (gpu_real)spj[i].quad.xx;
            dev_spj[i].quad1.y = (gpu_real)spj[i].quad.xy;
            dev_spj[i].quad1.z = (gpu_real)spj[i].quad.xz;
            dev_spj[i].quad1.w = (gpu_real)spj[i].quad.yy;
            dev_spj[i].quad2.x = (gpu_real)spj[i].quad.yz;
            dev_spj[i].quad2.y = (gpu_real)spj[i].quad.zz;
            // Pre-compute trace: xx + yy + zz
            // (matches the CPU code in gravity_kernel.hpp line 177)
            dev_spj[i].quad2.z = (gpu_real)(spj[i].quad.xx + spj[i].quad.yy + spj[i].quad.zz);
            dev_spj[i].quad2.w = (gpu_real)0;
        }

        // Transfer to device (async, EPJ/SPJ overlap on separate streams)
        dev_epj.htod(n_epj_tot, stream_ep);
        dev_spj.htod(n_spj_tot, stream_sp);
        return 0;
    }

    //------------------------------------------------------------------
    //  send_flag == false:  Pack per-walk data and launch kernels
    //------------------------------------------------------------------

    // Build displacement tables (separate for EP and SP)
    ij_disp_ep[0].x = 0;  ij_disp_ep[0].y = 0;
    ij_disp_sp[0].x = 0;  ij_disp_sp[0].y = 0;
    for (int k = 0; k < n_walk; k++) {
        ij_disp_ep[k + 1].x = ij_disp_ep[k].x + n_epi[k];
        ij_disp_ep[k + 1].y = ij_disp_ep[k].y + n_epj[k];
        ij_disp_sp[k + 1].x = ij_disp_sp[k].x + n_epi[k];
        ij_disp_sp[k + 1].y = ij_disp_sp[k].y + n_spj[k];
    }
    // Sentinel entry (for kernels that read one beyond n_walk)
    ij_disp_ep[n_walk + 1] = ij_disp_ep[n_walk];
    ij_disp_sp[n_walk + 1] = ij_disp_sp[n_walk];

    const int ni_tot    = ij_disp_ep[n_walk].x;
    const int nj_ep_tot = ij_disp_ep[n_walk].y;
    const int nj_sp_tot = ij_disp_sp[n_walk].y;

    assert(ni_tot    < NI_LIMIT);
    assert(nj_ep_tot < NJ_LIMIT);
    assert(nj_sp_tot < NJ_LIMIT);

    // Pad ni_tot to multiple of N_THREAD_GPU
    int ni_tot_reg = ni_tot;
    if (ni_tot_reg % N_THREAD_GPU) {
        ni_tot_reg = (ni_tot_reg / N_THREAD_GPU + 1) * N_THREAD_GPU;
    }

    // Pack EPI (same reference position as the j-particles sent with send_flag)
    const double rx = g_ref_pos[0], ry = g_ref_pos[1], rz = g_ref_pos[2];
#pragma omp parallel for
    for (int iw = 0; iw < n_walk; iw++) {
        int i_dst = ij_disp_ep[iw].x;
        for (int i = 0; i < n_epi[iw]; i++, i_dst++) {
            dev_epi[i_dst].pos.x     = (gpu_real)(epi[iw][i].pos.x - rx);
            dev_epi[i_dst].pos.y     = (gpu_real)(epi[iw][i].pos.y - ry);
            dev_epi[i_dst].pos.z     = (gpu_real)(epi[iw][i].pos.z - rz);
#ifdef USE_INDIVIDUAL_CUTOFF
            dev_epi[i_dst].r_out     = (gpu_real)epi[iw][i].r_out;
            dev_epi[i_dst].r_search  = (gpu_real)epi[iw][i].r_search;
#else
            dev_epi[i_dst].r_out     = (gpu_real)EPIGrav::r_out;
            dev_epi[i_dst].r_search  = (gpu_real)EPIGrav::r_search;
#endif
            dev_epi[i_dst].id_local  = (int)epi[iw][i].id_local;
            dev_epi[i_dst].id_walk   = iw;
            dev_epi[i_dst].myrank    = (int)epi[iw][i].myrank;
            dev_epi[i_dst].pad       = 0;
        }
    }
    // Pad sentinel EPI entries
    for (int i = ni_tot; i < ni_tot_reg; i++) {
        dev_epi[i].id_walk = n_walk;
    }

    // Pack EP index arrays
#pragma omp parallel for
    for (int iw = 0; iw < n_walk; iw++) {
        int j_dst = ij_disp_ep[iw].y;
        for (int j = 0; j < n_epj[iw]; j++, j_dst++) {
            dev_id_epj[j_dst] = id_epj[iw][j];
        }
    }

    // Pack SP index arrays
#pragma omp parallel for
    for (int iw = 0; iw < n_walk; iw++) {
        int j_dst = ij_disp_sp[iw].y;
        for (int j = 0; j < n_spj[iw]; j++, j_dst++) {
            dev_id_spj[j_dst] = id_spj[iw][j];
        }
    }

    const gpu_real eps2 = (gpu_real)FPGrav::eps2;
    int nblocks  = ni_tot_reg / N_THREAD_GPU;
    int nthreads = N_THREAD_GPU;

    // --- Stream EP: EP data transfer + EP kernel ---
    CUDA_SAFE_CALL(cudaEventRecord(ev_bat_beg, stream_ep));  // batch (dispatch->retrieve) start
    ij_disp_ep.htod(n_walk + 2, stream_ep);
    dev_epi.htod(ni_tot_reg, stream_ep);       // referenced by both EP and SP kernels
    dev_id_epj.htod(nj_ep_tot, stream_ep);

    // Phase 1: EP-EP kernel (initializes ForceGPU)
    CUDA_SAFE_CALL(cudaEventRecord(ev_ep_beg, stream_ep));
    ForceKernel_EP<<<nblocks, nthreads, 0, stream_ep>>>(
        ij_disp_ep, dev_epi, dev_epj, dev_id_epj, dev_force, eps2);
    CUDA_SAFE_CALL(cudaEventRecord(ev_ep_end, stream_ep));

    CUDA_SAFE_CALL(cudaEventRecord(event_ep_done, stream_ep));

    // --- Stream SP: SP data transfer + wait EP + SP kernel ---
    // SP index transfer overlaps with EP kernel execution
    ij_disp_sp.htod(n_walk + 2, stream_sp);
    dev_id_spj.htod(nj_sp_tot, stream_sp);

    // SP kernel must wait for EP kernel (reads force[] that EP initialized,
    // and reads dev_epi transferred on stream_ep)
    CUDA_SAFE_CALL(cudaStreamWaitEvent(stream_sp, event_ep_done, 0));

    // Phase 2: EP-SP quadrupole kernel (accumulates onto existing ForceGPU)
    // (ev_sp_beg is recorded AFTER the wait so the EP wait time is excluded)
    CUDA_SAFE_CALL(cudaEventRecord(ev_sp_beg, stream_sp));
    ForceKernel_SP_Quad<<<nblocks, nthreads, 0, stream_sp>>>(
        ij_disp_sp, dev_epi, dev_spj, dev_id_spj, dev_force, eps2);
    CUDA_SAFE_CALL(cudaEventRecord(ev_sp_end, stream_sp));
    CUDA_SAFE_CALL(cudaEventRecord(ev_bat_end, stream_sp));  // batch (dispatch->retrieve) end

    return 0;
}

//======================================================================
//  RetrieveKernel  --  copy results back to ForceGrav with negation
//======================================================================

PS::S32 RetrieveKernel(
    const PS::S32    tag,
    const PS::S32    n_walk,
    const PS::S32   *ni,
    ForceGrav      **force)
{
    int ni_tot = 0;
    for (int k = 0; k < n_walk; k++) {
        ni_tot += ni[k];
    }

    CUDA_SAFE_CALL(cudaStreamSynchronize(stream_sp));

    {
        float ms;
        CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_ep_beg, ev_ep_end));
        gpu_time_ep += (double)ms * 1e-3;
        CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_sp_beg, ev_sp_end));
        gpu_time_sp += (double)ms * 1e-3;
        CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_bat_beg, ev_bat_end));
        gpu_time_bat += (double)ms * 1e-3;
    }

    dev_force.dtoh(ni_tot);

    int walk_offset[n_walk + 1];
    walk_offset[0] = 0;
    for (int k = 0; k < n_walk; k++) {
        walk_offset[k + 1] = walk_offset[k] + ni[k];
    }

#pragma omp parallel for
    for (int iw = 0; iw < n_walk; iw++) {
        int n_cnt = walk_offset[iw];
        for (int i = 0; i < ni[iw]; i++, n_cnt++) {
            force[iw][i].acc.x  = -(PS::F64)dev_force[n_cnt].accp.x;
            force[iw][i].acc.y  = -(PS::F64)dev_force[n_cnt].accp.y;
            force[iw][i].acc.z  = -(PS::F64)dev_force[n_cnt].accp.z;
            force[iw][i].phi    = -(PS::F64)dev_force[n_cnt].accp.w;
            force[iw][i].neighbor.number = dev_force[n_cnt].ngb_num;
            force[iw][i].neighbor.rank   = dev_force[n_cnt].rank_sum;
            force[iw][i].neighbor.id_max = dev_force[n_cnt].id_max;
            force[iw][i].neighbor.id_min = dev_force[n_cnt].id_min;
            for (int k = 0; k < NGB_LIST_MAX; k++)
                force[iw][i].neighbor.ngb_adr[k] = dev_force[n_cnt].ngb_adr[k];
        }
    }
    return 0;
}

//======================================================================
//  GetEpjSortedBase -- epj entity array of the last send_flag dispatch
//  (ForceGPU::ngb_adr indexes into this array; see force_gpu_cuda.hpp)
//======================================================================
const EPJGrav * GetEpjSortedBase(PS::S32 & n_epj_tot)
{
    assert(g_epj_base != nullptr);
    n_epj_tot = g_n_epj_tot;
    return g_epj_base;
}

//======================================================================
//  getGpuKernelTime -- accessor for the cudaEvent-measured kernel time
//======================================================================
void getGpuKernelTime(double & t_ep, double & t_sp, double & t_bat)
{
    t_ep  = gpu_time_ep;
    t_sp  = gpu_time_sp;
    t_bat = gpu_time_bat;
}

//======================================================================
//  getGpuMemInfo -- current device memory usage [GiB] via cudaMemGetInfo
//  (device-wide; with MPS all ranks sharing a GPU see the same numbers)
//======================================================================
void getGpuMemInfo(double & used_GB, double & total_GB)
{
    size_t free_b = 0, total_b = 0;
    CUDA_SAFE_CALL(cudaMemGetInfo(&free_b, &total_b));
    used_GB  = (double)(total_b - free_b) / (1024. * 1024. * 1024.);
    total_GB = (double)total_b / (1024. * 1024. * 1024.);
}
