// ==========================================================================
//  Uses FDPS Index-based dispatch (MULTI_WALK_INDEX).
//  Two-phase execution:
//    Phase 1: ForceKernel_EP  -- EP-EP gravity with neighbor tracking
//    Phase 2: ForceKernel_SP  -- EP-SP monopole gravity (accumulates)
// ==========================================================================

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <particle_simulator.hpp>
#include "cuda_pointer.h"
#include "force_gpu_cuda.hpp"


// ======================================================================
//  Device helper: EP-EP gravity with distance clamping + neighbor tracking
// ======================================================================
__device__ __forceinline__
void dev_gravity_epep(
    const gpu_real   eps2,
    const gpu_real3  ipos,
    const gpu_real   i_r_out,
    const gpu_real   i_r_search,
    const int        i_id_local,
    const int        i_myrank,
    const gpu_real4  jposm,         // (x, y, z, mass)
    const gpu_real   j_r_out,
    const gpu_real   j_r_search,
    const int        j_id_local,
    const int        j_myrank,
    const int        j_adr,         // index of this j in the epj entity array
    gpu_real4       &accp,
    int             &ngb_num,
    int             &id_min,
    int             &id_max,
    int             &rank_sum,
    int            (&ngb_adr)[NGB_LIST_MAX])
{
    // displacement: i - j  (FROM j TO i)
    gpu_real dx = ipos.x - jposm.x;
    gpu_real dy = ipos.y - jposm.y;
    gpu_real dz = ipos.z - jposm.z;

    // individual cutoff: max of both particles' radii
    gpu_real rout    = (i_r_out > j_r_out) ? i_r_out : j_r_out;
    gpu_real rsearch = (i_r_search > j_r_search) ? i_r_search : j_r_search;
    gpu_real rout2    = rout * rout;
    gpu_real rsearch2 = rsearch * rsearch * (gpu_real)1.0201;  // safety factor

    gpu_real r2_real = dx * dx + dy * dy + dz * dz + eps2;
    gpu_real r2      = (r2_real > rout2) ? r2_real : rout2;    // clamp to cutoff

    gpu_real r_inv = GPU_RSQRT(r2 + GPU_EPS_TINY);
    // Newton-Raphson refinement (matching CPU code)
    gpu_real tmp = (gpu_real)3.0 - r2 * (r_inv * r_inv);
    r_inv *= (tmp * (gpu_real)0.5);

    gpu_real r2_inv = r_inv * r_inv;
    gpu_real pot    = r_inv * jposm.w;          // mass / r

    // accumulate acceleration (AWAY from j) and potential
    accp.x += pot * r2_inv * dx;
    accp.y += pot * r2_inv * dy;
    accp.z += pot * r2_inv * dz;
    accp.w += pot;

    // neighbor tracking
    if (r2_real < rsearch2) {
        if (i_id_local != j_id_local || i_myrank != j_myrank) {
            // Record the epj index of the first NGB_LIST_MAX neighbors
            // (consumed by the CPU fast path in correctForceLong)
            if (ngb_num < NGB_LIST_MAX) ngb_adr[ngb_num] = j_adr;
            ngb_num++;
            if (j_id_local > id_max) id_max = j_id_local;
            if (j_id_local < id_min) id_min = j_id_local;
            int dr = i_myrank - j_myrank;
            rank_sum += (dr < 0) ? -dr : dr;
        }
    }
}

// ======================================================================
//  Device helper: EP-SP monopole gravity
// ======================================================================
__device__ __forceinline__
void dev_gravity_epsp_mono(
    const gpu_real   eps2,
    const gpu_real3  ipos,
    const gpu_real4  jposm,         // SPJ (x, y, z, mass)
    gpu_real4       &accp)
{
    // displacement: i - j  (FROM j TO i)
    gpu_real dx = ipos.x - jposm.x;
    gpu_real dy = ipos.y - jposm.y;
    gpu_real dz = ipos.z - jposm.z;

    gpu_real r2 = dx * dx + dy * dy + dz * dz + eps2 + GPU_EPS_TINY;
    gpu_real r_inv = GPU_RSQRT(r2);
    // Newton-Raphson refinement
    gpu_real tmp = (gpu_real)3.0 - r2 * (r_inv * r_inv);
    r_inv *= (tmp * (gpu_real)0.5);
    gpu_real r2_inv = r_inv * r_inv;
    gpu_real pot    = r_inv * jposm.w;

    // accumulate (AWAY from j, matching EPEP convention)
    accp.x += pot * r2_inv * dx;
    accp.y += pot * r2_inv * dy;
    accp.z += pot * r2_inv * dz;
    accp.w += pot;
}

// ======================================================================
//  Phase 1 kernel: EP-EP interaction
//  Initializes ForceGPU, computes EP-EP gravity + neighbor tracking
// ======================================================================
__global__ void ForceKernel_EP(
    const int2          *ij_disp,
    const EpiGPU      *epi,
    const EpjGPU      *epj,
    const int           *id_epj,
    ForceGPU          *force,
    const gpu_real       eps2)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int lid = threadIdx.x;

    // load i-particle data
    gpu_real3 ipos       = epi[tid].pos;
    gpu_real  i_r_out    = epi[tid].r_out;
    gpu_real  i_r_search = epi[tid].r_search;
    int       i_id_local = epi[tid].id_local;
    int       i_myrank   = epi[tid].myrank;
    int       id_walk    = epi[tid].id_walk;

    // initialize accumulators
    gpu_real4 accp = MAKE_GPU_REAL4(0.0, 0.0, 0.0, 0.0);
    int ngb_num  = 0;
    int id_min   = INT_MAX;
    int id_max   = -1;
    int rank_sum = 0;
    int ngb_adr[NGB_LIST_MAX];
#pragma unroll
    for (int k = 0; k < NGB_LIST_MAX; k++) ngb_adr[k] = -1;

    // EP-EP j-loop via index array
    const int j_head = ij_disp[id_walk].x;
    const int j_tail = ij_disp[id_walk + 1].x;

    // Check if all threads in block share the same walk
    int t_head = blockDim.x * blockIdx.x;
    int t_tail = t_head + N_THREAD_GPU - 1;
    int nwalk_in_block = 1 + (epi[t_tail].id_walk - epi[t_head].id_walk);

    // Shared memory tile: EpjGPU = 2 x gpu_real4 (+ parallel epj-index tile)
    __shared__ gpu_real4 jpsh[N_THREAD_GPU];   // posm
    __shared__ gpu_real4 jpsh2[N_THREAD_GPU];  // (r_out, r_search, id, rank)
    __shared__ int       adrsh[N_THREAD_GPU];  // epj index of each tile entry

    if (nwalk_in_block == 1) {
        // Optimized path: all threads share the same j-list
        for (int j = j_head; j < j_tail; j += N_THREAD_GPU) {
            // Cooperative load into shared memory
            int j_idx = j + lid;
            int adr = (j_idx < j_tail) ? id_epj[j_idx] : id_epj[j_tail - 1];
            const gpu_real4 *src = (const gpu_real4 *)(epj + adr);
            jpsh[lid]  = src[0];
            jpsh2[lid] = src[1];
            adrsh[lid] = adr;    // tail-clamp duplicates never iterated
            __syncthreads();

            int nj_this = j_tail - j;
            int nj_loop = (nj_this < N_THREAD_GPU) ? nj_this : N_THREAD_GPU;

            for (int jj = 0; jj < nj_loop; jj++) {
                gpu_real4 jp  = jpsh[jj];
                gpu_real4 jp2 = jpsh2[jj];
                int j_id_local, j_rank_local;
                // Extract the int id/rank fields from the second gpu_real4
                // word (precision-agnostic; see force_gpu_cuda.hpp)
                unpack_epj_id_rank(jp2, j_id_local, j_rank_local);
                dev_gravity_epep(
                    eps2,
                    ipos, i_r_out, i_r_search, i_id_local, i_myrank,
                    jp, jp2.x, jp2.y, j_id_local, j_rank_local, adrsh[jj],
                    accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
            }
            __syncthreads();
        }
    } else {
        // Fallback: threads have different walks, use direct global memory
        for (int j = j_head; j < j_tail; j++) {
            int adr = id_epj[j];
            EpjGPU jpdata = epj[adr];

            dev_gravity_epep(
                eps2,
                ipos, i_r_out, i_r_search, i_id_local, i_myrank,
                jpdata.posm, jpdata.r_out, jpdata.r_search,
                jpdata.id_local, jpdata.myrank, adr,
                accp, ngb_num, id_min, id_max, rank_sum, ngb_adr);
        }
    }

    // write results (Phase 1 initializes force)
    force[tid].accp     = accp;
    force[tid].ngb_num  = ngb_num;
    force[tid].id_min   = id_min;
    force[tid].id_max   = id_max;
    force[tid].rank_sum = rank_sum;
#pragma unroll
    for (int k = 0; k < NGB_LIST_MAX; k++) force[tid].ngb_adr[k] = ngb_adr[k];
}

// ======================================================================
//  Phase 2 kernel: EP-SP monopole interaction
//  Accumulates onto existing ForceGPU (adds to accp from Phase 1)
// ======================================================================
__global__ void ForceKernel_SP(
    const int2          *ij_disp,
    const EpiGPU      *epi,
    const SpjMonoGPU  *spj,
    const int           *id_spj,
    ForceGPU          *force,
    const gpu_real       eps2)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int lid = threadIdx.x;

    // load i-particle position
    gpu_real3 ipos    = epi[tid].pos;
    int       id_walk = epi[tid].id_walk;

    // load existing accumulated accp from Phase 1
    gpu_real4 accp = force[tid].accp;

    // EP-SP j-loop via index array
    const int j_head = ij_disp[id_walk].x;
    const int j_tail = ij_disp[id_walk + 1].x;

    // Check if all threads in block share the same walk
    int t_head = blockDim.x * blockIdx.x;
    int t_tail = t_head + N_THREAD_GPU - 1;
    int nwalk_in_block = 1 + (epi[t_tail].id_walk - epi[t_head].id_walk);

    // SpjMonoGPU = 1 x gpu_real4
    __shared__ gpu_real4 spsh[N_THREAD_GPU];

    if (nwalk_in_block == 1) {
        // Optimized path: all threads share the same j-list
        for (int j = j_head; j < j_tail; j += N_THREAD_GPU) {
            int j_idx = j + lid;
            int adr = (j_idx < j_tail) ? id_spj[j_idx] : id_spj[j_tail - 1];
            spsh[lid] = spj[adr].posm;
            __syncthreads();

            int nj_this = j_tail - j;
            int nj_loop = (nj_this < N_THREAD_GPU) ? nj_this : N_THREAD_GPU;

            for (int jj = 0; jj < nj_loop; jj++) {
                dev_gravity_epsp_mono(eps2, ipos, spsh[jj], accp);
            }
            __syncthreads();
        }
    } else {
        // Fallback: threads have different walks, use direct global memory
        for (int j = j_head; j < j_tail; j++) {
            int adr = id_spj[j];
            gpu_real4 jposm = spj[adr].posm;
            dev_gravity_epsp_mono(eps2, ipos, jposm, accp);
        }
    }

    // accumulate back (only accp changes; neighbor info stays from Phase 1)
    force[tid].accp = accp;
}

// ======================================================================
//  Host-side device memory (persistent across calls)
// ======================================================================
static cudaPointer<EpiGPU>      dev_epi;
static cudaPointer<EpjGPU>      dev_epj;
static cudaPointer<SpjMonoGPU>  dev_spj;
static cudaPointer<ForceGPU>    dev_force;
static cudaPointer<int2>          dev_ij_disp_ep;
static cudaPointer<int2>          dev_ij_disp_sp;
static cudaPointer<int>           dev_id_epj;
static cudaPointer<int>           dev_id_spj;
static bool                       dev_init_call = true;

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
static bool   sp_timed    = false;
static double gpu_time_ep = 0.0, gpu_time_sp = 0.0;   // cumulative seconds (this rank)
static double gpu_time_bat = 0.0;                     // cumulative dispatch->retrieve span

// ======================================================================
//  DispatchKernelIndex  (monopole version)
// ======================================================================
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
    const bool                 send_flag)
{
    assert(n_walk <= N_WALK_LIMIT);

    // ------------------------------------------------------------------
    //  First-call allocation
    // ------------------------------------------------------------------
    if (dev_init_call) {
        dev_epi.allocate(NI_LIMIT);
        dev_epj.allocate(NJ_LIMIT);
        dev_spj.allocate(NJ_LIMIT);
        dev_force.allocate(NI_LIMIT);
        dev_ij_disp_ep.allocate(N_WALK_LIMIT + 2);
        dev_ij_disp_sp.allocate(N_WALK_LIMIT + 2);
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
        dev_init_call = false;
    }

    // ------------------------------------------------------------------
    //  send_flag == true:  copy flat j-particle arrays to GPU
    // ------------------------------------------------------------------
    if (send_flag) {
        // Stash for GetEpjSortedBase (refreshed on every force call)
        g_epj_base  = epj;
        g_n_epj_tot = n_epj_tot;

        assert(n_epj_tot < NJ_LIMIT);
        assert(n_spj_tot < NJ_LIMIT);

        // Reference position = mean of the EPJ positions (double precision)
        {
            double sx = 0., sy = 0., sz = 0.;
            for (int j = 0; j < n_epj_tot; j++) {
                sx += epj[j].pos.x;  sy += epj[j].pos.y;  sz += epj[j].pos.z;
            }
            const double ninv = (n_epj_tot > 0) ? 1.0 / n_epj_tot : 0.0;
            g_ref_pos[0] = sx * ninv;  g_ref_pos[1] = sy * ninv;  g_ref_pos[2] = sz * ninv;
        }
        const double rx = g_ref_pos[0], ry = g_ref_pos[1], rz = g_ref_pos[2];

        // copy EPJ particles
        for (int j = 0; j < n_epj_tot; j++) {
            dev_epj[j].posm.x    = (gpu_real)(epj[j].pos.x - rx);
            dev_epj[j].posm.y    = (gpu_real)(epj[j].pos.y - ry);
            dev_epj[j].posm.z    = (gpu_real)(epj[j].pos.z - rz);
            dev_epj[j].posm.w    = (gpu_real)epj[j].mass;
#ifdef USE_INDIVIDUAL_CUTOFF
            dev_epj[j].r_out     = (gpu_real)epj[j].r_out;
            dev_epj[j].r_search  = (gpu_real)epj[j].r_search;
#else
            dev_epj[j].r_out     = (gpu_real)EPIGrav::r_out;
            dev_epj[j].r_search  = (gpu_real)EPIGrav::r_search;
#endif
            dev_epj[j].id_local  = epj[j].id_local;
            dev_epj[j].myrank    = epj[j].myrank;
        }
        dev_epj.htod(n_epj_tot, stream_ep);

        // copy SPJ (monopole) particles
        for (int j = 0; j < n_spj_tot; j++) {
#ifdef USE_POLAR_COORDINATE
            dev_spj[j].posm.x = (gpu_real)(spj[j].pos_car.x - rx);
            dev_spj[j].posm.y = (gpu_real)(spj[j].pos_car.y - ry);
            dev_spj[j].posm.z = (gpu_real)(spj[j].pos_car.z - rz);
#else
            dev_spj[j].posm.x = (gpu_real)(spj[j].pos.x - rx);
            dev_spj[j].posm.y = (gpu_real)(spj[j].pos.y - ry);
            dev_spj[j].posm.z = (gpu_real)(spj[j].pos.z - rz);
#endif
            dev_spj[j].posm.w = (gpu_real)spj[j].mass;
        }
        dev_spj.htod(n_spj_tot, stream_sp);

        return 0;
    }

    // ------------------------------------------------------------------
    //  send_flag == false:  copy i-particles, build index arrays, launch
    // ------------------------------------------------------------------

    // Build displacement tables for EP and SP index arrays
    dev_ij_disp_ep[0].x = 0;
    dev_ij_disp_sp[0].x = 0;
    for (int k = 0; k < n_walk; k++) {
        dev_ij_disp_ep[k + 1].x = dev_ij_disp_ep[k].x + n_epj[k];
        dev_ij_disp_sp[k + 1].x = dev_ij_disp_sp[k].x + n_spj[k];
    }
    // sentinel entry
    dev_ij_disp_ep[n_walk + 1] = dev_ij_disp_ep[n_walk];
    dev_ij_disp_sp[n_walk + 1] = dev_ij_disp_sp[n_walk];

    const int nj_ep_tot = dev_ij_disp_ep[n_walk].x;
    const int nj_sp_tot = dev_ij_disp_sp[n_walk].x;
    assert(nj_ep_tot < NJ_LIMIT);
    assert(nj_sp_tot < NJ_LIMIT);

    // Count total i-particles and round up to warp multiple
    int ni_tot = 0;
    for (int k = 0; k < n_walk; k++) {
        ni_tot += n_epi[k];
    }
    int ni_tot_reg = ni_tot;
    if (ni_tot_reg % N_THREAD_GPU) {
        ni_tot_reg = ((ni_tot_reg / N_THREAD_GPU) + 1) * N_THREAD_GPU;
    }
    assert(ni_tot_reg < NI_LIMIT);

    // Copy i-particles to host-side pinned buffer
    // (same reference position as the j-particles sent with send_flag)
    const double rx = g_ref_pos[0], ry = g_ref_pos[1], rz = g_ref_pos[2];
    int i_dst = 0;
    for (int iw = 0; iw < n_walk; iw++) {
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
            dev_epi[i_dst].id_local  = epi[iw][i].id_local;
            dev_epi[i_dst].id_walk   = iw;
            dev_epi[i_dst].myrank    = epi[iw][i].myrank;
            dev_epi[i_dst].pad       = 0;
        }
    }
    // pad remaining threads to point at the last walk (sentinel)
    for (int i = ni_tot; i < ni_tot_reg; i++) {
        dev_epi[i].pos       = dev_epi[ni_tot - 1].pos;
        dev_epi[i].r_out     = 0;
        dev_epi[i].r_search  = 0;
        dev_epi[i].id_local  = -1;
        dev_epi[i].id_walk   = n_walk;   // points at sentinel
        dev_epi[i].myrank    = 0;
        dev_epi[i].pad       = 0;
    }

    // Copy EP index arrays (per-walk -> flat)
    for (int iw = 0; iw < n_walk; iw++) {
        int j_dst = dev_ij_disp_ep[iw].x;
        for (int j = 0; j < n_epj[iw]; j++, j_dst++) {
            dev_id_epj[j_dst] = id_epj[iw][j];
        }
    }

    // Copy SP index arrays (per-walk -> flat)
    for (int iw = 0; iw < n_walk; iw++) {
        int j_dst = dev_ij_disp_sp[iw].x;
        for (int j = 0; j < n_spj[iw]; j++, j_dst++) {
            dev_id_spj[j_dst] = id_spj[iw][j];
        }
    }

    // ------------------------------------------------------------------
    //  Async dual-stream transfer + kernel launch
    // ------------------------------------------------------------------
    const gpu_real eps2 = (gpu_real)FPGrav::eps2;
    int nblocks  = ni_tot_reg / N_THREAD_GPU;
    int nthreads = N_THREAD_GPU;

    // --- Stream EP: EP data transfer + EP kernel ---
    CUDA_SAFE_CALL(cudaEventRecord(ev_bat_beg, stream_ep));  // batch (dispatch->retrieve) start
    dev_ij_disp_ep.htod(n_walk + 2, stream_ep);
    dev_epi.htod(ni_tot_reg, stream_ep);       // referenced by both EP and SP kernels
    dev_id_epj.htod(nj_ep_tot, stream_ep);

    CUDA_SAFE_CALL(cudaEventRecord(ev_ep_beg, stream_ep));
    ForceKernel_EP<<<nblocks, nthreads, 0, stream_ep>>>(
        dev_ij_disp_ep, dev_epi, dev_epj, dev_id_epj, dev_force, eps2);
    CUDA_SAFE_CALL(cudaEventRecord(ev_ep_end, stream_ep));

    CUDA_SAFE_CALL(cudaEventRecord(event_ep_done, stream_ep));

    // --- Stream SP: SP data transfer + wait EP + SP kernel ---
    // SP index transfer overlaps with EP kernel execution
    if (nj_sp_tot > 0) {
        dev_ij_disp_sp.htod(n_walk + 2, stream_sp);
        dev_id_spj.htod(nj_sp_tot, stream_sp);

        // SP kernel must wait for EP kernel (reads force[] that EP initialized,
        // and reads dev_epi transferred on stream_ep)
        CUDA_SAFE_CALL(cudaStreamWaitEvent(stream_sp, event_ep_done, 0));

        // (ev_sp_beg is recorded AFTER the wait so the EP wait time is excluded)
        CUDA_SAFE_CALL(cudaEventRecord(ev_sp_beg, stream_sp));
        ForceKernel_SP<<<nblocks, nthreads, 0, stream_sp>>>(
            dev_ij_disp_sp, dev_epi, dev_spj, dev_id_spj, dev_force, eps2);
        CUDA_SAFE_CALL(cudaEventRecord(ev_sp_end, stream_sp));
        CUDA_SAFE_CALL(cudaEventRecord(ev_bat_end, stream_sp));  // batch end (after SP)
        sp_timed = true;
    } else {
        CUDA_SAFE_CALL(cudaEventRecord(ev_bat_end, stream_ep));  // batch end (EP only)
    }

    return 0;
}

// ======================================================================
//  RetrieveKernel  -- copy results from GPU back to host ForceGrav
// ======================================================================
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
    // Synchronize both streams: SP kernel may not have been launched
    // (nj_sp_tot == 0), so sync both to be safe
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream_ep));
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream_sp));

    // Harvest the true GPU kernel times of the batch just completed
    // (events were recorded by the matching DispatchKernelIndex call).
    {
        float ms;
        CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_ep_beg, ev_ep_end));
        gpu_time_ep += (double)ms * 1e-3;
        if (sp_timed) {
            CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_sp_beg, ev_sp_end));
            gpu_time_sp += (double)ms * 1e-3;
            sp_timed = false;
        }
        CUDA_SAFE_CALL(cudaEventElapsedTime(&ms, ev_bat_beg, ev_bat_end));
        gpu_time_bat += (double)ms * 1e-3;
    }

    dev_force.dtoh(ni_tot);

    int n = 0;
    for (int iw = 0; iw < n_walk; iw++) {
        for (int i = 0; i < ni[iw]; i++, n++) {
            // negate to match CPU's  force -= accumulated
            force[iw][i].acc.x = -(PS::F64)dev_force[n].accp.x;
            force[iw][i].acc.y = -(PS::F64)dev_force[n].accp.y;
            force[iw][i].acc.z = -(PS::F64)dev_force[n].accp.z;
            force[iw][i].phi   = -(PS::F64)dev_force[n].accp.w;

            // neighbor info
            force[iw][i].neighbor.number = dev_force[n].ngb_num;
            force[iw][i].neighbor.id_min = dev_force[n].id_min;
            force[iw][i].neighbor.id_max = dev_force[n].id_max;
            force[iw][i].neighbor.rank   = dev_force[n].rank_sum;
            for (int k = 0; k < NGB_LIST_MAX; k++)
                force[iw][i].neighbor.ngb_adr[k] = dev_force[n].ngb_adr[k];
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
