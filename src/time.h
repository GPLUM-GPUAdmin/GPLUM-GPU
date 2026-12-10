#pragma once

#include <cmath>            // sqrt (std deviation across ranks)
#include <iomanip>          // setprecision (per-line rank statistics)
#include <sstream>          // ostringstream (per-line rank statistics)
#include <sys/resource.h>   // getrusage (peak RSS)

#ifdef WTIME_BARRIER
#define WTIME_SYNC() PS::Comm::barrier()
#else
#define WTIME_SYNC() ((void)0)
#endif

#if defined(WEIGHTED_DECOMP) && !defined(CALC_WTIME)
#error "WEIGHTED_DECOMP requires calc_time = yes (CALC_WTIME): the per-rank domain weight is measured with the self timers."
#endif

#if defined(CALC_WTIME) && defined(ENABLE_GPU_CUDA)
void getGpuKernelTime(double & t_ep, double & t_sp, double & t_bat);
#endif
#ifdef ENABLE_GPU_CUDA
void getGpuMemInfo(double & used_GB, double & total_GB);
#endif

inline PS::F64 getStdDevOverRanks(PS::F64 val, PS::F64 avg, PS::S32 n_proc) {
    PS::F64 var = PS::Comm::getSum(val * val) / n_proc - avg * avg;
    return (var > 0.) ? std::sqrt(var) : 0.;
}

inline PS::F64 getPeakHostMemory_GB() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (PS::F64)ru.ru_maxrss / (1024. * 1024. * 1024.);
#else
    return (PS::F64)ru.ru_maxrss / (1024. * 1024.);
#endif
}

class Wtime{
public:
    PS::F64 init;
    PS::F64 now;

    PS::F64 soft;
    PS::F64 hard;
    PS::F64 soft_step;
    PS::F64 hard_step;

    PS::F64 start_soft;
    PS::F64 end_soft;
    PS::F64 start_hard;
    PS::F64 end_hard;

#ifdef CALC_WTIME
    PS::F64 calc_soft_force;
    PS::F64 neighbor_search;
    PS::F64 calc_hard_force;
    PS::F64 create_cluster;
    PS::F64 communication;
    PS::F64 output;
    PS::F64 calc_soft_force_step;
    PS::F64 neighbor_search_step;
    PS::F64 calc_hard_force_step;
    PS::F64 create_cluster_step;
    PS::F64 communication_step;
    PS::F64 output_step;

    PS::F64 calc_soft_force_self;
    PS::F64 neighbor_search_self;
    PS::F64 calc_hard_force_self;
    PS::F64 create_cluster_self;
    PS::F64 communication_self;
    PS::F64 output_self;

    // Own work with no collective inside (comparable across ranks):
    PS::F64 calc_hard_force_own;    // HardSystem::timeIntegrate only
    PS::F64 calc_hard_force_wait;   // reduction after the hard integration
    PS::F64 create_cluster_own;     // cluster construction minus MPI waits
    PS::F64 create_cluster_wait;    // MPI waits + allreduces in cluster construction
    PS::F64 merge_sync_wait;        // energy sum, boundary removal and merge between the
                                    // neighbor search and the re-calculation (collectives only:
                                    // absorbs the neighbor-search imbalance; not in Self Times)

    // Hard-part tail diagnostics: sum over steps of the per-step maximum over
    // ranks of the integration time (what every rank waits for), the longest
    // single cluster per step (sum) and the longest cluster of the run.
    PS::F64 hard_stepmax_sum;          // sum_step max_rank(own)
    PS::F64 cluster_longest_sum;       // sum_step (longest cluster on this rank)
    PS::F64 cluster_longest_run;       // longest single cluster of the run on this rank
    PS::S32 cluster_longest_run_n;     // its size
    PS::S32 cluster_longest_run_ncol;  // its collisions
    PS::S64 cluster_longest_run_step;  // its step
    void noteHardStep(const PS::F64 own_stepmax, const PS::F64 t_cl, const PS::S32 n_cl,
                      const PS::S32 ncol_cl, const PS::S64 istep) {
        hard_stepmax_sum    += own_stepmax;
        cluster_longest_sum += t_cl;
        if ( t_cl > cluster_longest_run ) {
            cluster_longest_run = t_cl; cluster_longest_run_n = n_cl;
            cluster_longest_run_ncol = ncol_cl; cluster_longest_run_step = istep;
        }
    }

    // FDPS cost of the soft re-calculation after collisions (share of the "Tree For Force" items below), and how many of them reused the lists.
    static const PS::S32 N_RECALC = 10;
    PS::F64 recalc_val[N_RECALC];
    PS::S64 n_recalc, n_recalc_reuse;
    void addRecalcProfile(const PS::TimeProfile & t1, const PS::TimeProfile & s1,
                          const PS::TimeProfile & t0, const PS::TimeProfile & s0,
                          const bool reuse) {
        recalc_val[0] += t1.calc_force_all - t0.calc_force_all;
        recalc_val[1] += t1.construct_lt - t0.construct_lt;
        recalc_val[2] += t1.construct_gt - t0.construct_gt;
        recalc_val[3] += t1.let_communication_1 - t0.let_communication_1;
        recalc_val[4] += t1.construct_interaction_list - t0.construct_interaction_list;
        recalc_val[5] += t1.calculate_force - t0.calculate_force;
        recalc_val[6] += s1.exchange_particle - s0.exchange_particle;
        recalc_val[7] += t1.let_comm_allgather_1 - t0.let_comm_allgather_1;
        recalc_val[8] += t1.let_comm_exchange_n_1 - t0.let_comm_exchange_n_1;
        recalc_val[9] += t1.let_comm_data_1 - t0.let_comm_data_1;
        n_recalc ++;
        if ( reuse ) n_recalc_reuse ++;
    }

    PS::F64 laptime;

    PS::F64 lap(PS::F64 time_now){
        PS::F64 time = time_now - laptime;
        laptime = time_now;
        return time;
    }

    PS::F64 peek(PS::F64 time_now) const { return time_now - laptime; }

    PS::F64 selfWorkTotal() const {
        return calc_hard_force_self + create_cluster_self + communication_self
             + calc_soft_force_self + neighbor_search_self;
    }

    static PS::F64 softOwnWork(const PS::TimeProfile & tp, const PS::TimeProfile & sp) {
        return tp.sort_particle_lt + tp.link_cell_lt + tp.set_moment_lt
             + tp.construct_gt + tp.set_moment_gt
             + tp.construct_ipg + tp.construct_interaction_list + tp.calculate_force
             + tp.construct_let_1 + tp.construct_let_2
             + sp.exchange_particle_search;
    }
    // Domain weight: own work only (no waiting inside), unlike selfWorkTotal().
    PS::F64 ownWorkTotal(const PS::TimeProfile & tp, const PS::TimeProfile & sp) const {
        return calc_hard_force_own + create_cluster_own + communication_self
             + neighbor_search_self + softOwnWork(tp, sp);
    }
#endif

    Wtime(){
        init = now = soft = hard = soft_step = hard_step = 0.;
        start_soft = end_soft = start_hard = end_hard = 0.;
#ifdef CALC_WTIME
        calc_soft_force = neighbor_search = calc_hard_force
            = create_cluster = communication = output = laptime = 0.;
        calc_soft_force_step = neighbor_search_step = calc_hard_force_step
            = create_cluster_step = communication_step = output_step = 0.;
        calc_soft_force_self = neighbor_search_self = calc_hard_force_self
            = create_cluster_self = communication_self = output_self = 0.;
        calc_hard_force_own = calc_hard_force_wait = create_cluster_own = create_cluster_wait = 0.;
        merge_sync_wait = 0.;
        for ( PS::S32 k=0; k<N_RECALC; k++ ) recalc_val[k] = 0.;
        n_recalc = n_recalc_reuse = 0;
        hard_stepmax_sum = cluster_longest_sum = cluster_longest_run = 0.;
        cluster_longest_run_n = cluster_longest_run_ncol = 0; cluster_longest_run_step = 0;
#endif
    }

    template <class Tpsys, class Tptree>
    void showTime(char * dir_name,
                  time_t wtime_start_program,
                  PS::F64 de_max,
                  PS::DomainInfo & dinfo,
                  Tpsys & system,
                  Tptree & tree);
};

template <class Tpsys, class Tptree>
void Wtime::showTime(char * dir_name,
                     time_t wtime_start_program,
                     PS::F64 de_max,
                     PS::DomainInfo & dinfo,
                     Tpsys & system,
                     Tptree & tree)
{
#ifdef CALC_WTIME
    PS::TimeProfile time_prof_d = dinfo.getTimeProfile();
    PS::TimeProfile time_prof_s = system.getTimeProfile();
    PS::TimeProfile time_prof_t = tree.getTimeProfile();
    PS::S64 n_EPEP = tree.getNumberOfInteractionEPEPGlobal();
    PS::S64 n_EPSP = tree.getNumberOfInteractionEPSPGlobal();
    PS::S64 n_Walk = tree.getNumberOfWalkGlobal();

    const PS::S32 my_rank_self = PS::Comm::getRank();
    const PS::S32 n_proc_self  = PS::Comm::getNumberOfProc();
    const PS::S32 n_own = 6;
    const char * own_name[n_own] = { "Hard Integrate (own)", "Hard Reduction (wait)",
                                     "Cluster Build (own)  ", "Cluster Comm (wait)  ", "Soft Own (FDPS)      ",
                                     "Merge/Energy (sync)  " };
    PS::F64 own_val[n_own] = { calc_hard_force_own, calc_hard_force_wait,
                               create_cluster_own,  create_cluster_wait,
                               softOwnWork(time_prof_t, time_prof_s),
                               merge_sync_wait };
    PS::F64 own_max[n_own], own_avg[n_own], own_std[n_own];
    int     own_argmax[n_own];
    for ( PS::S32 k=0; k<n_own; k++ ){
        PS::Comm::getMaxValue(own_val[k], (int)my_rank_self, own_max[k], own_argmax[k]);
        own_avg[k] = PS::Comm::getSum(own_val[k]) / n_proc_self;
        own_std[k] = getStdDevOverRanks(own_val[k], own_avg[k], n_proc_self);
    }
    PS::F64 cl_sum_max, cl_sum_avg, cl_run_max; int cl_sum_argmax, cl_run_argmax;
    PS::Comm::getMaxValue(cluster_longest_sum, (int)my_rank_self, cl_sum_max, cl_sum_argmax);
    cl_sum_avg = PS::Comm::getSum(cluster_longest_sum) / n_proc_self;
    PS::Comm::getMaxValue(cluster_longest_run, (int)my_rank_self, cl_run_max, cl_run_argmax);
    // size / collisions / step of the run's longest cluster (from the rank that holds it)
    PS::F64 cl_run_info_loc[3] = { 0., 0., 0. };
    if ( my_rank_self == cl_run_argmax ) {
        cl_run_info_loc[0] = cluster_longest_run_n; cl_run_info_loc[1] = cluster_longest_run_ncol;
        cl_run_info_loc[2] = (PS::F64)cluster_longest_run_step;
    }
    PS::F64 cl_run_info[3];
    PS::Comm::getSum(cl_run_info, cl_run_info_loc, 3);
    const char * recalc_name[N_RECALC] = { "Calc Force All", "Construct Local Tree", "Construct Global Tree",
                                           "LET Communication 1", "Interaction List", "Calculate Force",
                                           "Exchange Particles",
                                           "  LET (allgather)", "  LET (exchange n)", "  LET (data P2P/A2A)" };
    PS::F64 recalc_max[N_RECALC], recalc_avg[N_RECALC];
    int     recalc_argmax[N_RECALC];
    for ( PS::S32 k=0; k<N_RECALC; k++ ){
        PS::Comm::getMaxValue(recalc_val[k], (int)my_rank_self, recalc_max[k], recalc_argmax[k]);
        recalc_avg[k] = PS::Comm::getSum(recalc_val[k]) / n_proc_self;
    }
    const char * self_name[7] = { "Calc Hard Force", "Create Cluster ",
                                  "Communication  ", "Calc Soft Force",
                                  "Neighbor Search", "Output         ",
                                  "Total          " };
    PS::F64 self_val[7] = { calc_hard_force_self, create_cluster_self,
                            communication_self,   calc_soft_force_self,
                            neighbor_search_self, output_self, 0. };
    for ( PS::S32 k=0; k<6; k++ ) self_val[6] += self_val[k];
    PS::F64 self_max[7], self_avg[7], self_std[7];
    int     self_argmax[7];
    for ( PS::S32 k=0; k<7; k++ ){
        PS::Comm::getMaxValue(self_val[k], (int)my_rank_self,
                              self_max[k], self_argmax[k]);
        self_avg[k] = PS::Comm::getSum(self_val[k]) / n_proc_self;
        self_std[k] = getStdDevOverRanks(self_val[k], self_avg[k], n_proc_self);
    }

    enum ProfId { PROF_SAMPLE = 0, PROF_DECOMP, PROF_EXCH, PROF_EXCH_S, PROF_EXCH_C,
                  PROF_LT, PROF_LT_ROOT, PROF_LT_SORT, PROF_LT_LINK,
                  PROF_GT, PROF_CFA, PROF_SMLT, PROF_SMGT,
                  PROF_LET1, PROF_LET2, PROF_LETC1, PROF_LETC2,
                  PROF_IPG, PROF_ILIST, PROF_CF,
                  PROF_LETC1_AG, PROF_LETC1_EN, PROF_LETC1_DATA, N_PROF };
    PS::F64 prof_val[N_PROF] = {
        time_prof_d.select_sample_particle,
        time_prof_d.decompose_domain,
        time_prof_s.exchange_particle,
        time_prof_s.exchange_particle_search,
        time_prof_s.exchange_particle_communication,
        time_prof_t.construct_lt,
        time_prof_t.set_root_cell,
        time_prof_t.sort_particle_lt,
        time_prof_t.link_cell_lt,
        time_prof_t.construct_gt,
        time_prof_t.calc_force_all,
        time_prof_t.set_moment_lt,
        time_prof_t.set_moment_gt,
        time_prof_t.construct_let_1,
        time_prof_t.construct_let_2,
        time_prof_t.let_communication_1,
        time_prof_t.let_communication_2,
        time_prof_t.construct_ipg,
        time_prof_t.construct_interaction_list,
        time_prof_t.calculate_force,
        time_prof_t.let_comm_allgather_1,
        time_prof_t.let_comm_exchange_n_1,
        time_prof_t.let_comm_data_1,
    };
    PS::F64 prof_max[N_PROF], prof_avg[N_PROF], prof_std[N_PROF];
    int     prof_argmax[N_PROF];
    for ( PS::S32 k=0; k<N_PROF; k++ ){
        PS::Comm::getMaxValue(prof_val[k], (int)my_rank_self,
                              prof_max[k], prof_argmax[k]);
        prof_avg[k] = PS::Comm::getSum(prof_val[k]) / n_proc_self;
        prof_std[k] = getStdDevOverRanks(prof_val[k], prof_avg[k], n_proc_self);
    }
#ifdef ENABLE_GPU_CUDA
    // True GPU kernel time (cudaEvent; see force_gpu_cuda_*.cu).
    // getMaxValue is a collective -- must run on all ranks, before the barrier.
    PS::F64 t_gpu_ep = 0., t_gpu_sp = 0., t_gpu_bat = 0.;
    getGpuKernelTime(t_gpu_ep, t_gpu_sp, t_gpu_bat);
    PS::F64 t_gpu_ep_max  = PS::Comm::getMaxValue(t_gpu_ep);
    PS::F64 t_gpu_sp_max  = PS::Comm::getMaxValue(t_gpu_sp);
    PS::F64 t_gpu_bat_max = PS::Comm::getMaxValue(t_gpu_bat);
    PS::F64 t_gpu_ep_sum  = PS::Comm::getSum(t_gpu_ep);   // total GPU-seconds over all ranks
    PS::F64 t_gpu_sp_sum  = PS::Comm::getSum(t_gpu_sp);
    PS::F64 t_gpu_bat_sum = PS::Comm::getSum(t_gpu_bat);
    PS::S32 n_proc_gpu    = PS::Comm::getNumberOfProc();
    PS::F64 t_gpu_ep_avg  = t_gpu_ep_sum  / n_proc_gpu;
    PS::F64 t_gpu_sp_avg  = t_gpu_sp_sum  / n_proc_gpu;
    PS::F64 t_gpu_bat_avg = t_gpu_bat_sum / n_proc_gpu;
    PS::F64 t_gpu_ep_std  = getStdDevOverRanks(t_gpu_ep,  t_gpu_ep_avg,  n_proc_gpu);
    PS::F64 t_gpu_sp_std  = getStdDevOverRanks(t_gpu_sp,  t_gpu_sp_avg,  n_proc_gpu);
    PS::F64 t_gpu_bat_std = getStdDevOverRanks(t_gpu_bat, t_gpu_bat_avg, n_proc_gpu);

#ifdef USE_QUAD
    const PS::F64 flop_per_epsp = 60.;
#else
    const PS::F64 flop_per_epsp = 20.;
#endif
    const PS::F64 flop_per_epep = 30.;
    PS::F64 speed_ep  = (t_gpu_ep_max > 0.)
        ? flop_per_epep * (PS::F64)n_EPEP / t_gpu_ep_max : 0.;
    PS::F64 speed_sp  = (t_gpu_sp_max > 0.)
        ? flop_per_epsp * (PS::F64)n_EPSP / t_gpu_sp_max : 0.;
    PS::F64 speed_tot = (t_gpu_ep_max + t_gpu_sp_max > 0.)
        ? (flop_per_epep * (PS::F64)n_EPEP + flop_per_epsp * (PS::F64)n_EPSP)
          / (t_gpu_ep_max + t_gpu_sp_max) : 0.;

    PS::F64 speed_tot_avg = (t_gpu_ep_sum + t_gpu_sp_sum > 0.)
        ? (flop_per_epep * (PS::F64)n_EPEP + flop_per_epsp * (PS::F64)n_EPSP)
          * (PS::F64)n_proc_gpu / (t_gpu_ep_sum + t_gpu_sp_sum) : 0.;

    PS::F64 speed_bat = (t_gpu_bat_max > 0.)
        ? (flop_per_epep * (PS::F64)n_EPEP + flop_per_epsp * (PS::F64)n_EPSP)
          / t_gpu_bat_max : 0.;
#endif
#endif

    PS::F64 mem_host     = getPeakHostMemory_GB();
    PS::F64 mem_host_max = PS::Comm::getMaxValue(mem_host);
    PS::F64 mem_host_sum = PS::Comm::getSum(mem_host);
#ifdef ENABLE_GPU_CUDA
    PS::F64 mem_gpu_used = 0., mem_gpu_total = 0.;
    getGpuMemInfo(mem_gpu_used, mem_gpu_total);
    PS::F64 mem_gpu_used_max = PS::Comm::getMaxValue(mem_gpu_used);
#endif

    const PS::S32 n_proc_wall = PS::Comm::getNumberOfProc();
    PS::F64 wall_loc = now - init;
    PS::F64 wall_max = PS::Comm::getMaxValue(wall_loc);
    PS::F64 wall_avg = PS::Comm::getSum(wall_loc) / n_proc_wall;
    PS::F64 wall_std = getStdDevOverRanks(wall_loc, wall_avg, n_proc_wall);
    PS::F64 soft_max = PS::Comm::getMaxValue(soft);
    PS::F64 soft_avg = PS::Comm::getSum(soft) / n_proc_wall;
    PS::F64 soft_std = getStdDevOverRanks(soft, soft_avg, n_proc_wall);
    PS::F64 hard_max = PS::Comm::getMaxValue(hard);
    PS::F64 hard_avg = PS::Comm::getSum(hard) / n_proc_wall;
    PS::F64 hard_std = getStdDevOverRanks(hard, hard_avg, n_proc_wall);

    PS::Comm::barrier();

    if( PS::Comm::getRank() == 0 ){
        char wtime_s[64], wtime_n[64];
        time_t wtime_now_program = time(NULL);
        strftime(wtime_s, sizeof(wtime_s), "%Y/%m/%d %a %H:%M:%S", localtime(&wtime_start_program));
        strftime(wtime_n, sizeof(wtime_n), "%Y/%m/%d %a %H:%M:%S", localtime(&wtime_now_program));      
        
        char sout_param[256];
        std::ofstream fout_param;
        sprintf(sout_param,"%s/param.dat", dir_name);
        fout_param.open(sout_param, std::ios::app);
        fout_param << std::endl
                   << std::scientific << std::setprecision(15)
                   << "Max Energy Error: " << de_max << std::endl
                   << "Start Wall Time: " << wtime_s << std::endl
                   << "End Wall Time:   " << wtime_n << std::endl
                   << "Wall Time: " << now - init
                   << "\tSoft: " << soft
                   << "\tHard: " << hard << std::endl;
        
        std::cout << "Wall Time: " << now - init
                  << "\tSoft: " << soft
                  << "\tHard: " << hard << std::endl;
        std::cout << "\tWall (max: " << wall_max << ", avg: " << wall_avg
                  << ", std: " << wall_std
                  << ")\tSoft (max: " << soft_max << ", avg: " << soft_avg
                  << ", std: " << soft_std
                  << ")\tHard (max: " << hard_max << ", avg: " << hard_avg
                  << ", std: " << hard_std
                  << ")" << std::endl;
        std::cout << "Peak Host Memory [GB]: " << mem_host
                  << " (max: " << mem_host_max
                  << ", sum: " << mem_host_sum << ")" << std::endl;
#ifdef ENABLE_GPU_CUDA
        std::cout << "GPU Memory Used [GB]:  " << mem_gpu_used
                  << " / " << mem_gpu_total
                  << " (max: " << mem_gpu_used_max << ", device-wide)" << std::endl;
#endif

        char sout_time[256];
        std::ofstream fout_time;
        sprintf(sout_time,"%s/time.log", dir_name);
        fout_time.open(sout_time, std::ios::app);
        fout_time << std::endl
                  << "Start Wall Time: " << wtime_s << std::endl
                  << "End Wall Time:   " << wtime_n << std::endl
                  << std::scientific << std::setprecision(15)
                  << "Wall Time: " << now - init
                  << "\tSoft: " << soft
                  << "\tHard: " << hard << std::endl;
        fout_time << "\tWall (max: " << wall_max << ", avg: " << wall_avg
                  << ", std: " << wall_std
                  << ")\tSoft (max: " << soft_max << ", avg: " << soft_avg
                  << ", std: " << soft_std
                  << ")\tHard (max: " << hard_max << ", avg: " << hard_avg
                  << ", std: " << hard_std
                  << ")" << std::endl;
        fout_time << "Peak Host Memory [GB]: " << mem_host
                  << " (max: " << mem_host_max
                  << ", sum: " << mem_host_sum << ")" << std::endl;
#ifdef ENABLE_GPU_CUDA
        fout_time << "GPU Memory Used [GB]:  " << mem_gpu_used
                  << " / " << mem_gpu_total
                  << " (max: " << mem_gpu_used_max << ", device-wide)" << std::endl;
#endif

#ifdef CALC_WTIME

#if 0
        fout_param << "\tCalc Hard Force: " << calc_hard_force
                   << "\tCreate Cluster:  " << create_cluster
                   << "\tCommunication:   " << communication << std::endl
                   << "\tCalc Soft Force: " << calc_soft_force
                   << "\tNeighbor Search: " << neighbor_search
                   << "\tOutput:          " << output << std::endl
                   << std::endl
                   << "Domain Information: " << std::endl
                   << "\tSelect Sample Particles: " << time_prof_d.select_sample_particle << std::endl
                   << "\tDecompose Domain:         " << time_prof_d.decompose_domain << std::endl
                   << "Particle System: " << std::endl
                   << "\tExchange Particles:       " << time_prof_s.exchange_particle << std::endl
                   << "Tree For Force: " << std::endl
                   << "\tConstruct Local Tree:     " << time_prof_t.construct_lt << std::endl
                   << "\tConstruct Global Tree:    " << time_prof_t.construct_gt << std::endl
                   << "\tCalc Force All:           " << time_prof_t.calc_force_all << std::endl
                   << "\tSet Moment Local Tree:    " << time_prof_t.set_moment_lt << std::endl
                   << "\tSet Moment Global Tree:   " << time_prof_t.set_moment_gt << std::endl
                   << "\tConstruct LET 1:          " << time_prof_t.construct_let_1 << std::endl
                   << "\tConstruct LET 2:          " << time_prof_t.construct_let_2 << std::endl
                   << "\tLET Communication 1:      " << time_prof_t.let_communication_1 << std::endl
                   << "\tLET Communication 2:      " << time_prof_t.let_communication_2 << std::endl 
                   << std::endl
                   << "\tInteraction EPEP: " << n_EPEP << std::endl
                   << "\tInteraction EPSP: " << n_EPSP << std::endl
                   << "\tWalk:             " << n_Walk << std::endl;
#else
        fout_param<< "\tInteraction EPEP: " << n_EPEP << std::endl
                  << "\tInteraction EPSP: " << n_EPSP << std::endl
                  << "\tWalk:             " << n_Walk << std::endl;

        fout_param << std::endl
                   << PS::Comm::getNumberOfProc()
                   << "\t" << PS::Comm::getNumberOfThread()
                   << "\t" << FP_t::dt_tree
                   << "\t" << FP_t::R_cut0
            //<< "\t" << FP_t::R_cut1
                   << std::scientific << std::setprecision(15)
                   << "\t" << de_max
                   << "\t" << now - init
                   << "\t" << soft
                   << "\t" << hard;
        
        fout_param << "\t" << calc_hard_force
                   << "\t" << create_cluster
                   << "\t" << communication
                   << "\t" << calc_soft_force
                   << "\t" << neighbor_search
                   << "\t" << output
                   << "\t" << time_prof_d.select_sample_particle
                   << "\t" << time_prof_d.decompose_domain
                   << "\t" << time_prof_s.exchange_particle
                   << "\t" << time_prof_t.construct_lt
                   << "\t" << time_prof_t.construct_gt
                   << "\t" << time_prof_t.calc_force_all
                   << "\t" << time_prof_t.set_moment_lt
                   << "\t" << time_prof_t.set_moment_gt
                   << "\t" << time_prof_t.construct_let_1
                   << "\t" << time_prof_t.construct_let_2
                   << "\t " << time_prof_t.let_communication_1
                   << "\t" << time_prof_t.let_communication_2
                   << std::endl;
#endif

        std::cout << "\tCalc Hard Force: " << calc_hard_force
                  << "\tCreate Cluster:  " << create_cluster
                  << "\tCommunication:   " << communication << std::endl
                  << "\tCalc Soft Force: " << calc_soft_force
                  << "\tNeighbor Search: " << neighbor_search
                  << "\tOutput:          " << output << std::endl;
        std::cout << "Self Times (own work, barrier wait excluded): " << std::endl;
        for ( PS::S32 k=0; k<7; k++ )
            std::cout << "\t" << self_name[k] << ": " << self_val[k]
                      << " (max: " << self_max[k]
                      << " @rank " << self_argmax[k]
                      << ", avg: " << self_avg[k]
                      << ", std: " << self_std[k] << ")" << std::endl;
        std::cout << "Own Times (no collective inside; comparable across ranks; the last item is the sync wait between Neighbor Search and the re-calculation, outside the Self Times total): " << std::endl;
        for ( PS::S32 k=0; k<n_own; k++ )
            std::cout << "\t" << own_name[k] << ": " << own_val[k]
                      << " (max: " << own_max[k]
                      << " @rank " << own_argmax[k]
                      << ", avg: " << own_avg[k]
                      << ", std: " << own_std[k] << ")" << std::endl;
        std::cout << "Hard-part tail: sum over steps of the per-step maximum of Hard Integrate (own): "
                  << hard_stepmax_sum << std::endl
                  << "\tLongest cluster per step (sum): " << cluster_longest_sum
                  << " (max: " << cl_sum_max << " @rank " << cl_sum_argmax << ", avg: " << cl_sum_avg << ")" << std::endl
                  << "\tLongest single cluster of the run: " << cl_run_max << " s @rank " << cl_run_argmax
                  << " (particles: " << (PS::S32)cl_run_info[0] << ", collisions: " << (PS::S32)cl_run_info[1]
                  << ", step: " << (PS::S64)cl_run_info[2] << ")" << std::endl;
        std::cout << "Re-calculation after collisions (part of the FDPS items below; "
                  << n_recalc << " steps, " << n_recalc_reuse << " with list reuse): " << std::endl;
        for ( PS::S32 k=0; k<N_RECALC; k++ )
            std::cout << "\t" << recalc_name[k] << ": " << recalc_val[k]
                      << " (max: " << recalc_max[k]
                      << " @rank " << recalc_argmax[k]
                      << ", avg: " << recalc_avg[k] << ")" << std::endl;
        // Rank statistics suffix for one FDPS profile entry (arrays above).
        auto profStat = [&](PS::S32 k) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(15)
                << " (max: " << prof_max[k] << " @rank " << prof_argmax[k]
                << ", avg: " << prof_avg[k]
                << ", std: " << prof_std[k] << ")";
            return oss.str();
        };

        std::cout << std::endl
                  << "Domain Information: " << std::endl
                  << "\tSelect Sample Particles: " << prof_val[PROF_SAMPLE] << profStat(PROF_SAMPLE) << std::endl
                  << "\tDecompose Domain:         " << prof_val[PROF_DECOMP] << profStat(PROF_DECOMP) << std::endl
                  << "Particle System: " << std::endl
                  << "\tExchange Particles:       " << prof_val[PROF_EXCH] << profStat(PROF_EXCH) << std::endl
                  << "\t  (search):              " << prof_val[PROF_EXCH_S] << profStat(PROF_EXCH_S) << std::endl
                  << "\t  (communication):       " << prof_val[PROF_EXCH_C] << profStat(PROF_EXCH_C) << std::endl
                  << "Tree For Force: " << std::endl
                  << "\tConstruct Local Tree:     " << prof_val[PROF_LT] << profStat(PROF_LT) << std::endl
                  << "\t  (set root cell):       " << prof_val[PROF_LT_ROOT] << profStat(PROF_LT_ROOT) << std::endl
                  << "\t  (morton sort):         " << prof_val[PROF_LT_SORT] << profStat(PROF_LT_SORT) << std::endl
                  << "\t  (link cell):           " << prof_val[PROF_LT_LINK] << profStat(PROF_LT_LINK) << std::endl
                  << "\tConstruct Global Tree:    " << prof_val[PROF_GT] << profStat(PROF_GT) << std::endl
                  << "\tCalc Force All:           " << prof_val[PROF_CFA] << profStat(PROF_CFA) << std::endl
                  << "\tSet Moment Local Tree:    " << prof_val[PROF_SMLT] << profStat(PROF_SMLT) << std::endl
                  << "\tSet Moment Global Tree:   " << prof_val[PROF_SMGT] << profStat(PROF_SMGT) << std::endl
                  << "\tConstruct LET 1:          " << prof_val[PROF_LET1] << profStat(PROF_LET1) << std::endl
            //<< "\tConstruct LET 2: " << prof_val[PROF_LET2] << profStat(PROF_LET2) << std::endl
                  << "\tLET Communication 1:      " << prof_val[PROF_LETC1] << profStat(PROF_LETC1) << std::endl
                  << "\t  (allgather):           " << prof_val[PROF_LETC1_AG] << profStat(PROF_LETC1_AG) << std::endl
                  << "\t  (exchange n):          " << prof_val[PROF_LETC1_EN] << profStat(PROF_LETC1_EN) << std::endl
                  << "\t  (data P2P/A2A):        " << prof_val[PROF_LETC1_DATA] << profStat(PROF_LETC1_DATA) << std::endl
            //<< "\tLET Communication 2: " << prof_val[PROF_LETC2] << profStat(PROF_LETC2) << std::endl
                  << "\tConstruct IPG:              " << prof_val[PROF_IPG] << profStat(PROF_IPG) << std::endl
                  << "\tInteraction List:           " << prof_val[PROF_ILIST] << profStat(PROF_ILIST) << std::endl
                  << "\tCalculate Force:            " << prof_val[PROF_CF] << profStat(PROF_CF) << std::endl;
#ifdef ENABLE_GPU_CUDA
        std::cout << "\tGPU Kernel EP:              " << t_gpu_ep
                  << " (max: " << t_gpu_ep_max
                  << ", sum: " << t_gpu_ep_sum
                  << ", avg: " << t_gpu_ep_avg
                  << ", std: " << t_gpu_ep_std << ")" << std::endl
                  << "\tGPU Kernel SP:              " << t_gpu_sp
                  << " (max: " << t_gpu_sp_max
                  << ", sum: " << t_gpu_sp_sum
                  << ", avg: " << t_gpu_sp_avg
                  << ", std: " << t_gpu_sp_std << ")" << std::endl
                  << "\tGPU Disp-Retr:              " << t_gpu_bat
                  << " (max: " << t_gpu_bat_max
                  << ", sum: " << t_gpu_bat_sum
                  << ", avg: " << t_gpu_bat_avg
                  << ", std: " << t_gpu_bat_std << ")" << std::endl
                  << "\tGPU Speed EP [Flops]:       " << speed_ep << std::endl
                  << "\tGPU Speed SP [Flops]:       " << speed_sp << std::endl
                  << "\tGPU Speed Total [Flops]:    " << speed_tot
                  << " (avg-based: " << speed_tot_avg << ")" << std::endl
                  << "\tGPU Speed Disp-Retr [Flops]:" << speed_bat << std::endl;
#endif
        std::cout << std::endl
                  << "\tInteraction EPEP: " << n_EPEP << std::endl
                  << "\tInteraction EPSP: " << n_EPSP << std::endl
                  << "\tWalk:             " << n_Walk << std::endl;

        fout_time << "\tCalc Hard Force: " << calc_hard_force
                  << "\tCreate Cluster:  " << create_cluster
                  << "\tCommunication:   " << communication << std::endl
                  << "\tCalc Soft Force: " << calc_soft_force
                  << "\tNeighbor Search: " << neighbor_search
                  << "\tOutput:          " << output << std::endl;
        fout_time << "Self Times (own work, barrier wait excluded): " << std::endl;
        for ( PS::S32 k=0; k<7; k++ )
            fout_time << "\t" << self_name[k] << ": " << self_val[k]
                      << " (max: " << self_max[k]
                      << " @rank " << self_argmax[k]
                      << ", avg: " << self_avg[k]
                      << ", std: " << self_std[k] << ")" << std::endl;
        fout_time << "Own Times (no collective inside; comparable across ranks; the last item is the sync wait between Neighbor Search and the re-calculation, outside the Self Times total): " << std::endl;
        for ( PS::S32 k=0; k<n_own; k++ )
            fout_time << "\t" << own_name[k] << ": " << own_val[k]
                      << " (max: " << own_max[k]
                      << " @rank " << own_argmax[k]
                      << ", avg: " << own_avg[k]
                      << ", std: " << own_std[k] << ")" << std::endl;
        fout_time << "Hard-part tail: sum over steps of the per-step maximum of Hard Integrate (own): "
                  << hard_stepmax_sum << std::endl
                  << "\tLongest cluster per step (sum): " << cluster_longest_sum
                  << " (max: " << cl_sum_max << " @rank " << cl_sum_argmax << ", avg: " << cl_sum_avg << ")" << std::endl
                  << "\tLongest single cluster of the run: " << cl_run_max << " s @rank " << cl_run_argmax
                  << " (particles: " << (PS::S32)cl_run_info[0] << ", collisions: " << (PS::S32)cl_run_info[1]
                  << ", step: " << (PS::S64)cl_run_info[2] << ")" << std::endl;
        fout_time << "Re-calculation after collisions (part of the FDPS items below; "
                  << n_recalc << " steps, " << n_recalc_reuse << " with list reuse): " << std::endl;
        for ( PS::S32 k=0; k<N_RECALC; k++ )
            fout_time << "\t" << recalc_name[k] << ": " << recalc_val[k]
                      << " (max: " << recalc_max[k]
                      << " @rank " << recalc_argmax[k]
                      << ", avg: " << recalc_avg[k] << ")" << std::endl;
        fout_time << std::endl
                  << "Domain Information: " << std::endl
                  << "\tSelect Sample Particles: " << prof_val[PROF_SAMPLE] << profStat(PROF_SAMPLE) << std::endl
                  << "\tDecompose Domain:         " << prof_val[PROF_DECOMP] << profStat(PROF_DECOMP) << std::endl
                  << "Particle System: " << std::endl
                  << "\tExchange Particles:       " << prof_val[PROF_EXCH] << profStat(PROF_EXCH) << std::endl
                  << "\t  (search):              " << prof_val[PROF_EXCH_S] << profStat(PROF_EXCH_S) << std::endl
                  << "\t  (communication):       " << prof_val[PROF_EXCH_C] << profStat(PROF_EXCH_C) << std::endl
                  << "Tree For Force: " << std::endl
                  << "\tConstruct Local Tree:     " << prof_val[PROF_LT] << profStat(PROF_LT) << std::endl
                  << "\t  (set root cell):       " << prof_val[PROF_LT_ROOT] << profStat(PROF_LT_ROOT) << std::endl
                  << "\t  (morton sort):         " << prof_val[PROF_LT_SORT] << profStat(PROF_LT_SORT) << std::endl
                  << "\t  (link cell):           " << prof_val[PROF_LT_LINK] << profStat(PROF_LT_LINK) << std::endl
                  << "\tConstruct Global Tree:    " << prof_val[PROF_GT] << profStat(PROF_GT) << std::endl
                  << "\tCalc Force All:           " << prof_val[PROF_CFA] << profStat(PROF_CFA) << std::endl
                  << "\tSet Moment Local Tree:    " << prof_val[PROF_SMLT] << profStat(PROF_SMLT) << std::endl
                  << "\tSet Moment Global Tree:   " << prof_val[PROF_SMGT] << profStat(PROF_SMGT) << std::endl
                  << "\tConstruct LET 1:          " << prof_val[PROF_LET1] << profStat(PROF_LET1) << std::endl
                  << "\tConstruct LET 2:          " << prof_val[PROF_LET2] << profStat(PROF_LET2) << std::endl
                  << "\tLET Communication 1:      " << prof_val[PROF_LETC1] << profStat(PROF_LETC1) << std::endl
                  << "\t  (allgather):           " << prof_val[PROF_LETC1_AG] << profStat(PROF_LETC1_AG) << std::endl
                  << "\t  (exchange n):          " << prof_val[PROF_LETC1_EN] << profStat(PROF_LETC1_EN) << std::endl
                  << "\t  (data P2P/A2A):        " << prof_val[PROF_LETC1_DATA] << profStat(PROF_LETC1_DATA) << std::endl
                  << "\tLET Communication 2:      " << prof_val[PROF_LETC2] << profStat(PROF_LETC2) << std::endl
                  << "\tConstruct IPG:              " << prof_val[PROF_IPG] << profStat(PROF_IPG) << std::endl
                  << "\tInteraction List:           " << prof_val[PROF_ILIST] << profStat(PROF_ILIST) << std::endl
                  << "\tCalculate Force:            " << prof_val[PROF_CF] << profStat(PROF_CF) << std::endl;
#ifdef ENABLE_GPU_CUDA
        fout_time << "\tGPU Kernel EP:              " << t_gpu_ep
                  << " (max: " << t_gpu_ep_max
                  << ", sum: " << t_gpu_ep_sum
                  << ", avg: " << t_gpu_ep_avg
                  << ", std: " << t_gpu_ep_std << ")" << std::endl
                  << "\tGPU Kernel SP:              " << t_gpu_sp
                  << " (max: " << t_gpu_sp_max
                  << ", sum: " << t_gpu_sp_sum
                  << ", avg: " << t_gpu_sp_avg
                  << ", std: " << t_gpu_sp_std << ")" << std::endl
                  << "\tGPU Disp-Retr:              " << t_gpu_bat
                  << " (max: " << t_gpu_bat_max
                  << ", sum: " << t_gpu_bat_sum
                  << ", avg: " << t_gpu_bat_avg
                  << ", std: " << t_gpu_bat_std << ")" << std::endl
                  << "\tGPU Speed EP [Flops]:       " << speed_ep << std::endl
                  << "\tGPU Speed SP [Flops]:       " << speed_sp << std::endl
                  << "\tGPU Speed Total [Flops]:    " << speed_tot
                  << " (avg-based: " << speed_tot_avg << ")" << std::endl
                  << "\tGPU Speed Disp-Retr [Flops]:" << speed_bat << std::endl;
#endif
        fout_time << std::endl
                  << "\tInteraction EPEP: " << n_EPEP << std::endl
                  << "\tInteraction EPSP: " << n_EPSP << std::endl
                  << "\tWalk:             " << n_Walk << std::endl;
#endif
        fout_time.close();
    }
}
