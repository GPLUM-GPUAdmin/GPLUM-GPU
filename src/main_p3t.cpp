#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <stdlib.h>
#include <unistd.h>
#include <sys/stat.h>
#include <map>
#include <dirent.h>
#include <ctime>
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
#include <mpi.h>
#endif

#define USE_RE_SEARCH_NEIGHBOR
#define PIKG_USE_FDPS_VECTOR

#include <particle_simulator.hpp>

#define GPLUMVERSION    "2.5 (2021/10)"
#define GPLUMGPUVERSION "1.0 (2026/7)"

#define PRC(x) std::cerr << #x << " = " << x << ", "
#define PRL(x) std::cerr << #x << " = " << x << "\n"

constexpr PS::F64 MY_PI = 3.14159265358979323846L;
constexpr PS::F64 L_MKS = 149597870700;
constexpr PS::F64 L_CGS = 14959787070000;
constexpr PS::F64 M_MKS = 1.9884e30;
constexpr PS::F64 M_CGS = 1.9884e33;
constexpr PS::F64 T_MKS = 365.25*24.*60.*60./(2.*MY_PI);
constexpr PS::F64 T_CGS = 365.25*24.*60.*60./(2.*MY_PI);
constexpr PS::S64 S32_MAX = (1LL<<31);

#include "mathfunc.h"
#include "kepler.h"
#include "particle.h"

using EPI_t    = EPIGrav;
using EPJ_t    = EPJGrav;
#ifdef USE_QUAD
using SPJ_t    = MySPJQuadrupole;
using Moment_t = MyMomentQuadrupole;
#else
using SPJ_t    = MySPJMonopole;
using Moment_t = MyMomentMonopole;
#endif
using Force_t  = ForceGrav;
using FP_t  = FPGrav;
using FPH_t = FPHard;

#include "energy.h"
#include "neighbor.h"
#include "disk.h"
#include "gravity_hard.h"
#include "gravity_soft.h"
#include "collisionA.h"
#include "collisionB.h"
#include "hermite.h"
#include "hard.h"
#include "read.h"
#include "time.h"
#include "func.h"
#include "gravity_kernel.hpp"

#ifdef ENABLE_GPU_CUDA
#include <cuda_runtime.h>
#include "force_gpu_cuda.hpp"
#endif

#ifdef USE_INDIVIDUAL_CUTOFF
using MY_SEARCH_MODE = PS::SEARCH_MODE_LONG_SYMMETRY;
#else
using MY_SEARCH_MODE = PS::SEARCH_MODE_LONG_SCATTER;
#endif
#ifdef USE_POLAR_COORDINATE
using Tree_t = PS::TreeForForce<MY_SEARCH_MODE, Force_t, EPI_t, EPJ_t, Moment_t, Moment_t, SPJ_t, PS::CALC_DISTANCE_TYPE_NEAREST_X>;
#else
using Tree_t = PS::TreeForForce<MY_SEARCH_MODE, Force_t, EPI_t, EPJ_t, Moment_t, Moment_t, SPJ_t, PS::CALC_DISTANCE_TYPE_NORMAL>;
#endif
#define MY_INTERACTION_LIST_MODE PS::MAKE_LIST
// The soft calculation inside the loop keeps its interaction lists so that the re-calculation after collisions (same positions, changed masses) can reuse them.
#ifdef REUSE_INTERACTION_LIST
#define MAIN_LIST_MODE PS::MAKE_LIST_FOR_REUSE
#else
#define MAIN_LIST_MODE MY_INTERACTION_LIST_MODE
#endif
#ifdef USE_P2P_FAST
#define MY_EXCHANGE_LET_MODE PS::EXCHANGE_LET_P2P_FAST
#else
#define MY_EXCHANGE_LET_MODE PS::EXCHANGE_LET_A2A
#endif


int main(int argc, char *argv[])
{
    PS::Initialize(argc, argv);
#ifdef ENABLE_GPU_CUDA
    {
        int my_rank = PS::Comm::getRank();
        int n_proc  = PS::Comm::getNumberOfProc();
        int n_device = 0;
        cudaGetDeviceCount(&n_device);
        if(n_device > 0){
            int my_device = my_rank % n_device;
            cudaSetDevice(my_device);
        }
    }
#endif
#ifdef ENABLE_GPU_CUDA
    showGplumGPUVersion(GPLUMGPUVERSION);
#else
    showGplumVersion(GPLUMVERSION);
#endif
    //PS::Comm::barrier();
    time_t wtime_start_program = time(NULL);
    
    ////////////////////////
    /*   Set Parameters   */
    ////////////////////////
    // Set Default Parameters
    Parameter param;
    snprintf(param.param_file, sizeof(param.param_file), "parameter.dat");
    
    // Read Parameter File
    opterr = 0;
    PS::S32 opt;
    char init_file_opt[256];
    char output_dir_opt[256];
    PS::S32 seed_opt;
    PS::F64 dt_opt;
    PS::F64 Rcut0_opt, Rcut1_opt;
    PS::S32 nx_opt, ny_opt;
    bool opt_r=false, opt_i=false, opt_s=false, opt_o=false,
        opt_D=false, opt_R=false, opt_S=false, opt_x=false, opt_y=false;
    while ((opt = getopt(argc, argv, "p:ri:s:e:o:D:R:S:x:y:")) != -1) {
        switch (opt) {
        case 'p':
            snprintf(param.param_file, sizeof(param.param_file), "%s", optarg);
            break;
        case 'r':
            opt_r = true;
            break;
        case 'i':
            snprintf(init_file_opt, sizeof(init_file_opt), "%s", optarg);
            opt_i = true;
            break;
        case 's':
            seed_opt = std::atoi(optarg);
            opt_s = true;
            break;
        case 'e':
            param.wtime_max = std::atof(optarg)*60.*60.;
            break;
        case 'o':
            snprintf(output_dir_opt, sizeof(output_dir_opt), "%s", optarg);
            opt_o = true;
            break;
        case 'D':
            dt_opt = pow2(-std::atoi(optarg));
            opt_D = true;
            break;
        case 'R':
            Rcut0_opt = std::atof(optarg);
            opt_R = true;
            break;
        case 'S':
            Rcut1_opt = std::atof(optarg);
            opt_S = true;
            break;
        case 'x':
            nx_opt = std::atoi(optarg);
            opt_x = true;
            break;
        case 'y':
            ny_opt = std::atoi(optarg);
            opt_y = true;
            break;
        default:
            std::cout << "Usage: "
                      <<  argv[0]
                      << " [-p argment] [-r] [-i argment] [-s argment] [-e argment] [-o argment] [-D argment] [-R argment] [-S argment] [-x argment] [-y argment] "
                      << std::endl;
            break;
        }
    }

    if ( readParameter(param) ){
        PS::Finalize();
        return 1;
    }
    
    if (opt_r) param.bRestart = true;
    if (opt_i) sprintf(param.init_file,"%s",init_file_opt);
    if (opt_s) param.seed = seed_opt;
    if (opt_o) sprintf(param.output_dir,"%s",output_dir_opt);
    if (opt_D) FP_t::dt_tree = dt_opt;
    if (opt_R) FP_t::R_cut0 = Rcut0_opt;
    if (opt_S) FP_t::R_cut1 = Rcut1_opt;
    if (opt_x) param.nx = nx_opt;
    if (opt_y) param.ny = ny_opt;

    if ( param.nx == 0 && param.ny == 0 ) {
        param.nx = (int)sqrt(PS::Comm::getNumberOfProc());
        while ( PS::Comm::getNumberOfProc()%param.nx != 0 ) param.nx++;
        param.ny = PS::Comm::getNumberOfProc()/param.nx;
    } else if ( param.nx == 0 ) {
        param.nx = PS::Comm::getNumberOfProc()/param.ny;
    } else if ( param.ny == 0 ) {
        param.ny = PS::Comm::getNumberOfProc()/param.nx;
    }

    if ( checkParameter(param) ){
        PS::Finalize();
        return 1;
    }

    FP_t::setGamma(FP_t::gamma);
    
    char dir_name[256];
    //sprintf(dir_name,"./%s",param.output_dir);
    sprintf(dir_name,"%s",param.output_dir);
    if ( makeOutputDirectory(dir_name) ){
        PS::Finalize();
        return 1;
    }
    if ( param.bRestart ) sprintf(param.init_file, "%s/snap_tmp.dat", param.output_dir);
    
    srand48( param.seed + PS::Comm::getRank() );
    Collision0::seed = param.seed;

    PS::F64 time_sys = 0.;
    PS::S32 n_tot  = 0;
    PS::F64 de_max = 0.;
    PS::F64 de_d_cum = 0.;
    PS::S64 istep     = 0;
    PS::S32 isnap     = 0;
    PS::S32 n_col_tot  = 0;
    PS::S32 n_frag_tot = 0;
    
    ////////////////////////////////
    /*   Create Particle System   */
    ////////////////////////////////
    // Soft System
    PS::ParticleSystem<FP_t> system_grav;
    system_grav.initialize();
    system_grav.setAverageTargetNumberOfSampleParticlePerProcess(param.n_smp_ave);
    PS::S32 n_loc = 0;
    Energy e_init, e_now;
#ifdef OUTPUT_DETAIL
    PS::F64 ekin_before = 0., ekin_after = 0., edisp_d = 0.;
#endif
    PS::S64 id_next = 0;
    
    NeighborList NList;
    //ExPair::initialize();

    if ( !param.bRestart ) {
        if ( param.makeInit ){
            //Make Initial Condition
            SolidDisk::createInitialCondition(system_grav, param.seed);
            istep = 0;
            isnap = 0;
            time_sys = 0.;
            sprintf(param.init_file, "NONE");
            param.bHeader = false;
        } else {
            // Read Initial File
            if ( param.bHeader ) {
                FileHeader header;
                PS::F64 dt_tree = FP_t::dt_tree;
                if ( param.bBinary ) {
#ifdef DISTRIBUTED_IO
                    system_grav.readParticleBinary(param.init_file, "%s%.0d_r%04d", header, &FP_t::readSnapBinary);
#else
                    system_grav.readParticleBinary(param.init_file, header, &FP_t::readSnapBinary);
#endif
                } else {
#ifdef DISTRIBUTED_IO
                    system_grav.readParticleAscii(param.init_file, "%s%.0d_r%04d", header);
#else
                    system_grav.readParticleAscii(param.init_file, header);
#endif
                }
                if ( PS::Comm::getRank() == 0 ){
                    istep = (PS::S64)round(header.time/dt_tree);
                    isnap = (PS::S32)round(header.time/param.dt_snap);
                    e_init = header.e_init;
                    e_now = header.e_now;
                }
                PS::Comm::barrier();
                PS::Comm::broadcast(&istep, 1);
                PS::Comm::broadcast(&isnap, 1);
                PS::Comm::broadcast(&e_init, 1);
                PS::Comm::broadcast(&e_now, 1);
                time_sys = istep*dt_tree;
                id_next = header.id_next-1;
            } else {
                if ( param.bBinary ) {
                    system_grav.readParticleBinary(param.init_file, &FP_t::readSnapBinary);
                } else {
                    system_grav.readParticleAscii(param.init_file);
                }
                istep = 0;
                isnap = 0;
                time_sys = 0.;
            }
        }
    } else {
        FileHeader header;
        PS::F64 dt_tree = FP_t::dt_tree;
#ifdef DISTRIBUTED_IO
        system_grav.readParticleBinary(param.init_file, "%s%.0d_r%04d", header);
#else
        system_grav.readParticleBinary(param.init_file, header);
#endif
        if ( PS::Comm::getRank() == 0 ){
            istep = (PS::S64)round(header.time/dt_tree);
            isnap = (PS::S32)floor(header.time/param.dt_snap);
            e_init = header.e_init;
            e_now = header.e_now;
        }
        PS::Comm::barrier();
        PS::Comm::broadcast(&istep, 1);
        PS::Comm::broadcast(&isnap, 1);
        PS::Comm::broadcast(&e_init, 1);
        PS::Comm::broadcast(&e_now, 1);
        time_sys = istep*dt_tree;
        id_next = header.id_next-1;

        if ( header.n_body < 0 ) {
            errorMessage("Restart snapshot header has an invalid particle count.",
                         "FileHeader.n_body is negative; the snapshot may be corrupt "
                         "or was written by a build with a different I/O layout "
                         "(DISTRIBUTED_IO vs non-distributed).");
            PS::Abort();
        }
    }
    n_loc = system_grav.getNumberOfParticleLocal();
    n_tot = system_grav.getNumberOfParticleGlobal();
#pragma omp parallel for reduction (max: id_next)
    for ( PS::S32 i=0; i<n_loc; i++ ){
        //#pragma omp critical
        //{
        if ( system_grav[i].id > id_next ) id_next = system_grav[i].id;
        //}
        system_grav[i].time = time_sys;
        system_grav[i].neighbor.number = system_grav[i].n_cluster = 0;
        system_grav[i].isMerged = false;
        system_grav[i].isDead = false;
        if ( system_grav[i].r_planet <= 0. ) system_grav[i].setRPlanet();
        if ( system_grav[i].f == 0. ) system_grav[i].f = FP_t::increase_factor;
    }
    id_next = PS::Comm::getMaxValue(id_next);
    id_next ++;
    setCutoffRadii(system_grav);
#ifdef USE_POLAR_COORDINATE
    setPosPolar(system_grav);
#endif
        
    // Hard System
    HardSystem system_hard;
    ExParticleSystem<FP_t> system_ex;
    system_hard.clear();
    system_ex.initialize();
    PS::S32 n_ngb_tot        = 0;
    PS::S32 n_with_ngb       = 0;
    PS::S32 n_largestcluster = 0;
    PS::S32 n_cluster        = 0;
    PS::S32 n_isoparticle    = 0;
#ifdef WEIGHTED_DECOMP
    PS::F64 w_last_decomp    = 0.;
#endif
    

    ////////////////////
    /*   Set Domain   */
    ////////////////////
    PS::DomainInfo dinfo;
    dinfo.initialize(param.coef_ema);
    dinfo.setNumberOfDomainMultiDimension(param.nx,param.ny,1);
    dinfo.setBoundaryCondition(PS::BOUNDARY_CONDITION_OPEN);
#ifdef USE_POLAR_COORDINATE
    dinfo.setPosRootDomainX(-MY_PI, MY_PI);
#endif
    dinfo.collectSampleParticle(system_grav, true);
    dinfo.decomposeDomain();
    
    system_grav.exchangeParticle(dinfo);
    n_loc = system_grav.getNumberOfParticleLocal();

    setIDLocalAndMyrank(system_grav, NList);

    /////////////////////
    /*   Create Tree   */
    /////////////////////
    Tree_t tree_grav;
    tree_grav.initialize(n_tot, param.theta, param.n_leaf_limit, param.n_group_limit);
    tree_grav.setExchangeLETMode(MY_EXCHANGE_LET_MODE);

#ifdef USE_RE_SEARCH_NEIGHBOR
    for (PS::S32 i=0; i<2; i++) {
        PS::INTERACTION_LIST_MODE list_mode = (i == 0) ? PS::MAKE_LIST_FOR_REUSE : PS::REUSE_LIST;
#ifdef ENABLE_GPU_CUDA
        tree_grav.calcForceAllAndWriteBackMultiWalkIndex(
            DispatchKernelIndex,
            RetrieveKernel,
            1,
            system_grav,
            dinfo,
            N_WALK_LIMIT,
            true,
            list_mode);
#else
        tree_grav.calcForceAllAndWriteBack(calcForceEPEPWithSearch(),
                                           calcForceEPSP(),
                                           system_grav,
                                           dinfo,
                                           true, list_mode, false);
#endif
#else
#ifdef ENABLE_GPU_CUDA
        tree_grav.calcForceAllAndWriteBackMultiWalkIndex(
            DispatchKernelIndex,
            RetrieveKernel,
            1,
            system_grav,
            dinfo,
            N_WALK_LIMIT,
            true,
            MY_INTERACTION_LIST_MODE);
#else
        tree_grav.calcForceAllAndWriteBack(calcForceEPEPWithSearch(),
                                           calcForceEPSP(),
                                           system_grav,
                                           dinfo,
                                           true, MY_INTERACTION_LIST_MODE, false);
#endif
#endif
        //NList.initializeList(system_grav);
        if ( param.bRestart ) {
            correctForceLong(system_grav, tree_grav, NList, n_ngb_tot, n_with_ngb);
        } else {
            correctForceLongInitial(system_grav, tree_grav, NList, n_ngb_tot, n_with_ngb);
        }
#ifdef USE_RE_SEARCH_NEIGHBOR
    }
#endif

#ifdef INDIRECT_TERM
    calcIndirectTerm(system_grav);
#endif

#ifdef GAS_DRAG
    GasDisk gas_disk;
    gas_disk.calcGasDrag(system_grav, time_sys);
#endif
    
    //////////////////
    /*  File Open   */
    //////////////////
#ifdef KS_INTEGRATION
    BinaryProfileOutput binary_profile_output(dir_name, PS::Comm::getRank(),
                                             time_sys, FP_t::ks_profile);
#endif
    std::ofstream fout_eng;
    AsyncRecordWriter<Collision> fout_col;   // collision records: written by a background thread on rank 0
    std::ofstream fout_rem;
    char sout_eng[256];
    char sout_col[256];
    char sout_rem[256];

    if ( PS::Comm::getRank() == 0 ) {
        sprintf(sout_eng, "%s/energy.dat",    dir_name);
        sprintf(sout_col, "%s/collision%06d.dat", dir_name, isnap+1);
        sprintf(sout_rem, "%s/remove%06d.dat",    dir_name, isnap+1);
        if ( time_sys == 0. ) {
            fout_eng.open(sout_eng, std::ios::out);
            fout_col.open(sout_col, false);
            fout_rem.open(sout_rem, std::ios::out);
        } else {
            // restart: keep the records already written in this snapshot interval
            fout_eng.open(sout_eng, std::ios::app);
            fout_col.open(sout_col, true);
            fout_rem.open(sout_rem, std::ios::app);
        }
    }
    //PS::Comm::barrier();
 
    showParameter(param, time_sys);

    ////////////////////////////////
    /*  Preparation Before Loop   */
    ////////////////////////////////
    e_now.calcEnergy(system_grav);
    if ( ( !param.bHeader && !param.bRestart ) || e_init.etot == 0. ) e_init = e_now;
    PS::F64 de =  e_now.calcEnergyError(e_init);
    
    Wtime wtime;

    PS::Comm::barrier();
    wtime.init = wtime.now = PS::GetWtime();

    outputStep(system_grav, time_sys, e_init, e_now, de,
               n_col_tot, n_frag_tot, dir_name, isnap, id_next, fout_eng, 
               wtime, n_largestcluster, n_cluster, n_isoparticle, 
               (time_sys==0.) );
    istep ++;
    isnap ++;
    
    
    // Soft force on the whole system with the given interaction-list mode.
    auto calcSoftForce = [&](const PS::INTERACTION_LIST_MODE mode) {
#ifdef ENABLE_GPU_CUDA
        tree_grav.calcForceAllAndWriteBackMultiWalkIndex(
            DispatchKernelIndex,
            RetrieveKernel,
            1,
            system_grav,
            dinfo,
            N_WALK_LIMIT,
            true,
            mode);
#else
        tree_grav.calcForceAllAndWriteBack(calcForceEPEPWithSearch(),
                                           calcForceEPSP(),
                                           system_grav,
                                           dinfo,
                                           true, mode, false);
#endif
    };

    std::vector<PS::S32> dead_list;
    // Output tests, shared by the output section and by the list-reuse decision
    // (dead particles must never reach a snapshot).
    auto isSnapStep    = [&](const PS::F64 t) { return t >= param.dt_snap*isnap; };
    auto isSnapTmpStep = [&](const PS::F64 t) { return fmod(t, param.dt_snap_tmp) < 1.e-10 * param.dt_snap_tmp; };
    auto isEndStep     = [&](const PS::F64 t) { return t >= param.t_end - 1.e-14 * fabs(param.t_end); };

    //////////////////////
    ///   Loop Start
    PS::S32 n_loop_executed = 0;
    while(1){
        // Guard: prevent extra iteration after t_end reached
        if ( time_sys >= param.t_end ) break;
        n_loop_executed ++;

        PS::S32 n_col = 0;
        PS::S32 n_frag = 0;
        PS::S32 n_remove = 0;
#ifdef GAS_DRAG
        PS::F64 edisp_gd = 0.;
#endif
        
        n_loc = system_grav.getNumberOfParticleLocal();

        WTIME_SYNC();
        wtime.start_soft = PS::GetWtime();
#ifdef CALC_WTIME
        wtime.lap(wtime.start_soft);
#endif

        ////////////////////
        ///   Soft Part
        
        ///////////////////////////
        /*   1st Velocity kick   */
        ///////////////////////////
#ifdef GAS_DRAG
        correctEnergyForGas(system_grav, edisp_gd, false);
#endif
        velKick(system_grav);
#ifdef OUTPUT_DETAIL
        calcKineticEnergy(system_grav, ekin_before);
#endif
        
        ///   Soft Part
        ////////////////////
        

#ifdef CALC_WTIME
        wtime.calc_soft_force_self += wtime.peek(PS::GetWtime());
#endif
        WTIME_SYNC();
        wtime.end_soft = wtime.start_hard = PS::GetWtime();
        wtime.soft += wtime.soft_step = wtime.end_soft - wtime.start_soft;
#ifdef CALC_WTIME
        wtime.calc_soft_force += wtime.lap(wtime.end_soft);
#endif
        
     
        /////////////////////
        ///   Hard Part

        ////////////////////////////
        /*   Create Hard System   */
        ////////////////////////////
        NList.createConnectedRankList();
        NList.resizeExDataBuffer();

        bool check = true;
        bool check_loc = true;
        PS::S32 TAG = 32;
#ifdef CALC_WTIME
        PS::F64 t_cluster_sync = 0.;
#endif
        while ( check ) {
            NList.createNeighborCluster(system_grav);
            NList.inputExData(system_grav);
            check_loc = NList.exchangeExData(system_grav, TAG);
#ifdef CALC_WTIME
            const PS::F64 t_sync0 = PS::GetWtime();
#endif
            check = PS::Comm::synchronizeConditionalBranchOR(check_loc);
#ifdef CALC_WTIME
            t_cluster_sync += PS::GetWtime() - t_sync0;
#endif
            TAG ++ ;
        }

        NList.selectSendRecvParticle(system_grav);
        
#ifdef CALC_WTIME
        {
            const PS::F64 t_region = wtime.peek(PS::GetWtime());
            wtime.create_cluster_self += t_region;
            wtime.create_cluster_wait += NList.wtime_wait + t_cluster_sync;
            wtime.create_cluster_own  += t_region - NList.wtime_wait - t_cluster_sync;
        }
        WTIME_SYNC();
        wtime.create_cluster += wtime.create_cluster_step = wtime.lap(PS::GetWtime());
#endif

        system_ex.resize(NList.getNumberOfRankSend(), NList.getNumberOfRankRecv());

            
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        /////////////////////
        /*   Gather Hard   */
        /////////////////////
        // Send & Receive Particles Number
        system_ex.inputNumberOfExParticleSend(system_grav, NList);
        system_ex.sendRecvNumberOfExParticle(NList);

        // Send & Receive Particles
        system_ex.inputAdress();
        system_ex.inputExParticleSend(system_grav, NList);
        system_ex.sendRecvExParticle(NList);        
        //system_ex.inputNeighborListOfExParticleRecv();
#endif
        
#ifdef CALC_WTIME
        wtime.communication_self += wtime.peek(PS::GetWtime());
        WTIME_SYNC();
        wtime.communication_step = wtime.lap(PS::GetWtime());
#endif
    
        ////////////////////////
        /*   Time Integrate   */
        ////////////////////////
        PS::S32 n_in = 0;
        PS::S32 n_out = 0;
        system_hard.clear();
        system_hard.reserve_hard(2 * (n_with_ngb + system_ex.getNumberOfParticleRecv()));
        n_in = system_hard.makeList(system_grav, system_ex);
#ifdef CALC_WTIME
        const PS::F64 t_hard_own0 = PS::GetWtime();
#endif
        n_out = system_hard.timeIntegrate(system_grav, system_ex,
                                          NList.n_list, istep);
#ifdef CALC_WTIME
        const PS::F64 t_hard_own = PS::GetWtime() - t_hard_own0;
#endif
        //system_hard.showParticleID();
        assert( n_in == n_out ); 
        assert( n_loc - (PS::S32)dead_list.size() == system_hard.getNumberOfParticleLocal()-system_hard.getNumberOfFragmentLocal()
                +system_ex.getNumberOfParticleSend()-system_ex.getNumberOfParticleRecv() );
            
        const bool with_stats = isSnapStep( (istep) * FP_t::dt_tree );
        PS::F64 edisp_hard_glb = 0., edisp_d_hard_glb = 0.;
#ifdef CALC_WTIME
        const PS::F64 t_hard_red0 = PS::GetWtime();
#endif
        system_hard.reduceGlobal(n_col, edisp_hard_glb, edisp_d_hard_glb, with_stats,
                                 n_largestcluster, n_cluster, n_isoparticle);
#ifdef CALC_WTIME
        const PS::F64 t_hard_red = PS::GetWtime() - t_hard_red0;
#endif
        if ( n_col ) n_frag = system_hard.addFragment2ParticleSystem(system_grav, system_ex,
                                                                     id_next, fout_col);

        n_col_tot   += n_col;
        n_frag_tot  += n_frag;
        e_now.edisp += edisp_hard_glb;
#ifdef OUTPUT_DETAIL
        edisp_d      = edisp_d_hard_glb;
#endif

#ifdef CALC_WTIME
        wtime.calc_hard_force_own  += t_hard_own;
        wtime.calc_hard_force_wait += t_hard_red;
        wtime.noteHardStep(PS::Comm::getMaxValue(t_hard_own),
                           system_hard.t_cluster_longest, system_hard.n_cluster_longest,
                           system_hard.ncol_cluster_longest, istep);
        wtime.calc_hard_force_self += wtime.peek(PS::GetWtime());
        WTIME_SYNC();
        wtime.calc_hard_force += wtime.calc_hard_force_step = wtime.lap(PS::GetWtime());
#endif
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        //////////////////////
        /*   Scatter Hard   */
        //////////////////////
        system_ex.returnExParticle(NList);
        system_ex.outputExParticleSend(system_grav, NList);
#endif
        ///   Hard Part
        ////////////////////              
 
#ifdef CALC_WTIME
        wtime.communication_self += wtime.peek(PS::GetWtime());
#endif
        WTIME_SYNC();
        wtime.end_hard = wtime.start_soft = PS::GetWtime();
        wtime.hard += wtime.hard_step = wtime.end_hard - wtime.start_hard;
#ifdef CALC_WTIME
        wtime.communication_step += wtime.lap(wtime.end_hard);
        wtime.communication += wtime.communication_step;
#endif


        ////////////////////
        ///   Soft Part

        ////////////////////////
        /*   Calculate Soft   */
        ////////////////////////

        if ( !dead_list.empty() ) {
            removeDeadParticles(system_grav, dead_list);
            dead_list.clear();
        }
        n_loc = system_grav.getNumberOfParticleLocal();
#ifdef USE_POLAR_COORDINATE
        setPosPolar(system_grav);
#endif
        system_grav.exchangeParticle(dinfo);
        setIDLocalAndMyrank(system_grav, NList);
        calcSoftForce(MAIN_LIST_MODE);
#ifdef CALC_WTIME
        wtime.calc_soft_force_self += wtime.peek(PS::GetWtime());
        WTIME_SYNC();
        wtime.calc_soft_force += wtime.calc_soft_force_step = wtime.lap(PS::GetWtime());
#endif
        //NList.initializeList(system_grav);
        correctForceLong(system_grav, tree_grav, NList, n_ngb_tot, n_with_ngb);
#ifdef INDIRECT_TERM
        calcIndirectTerm(system_grav);
#endif
#ifdef CALC_WTIME
        wtime.neighbor_search_self += wtime.peek(PS::GetWtime());
        WTIME_SYNC();
        wtime.neighbor_search += wtime.neighbor_search_step = wtime.lap(PS::GetWtime());
#endif
        
        ///////////////////////////
        /*   2nd Velocity kick   */
        ///////////////////////////
#ifdef OUTPUT_DETAIL
        calcKineticEnergy(system_grav, ekin_after);
#endif
#ifdef GAS_DRAG
        gas_disk.calcGasDragAndVelKick(system_grav, time_sys+FP_t::dt_tree);
#else
    #ifndef CORRECT_NEIGHBOR
        velKick(system_grav);
    #else
        velKick2nd(system_grav);
    #endif
#endif
#ifdef GAS_DRAG
        correctEnergyForGas(system_grav, edisp_gd, true);
        e_now.edisp += edisp_gd;
#endif
        
        //////////////////////////
        /*   Calculate Energy   */
        //////////////////////////
#ifdef OUTPUT_DETAIL
        Energy e_tmp = e_now;
        PS::F64 dekin_d = ekin_after - ekin_before;
#endif
        e_now.calcEnergy(system_grav);
#ifdef OUTPUT_DETAIL
        PS::F64 dephi_d_d = e_now.ephi_d - e_tmp.ephi_d;
        PS::F64 dephi_s_d = e_now.ephi_sun - e_tmp.ephi_sun;
        PS::F64 de_d = ( dekin_d + dephi_d_d + dephi_s_d - edisp_d ) / e_init.etot;
        de_d_cum += de_d;
#endif

        ///////////////
        /*   Merge   */
        ///////////////
        const bool reset_now = ( istep % param.reset_step == param.reset_step-1 );

        const PS::F64 time_next = (istep) * FP_t::dt_tree;
        const bool output_now = isSnapStep(time_next) || isSnapTmpStep(time_next) || isEndStep(time_next);
#ifdef REUSE_INTERACTION_LIST
        const bool reuse_candidate = ( n_col > 0 ) && ( n_frag == 0 ) && !reset_now && !output_now;
#else
        const bool reuse_candidate = false;
#endif
        n_remove = removeParticlesOutOfBoundary(system_grav, e_now.edisp, param.r_max, param.r_min, fout_rem);
        const bool reuse_lists = reuse_candidate && ( n_remove == 0 );

        if ( n_col ) {
            MergeParticle(system_grav, n_col, e_now.edisp, !reuse_lists, dead_list);
        }

        ///////////////////////////
        /*   Re-Calculate Soft   */
        ///////////////////////////
        if ( n_col || n_remove || reset_now ) {
            if( reset_now ) {
#ifdef USE_POLAR_COORDINATE
                setPosPolar(system_grav);
#endif
#ifdef WEIGHTED_DECOMP
                {
                    PS::F64 w_now = wtime.ownWorkTotal(tree_grav.getTimeProfile(),
                                                       system_grav.getTimeProfile());
                    PS::F64 w = w_now - w_last_decomp + 1.e-10;
                    w_last_decomp = w_now;
                    PS::F64 w_max = PS::Comm::getMaxValue(w);
                    PS::F64 w_avg = PS::Comm::getSum(w) / PS::Comm::getNumberOfProc();
                    if ( PS::Comm::getRank() == 0 )
                        std::cout << "Weighted Decomposition: weight max: " << w_max
                                  << "  avg: " << w_avg
                                  << "  (max/avg: " << w_max/w_avg << ")" << std::endl;
                    dinfo.decomposeDomainAll(system_grav, w);
                }
#else
                dinfo.decomposeDomainAll(system_grav);
#endif
                system_grav.exchangeParticle(dinfo);
 
                // Remove Particle Out Of Boundary
                //removeParticlesOutOfBoundary(system_grav, e_now.edisp, param.r_max, param.r_min, fout_rem);
            }
                
            // Reset Number Of Particles
            {
                // alive particles only: the dead partners may still be in the system
                const PS::S64 n_alive_loc = (PS::S64)system_grav.getNumberOfParticleLocal() - (PS::S64)dead_list.size();
                n_tot = PS::Comm::getSum(n_alive_loc);
            }
            n_loc = system_grav.getNumberOfParticleLocal();
            
#ifdef CALC_WTIME
            WTIME_SYNC();
            wtime.merge_sync_wait += wtime.lap(PS::GetWtime());
            const PS::TimeProfile tprof_recalc0 = tree_grav.getTimeProfile();
            const PS::TimeProfile sprof_recalc0 = system_grav.getTimeProfile();
#endif
            setIDLocalAndMyrank(system_grav, NList);
            setCutoffRadii(system_grav);
#ifdef REUSE_DEBUG_MAKE_LIST
            calcSoftForce(MY_INTERACTION_LIST_MODE);   // debug: deferred removal but freshly built lists
#else
            calcSoftForce(reuse_lists ? PS::REUSE_LIST : MY_INTERACTION_LIST_MODE);
#endif
#ifdef REUSE_LIST_CHECK
            if ( reuse_lists ) {
                // Self-check: redo the force with freshly built lists and compare.
                std::vector<PS::F64vec> acc_r(n_loc);
                std::vector<PS::F64>    phi_r(n_loc);
                std::vector<PS::S32>    ngb_r(n_loc);
                for ( PS::S32 i=0; i<n_loc; i++ ) {
                    acc_r[i] = system_grav[i].acc; phi_r[i] = system_grav[i].phi;
                    ngb_r[i] = system_grav[i].neighbor.number;
                }
                calcSoftForce(MY_INTERACTION_LIST_MODE);
                PS::F64 dmax = 0.; PS::S32 n_ngb_diff = 0;
                for ( PS::S32 i=0; i<n_loc; i++ ) {
                    const PS::F64vec da = system_grav[i].acc - acc_r[i];
                    const PS::F64 d = sqrt(da*da) / (sqrt(system_grav[i].acc*system_grav[i].acc) + 1.e-300);
                    const PS::F64 dp = fabs(system_grav[i].phi - phi_r[i]) / (fabs(system_grav[i].phi) + 1.e-300);
                    dmax = std::max(dmax, std::max(d, dp));
                    if ( system_grav[i].neighbor.number != ngb_r[i] ) n_ngb_diff ++;
                }
                const PS::F64 dmax_g = PS::Comm::getMaxValue(dmax);
                const PS::S32 ndiff_g = PS::Comm::getSum(n_ngb_diff);
                if ( PS::Comm::getRank() == 0 )
                    std::cout << "REUSE_LIST_CHECK: step " << istep
                              << "  max rel diff (acc, phi) = " << std::scientific << dmax_g
                              << "  neighbor-count mismatches = " << ndiff_g << std::endl;
            }
#endif
#ifdef CALC_WTIME
            wtime.calc_soft_force_self += wtime.peek(PS::GetWtime());
            WTIME_SYNC();
            PS::F64 time_tmp = wtime.lap(PS::GetWtime());
            wtime.calc_soft_force_step += time_tmp;
            wtime.calc_soft_force += time_tmp;
#endif
            //NList.initializeList(system_grav);
            correctForceLongInitial(system_grav, tree_grav, NList, n_ngb_tot, n_with_ngb);
#ifdef CALC_WTIME
            wtime.addRecalcProfile(tree_grav.getTimeProfile(), system_grav.getTimeProfile(),
                                   tprof_recalc0, sprof_recalc0, reuse_lists);
#endif
#ifdef INDIRECT_TERM
    calcIndirectTerm(system_grav);
#endif
#ifdef CALC_WTIME
            wtime.neighbor_search_self += wtime.peek(PS::GetWtime());
            WTIME_SYNC();
            time_tmp = wtime.lap(PS::GetWtime());
            wtime.neighbor_search_step += time_tmp;
            wtime.neighbor_search += time_tmp;
#endif
#ifdef GAS_DRAG
#pragma omp parallel for
            for(PS::S32 i=0; i<n_loc; i++) system_grav[i].acc += system_grav[i].acc_gd;
#endif
            e_now.calcEnergy(system_grav);
        }

        ///   Soft Part
        ////////////////////
        

#ifdef CALC_WTIME
        wtime.calc_soft_force_self += wtime.peek(PS::GetWtime());
#endif
        WTIME_SYNC();
        wtime.now = wtime.end_soft = PS::GetWtime();
        wtime.soft += wtime.end_soft - wtime.start_soft;
        wtime.soft_step +=  wtime.end_soft - wtime.start_soft;
#ifdef CALC_WTIME
        wtime.calc_soft_force += wtime.calc_soft_force_step = wtime.lap(wtime.now);
#endif
        
        ////////////////
        /*   Output   */
        ////////////////
        time_sys = istep * FP_t::dt_tree;
        istep ++;

        PS::F64 de =  e_now.calcEnergyError(e_init);
        PS::F64 de_tmp = sqrt(de*de);
        if( de_tmp > de_max ) de_max = de_tmp;
        if ( PS::Comm::getRank() == 0 ) {
            std::cout << std::fixed << std::setprecision(8)
                      << "Time: " << time_sys
                      << "  NumberOfParticle: " << n_tot 
                      << "  NumberOfCol: " << n_col_tot
                      << "  NumberOfFrag: " << n_frag_tot << std::endl
                      << std::scientific << std::setprecision(15)
                      << "                  "
#ifdef OUTPUT_DETAIL
                      << "HardEnergyError: " << de_d_cum
                      << "  "
#endif
                      << "EnergyError: " << de
                      << "  MaxEnergyError: " << de_max << std::endl;
            
            //std::cerr << std::scientific<<std::setprecision(15);
            //PRC(etot1); PRL(ekin);
            //PRC(ephi); PRC(ephi_s); PRL(ephi_d);
        }
                
#ifdef KS_INTEGRATION
        if (FP_t::ks_profile && (isSnapStep(time_sys) || time_sys >= param.t_end))
            binary_profile_output.write(time_sys);
#endif
        if( isSnapStep(time_sys) ){
            outputStep(system_grav, time_sys, e_init, e_now, de,
                       n_col_tot, n_frag_tot, dir_name, isnap, id_next, fout_eng,
                       wtime, n_largestcluster, n_cluster, n_isoparticle);
            makeSnapTmp(system_grav, time_sys, e_init, e_now, dir_name, id_next);
            isnap ++;

            bool wtime_over = PS::Comm::synchronizeConditionalBranchOR(
                param.wtime_max > 0. && param.wtime_max < difftime(time(NULL), wtime_start_program) );
            if ( time_sys >= param.t_end || wtime_over ) break;

            if ( PS::Comm::getRank() == 0 ) {
                fout_col.close();
                fout_rem.close();
                sprintf(sout_col, "%s/collision%06d.dat", dir_name, isnap);
                sprintf(sout_rem, "%s/remove%06d.dat",    dir_name, isnap);
                fout_col.open(sout_col, false);
                fout_rem.open(sout_rem, std::ios::out);
            }
        }

        if( isSnapTmpStep(time_sys) ){
            makeSnapTmp(system_grav, time_sys, e_init, e_now, dir_name, id_next);

            bool wtime_over = PS::Comm::synchronizeConditionalBranchOR(
                param.wtime_max > 0. && param.wtime_max < difftime(time(NULL), wtime_start_program) );
            if ( wtime_over ) break;
        }

        // Termination check (outside snapshot boundary for robustness against FP equality miss)
        if ( isEndStep(time_sys) ) break;
#ifdef CALC_WTIME
        wtime.output_self += wtime.peek(PS::GetWtime());
        WTIME_SYNC();
        wtime.output += wtime.output_step = wtime.lap(PS::GetWtime());
#endif
    }
       
    ///   Loop End
    ////////////////////

    if ( PS::Comm::getRank() == 0 ) {
        fout_eng.close();
        fout_col.finish();     // flush the queued collision records and stop the writer thread
        fout_rem.close();
    }
    
    PS::Comm::barrier();

    wtime.now = PS::GetWtime();
    if ( n_loop_executed > 0 ) {
        wtime.showTime(dir_name, wtime_start_program, de_max, dinfo, system_grav, tree_grav);
    }
    
#ifdef KS_INTEGRATION
    if (FP_t::ks_profile) binary_profile_output.write(time_sys);
#endif
    PS::Finalize();
    return 0;
}
