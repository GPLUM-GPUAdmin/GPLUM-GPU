#pragma once

#include <set>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include "async_writer.h"
//#ifdef PARTICLE_SIMULATOR_THREAD_PARALLEL
#include "samplesortlib.hpp"
//#endif

typedef struct boolint{
    bool isin;
    PS::S32 id;
    PS::S32 cid;
}BoolInt, *PBoolInt;

class ParticleCluster{
public:
    static std::vector<FPH_t> ptcl_hard;   
    std::vector<PS::S32> id_list;

    static void resize_hard(PS::S32 n) { ptcl_hard.resize(n); }
    static void reserve_hard(PS::S32 n) { ptcl_hard.reserve(n); }
    static void clear_hard() { ptcl_hard.clear(); }
    
    FPH_t & operator [](PS::S32 i) { return ptcl_hard[id_list[i]]; }
    FPH_t const & operator [](PS::S32 i) const { return ptcl_hard[id_list[i]]; }
    FPH_t & at(PS::S32 i) { return ptcl_hard.at(id_list.at(i)); }
    FPH_t const & at(PS::S32 i) const { return ptcl_hard.at(id_list.at(i)); }

    void clear() { id_list.clear(); }
    
    void push_back(const FPH_t & pi) {
        PS::S32 i = 0;
#pragma omp critical
        {
            i = ptcl_hard.size();
            ptcl_hard.push_back(pi);
        }
        id_list.push_back(i);
    }
    void push_back(FPH_t && pi) {
        PS::S32 i = 0;
#pragma omp critical
        {
            i = ptcl_hard.size();
            ptcl_hard.push_back(pi);
        }
        id_list.push_back(i);
    }
    void resize(const PS::U32 n) {
        PS::S32 i = 0;
        PS::S32 m = n - id_list.size();
        if ( m > 0 ) {
#pragma omp critical
            {
                i = ptcl_hard.size();
                ptcl_hard.resize(i + m);
            }
        }
        PS::S32 j = id_list.size();
        id_list.resize(n);
        for (PS::U32 k=j; k<n; k++) id_list.at(k) = i + k;
    }
    void reserve (const PS::U32 n) { id_list.reserve(n); }

    PS::U32 size() const { return id_list.size(); }
    PS::U32 capacity() const { return id_list.capacity(); }
};

std::vector<FPH_t> ParticleCluster::ptcl_hard;

class ClusterSystem : public std::vector<ParticleCluster> {
public:
    void clear() { 
        std::vector<ParticleCluster>::clear();
        ParticleCluster::clear_hard();
    }

    void reserve_hard(const PS::U32 n) { ParticleCluster::reserve_hard(n); }
};

#define NHARDTIMERS (16)
class HardSystem{
public:
    std::vector<PS::S32> list_iso;
    PS::S32 list_iso_size;
    std::vector<std::vector<std::pair<bool,PS::S32> > > list_multi;
    //std::vector<std::vector<FPH_t> > ptcl_multi;
    ClusterSystem ptcl_multi;
    std::map<PS::S32,PS::S32> mp_cluster;  // cluster ID -> cluster adress in HardSystem

    std::vector<Collision> collision_list;
    std::vector<std::pair<PS::S32,PS::S32> > frag_list;

    PS::S32 n_col;
    PS::S32 n_frag;
    PS::F64 edisp;
    PS::F64 edisp_d;

    //static PS::F64 f;

    std::vector<PS::S32>   n_col_list;
    std::vector<PS::S32>   n_frag_list;
    std::vector<Collision> col_list_tot;
    std::vector<PS::S64>   id_frag_list;
    std::vector<PS::S64>   id_frag_loc;
    std::vector<PS::S32>   col_recv;
    std::vector<PS::S32>   frag_recv;
    PS::F64 timers[NHARDTIMERS];
    PS::U32 n_hard_reserved = 0;
    // Longest single cluster integration of this step on this rank (the
    // per-step maximum over ranks is what sets the hard-part floor).
    PS::F64 t_cluster_longest = 0.;
    PS::S32 n_cluster_longest = 0;
    PS::S32 ncol_cluster_longest = 0;
    void noteClusterTime(const PS::F64 t, const PS::S32 n, const PS::S32 ncol) {
        if ( t > t_cluster_longest ) {
#pragma omp critical
            if ( t > t_cluster_longest ) { t_cluster_longest = t; n_cluster_longest = n; ncol_cluster_longest = ncol; }
        }
    }
#ifdef HARD_TAIL_DEBUG
    // Dump a cluster whose integration took longer than HARD_TAIL_DEBUG seconds.
    template <class Tvec>
    void dumpSlowCluster(const Tvec & pc, const PS::F64 t, const PS::S32 ncol, const PS::S64 istep) {
        if ( t < (PS::F64)HARD_TAIL_DEBUG ) return;
#pragma omp critical
        {
            const PS::S32 n = pc.size();
            PS::F64 Rmin = 1.e300; PS::S32 imin=-1, jmin=-1;
            for ( PS::S32 i=0; i<n; i++ ) for ( PS::S32 j=i+1; j<n; j++ ) {
                if ( pc[i].isDead || pc[j].isDead ) continue;
                const PS::F64vec dr = pc[i].pos - pc[j].pos;
                const PS::F64 R = sqrt(dr*dr) / (pc[i].f*pc[i].r_planet + pc[j].f*pc[j].r_planet);
                if ( R < Rmin ) { Rmin = R; imin = i; jmin = j; }
            }
            fprintf(stderr, "[SLOW CLUSTER] rank=%d step=%lld n=%d ncol=%d t=%.3f s substeps=%lld dt_min_used=%.3e  closest pair R=r/(f*(ri+rj))=%.4e (%d,%d)\n",
                    PS::Comm::getRank(), (long long)istep, n, ncol, t, (long long)g_hard_nsub, g_hard_dtmin, Rmin, imin, jmin);
            for ( PS::S32 i=0; i<n; i++ )
                fprintf(stderr, "   id=%lld m=%.3e r_pl=%.3e dt=%.3e acc0=%.3e |acc_d|=%.3e |jerk_d|=%.3e dead=%d merged=%d r_out=%.3e r_search=%.3e\n",
                        (long long)pc[i].id, pc[i].mass, pc[i].r_planet, pc[i].dt, pc[i].acc0,
                        sqrt(pc[i].acc_d*pc[i].acc_d), sqrt(pc[i].jerk_d*pc[i].jerk_d), (int)pc[i].isDead, (int)pc[i].isMerged,
                        pc[i].r_out, pc[i].r_search);
        }
    }
#endif
    

    PS::S32 getNumberOfClusterLocal() const { return ptcl_multi.size(); }
    PS::S32 getNumberOfClusterGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_cluster_loc = ptcl_multi.size();
        return PS::Comm::getSum(n_cluster_loc);
#else
        return ptcl_multi.size();
#endif
    }
    PS::S32 getNumberOfIsolatedParticleLocal() const { return list_iso_size; }
    PS::S32 getNumberOfIsolatedParticleGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_ptcl_loc = list_iso_size;
        return PS::Comm::getSum(n_ptcl_loc);
#else
        return list_iso_size;
#endif
    }
    PS::S32 getNumberOfParticleLocal(){
        PS::S32 n = 0;
        PS::S32 size = ptcl_multi.size();
        for ( PS::S32 i=0; i<size; i++ ) n += ptcl_multi[i].size();
        n += list_iso_size;
        return n;
    }
    PS::S32 getNumberOfParticleGlobal() {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_ptcl_loc = getNumberOfParticleLocal();
        return PS::Comm::getSum(n_ptcl_loc);
#else
        return getNumberOfParticleLocal();
#endif
    }
    PS::S32 getNumberOfParticleInLargestClusterLocal(){
        PS::S32 n = 0;
        PS::S32 size = ptcl_multi.size();
        for ( PS::S32 i=0; i<size; i++ )
            if ( n < (PS::S32)ptcl_multi[i].size() ) n = (PS::S32)ptcl_multi[i].size();
        return n;
    }
    PS::S32 getNumberOfParticleInLargestClusterGlobal() {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_loc = getNumberOfParticleInLargestClusterLocal();
        return PS::Comm::getMaxValue(n_loc);
#else
        return getNumberOfParticleInLargestClusterLocal();
#endif
    }
    
    PS::S32 getNumberOfFragmentLocal() const { return n_frag; }
    PS::S32 getNumberOfFragmentGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_frag_ = n_frag;
        return PS::Comm::getSum(n_frag_);
#else
        return n_frag;
#endif
    }
    PS::S32 getNumberOfCollisionLocal() const { return n_col; }
    PS::S32 getNumberOfCollisionGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::S32 n_col_ = n_col;
        return PS::Comm::getSum(n_col_);
#else
        return n_col;
#endif
    }
    PS::F64 getEnergyDissipationLocal() const { return edisp; }
    PS::F64 getEnergyDissipationGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::F64 edisp_ = edisp;
        return PS::Comm::getSum(edisp_);
#else
        return edisp;
#endif
    }
    // Collision count, energy dissipations and (optionally) the cluster statistics in ONE reduction. 
    void reduceGlobal(PS::S32 & n_col_glb, PS::F64 & edisp_glb, PS::F64 & edisp_d_glb,
                      const bool with_stats,
                      PS::S32 & n_largest_glb, PS::S32 & n_cluster_glb, PS::S32 & n_iso_glb) {
        PS::F64 loc[5] = { (PS::F64)n_col, edisp, edisp_d,
                           (PS::F64)ptcl_multi.size(), (PS::F64)list_iso_size };
        PS::F64 glb[5] = { loc[0], loc[1], loc[2], loc[3], loc[4] };
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::Comm::getSum(glb, loc, with_stats ? 5 : 3);
#endif
        n_col_glb   = (PS::S32)glb[0];
        edisp_glb   = glb[1];
        edisp_d_glb = glb[2];
        if ( with_stats ) {
            n_cluster_glb = (PS::S32)glb[3];
            n_iso_glb     = (PS::S32)glb[4];
            n_largest_glb = getNumberOfParticleInLargestClusterGlobal();
        }
    }
    PS::F64 getHardEnergyDissipationLocal() const { return edisp_d; }
    PS::F64 getHardEnergyDissipationGlobal() const {
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
        PS::F64 edisp_d_ = edisp_d;
        return PS::Comm::getSum(edisp_d_);
#else
        return edisp_d;
#endif
    }

#if 0    
    void reserve_hard(const PS::U32 n) { ptcl_multi.reserve_hard(n); }
#else
    void reserve_hard(const PS::U32 n) {
        if (n > n_hard_reserved){
            n_hard_reserved= n* 2;
            ptcl_multi.reserve_hard(n_hard_reserved);
        }
    }
#endif    
    
    
    void showParticleID() const {
        PS::S32 size = ptcl_multi.size();
        for ( PS::S32 i=0; i<size; i++ ){
            bool flag = ptcl_multi.at(i).at(0).inDomain;
            std::cout << "Rank " << PS::Comm::getRank()
                      << " Cluster " << ptcl_multi.at(i).at(0).id_cluster
                      << " (" << flag << "): ";
            PS::S32 sizei = ptcl_multi.at(i).size();
            for ( PS::S32 j=0; j<sizei; j++ ){
                std::cout << " " << ptcl_multi.at(i).at(j).id;
                assert( flag == ptcl_multi.at(i).at(j).inDomain );
            }
            std::cout << std::endl;
        }
    }

    void initialize()
    {
        n_hard_reserved = 0;
    }
    void clear(){
    //        list_iso.clear();
        list_multi.clear();        
        ptcl_multi.clear();
        mp_cluster.clear();
        collision_list.clear();
        frag_list.clear();

        n_col = n_frag = 0;
        edisp = edisp_d = 0.;
        t_cluster_longest = 0.; n_cluster_longest = 0; ncol_cluster_longest = 0;
	for(auto i=0;i<NHARDTIMERS; i++)timers[i]=0;
	timers[0]=PS::GetWtime();
    }

    template <class Tpsys, class Tpsys2>
    PS::S32 makeList(Tpsys & pp,
                     Tpsys2 & ex_pp);

    template <class Tpsys, class Tpsys2, class NL>
    PS::S32 timeIntegrate(Tpsys & pp,
                          Tpsys2 & ex_pp,
                          NL & NList,
                          //NL2 & ex_NList,
                          const PS::S64 istep);

    static void rewriteFragmentID(std::vector<PS::S64> & id_frag_list,
                                  std::vector<Collision> & col_list,
                                  PS::S32 n_col_tot,
                                  PS::S32 n_frag_tot,
                                  PS::S64 & id_next);
    template <class Tpsys, class Tpsys2>
    PS::S32 addFragment2ParticleSystem(Tpsys & pp,
                                       Tpsys2 & ex_pp,
                                       PS::S64 & id_next,
                                       AsyncRecordWriter<Collision> & col_writer); 
};

#if 0
template <class Tpsys, class Tpsys2>
    inline PS::S32 HardSystem::makeList(Tpsys & pp,
					Tpsys2 & ex_pp)
{
    const PS::S32 n_pp    = pp.getNumberOfParticleLocal();
    const PS::S32 n_ex_pp = ex_pp.getNumberOfParticleLocal();
    PS::S32 n_ptcl_loc = 0;
    PS::S32 n_cluster_loc = 0;
    PS::U32 tmp = 0;
    PS::S32 isotmp[n_pp];
    PS::S32 niso=0;
    for ( PS::S32 i=0; i<n_pp; i++ ){
        if ( pp[i].neighbor.number ){
            if ( pp[i].isSent ) continue;
            auto itr = mp_cluster.find(pp[i].id_cluster);                    
            if ( itr == mp_cluster.end() ){
                mp_cluster[pp[i].id_cluster] = tmp;
		list_multi.push_back(std::vector<std::pair<bool,PS::S32> >{std::make_pair(true, i)});
                tmp ++;
                assert( list_multi.size() == tmp );
            } else {
                assert( mp_cluster.at(pp[i].id_cluster) == itr->second );
                list_multi.at(itr->second).push_back(std::make_pair(true, i));
            }
            n_ptcl_loc ++;
        } else {
            list_iso.push_back(i);
            n_ptcl_loc ++;
        }
    }
    
    
    for ( PS::S32 i=0; i<n_ex_pp; i++ ){
	assert( ex_pp[i].neighbor.number > 0 );
	assert( ex_pp[i].isSent );
	assert( !ex_pp[i].inDomain );
	auto itr = mp_cluster.find(ex_pp[i].id_cluster);                    
	if ( itr == mp_cluster.end() ){
	    mp_cluster[ex_pp[i].id_cluster] = tmp;
	    list_multi.push_back(std::vector<std::pair<bool,PS::S32> >{std::make_pair(false, i)});
	    tmp ++;
	    assert( list_multi.size() == tmp );
	} else {
	    assert( mp_cluster.at(ex_pp[i].id_cluster) == itr->second );
	    list_multi.at(itr->second).push_back(std::make_pair(false, i));
	}
	n_ptcl_loc ++;
    }
    n_cluster_loc = tmp;
    assert( list_multi.size() == tmp );
    ptcl_multi.resize(n_cluster_loc);
    
    return n_ptcl_loc;
}
#endif
template <class Tpsys, class Tpsys2>
inline PS::S32 HardSystem::makeList(Tpsys & pp,
                                    Tpsys2 & ex_pp)
{
    auto time0 = PS::GetWtime();
    const PS::S32 n_pp    = pp.getNumberOfParticleLocal();
    const PS::S32 n_ex_pp = ex_pp.getNumberOfParticleLocal();
    PS::S32 n_ptcl_loc = 0;
    PS::S32 n_cluster_loc = 0;
    PS::U32 tmp = 0;
    PS::S32 niso=0;

#pragma omp parallel for reduction(+:niso,n_ptcl_loc) schedule(static)
    for ( PS::S32 i=0; i<n_pp; i++ ){
        if ( pp[i].isDead ) continue;          // deferred removal: not part of the hard system
        if (! pp[i].neighbor.number ){
            niso++;
            n_ptcl_loc ++; 
        }	    
	
    }
    list_iso_size = niso;
    auto time1 = PS::GetWtime();

    
    auto ncmax = n_pp - niso+ n_ex_pp+100;
    std::vector<BoolInt> keys(ncmax);
    PS::S32 nkeys=0;
#ifndef PARTICLE_SIMULATOR_THREAD_PARALLEL
    for ( PS::S32 i=0; i<n_pp; i++ ){
        if ( pp[i].neighbor.number && ! pp[i].isSent && ! pp[i].isDead ){
            keys[nkeys].isin=true;
            keys[nkeys].id=i;
            keys[nkeys].cid=pp[i].id_cluster;
            nkeys++;
        }
    }
#else
    auto n_threads = PS::Comm::getNumberOfThread();
    auto ncpp = (n_pp + n_threads )/n_threads;
    std::vector<int> workindex((size_t)n_threads * ncpp);
    std::vector<int> nwork(n_threads);
#pragma omp parallel for schedule(static)
    for(auto ic = 0; ic < n_threads; ic++){
        auto istart = ic*ncpp;
        auto iend = istart + ncpp;
        if (iend > n_pp) iend = n_pp;
        auto ntmp=0;
        for(auto j = istart; j<iend; j++){
            if ( pp[j].neighbor.number && ! pp[j].isSent && ! pp[j].isDead ){
                workindex[ic*ncpp + ntmp]=j;
                ntmp++;
            }
        }
        nwork[ic]=ntmp;
    }
    
    for(auto ic = 0; ic < n_threads; ic++){
        for(auto j = 0; j<nwork[ic]; j++){
            keys[nkeys].isin=true;
            keys[nkeys].id=workindex[ic*ncpp + j];
            keys[nkeys].cid=pp[workindex[ic*ncpp + j]].id_cluster;
            nkeys++;
        }
    }

#endif

#ifdef DEBUG_TIME_MISMATCH
    {
        PS::S32 n_should_be = 0;
        for (PS::S32 i = 0; i < n_pp; i++) {
            if (pp[i].neighbor.number && !pp[i].isSent) n_should_be++;
        }
        fprintf(stderr, "[DEBUG-MAKELIST-COUNT] rank=%d n_should_be=%d nkeys=%d n_pp=%d niso=%d\n",
                PS::Comm::getRank(), n_should_be, nkeys, n_pp, niso);
        if (n_should_be != nkeys) {
            fprintf(stderr, "[DEBUG-MAKELIST] rank=%d n_should_be=%d nkeys=%d n_pp=%d niso=%d MISMATCH!\n",
                    PS::Comm::getRank(), n_should_be, nkeys, n_pp, niso);
        }
    }
#endif

    for ( PS::S32 i=0; i<n_ex_pp; i++ ){
        keys[nkeys].isin=false;
        keys[nkeys].id=i;
        keys[nkeys].cid=ex_pp[i].id_cluster;
        nkeys++;
    }


    n_ptcl_loc +=nkeys;
#ifdef DEBUG_TIME_MISMATCH
    {
        // Count unique local indices before sort
        PS::S32 n_local_before = 0;
        for (PS::S32 ki = 0; ki < nkeys; ki++) {
            if (keys[ki].isin) n_local_before++;
        }
        fprintf(stderr, "[DEBUG-SORT] rank=%d n_local_before_sort=%d nkeys=%d\n",
                PS::Comm::getRank(), n_local_before, nkeys);
    }
#endif
    std::sort(keys.begin(), keys.begin() + nkeys,
              [](const BoolInt & a, const BoolInt & b) { return a.cid < b.cid; });
#ifdef DEBUG_TIME_MISMATCH
    {
        PS::S32 n_local_after = 0;
        std::set<PS::S32> unique_ids;
        for (PS::S32 ki = 0; ki < nkeys; ki++) {
            if (keys[ki].isin) {
                n_local_after++;
                unique_ids.insert(keys[ki].id);
            }
        }
        fprintf(stderr, "[DEBUG-SORT] rank=%d n_local_after_sort=%d n_unique_local=%d\n",
                PS::Comm::getRank(), n_local_after, (PS::S32)unique_ids.size());
        if (n_local_after != (PS::S32)unique_ids.size()) {
            fprintf(stderr, "[DEBUG-SORT] DUPLICATE DETECTED! n_local=%d n_unique=%d diff=%d\n",
                    n_local_after, (PS::S32)unique_ids.size(), n_local_after - (PS::S32)unique_ids.size());
        }
    }
#endif
    PS::S32 nc = 0;
    if (nkeys > 0) nc=1;
    std::vector<PS::S32> startloc(ncmax);
    std::vector<PS::S32> ccount(ncmax);
    startloc[0]=0;
    for(auto i=1; i<nkeys; i++){
        if (keys[i].cid != keys[i-1].cid){
            startloc[nc]=i;
            nc++;
        }
    }
    startloc[nc] = nkeys;
    for(auto i=0; i<nc; i++){
        ccount[i]= startloc[i+1]-startloc[i];
    }
    auto time2 = PS::GetWtime();

    list_multi.resize(nc);
    //#pragma omp parallel for schedule(static) become slower on A64fx
    for(auto i=0;i<nc; i++){
        list_multi[i].resize(ccount[i]);
        for(auto j=0;j<ccount[i]; j++){
            list_multi[i][j]=std::make_pair(keys[startloc[i]+j].isin,
                                            keys[startloc[i]+j].id);
        }
    }

#ifdef DEBUG_TIME_MISMATCH
    {
        PS::S32 n_local_in_list = 0;
        for (PS::S32 ci = 0; ci < nc; ci++) {
            for (PS::S32 cj = 0; cj < (PS::S32)list_multi[ci].size(); cj++) {
                if (list_multi[ci][cj].first) n_local_in_list++;
            }
        }
        PS::S32 n_local_keys = 0;
        for (PS::S32 ki = 0; ki < nkeys; ki++) {
            if (keys[ki].isin) n_local_keys++;
        }
        if (n_local_in_list != n_local_keys) {
            fprintf(stderr, "[DEBUG-MAKELIST] rank=%d n_local_in_list=%d n_local_keys=%d SORT_LOSS!\n",
                    PS::Comm::getRank(), n_local_in_list, n_local_keys);
        }
    }
#endif

#ifdef DEBUG_TIME_MISMATCH
    {
        // Build reverse lookup identical to SNAPSHOT
        std::vector<PS::S32> in_list_check(n_pp, 0);
        for (PS::S32 ci = 0; ci < nc; ci++) {
            for (PS::S32 cj = 0; cj < (PS::S32)list_multi[ci].size(); cj++) {
                if (list_multi[ci][cj].first) {
                    PS::S32 idx = list_multi[ci][cj].second;
                    if (idx >= 0 && idx < n_pp) in_list_check[idx] = 1;
                }
            }
        }
        PS::S32 n_unique_in_list = 0, n_orphan_ml = 0;
        for (PS::S32 i = 0; i < n_pp; i++) {
            if (in_list_check[i]) n_unique_in_list++;
            if (pp[i].neighbor.number && !pp[i].isSent && !pp[i].isDead && !in_list_check[i]) n_orphan_ml++;
        }
        fprintf(stderr, "[DEBUG-MAKELIST-REVLOOKUP] rank=%d n_unique_in_list=%d n_orphan_ml=%d\n",
                PS::Comm::getRank(), n_unique_in_list, n_orphan_ml);
        if (n_orphan_ml > 0) {
            PS::S32 printed = 0;
            for (PS::S32 i = 0; i < n_pp && printed < 5; i++) {
                if (pp[i].neighbor.number && !pp[i].isSent && !pp[i].isDead && !in_list_check[i]) {
                    // Check if this particle's index appears in keys
                    PS::S32 found_in_keys = 0;
                    for (PS::S32 ki = 0; ki < nkeys; ki++) {
                        if (keys[ki].isin && keys[ki].id == i) { found_in_keys = 1; break; }
                    }
                    fprintf(stderr, "[DEBUG-MAKELIST-ORPHAN] rank=%d i=%d id=%lld neighbor=%d isSent=%d isDead=%d id_cluster=%lld found_in_keys=%d\n",
                            PS::Comm::getRank(), i, (long long)pp[i].id, pp[i].neighbor.number,
                            (int)pp[i].isSent, (int)pp[i].isDead, (long long)pp[i].id_cluster, found_in_keys);
                    printed++;
                }
            }
        }
    }
#endif

    auto time3 = PS::GetWtime();

    n_cluster_loc = nc;
    assert( list_multi.size() == nc );

    ptcl_multi.resize(n_cluster_loc);
    timers[6]=time1-time0;
    timers[7]=time2-time1;
    timers[8]=time3-time2;

    
    return n_ptcl_loc;
}
 
#if 0
template <class Tpsys, class Tpsys2, class NL>
inline PS::S32 HardSystem::timeIntegrate(Tpsys & pp,
                                         Tpsys2 & ex_pp,
                                         NL & NList,
                                         //NL2 & ex_NList,
                                         const PS::S64 istep)
{
    PS::S32 n_all = list_multi.size() + list_iso_size;
    PS::S32 n_ptcl_loc = 0;

#pragma omp parallel for reduction(+:n_ptcl_loc) schedule (dynamic)
    for ( PS::S32 ii=0; ii<n_all; ii++ ){
        PS::S32 size = list_multi.size();
        if ( ii<size ){
            PS::S32 i = ii;
            //for ( PS::S32 i=0; i<size; i++ ){
            PS::S32 n_p = list_multi.at(i).size();
            PS::S32 id_cluster = 0;
            std::unordered_map<PS::S64, PS::S32> id_map;
            ptcl_multi[i].clear();
            id_map.clear();
            
            // Add Particle To Hard System
            ptcl_multi[i].reserve(n_p);
            for ( PS::S32 j=0; j<n_p; j++ ){
                std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
                PS::S32 id_loc = adr.second;
                if ( adr.first ) {
                    ptcl_multi[i].push_back(FPH_t(pp[id_loc]));
                    ptcl_multi[i][j].copyList(NList[id_loc]);
                } else {
                    ptcl_multi[i].push_back(FPH_t(ex_pp[id_loc]));
                    ptcl_multi[i][j].copyList(ex_NList[id_loc]);
                }
                if ( j==0 ) id_cluster = ptcl_multi[i][j].id_cluster;
                assert ( ptcl_multi[i][j].id_cluster == id_cluster );
                id_map[ptcl_multi[i][j].id] = j;
            }

            // Make Neighbor List
#ifdef TEST_PTCL
            for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map, ptcl_multi[i]);
#else
            for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map);
#endif

            PS::S32 n_col_tmp  = 0;
            PS::S32 n_frag_tmp = 0;
            PS::F64 edisp_tmp   = 0.;
            PS::F64 edisp_d_tmp = 0.;
            timeIntegrate_multi(ptcl_multi[i], 0., FP_t::dt_tree,
                                n_col_tmp, n_frag_tmp, edisp_tmp, edisp_d_tmp, collision_list_tmp);
            if ( n_col_tmp > 0 ){
#pragma omp critical
                {
                    n_col  += n_col_tmp;
                    n_frag += n_frag_tmp;
                    edisp   += edisp_tmp;
                    edisp_d += edisp_d_tmp;
                    for ( PS::S32 j=0; j<n_col_tmp; j++ ) 
                        collision_list.push_back(collision_list_tmp.at(j));
                    for ( PS::S32 j=0; j<n_frag_tmp; j++ ) 
                        frag_list.push_back(std::make_pair(i, ptcl_multi[i].size()-n_frag_tmp+j));
                }
            }

            PS::S32 sizei = ptcl_multi[i].size();
            for ( PS::S32 j=0; j<sizei; j++ ) {
                ptcl_multi[i][j].n_cluster = ptcl_multi[i].size();
                ptcl_multi[i][j].resetTime();
            }
                
            for ( PS::S32 j=0; j<sizei-n_frag_tmp; j++ ){
                std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
                PS::S32 id_loc = adr.second;
                if ( adr.first ) {
                    if ( !ptcl_multi[i][j].isDead ) assert ( pp[id_loc].id == ptcl_multi[i][j].id );
                    pp[id_loc] = FP_t(ptcl_multi[i][j]);
                    pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
                } else {
                    if ( !ptcl_multi[i][j].isDead ) assert ( ex_pp[id_loc].id == ptcl_multi[i][j].id );
                    ex_pp[id_loc] = FP_t(ptcl_multi[i][j]);
                    ex_pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
                }
                n_ptcl_loc ++;
            }
            
            
        } else {
            PS::S32 i = ii - list_multi.size();
            //#pragma omp parallel for reduction(+:n_ptcl_loc)
            //for ( PS::S32 i=0; i<list_iso_size; i++ ){
#ifndef WITHOUT_SUN
            if ( pp[list_iso[i]].getEccentricity() < 0.8 && FP_t::eps2 == 0. ){
                timeIntegrateKepler_isolated(pp[list_iso[i]], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
            } else {
                FPH_t pi = FPH_t(pp[list_iso[i]]);
                timeIntegrate_isolated(pi, 0., FP_t::dt_tree);
                pi.resetTime();
                pp[list_iso[i]] = FP_t(pi);
            }
#else
            freeMotion(pp[list_iso[i]], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
#endif
            n_ptcl_loc ++;

            pp[list_iso[i]].n_cluster = 1;
        }
    }
    
    return n_ptcl_loc;
}
#else
template <class Tpsys, class Tpsys2, class NL>
inline PS::S32 HardSystem::timeIntegrate(Tpsys & pp,
                                         Tpsys2 & ex_pp,
                                         NL & NList,
                                         //NL2 & ex_NList,
                                         const PS::S64 istep)
{
    PS::S32 n_ptcl_loc = 0;
    const PS::S32 large_cluster_size = 64;

#ifdef DEBUG_TIME_MISMATCH
    {
        PS::F64 expected_time = (istep-1) * FP_t::dt_tree;
        PS::S32 n_bad = 0;
        for (PS::S32 i = 0; i < pp.getNumberOfParticleLocal(); i++) {
            if (!pp[i].isDead && pp[i].time != expected_time) {
                if (n_bad < 10) {
                    fprintf(stderr, "[DEBUG-TI-ENTRY] rank=%d istep=%lld i=%d id=%lld time=%.15e expected=%.15e neighbor=%d isSent=%d id_cluster=%lld\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].time, expected_time,
                            pp[i].neighbor.number, (int)pp[i].isSent, (long long)pp[i].id_cluster);
                }
                n_bad++;
            }
        }
        if (n_bad > 0) fprintf(stderr, "[DEBUG-TI-ENTRY] rank=%d istep=%lld total_bad=%d\n", PS::Comm::getRank(), (long long)istep, n_bad);
    }
#endif

#ifdef DEBUG_TIME_MISMATCH
    // Snapshot neighbor.number for all local particles
    const PS::S32 n_snap = pp.getNumberOfParticleLocal();
    std::vector<PS::S32> ngb_snapshot(n_snap);
    std::vector<PS::S32> in_list(n_snap, 0);
    for (PS::S32 i = 0; i < n_snap; i++) {
        ngb_snapshot[i] = pp[i].neighbor.number;
    }
    // Mark which local particles are in list_multi
    for (PS::S32 ci = 0; ci < (PS::S32)list_multi.size(); ci++) {
        for (PS::S32 cj = 0; cj < (PS::S32)list_multi[ci].size(); cj++) {
            if (list_multi[ci][cj].first) {
                PS::S32 idx = list_multi[ci][cj].second;
                if (idx >= 0 && idx < n_snap) in_list[idx] = 1;
            }
        }
    }
    {
        PS::S32 n_ngb_nonzero = 0, n_in_list = 0, n_orphan = 0;
        for (PS::S32 i = 0; i < n_snap; i++) {
            if (pp[i].neighbor.number && !pp[i].isSent) n_ngb_nonzero++;
            if (in_list[i]) n_in_list++;
            if (pp[i].neighbor.number && !pp[i].isSent && !in_list[i] && !pp[i].isDead) n_orphan++;
        }
        fprintf(stderr, "[DEBUG-SNAPSHOT] rank=%d istep=%lld n_snap=%d n_ngb_nonzero=%d n_in_list=%d n_orphan=%d\n",
                PS::Comm::getRank(), (long long)istep, n_snap, n_ngb_nonzero, n_in_list, n_orphan);
        if (n_orphan > 0) {
            PS::S32 printed = 0;
            for (PS::S32 i = 0; i < n_snap && printed < 5; i++) {
                if (pp[i].neighbor.number && !pp[i].isSent && !in_list[i] && !pp[i].isDead) {
                    fprintf(stderr, "[DEBUG-SNAPSHOT] ORPHAN rank=%d istep=%lld i=%d id=%lld neighbor=%d id_cluster=%lld time=%.15e\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].neighbor.number, (long long)pp[i].id_cluster, pp[i].time);
                    printed++;
                }
            }
        }
    }
#endif

    PS::S32 size = list_multi.size();
    auto time0 = PS::GetWtime();
    std::vector<PS::S32> small_cluster, large_cluster;
    small_cluster.clear();
    large_cluster.clear();
    for ( PS::S32 i=0; i<size; i++ ){
        if ( list_multi.at(i).size() < large_cluster_size ){
            small_cluster.push_back(i);
        } else {
            large_cluster.push_back(i);
        }
    }
    std::sort(small_cluster.begin(), small_cluster.end(),
              [&](PS::S32 a, PS::S32 b) {
                  return list_multi.at(a).size() > list_multi.at(b).size();
              });
    PS::S32 n_small = small_cluster.size();
    PS::S32 n_large = large_cluster.size();
    PS::S32 n_all = n_small + list_iso_size;

    ///////////////////////////////////
    ///   Integrate Large Cluster   ///
    ///////////////////////////////////
    for ( PS::S32 ii=0; ii<n_large; ii++ ){
        PS::S32 i = large_cluster.at(ii);
        PS::S32 n_p = list_multi.at(i).size();
        PS::S32 id_cluster = 0;
        //std::map<PS::S64, PS::S32> id_map;
        ptcl_multi[i].clear();
        //id_map.clear();
        assert( large_cluster_size <= n_p );
        
        // Add Particle To Hard System
        ptcl_multi[i].reserve(n_p);
        for ( PS::S32 j=0; j<n_p; j++ ){
            std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
            PS::S32 id_loc = adr.second;
            if ( adr.first ) {
                ptcl_multi[i].push_back(FPH_t(pp[id_loc]));
                //ptcl_multi[i][j].copyList(NList[id_loc]);
            } else {
                ptcl_multi[i].push_back(FPH_t(ex_pp[id_loc]));
                //ptcl_multi[i][j].copyList(ex_NList[id_loc]);
            }
            if ( j==0 ) id_cluster = ptcl_multi[i][j].id_cluster;
            assert ( ptcl_multi[i][j].id_cluster == id_cluster );
            //id_map[ptcl_multi[i][j].id] = j;
        }

        // Make Neighbor List
        //#ifdef TEST_PTCL
        //#pragma omp parallel for
        //for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map, ptcl_multi[i]);
        //#else
        //#pragma omp parallel for
        //for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map);
        //#endif
        
        PS::S32 n_col_tmp  = 0;
        PS::S32 n_frag_tmp = 0;
        PS::F64 edisp_tmp   = 0.;
        PS::F64 edisp_d_tmp = 0.;
        std::vector<Collision> collision_list_tmp;
#ifdef KS_INTEGRATION
        BinaryNeighborCache binary_neighbors;
        binary_neighbors.defer(pp, list_multi[i], NList);
#endif
        const PS::F64 t_cl0 = PS::GetWtime();
        timeIntegrate_multi_omp(ptcl_multi[i], 0., FP_t::dt_tree,
                                n_col_tmp, n_frag_tmp, edisp_tmp, edisp_d_tmp, collision_list_tmp
#ifdef KS_INTEGRATION
                                , &binary_neighbors
#endif
                                );
        noteClusterTime(PS::GetWtime() - t_cl0, n_p, n_col_tmp);
        if ( n_col_tmp > 0 ){
            n_col  += n_col_tmp;
            n_frag += n_frag_tmp;
            edisp   += edisp_tmp;
            edisp_d += edisp_d_tmp;
            for ( PS::S32 j=0; j<n_col_tmp; j++ )
                collision_list.push_back(collision_list_tmp.at(j));
            for ( PS::S32 j=0; j<n_frag_tmp; j++ ) 
                frag_list.push_back(std::make_pair(i, ptcl_multi[i].size()-n_frag_tmp+j));
        }
        
        PS::S32 sizei = ptcl_multi[i].size();
#pragma omp parallel for
        for ( PS::S32 j=0; j<sizei; j++ ) {
            ptcl_multi[i][j].n_cluster = ptcl_multi[i].size();
            ptcl_multi[i][j].resetTime();
        }

#pragma omp parallel for reduction(+:n_ptcl_loc)
        for ( PS::S32 j=0; j<sizei-n_frag_tmp; j++ ){
            std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
            PS::S32 id_loc = adr.second;
            if ( adr.first ) {
                if ( !ptcl_multi[i][j].isDead ) assert ( pp[id_loc].id == ptcl_multi[i][j].id );
                pp[id_loc] = FP_t(ptcl_multi[i][j]);
                //pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
            } else {
                if ( !ptcl_multi[i][j].isDead ) assert ( ex_pp[id_loc].id == ptcl_multi[i][j].id );
                ex_pp[id_loc] = FP_t(ptcl_multi[i][j]);
                //ex_pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
            }
            n_ptcl_loc ++;
        }
    }
#ifdef DEBUG_TIME_MISMATCH
    {
        PS::F64 expected_time = (istep-1) * FP_t::dt_tree;
        PS::F64 expected_after = istep * FP_t::dt_tree;
        PS::S32 n_bad = 0;
        for (PS::S32 i = 0; i < pp.getNumberOfParticleLocal(); i++) {
            if (!pp[i].isDead && pp[i].time != expected_time && pp[i].time != expected_after) {
                if (n_bad < 10) {
                    fprintf(stderr, "[DEBUG-POST-LARGE] rank=%d istep=%lld i=%d id=%lld time=%.15e neighbor=%d\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].time, pp[i].neighbor.number);
                }
                n_bad++;
            }
        }
        if (n_bad > 0) fprintf(stderr, "[DEBUG-POST-LARGE] rank=%d istep=%lld total_bad=%d\n", PS::Comm::getRank(), (long long)istep, n_bad);
    }
    {
        PS::S32 n_changed = 0;
        for (PS::S32 i = 0; i < n_snap; i++) {
            if (ngb_snapshot[i] == 0 && pp[i].neighbor.number != 0 && !in_list[i]) {
                if (n_changed < 5) {
                    fprintf(stderr, "[DEBUG-NGBchange-LARGE] rank=%d istep=%lld i=%d id=%lld old_ngb=0 new_ngb=%d in_list=0\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].neighbor.number);
                }
                n_changed++;
            }
        }
        if (n_changed > 0) {
            fprintf(stderr, "[DEBUG-NGBchange-LARGE] rank=%d istep=%lld total_changed=%d\n",
                    PS::Comm::getRank(), (long long)istep, n_changed);
        }
    }
#endif
    auto time1 = PS::GetWtime();

    //////////////////////////////////////////////////////
    ///   Integrate Small Cluster & Isolated Particle  ///
    //////////////////////////////////////////////////////
    //    printf("rank, nc = %d %d\n", PS::Comm::getRank(), n_small);
    //std::map<PS::S64, PS::S32> id_map[n_small];
    //for ( auto  ii=0; ii<n_small; ii++ )
        //id_map[ii].clear();

    /*    auto time4= PS::GetWtime();
    const PS::S32 n_pp    = pp.getNumberOfParticleLocal();

#pragma omp parallel for schedule(static)
    //#if USE_ISO_LIST    
	//for ( PS::S32 ii=n_small; ii<n_all; ii++ ){
	//    PS::S32 i = list_iso[ii - n_small];
    //#else
    for ( PS::S32 i=0; i<n_pp; i++ )if( !pp[i].neighbor.number ){
            //#endif
            
#ifndef WITHOUT_SUN
            if ( pp[i].getEccentricity() < 0.8 && FP_t::eps2_sun == 0. ){
                timeIntegrateKepler_isolated(pp[i], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
            } else {
                FPH_t pi = FPH_t(pp[i]);
                timeIntegrate_isolated(pi, 0., FP_t::dt_tree);
                //timeIntegrate_isolated(pi, (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
                pi.resetTime();
                pp[i] = FP_t(pi);
            }
#else
            freeMotion(pp[i], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
#endif
            
            pp[i].n_cluster = 1;
        }
        n_ptcl_loc += n_all - n_small;
*/
    
    
#pragma omp parallel for reduction(+:n_ptcl_loc) schedule (dynamic,2)
    for ( PS::S32 ii=0; ii<n_small; ii++ ){
        PS::S32 i = small_cluster.at(ii);
        PS::S32 n_p = list_multi.at(i).size();
        PS::S32 id_cluster = 0;
        ptcl_multi[i].clear();
        assert( large_cluster_size > n_p );
        
        // Add Particle To Hard System
        ptcl_multi[i].reserve(n_p);
        for ( PS::S32 j=0; j<n_p; j++ ){
            std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
            PS::S32 id_loc = adr.second;
            if ( adr.first ) {
                ptcl_multi[i].push_back(FPH_t(pp[id_loc]));
                //ptcl_multi[i][j].copyList(NList[id_loc]);
            } else {
                ptcl_multi[i].push_back(FPH_t(ex_pp[id_loc]));
                //ptcl_multi[i][j].copyList(ex_NList[id_loc]);
            }
            if ( j==0 ) id_cluster = ptcl_multi[i][j].id_cluster;
            assert ( ptcl_multi[i][j].id_cluster == id_cluster );
            //id_map[ii][ptcl_multi[i][j].id] = j;
        }
    }	
    auto time2 = PS::GetWtime();
    //#pragma omp parallel for reduction(+:n_ptcl_loc) schedule (dynamic,2)
    //for ( PS::S32 ii=0; ii<n_small; ii++ ){
	//PS::S32 i = small_cluster.at(ii);
	//PS::S32 n_p = list_multi.at(i).size();
	// Make Neighbor List
    //#ifdef TEST_PTCL
	//for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map[ii], ptcl_multi[i]);
    //#else
	//for ( PS::S32 j=0; j<n_p; j++ ) ptcl_multi[i][j].makeHardList(id_map[ii]);
    //#endif
    //}
    auto time3 = PS::GetWtime();
#pragma omp parallel for reduction(+:n_ptcl_loc) schedule (dynamic,2)
    for ( PS::S32 ii=0; ii<n_small; ii++ ){
	PS::S32 i = small_cluster.at(ii);
	PS::S32 n_p = list_multi.at(i).size();
	
	PS::S32 n_col_tmp  = 0;
	PS::S32 n_frag_tmp = 0;
	PS::F64 edisp_tmp   = 0.;
	PS::F64 edisp_d_tmp = 0.;
	std::vector<Collision> collision_list_tmp;
	const PS::F64 t_cl0 = PS::GetWtime();
	timeIntegrate_multi(ptcl_multi[i], 0., FP_t::dt_tree,
			    n_col_tmp, n_frag_tmp, edisp_tmp, edisp_d_tmp, collision_list_tmp);
	noteClusterTime(PS::GetWtime() - t_cl0, n_p, n_col_tmp);
#ifdef HARD_TAIL_DEBUG
	dumpSlowCluster(ptcl_multi[i], PS::GetWtime() - t_cl0, n_col_tmp, istep);
#endif

	if ( n_col_tmp > 0 ){
#pragma omp critical
	    {
		n_col  += n_col_tmp;
		n_frag += n_frag_tmp;
		edisp   += edisp_tmp;
		edisp_d += edisp_d_tmp;
		for ( PS::S32 j=0; j<n_col_tmp; j++ )
		    collision_list.push_back(collision_list_tmp.at(j));
		for ( PS::S32 j=0; j<n_frag_tmp; j++ )
		    frag_list.push_back(std::make_pair(i, ptcl_multi[i].size()-n_frag_tmp+j));
	    }
	}

	    
	PS::S32 sizei = ptcl_multi[i].size();
	for ( PS::S32 j=0; j<sizei; j++ ) {
	    ptcl_multi[i][j].n_cluster = ptcl_multi[i].size();
	    ptcl_multi[i][j].resetTime();
	}

#ifdef DEBUG_TIME_MISMATCH
        {
            PS::F64 expected_after_hard = istep * FP_t::dt_tree;
            for (PS::S32 j = 0; j < sizei; j++) {
                if (ptcl_multi[i][j].isDead) continue;
                if (ptcl_multi[i][j].time != expected_after_hard) {
                    std::pair<bool,PS::S32> adr = (j < (PS::S32)list_multi.at(i).size()) ? list_multi.at(i).at(j) : std::make_pair(false, -1);
                    fprintf(stderr, "[DEBUG-SMALL-WRITEBACK] rank=%d istep=%lld cluster=%d j=%d id=%lld time=%.15e expected=%.15e is_local=%d id_loc=%d\n",
                            PS::Comm::getRank(), (long long)istep, i, j, (long long)ptcl_multi[i][j].id,
                            ptcl_multi[i][j].time, expected_after_hard,
                            (int)adr.first, adr.second);
                }
            }
        }
#endif

	for ( PS::S32 j=0; j<sizei-n_frag_tmp; j++ ){
	    std::pair<bool,PS::S32> adr = list_multi.at(i).at(j);
	    PS::S32 id_loc = adr.second;
	    if ( adr.first ) {
            if ( !ptcl_multi[i][j].isDead ) assert ( pp[id_loc].id == ptcl_multi[i][j].id );
            pp[id_loc] = FP_t(ptcl_multi[i][j]);
            //pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
	    } else {
            if ( !ptcl_multi[i][j].isDead ) assert ( ex_pp[id_loc].id == ptcl_multi[i][j].id );
            ex_pp[id_loc] = FP_t(ptcl_multi[i][j]);
            //ex_pp[id_loc].neighbor.number = ptcl_multi[i][j].n_list.size();
	    }
	    n_ptcl_loc ++;
	}
    }
#ifdef DEBUG_TIME_MISMATCH
    {
        PS::S32 n_changed = 0;
        for (PS::S32 i = 0; i < n_snap; i++) {
            if (ngb_snapshot[i] == 0 && pp[i].neighbor.number != 0 && !in_list[i]) {
                if (n_changed < 5) {
                    fprintf(stderr, "[DEBUG-NGBchange-SMALL] rank=%d istep=%lld i=%d id=%lld old_ngb=0 new_ngb=%d in_list=0 id_cluster=%lld time=%.15e\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].neighbor.number, (long long)pp[i].id_cluster, pp[i].time);
                    // Find which cluster wrote to an adjacent index
                    if (n_changed <= 5) {
                        for (PS::S32 ci = 0; ci < (PS::S32)list_multi.size(); ci++) {
                            for (PS::S32 cj = 0; cj < (PS::S32)list_multi[ci].size(); cj++) {
                                if (list_multi[ci][cj].first) {
                                    PS::S32 adj = list_multi[ci][cj].second;
                                    if (adj == i-1 || adj == i+1) {
                                        fprintf(stderr, "[DEBUG-NGBchange-SMALL] ADJACENT rank=%d i=%d adj_idx=%d adj_id=%lld cluster=%d\n",
                                                PS::Comm::getRank(), i, adj, (long long)pp[adj].id, ci);
                                    }
                                }
                            }
                        }
                    }
                }
                n_changed++;
            }
        }
        if (n_changed > 0) {
            fprintf(stderr, "[DEBUG-NGBchange-SMALL] rank=%d istep=%lld total_changed=%d\n",
                    PS::Comm::getRank(), (long long)istep, n_changed);
        }
    }
#endif
#ifdef DEBUG_TIME_MISMATCH
    {
        PS::F64 expected_before = (istep-1) * FP_t::dt_tree;
        PS::F64 expected_after = istep * FP_t::dt_tree;
        PS::S32 n_not_advanced = 0;
        PS::S32 n_advanced = 0;
        PS::S32 n_in_list = 0;
        PS::S32 n_not_in_list = 0;

        // Build reverse lookup: local particle index -> cluster index in list_multi
        std::vector<int> particle_cluster(pp.getNumberOfParticleLocal(), -1);
        for (PS::S32 ci = 0; ci < (PS::S32)list_multi.size(); ci++) {
            for (PS::S32 cj = 0; cj < (PS::S32)list_multi[ci].size(); cj++) {
                if (list_multi[ci][cj].first) { // local particle
                    PS::S32 idx = list_multi[ci][cj].second;
                    particle_cluster[idx] = ci;
                }
            }
        }

        // Build set of small_cluster indices for quick lookup
        std::set<PS::S32> small_cluster_set(small_cluster.begin(), small_cluster.end());

        for (PS::S32 i = 0; i < pp.getNumberOfParticleLocal(); i++) {
            if (pp[i].isDead) continue;
            if (pp[i].time == expected_after) { n_advanced++; continue; }
            if (pp[i].time == expected_before) {
                // This particle hasn't been advanced yet - should be either isSent or isolated
                if (pp[i].neighbor.number != 0 && !pp[i].isSent) {
                    // This particle has neighbors and is not sent - it should have been in a cluster!
                    PS::S32 cluster_idx = particle_cluster[i];
                    PS::S32 cluster_size = (cluster_idx >= 0) ? (PS::S32)list_multi[cluster_idx].size() : 0;
                    PS::S32 in_small = (cluster_idx >= 0) ? (small_cluster_set.count(cluster_idx) ? 1 : 0) : -1;

                    if (cluster_idx >= 0) {
                        n_in_list++;
                    } else {
                        n_not_in_list++;
                    }

                    if (n_not_advanced < 20) {
                        fprintf(stderr, "[DEBUG-POST-SMALL] MISSED rank=%d istep=%lld i=%d id=%lld time=%.15e neighbor=%d isSent=%d id_cluster=%lld cluster_idx=%d cluster_size=%d in_small=%d\n",
                                PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].time,
                                pp[i].neighbor.number, (int)pp[i].isSent, (long long)pp[i].id_cluster,
                                cluster_idx, cluster_size, in_small);
                    }
                    n_not_advanced++;
                }
            } else {
                // Unexpected time value
                fprintf(stderr, "[DEBUG-POST-SMALL] UNEXPECTED rank=%d istep=%lld i=%d id=%lld time=%.15e expected_before=%.15e expected_after=%.15e\n",
                        PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].time, expected_before, expected_after);
            }
        }
        if (n_not_advanced > 0) fprintf(stderr, "[DEBUG-POST-SMALL] rank=%d istep=%lld n_missed=%d n_in_list=%d n_not_in_list=%d n_advanced=%d n_total=%d\n",
                                         PS::Comm::getRank(), (long long)istep, n_not_advanced, n_in_list, n_not_in_list, n_advanced, (int)pp.getNumberOfParticleLocal());
    }
#endif

    auto time4= PS::GetWtime();
    const PS::S32 n_pp    = pp.getNumberOfParticleLocal();
	    
   #pragma omp parallel for schedule(static)
#if USE_ISO_LIST    
	for ( PS::S32 ii=n_small; ii<n_all; ii++ ){
	    PS::S32 i = list_iso[ii - n_small];
#else
        for ( PS::S32 i=0; i<n_pp; i++ )if( !pp[i].neighbor.number && !pp[i].isDead ){
#endif
		
	    
#ifndef WITHOUT_SUN
	    if ( pp[i].getEccentricity() < 0.8 && FP_t::eps2_sun == 0. ){
	    timeIntegrateKepler_isolated(pp[i], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
	} else {
	    FPH_t pi = FPH_t(pp[i]);
	    timeIntegrate_isolated(pi, 0., FP_t::dt_tree);
	    //timeIntegrate_isolated(pi, (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
	    pi.resetTime();
                pp[i] = FP_t(pi);
            }
#else
	freeMotion(pp[i], (istep-1)*FP_t::dt_tree, istep*FP_t::dt_tree);
#endif
	
	pp[i].n_cluster = 1;
    }
    n_ptcl_loc += n_all - n_small;
#ifdef DEBUG_TIME_MISMATCH
    {
        PS::F64 expected_after = istep * FP_t::dt_tree;
        PS::S32 n_not_done = 0;
        for (PS::S32 i = 0; i < pp.getNumberOfParticleLocal(); i++) {
            if (pp[i].isDead || pp[i].isSent) continue;
            if (pp[i].time != expected_after) {
                if (n_not_done < 20) {
                    fprintf(stderr, "[DEBUG-POST-ISO] NOT_DONE rank=%d istep=%lld i=%d id=%lld time=%.15e expected=%.15e neighbor=%d id_cluster=%lld\n",
                            PS::Comm::getRank(), (long long)istep, i, (long long)pp[i].id, pp[i].time, expected_after,
                            pp[i].neighbor.number, (long long)pp[i].id_cluster);
                }
                n_not_done++;
            }
        }
        if (n_not_done > 0) fprintf(stderr, "[DEBUG-POST-ISO] rank=%d istep=%lld total_not_done=%d\n", PS::Comm::getRank(), (long long)istep, n_not_done);
    }
#endif

    auto time5 = PS::GetWtime();
    timers[1]=time1-time0;
    timers[2]=time2-time1;
    timers[3]=time3-time2;
    timers[4]=time4-time3;
    timers[5]=time5-time4;
    //    printf("Hard inegrate times=%g %g %g\n", time0, time1, time2);
    return n_ptcl_loc;
}
#endif

inline void HardSystem::rewriteFragmentID(std::vector<PS::S64> & id_frag_list,
                                          std::vector<Collision> & col_list,
                                          PS::S32 n_col_tot,
                                          PS::S32 n_frag_tot,
                                          PS::S64 & id_next)
{
    std::map<PS::S64, PS::S64> id_old2new;
    id_old2new.clear();
        
    for ( PS::S32 i=0; i<n_col_tot; i++ ){
        PS::S32 n_fragi  = col_list[i].getNumberOfFragment();
        PS::S64 id_fragi = col_list[i].getFragmentID();
        if ( n_fragi == 0 ) continue;
        for ( PS::S32 j=0; j<n_fragi; j++ ){
            id_old2new[id_fragi - j] = id_next;
            id_next ++;
        }
    }
    
    for ( PS::S32 i=0; i<n_frag_tot; i++ )
        if ( id_frag_list[i] < 0 ) id_frag_list[i] = id_old2new.at(id_frag_list[i]);
    for ( PS::S32 i=0; i<n_col_tot; i++ )
        col_list[i].setNewFragmentID(id_old2new);
}

template <class Tpsys, class Tpsys2>
inline PS::S32 HardSystem::addFragment2ParticleSystem(Tpsys & pp,
                                                      Tpsys2 & ex_pp,
                                                      PS::S64 & id_next,
                                                      AsyncRecordWriter<Collision> & col_writer)
{
    const PS::S32 n_proc = PS::Comm::getNumberOfProc();
    //PS::S32 * n_col_list     = nullptr;
    //PS::S32 * n_frag_list    = nullptr;
    //Collision * col_list_tot = nullptr;
    //PS::S64 * id_frag_list   = nullptr;
    //PS::S64 * id_frag_loc    = nullptr;
    //PS::S32 * col_recv  = nullptr;
    //PS::S32 * frag_recv = nullptr;

    //id_frag_loc = new PS::S64[n_frag];
    id_frag_loc.resize(n_frag);
    for ( PS::S32 i=0; i<n_frag; i++ ){
        std::pair<PS::S32, PS::S32> adr = frag_list.at(i);
        id_frag_loc[i] = ptcl_multi[adr.first][adr.second].id;
    }
    if ( PS::Comm::getRank() == 0 ){
        //n_col_list  = new PS::S32[n_proc];
        //n_frag_list = new PS::S32[n_proc];
        //col_recv    = new PS::S32[n_proc];
        //frag_recv   = new PS::S32[n_proc];
        n_col_list.resize(n_proc);
        n_frag_list.resize(n_proc);
        col_recv.resize(n_proc);
        frag_recv.resize(n_proc);
    }
    // Send Number of Collision & Fragments
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
    MPI_Gather(&n_col,      1, PS::GetDataType(n_col),
               &n_col_list[0],  1, PS::GetDataType(n_col_list[0]),  0, MPI_COMM_WORLD);
    MPI_Gather(&n_frag,     1, PS::GetDataType(n_frag),
               &n_frag_list[0], 1, PS::GetDataType(n_frag_list[0]), 0, MPI_COMM_WORLD);
#else
    n_col_list[0]  = n_col;
    n_frag_list[0] = n_frag;
#endif
    //PS::Comm::gather(&n_col, 1, n_col_list);
    //PS::Comm::gather(&n_frag, 1, n_frag_list);

    PS::S32 n_col_tot = 0;
    PS::S32 n_frag_tot = 0;
    if ( PS::Comm::getRank() == 0 ){
        PS::S32 tmp_col = 0;
        PS::S32 tmp_frag = 0;
        for ( PS::S32 i=0; i<n_proc; i++ ){
            col_recv[i]  = tmp_col;
            frag_recv[i] = tmp_frag;
            tmp_col  += n_col_list[i];
            tmp_frag += n_frag_list[i];
        }
        //col_recv[n_proc]  = tmp_col;
        //frag_recv[n_proc] = tmp_frag;
        n_col_tot = tmp_col;
        n_frag_tot = tmp_frag;
        //col_list_tot = new Collision[n_col_tot];
        //id_frag_list = new PS::S64[n_frag_tot];
        col_list_tot.resize(n_col_tot);
        id_frag_list.resize(n_frag_tot);
    }
    // Send Collision Information & Fragments ID
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
    MPI_Gatherv(&collision_list[0],  n_col,                         PS::GetDataType(collision_list[0]),
                &col_list_tot[0],   &n_col_list[0],  &col_recv[0],  PS::GetDataType(col_list_tot[0]),   0, MPI_COMM_WORLD);
    MPI_Gatherv(&id_frag_loc[0],     n_frag,                        PS::GetDataType(id_frag_loc[0]),
                &id_frag_list[0],   &n_frag_list[0], &frag_recv[0], PS::GetDataType(id_frag_list[0]),   0, MPI_COMM_WORLD);
#else
    for(PS::S32 i=0; i<n_col; i++)  col_list_tot[i] = collision_list[i];
    for(PS::S32 i=0; i<n_frag; i++) id_frag_list[i] = id_frag_loc[i];
#endif
    //PS::Comm::gatherV(&collision_list[0], n_col,  col_list_tot, n_col_list,  col_recv);
    //PS::Comm::gatherV(id_frag_loc,        n_frag, id_frag_list, n_frag_list, frag_recv);
    
    // Rewrite Fragments ID
    if ( PS::Comm::getRank() == 0 ){
        rewriteFragmentID(id_frag_list, col_list_tot, n_col_tot, n_frag_tot, id_next);
    }
    
    // Return Fragments ID
#ifdef PARTICLE_SIMULATOR_MPI_PARALLEL
    MPI_Scatterv(&id_frag_list[0], &n_frag_list[0], &frag_recv[0], PS::GetDataType(id_frag_list[0]),
                 &id_frag_loc[0],   n_frag,                        PS::GetDataType(id_frag_loc[0]),  0, MPI_COMM_WORLD);
#else
    for(int i=0; i<n_frag_list[0]; i++) id_frag_loc[i] = id_frag_list[i];
#endif
    //PS::Comm::scatterV(id_frag_list, n_frag_list, frag_recv, id_frag_loc, n_frag);
    assert( (PS::S32)(frag_list.size()) == n_frag );
    for ( PS::S32 i=0; i<n_frag; i++ ){
        std::pair<PS::S32, PS::S32> adr = frag_list.at(i);
        
        if ( ptcl_multi[adr.first][adr.second].isMerged ) {
            PS::S32 sizef = list_multi.at(adr.first).size();
            for ( PS::S32 j=0; j<sizef; j++ ) {
                if ( ptcl_multi[adr.first][j].id == ptcl_multi[adr.first][adr.second].id &&
                     j != adr.second ) {
                    std::pair<bool,PS::S32> adr_j = list_multi.at(adr.first).at(j);
                    if ( adr_j.first ) {
                        pp[adr_j.second].id = id_frag_loc[i];
                        assert ( pp[adr_j.second].isDead );
                    } else {
                        ex_pp[adr_j.second].id = id_frag_loc[i];
                        assert ( ex_pp[adr_j.second].isDead );
                    }
                    ptcl_multi[adr.first][j].id = id_frag_loc[i];
                    assert ( ptcl_multi[adr.first][j].isDead );
                }
            }
        }
        
        ptcl_multi[adr.first][adr.second].id = id_frag_loc[i];
        pp.addOneParticle(ptcl_multi[adr.first][adr.second]);
        assert( ptcl_multi[adr.first][adr.second].time_c == 0. );
    }
    PS::Comm::broadcast(&id_next, 1);

    if ( PS::Comm::getRank() == 0 ){
        // Output Collision Information (formatted and written by the background thread)
        col_writer.write(col_list_tot, n_col_tot);
            
        //delete [] n_col_list;
        //delete [] n_frag_list;
        //delete [] col_list_tot;
        //delete [] id_frag_list;
        //delete [] col_recv;
        //delete [] frag_recv;
    }
    //delete [] id_frag_loc;

    return n_frag_tot;
}
