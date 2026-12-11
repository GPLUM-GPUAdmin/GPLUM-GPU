#pragma once
#include "binary.h"
#include <limits>
#include <functional>
#include <unordered_map>

// Valid only within one hard interval. NList is complete inside
// S_i=min(r_search_i,R_search2*r_out_i), even with approach filtering.
// Subtract one common displacement (the mass-weighted mean) from all motions.
// It cancels from pair separations. If twice the maximum residual displacement
// is below min(S_i-gamma*r_out_i), an omitted edge cannot enter the cutoff.
// Recompute all orbital tests at query time.
enum class BinaryNeighborDetectionStatus { Computed, Unavailable };

class BinaryNeighborCache {
    struct State {
        PS::S64 id;
        PS::F64vec pos;
        PS::F64 mass, rout, search;
    };
    std::vector<State> states;
    std::vector<std::pair<std::size_t,std::size_t>> edges;
    std::vector<std::size_t> offsets, adjacent;
    PS::F64 gamma = 0, max_motion = 0, total_mass = 0;
    bool ready = false;
    std::function<void()> initialize;
public:
    BinaryNeighborCache() = default;
    BinaryNeighborCache(const BinaryNeighborCache&) = delete;
    BinaryNeighborCache& operator=(const BinaryNeighborCache&) = delete;

    // The original soft particles and NList remain unchanged until this cluster's
    // hard integration returns. Build nothing unless a KS rescan actually runs.
    template<class Particles, class Addresses, class Lists>
    void defer(const Particles& source, const Addresses& addresses, const Lists& lists) {
#ifndef KS_DISABLE_NEIGHBOR_CACHE
        initialize = [this, &source, &addresses, &lists]() {
            struct View {
                const Particles& source;
                const Addresses& addresses;
                std::size_t size() const { return addresses.size(); }
                const auto& operator[](std::size_t i) const { return source[addresses[i].second]; }
            };
            prepare(View{source, addresses}, addresses, lists);
        };
#endif
    }
    template<class Particles, class Addresses, class Lists>
    void prepare(const Particles& p, const Addresses& addresses, const Lists& lists) {
        initialize = {}; ready = false; total_mass = 0; states.clear(); edges.clear();
        offsets.clear(); adjacent.clear();
#ifdef KS_DISABLE_NEIGHBOR_CACHE
        return;
#endif
        if (p.size()<64 || addresses.size()!=p.size() || FP_t::eps2!=0) return;
        for (const auto& a:addresses)
            if (!a.first || a.second<0 || std::size_t(a.second)>=lists.size()) return;
#ifdef USE_RE_SEARCH_NEIGHBOR
        if (!(FP_t::R_search2>0) || !std::isfinite(FP_t::R_search2)) return;
#endif
        gamma=FP_t::gamma;
        if (!(gamma>0) || !std::isfinite(gamma)) return;
        PS::F64 gap=std::numeric_limits<PS::F64>::infinity(), scale=0;
        std::unordered_map<PS::S64,std::size_t> index;
        index.reserve(p.size()); states.reserve(p.size());
        const auto rank=PS::Comm::getRank();
        for (std::size_t i=0;i<p.size();++i) {
            const auto& a=p[i];
            const auto& list=lists[addresses[i].second];
            if (a.isDead || a.isMerged || !(a.mass>0) || !std::isfinite(a.mass)
                || a.neighbor.number<0
                || list.size()!=std::size_t(a.neighbor.number)
                || !index.emplace(a.id,i).second) return;
            PS::F64 envelope=a.r_search;
#ifdef USE_RE_SEARCH_NEIGHBOR
            envelope=std::min(envelope,FP_t::R_search2*a.getROut());
#endif
            const PS::F64 position_scale=std::sqrt(a.pos*a.pos);
            if (!std::isfinite(position_scale) || !std::isfinite(envelope)
                || !(a.getROut()>0) || !std::isfinite(a.getROut())) return;
            gap=std::min(gap,envelope-gamma*a.getROut());
            scale=std::max(scale,std::max(position_scale,envelope));
            total_mass+=a.mass;
            states.push_back({a.id,a.pos,a.mass,a.getROut(),a.r_search});
        }
        if (!(total_mass>0) || !std::isfinite(total_mass)) return;
        // Conservative padding also covers single-precision GPU search boundaries.
        const PS::F64 padding=64*std::numeric_limits<float>::epsilon()*scale;
        max_motion=(gap-padding)*0.5;
        if (!(max_motion>0) || !std::isfinite(max_motion)) return;
        for (std::size_t i=0;i<p.size();++i) {
            for (const auto& nb:lists[addresses[i].second]) {
                const auto it=index.find(nb.id);
                if (it==index.end()) return;
                const auto j=it->second;
                if (nb.rank!=rank || nb.id_local!=addresses[j].second) return;
                if (i!=j) edges.emplace_back(std::min(i,j),std::max(i,j));
            }
        }
        std::sort(edges.begin(),edges.end());
        edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
        ready=true;
    }
    std::size_t pairCount() const { return edges.size(); }
    // Computed includes an empty candidate list. Unavailable preserves result
    // and leaves pair_tests zero so the caller can perform the full search.
    template<class Particles>
    BinaryNeighborDetectionStatus detect(const Particles& p, const BinarySearchParameters& param,
        std::vector<BinaryInfo>& result,
        const std::vector<std::size_t>* seeds = nullptr,
        PS::U64* pair_tests = nullptr) {
        if (pair_tests) *pair_tests = 0;
        if (initialize) {
            auto build = std::move(initialize);
            initialize = {};
            build();
        }
        if (!ready || p.size()!=states.size() || FP_t::eps2!=0
            || param.inner_cutoff_ratio!=gamma) return BinaryNeighborDetectionStatus::Unavailable;
        PS::F64vec common_motion(0.);
        PS::F64 coordinate_scale=0;
        for (std::size_t i=0;i<p.size();++i) {
            const auto& a=p[i]; const auto& s=states[i];
            if (a.id!=s.id || a.mass!=s.mass || a.getROut()!=s.rout
                || a.r_search!=s.search || a.isDead || a.isMerged) return BinaryNeighborDetectionStatus::Unavailable;
            const auto dx=a.pos-s.pos;
            const PS::F64 scale2=std::max(a.pos*a.pos,s.pos*s.pos);
            if (!std::isfinite(scale2) || !std::isfinite(dx*dx)) return BinaryNeighborDetectionStatus::Unavailable;
            coordinate_scale=std::max(coordinate_scale,std::sqrt(scale2));
            common_motion+=(s.mass/total_mass)*dx;
        }
        // Account for subtraction and reduction roundoff, including large
        // translations. The proof holds for any common vector, not only an
        // exactly evaluated centre-of-mass displacement.
        const PS::F64 roundoff=64*std::numeric_limits<PS::F64>::epsilon()
            *(p.size()+1)*coordinate_scale;
        const PS::F64 limit=max_motion-roundoff;
        if (!(limit>0) || !std::isfinite(common_motion*common_motion)) return BinaryNeighborDetectionStatus::Unavailable;
        for (std::size_t i=0;i<p.size();++i) {
            const auto residual=(p[i].pos-states[i].pos)-common_motion;
            if (!(residual*residual<limit*limit)) return BinaryNeighborDetectionStatus::Unavailable;
        }
        result.clear();
        const auto test_pair = [&](std::size_t first, std::size_t second) {
            if (pair_tests) ++*pair_tests;
            BinaryInfo candidate;
            if (!isBinaryCandidate(p[first],p[second],param,candidate)) return;
            candidate.first=first; candidate.second=second;
            result.push_back(candidate);
        };
        if (seeds) {
            // Build adjacency only when particle-directed admission is used.
            if (offsets.empty()) {
                offsets.assign(p.size()+1,0);
                for (const auto& e:edges) { ++offsets[e.first+1]; ++offsets[e.second+1]; }
                for (std::size_t i=1;i<offsets.size();++i) offsets[i]+=offsets[i-1];
                adjacent.resize(2*edges.size());
                auto cursor=offsets;
                for (const auto& e:edges) {
                    adjacent[cursor[e.first]++]=e.second;
                    adjacent[cursor[e.second]++]=e.first;
                }
            }
            for (const auto i:*seeds) {
                for (std::size_t k=offsets[i];k<offsets[i+1];++k) {
                    const auto j=adjacent[k];
                    if (j<i && std::binary_search(seeds->begin(),seeds->end(),j)) continue;
                    test_pair(std::min(i,j),std::max(i,j));
                }
            }
            std::sort(result.begin(),result.end(),[](const BinaryInfo& a,const BinaryInfo& b) {
                return a.first<b.first || (a.first==b.first && a.second<b.second);
            });
        } else {
            for (const auto& edge:edges) test_pair(edge.first,edge.second);
        }
#ifdef KS_VALIDATE_NEIGHBOR_CACHE
        const auto reference=detectBinaries(p,param,seeds);
        if (reference.size()!=result.size())
            throw std::logic_error("KS neighbor cache: candidate count mismatch");
        for (std::size_t i=0;i<result.size();++i)
            if (reference[i].first!=result[i].first || reference[i].second!=result[i].second)
                throw std::logic_error("KS neighbor cache: candidate order mismatch");
#endif
        return BinaryNeighborDetectionStatus::Computed;
    }
};
