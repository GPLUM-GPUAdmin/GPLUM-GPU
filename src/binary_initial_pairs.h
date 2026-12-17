#pragma once
#include "binary.h"
#include <array>
#include <cassert>
#include <cstdint>

// Broad phase collected from the initial, unpredicted hard force evaluation.
// Consume only for the immediately following start probe: positions, masses,
// cutoffs and membership must not change between collection and detection.
// No reuse after a Hermite update, a KS attempt, collision, or soft kick.
class BinaryInitialPairs {
    std::array<std::uint64_t,64> masks_;
    std::array<PS::F64,64> inner_;
    std::size_t size_ = 0;
public:
    bool isPrepared() const { return size_ != 0; }

    template<class Particles>
    void prepare(const Particles& p) {
        size_ = 0;
        if (p.size()<3 || p.size()>=64 || FP_t::eps2!=0
            || !(FP_t::gamma>0) || !std::isfinite(FP_t::gamma)) return;
        for (std::size_t i=0;i<p.size();++i) {
            if (p[i].isDead || p[i].isMerged || !(p[i].mass>0)
                || !std::isfinite(p[i].mass) || !(p[i].getROut()>0)
                || !std::isfinite(p[i].getROut())) return;
            inner_[i]=FP_t::gamma*p[i].getROut();
            if (!(inner_[i]>0) || !std::isfinite(inner_[i])) return;
            masks_[i]=0;
        }
        size_=p.size();
    }
    void observe(std::size_t i,std::size_t j,PS::F64 r2) {
        const auto inner=std::max(inner_[i],inner_[j]);
        if (r2<inner*inner) masks_[i]|=std::uint64_t(1)<<j;
    }
    template<class Particles>
    std::vector<BinaryInfo> detect(const Particles& p,const BinarySearchParameters& param,
        const std::vector<std::size_t>* seeds,PS::U64* tests) const {
        assert(p.size()==size_ && param.inner_cutoff_ratio==FP_t::gamma);
        std::vector<BinaryInfo> result;
        *tests=0;
        const auto count=seeds?seeds->size():size_;
        for (std::size_t s=0;s<count;++s) {
            const auto i=seeds?(*seeds)[s]:s;
            auto mask=masks_[i];
            while (mask) {
                const std::size_t j=__builtin_ctzll(mask);
                mask&=mask-1;
                if (j==i || (!seeds && j<i) || (seeds && j<i
                    && std::binary_search(seeds->begin(),seeds->end(),j))) continue;
                const auto first=std::min(i,j),second=std::max(i,j);
                ++*tests;
                BinaryInfo pair;
                if (!isBinaryCandidate(p[first],p[second],param,pair)) continue;
                pair.first=first;pair.second=second;result.push_back(pair);
            }
        }
        if (seeds) std::sort(result.begin(),result.end(),[](const BinaryInfo& a,const BinaryInfo& b){
            return a.first<b.first || (a.first==b.first && a.second<b.second);
        });
#ifdef KS_VALIDATE_INITIAL_PAIRS
        const auto reference=detectBinaries(p,param,seeds);
        if (reference.size()!=result.size()) throw std::logic_error("initial pair count mismatch");
        for (std::size_t i=0;i<result.size();++i)
            if (reference[i].first!=result[i].first || reference[i].second!=result[i].second)
                throw std::logic_error("initial pair order mismatch");
#endif
        return result;
    }
};
