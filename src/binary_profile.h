#pragma once
#include "binary.h"
#include "ks_integrator.h"
#include <chrono>
#include <mutex>
#include <ostream>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <vector>
#ifdef BINARY_ENCOUNTER_TRACE
#include <iostream>
#endif

enum class BinaryFailure {
    none, unsupported, invalid_input, no_candidate, unsafe_candidate,
    force, unbound, encounter, perturbation, contact, integrator,
    coupling, schedule, step_limit, cost, count
};

inline const char* binaryFailureName(BinaryFailure reason)
{
    static const char* names[] = {"none", "unsupported", "invalid_input", "no_candidate",
        "unsafe_candidate", "force", "unbound", "encounter", "perturbation", "contact",
        "integrator", "coupling", "schedule", "step_limit", "cost"};
    return names[static_cast<int>(reason)];
}

struct BinaryProfile {
    PS::U64 neighbor_cache_hits = 0, neighbor_cache_fallbacks = 0;
    PS::U64 initial_force_cache_hits = 0;
    PS::U64 encounter_bound_tests = 0, encounter_bound_skips = 0;
    PS::U64 candidate_pair_tests = 0, candidate_all_pairs = 0;
    PS::U64 attempts = 0;
    PS::U64 accepted = 0;
    PS::U64 groups = 0;
    PS::U64 prefixes = 0;
    PS::U64 screened_candidates = 0;
    PS::U64 blocks = 0;
    PS::U64 coupling_iterations = 0;
    PS::U64 full_force_evaluations = 0;
    PS::U64 fallback_intervals = 0;
    PS::U64 rescan_attempts = 0;
    PS::U64 reactivations = 0;
    PS::U64 rescan_precheck_skips = 0;
    PS::U64 reasons[static_cast<int>(BinaryFailure::count)] = {};
    PS::U64 single_step_limits = 0, initial_perturbation_rejections = 0;
    PS::F64 max_perturbation_seen = 0;
    PS::U64 omitted_tide_samples = 0;
    PS::F64 max_omitted_tide_ratio = 0;
    KSIntegrationStatistics integration;
    PS::F64 attempt_seconds = 0, fallback_seconds = 0;
};

struct BinaryProfileRegistry {
    std::mutex mutex;
    std::vector<std::unique_ptr<BinaryProfile>> slots;
};

inline BinaryProfileRegistry& binaryProfileRegistry()
{
    static BinaryProfileRegistry registry;
    return registry;
}

// Slots outlive worker threads and vector reallocations. Only first use by a
// thread registers under a lock; the recording path then owns its slot.
inline BinaryProfile& binaryProfileStorage()
{
    thread_local BinaryProfile* slot = nullptr;
    if (!slot) {
        auto& registry = binaryProfileRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.slots.emplace_back(new BinaryProfile);
        slot = registry.slots.back().get();
    }
    return *slot;
}

inline BinaryProfile getBinaryProfile()
{
    // Call only after all recording workers are quiescent (e.g. the implicit
    // OpenMP barrier), never concurrently with recording or registration.
    BinaryProfile total;
    for (const auto& slot : binaryProfileRegistry().slots) {
        const auto& p = *slot;
#define BINARY_PROFILE_SUM(field) total.field += p.field
        BINARY_PROFILE_SUM(neighbor_cache_hits); BINARY_PROFILE_SUM(neighbor_cache_fallbacks);
        BINARY_PROFILE_SUM(initial_force_cache_hits);
        BINARY_PROFILE_SUM(encounter_bound_tests); BINARY_PROFILE_SUM(encounter_bound_skips);
        BINARY_PROFILE_SUM(candidate_pair_tests); BINARY_PROFILE_SUM(candidate_all_pairs);
        BINARY_PROFILE_SUM(attempts); BINARY_PROFILE_SUM(accepted); BINARY_PROFILE_SUM(groups);
        BINARY_PROFILE_SUM(prefixes); BINARY_PROFILE_SUM(screened_candidates);
        BINARY_PROFILE_SUM(blocks); BINARY_PROFILE_SUM(coupling_iterations);
        BINARY_PROFILE_SUM(full_force_evaluations); BINARY_PROFILE_SUM(fallback_intervals);
        BINARY_PROFILE_SUM(rescan_attempts); BINARY_PROFILE_SUM(reactivations);
        BINARY_PROFILE_SUM(rescan_precheck_skips); BINARY_PROFILE_SUM(single_step_limits);
        BINARY_PROFILE_SUM(initial_perturbation_rejections); BINARY_PROFILE_SUM(omitted_tide_samples);
        BINARY_PROFILE_SUM(attempt_seconds); BINARY_PROFILE_SUM(fallback_seconds);
        BINARY_PROFILE_SUM(integration.step_calls); BINARY_PROFILE_SUM(integration.correction_iterations);
        BINARY_PROFILE_SUM(integration.force_evaluations); BINARY_PROFILE_SUM(integration.accepted_steps);
        BINARY_PROFILE_SUM(integration.rejected_steps); BINARY_PROFILE_SUM(integration.reject_iteration);
        BINARY_PROFILE_SUM(integration.reject_target); BINARY_PROFILE_SUM(integration.reject_error);
        BINARY_PROFILE_SUM(integration.startup_steps); BINARY_PROFILE_SUM(integration.warm_start_steps);
        BINARY_PROFILE_SUM(integration.history_resets);
#undef BINARY_PROFILE_SUM
        for (int i = 0; i < static_cast<int>(BinaryFailure::count); ++i) total.reasons[i] += p.reasons[i];
        total.max_perturbation_seen = std::max(total.max_perturbation_seen, p.max_perturbation_seen);
        total.max_omitted_tide_ratio = std::max(total.max_omitted_tide_ratio, p.max_omitted_tide_ratio);
    }
    return total;
}

template<class Report>
inline void recordBinaryHardProfile(
    const Report& report,
    const PS::F64 begin,
    const PS::F64 end,
    const bool success)
{
#ifndef BINARY_ENCOUNTER_TRACE
    if (!FP_t::ks_profile) return;
#endif
#ifdef BINARY_ENCOUNTER_TRACE
    if (report.reason == BinaryFailure::encounter) {
        static std::mutex trace_mutex;
        std::lock_guard<std::mutex> lock(trace_mutex);
        const auto& d = report.encounter;
        const auto precision = std::cerr.precision();
        std::cerr.precision(17);
        std::cerr << "BINARY_ENCOUNTER," << begin << ',' << end << ',' << d.time
            << ',' << d.stage << ',' << report.groups;
        for (const auto id : d.ids) std::cerr << ',' << id;
        std::cerr << ',' << d.binary[0] << ',' << d.binary[1] << ',' << d.distance
            << ',' << d.buffer << ',' << d.threshold << ',' << d.extent[0]
            << ',' << d.extent[1] << '\n';
        std::cerr.precision(precision);
    }
#endif
    if (!FP_t::ks_profile) return;
    auto& p = binaryProfileStorage();
    p.single_step_limits += report.single_step_limits;
    p.initial_perturbation_rejections += report.initial_perturbation_rejections;
    p.max_perturbation_seen = std::max(p.max_perturbation_seen, report.max_perturbation_seen);
    p.omitted_tide_samples += report.omitted_tide_samples;
    p.max_omitted_tide_ratio = std::max(p.max_omitted_tide_ratio, report.max_omitted_tide_ratio);
    p.initial_force_cache_hits += report.initial_force_cache_hits;
    p.encounter_bound_tests += report.encounter_bound_tests;
    p.encounter_bound_skips += report.encounter_bound_skips;
    p.neighbor_cache_hits += report.neighbor_cache_hits;
    p.neighbor_cache_fallbacks += report.neighbor_cache_fallbacks;
    p.candidate_pair_tests += report.candidate_pair_tests;
    p.candidate_all_pairs += report.candidate_all_pairs;
    p.screened_candidates += report.screened_candidates;
    ++p.attempts;
    if (success) { ++p.accepted; p.groups += report.groups; }
    else ++p.reasons[static_cast<int>(report.reason)];
    if (!success && report.resume_time > begin) ++p.prefixes;
    p.blocks += report.blocks;
    p.coupling_iterations += report.coupling_iterations;
    p.full_force_evaluations += report.full_force_evaluations;
    p.attempt_seconds += report.attempt_seconds;
    p.integration.step_calls += report.integration.step_calls;
    p.integration.correction_iterations += report.integration.correction_iterations;
    p.integration.force_evaluations += report.integration.force_evaluations;
    p.integration.accepted_steps += report.integration.accepted_steps;
    p.integration.rejected_steps += report.integration.rejected_steps;
    p.integration.reject_iteration += report.integration.reject_iteration;
    p.integration.reject_target += report.integration.reject_target;
    p.integration.reject_error += report.integration.reject_error;
}

inline void recordBinaryRescanProfile(
    const PS::U64 attempts,
    const PS::U64 skipped,
    const PS::U64 accepted)
{
    if (!FP_t::ks_profile || (attempts == 0 && skipped == 0)) return;
    auto& profile = binaryProfileStorage();
    profile.rescan_attempts += attempts;
    profile.rescan_precheck_skips += skipped;
    profile.reactivations += accepted;
}

class BinaryAttemptTimer {
    bool enabled;
    std::chrono::steady_clock::time_point start;
public:
    BinaryAttemptTimer(): enabled(FP_t::ks_profile), start{} {
        if (enabled) start = std::chrono::steady_clock::now();
    }
    PS::F64 elapsed() const {
        if (!enabled) return 0;
        return std::chrono::duration<PS::F64>(std::chrono::steady_clock::now()-start).count();
    }
};

class BinaryFallbackTimer {
public:
    bool enabled;
    PS::F64 excluded_seconds = 0;
    std::chrono::steady_clock::time_point start;
    explicit BinaryFallbackTimer(bool active): enabled(false), start{} {
        if (active) activate();
    }
    void activate() {
        if (!FP_t::ks_profile || enabled) return;
        start = std::chrono::steady_clock::now();
        enabled = true;
    }
    ~BinaryFallbackTimer() {
        if (!enabled) return;
        const PS::F64 seconds = std::chrono::duration<PS::F64>(std::chrono::steady_clock::now()-start).count();
        ++binaryProfileStorage().fallback_intervals;
        binaryProfileStorage().fallback_seconds += std::max(PS::F64(0), seconds-excluded_seconds);
    }
};

inline void writeBinaryProfile(std::ostream& out, PS::F64 time, bool header = false)
{
    if (header) {
        out << "time,attempts,accepted,groups,prefixes,blocks,coupling_iterations,full_force_evaluations,"
            << "ks_step_calls,ks_corrections,ks_force_evaluations,ks_accepted_steps,ks_rejected_steps,"
            << "fallback_intervals,rescan_attempts,reactivations,attempt_seconds,fallback_seconds";
        for (int i = 1; i < static_cast<int>(BinaryFailure::count); ++i)
            out << ",reject_" << binaryFailureName(static_cast<BinaryFailure>(i));
        out << ",screened_candidates,ks_reject_iteration,ks_reject_target,ks_reject_error,rescan_precheck_skips,omitted_tide_samples,max_omitted_tide_ratio,neighbor_cache_hits,neighbor_cache_fallbacks,candidate_pair_tests,candidate_all_pairs,single_step_limits,initial_perturbation_rejections,max_perturbation_seen,initial_force_cache_hits,encounter_bound_tests,encounter_bound_skips\n";
    }
    const auto p = getBinaryProfile();
    out << time << ',' << p.attempts << ',' << p.accepted << ',' << p.groups << ',' << p.prefixes
        << ',' << p.blocks << ',' << p.coupling_iterations << ',' << p.full_force_evaluations
        << ',' << p.integration.step_calls << ',' << p.integration.correction_iterations
        << ',' << p.integration.force_evaluations << ',' << p.integration.accepted_steps
        << ',' << p.integration.rejected_steps << ',' << p.fallback_intervals
        << ',' << p.rescan_attempts << ',' << p.reactivations
        << ',' << p.attempt_seconds << ',' << p.fallback_seconds;
    for (int i = 1; i < static_cast<int>(BinaryFailure::count); ++i) out << ',' << p.reasons[i];
    out << ',' << p.screened_candidates << ',' << p.integration.reject_iteration
        << ',' << p.integration.reject_target << ',' << p.integration.reject_error << ',' << p.rescan_precheck_skips << ',' << p.omitted_tide_samples
        << ',' << p.max_omitted_tide_ratio << ',' << p.neighbor_cache_hits
        << ',' << p.neighbor_cache_fallbacks << ',' << p.candidate_pair_tests
        << ',' << p.candidate_all_pairs << ',' << p.single_step_limits
        << ',' << p.initial_perturbation_rejections << ',' << p.max_perturbation_seen << ',' << p.initial_force_cache_hits << ',' << p.encounter_bound_tests << ',' << p.encounter_bound_skips << '\n';
    out.flush();
}

// avoid writing the same time twice
//
class BinaryProfileOutput {
    std::ofstream file;
    std::ostream* out;
    PS::F64 last_time;
public:
    explicit BinaryProfileOutput(std::ostream& stream,
        PS::F64 previous_time = std::numeric_limits<PS::F64>::quiet_NaN())
        : out(&stream), last_time(previous_time) {}

    BinaryProfileOutput(const char* directory, int rank, PS::F64 time, bool enabled)
        : out(nullptr), last_time(std::numeric_limits<PS::F64>::quiet_NaN())
    {
        if (!enabled) return;
        std::ostringstream path;
        path << directory << "/binary_profile_rank" << std::setfill('0')
             << std::setw(6) << rank << ".csv";
        std::ifstream existing(path.str());
        const bool append = time != 0. && existing.peek() != std::ifstream::traits_type::eof();
        existing.close();
        file.open(path.str(), time == 0. ? std::ios::out : std::ios::app);
        out = &file;
        if (append) last_time = time;
        else write(time, true);
    }

    void write(PS::F64 time, bool header = false)
    {
        if (!out || time == last_time) return;
        writeBinaryProfile(*out, time, header);
        if (*out) last_time = time;
    }
};
