// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// WaveFit (arXiv:2612.48034, Sec. 4.1) wave-aware Split-K selector for paged KV decode attention.
// Chooses the split count minimizing predicted wave execution + reduction + partial-traffic
// latency for the target GPU's actual CTA wave capacity (sm_count * active_blocks_per_sm).

#pragma once

#include <algorithm>
#include <cfloat>
#include <cstdint>

constexpr int32_t L0XRE_WAVEFIT_MAX_SPLITS            = 64;
constexpr int32_t L0XRE_WAVEFIT_DEFAULT_MIN_WORK      = 4;
constexpr float   L0XRE_WAVEFIT_DEFAULT_WORK_WEIGHT   = 1.0f;
constexpr float   L0XRE_WAVEFIT_DEFAULT_T_RED_LAUNCH  = 2.5f;
constexpr float   L0XRE_WAVEFIT_DEFAULT_T_RED_SPLIT   = 0.12f;
constexpr float   L0XRE_WAVEFIT_DEFAULT_MEM_PENALTY   = 0.35f;

// Compute the maximum auto Split-K factor that fits inside a pool's already-preallocated
// Split-K scratch buffers without reallocating or invalidating sibling pools / CUDA graphs.
inline int32_t l0xre_wavefit_scratch_max_splits(
        size_t  splitk_o_cap_floats,
        size_t  splitk_ml_cap_elems,
        int32_t num_queries,
        int32_t num_q_heads,
        int32_t head_dim,
        int32_t hard_max_splits = L0XRE_WAVEFIT_MAX_SPLITS) {
    if (num_queries <= 0 || num_q_heads <= 0 || head_dim <= 0 || hard_max_splits <= 1) {
        return 1;
    }
    const size_t per_split_ml = size_t(num_queries) * size_t(num_q_heads);
    const size_t per_split_o  = per_split_ml * size_t(head_dim);
    if (per_split_ml == 0 || per_split_o == 0) {
        return 1;
    }
    const size_t cap_ml = splitk_ml_cap_elems / per_split_ml;
    const size_t cap_o  = splitk_o_cap_floats / per_split_o;
    const size_t cap = std::min(cap_ml, cap_o);
    const int32_t limit = std::min<int32_t>(hard_max_splits, L0XRE_WAVEFIT_MAX_SPLITS);
    return int32_t(std::min<size_t>(cap, size_t(limit)));
}

inline int32_t l0xre_wavefit_select_splits_impl(
        int32_t base_ctas,
        int32_t work_units,
        int32_t min_work_per_split = L0XRE_WAVEFIT_DEFAULT_MIN_WORK,
        int32_t max_splits         = L0XRE_WAVEFIT_MAX_SPLITS,
        int32_t wave_capacity_ctas = 256,
        int32_t require_pow2       = 0,
        int32_t min_splits         = 1,
        float   work_unit_weight   = L0XRE_WAVEFIT_DEFAULT_WORK_WEIGHT,
        float   t_red_launch       = L0XRE_WAVEFIT_DEFAULT_T_RED_LAUNCH,
        float   t_red_per_split    = L0XRE_WAVEFIT_DEFAULT_T_RED_SPLIT,
        float   mem_penalty        = L0XRE_WAVEFIT_DEFAULT_MEM_PENALTY) {
    const int32_t clamped_max = std::min<int32_t>(max_splits, L0XRE_WAVEFIT_MAX_SPLITS);
    if (base_ctas <= 0 || work_units <= 0 || clamped_max <= 1 || wave_capacity_ctas <= 0) {
        return 1;
    }

    int32_t lo_s = std::max<int32_t>(1, std::min<int32_t>(min_splits, clamped_max));
    if (require_pow2 != 0) {
        int32_t p = 1;
        while (p < lo_s && (p << 1) <= clamped_max) {
            p <<= 1;
        }
        lo_s = p;
    }

    const int32_t min_w = std::max<int32_t>(1, min_work_per_split);
    int32_t s_cap = std::min<int32_t>(clamped_max, work_units / min_w);
    if (s_cap <= 1) {
        return 1;
    }
    if (s_cap < lo_s) {
        if (require_pow2 != 0) {
            int32_t p = 1;
            while ((p << 1) <= s_cap) {
                p <<= 1;
            }
            return p;
        }
        return s_cap;
    }

    // Once base_ctas already saturates a full GPU wave, splitting adds partial-output traffic
    // and reduction overhead without improving SM occupancy.
    if (base_ctas >= wave_capacity_ctas) {
        return lo_s;
    }

    // Never split past ~2 full waves of total CTAs (prevents runaway partial-buffer traffic).
    const int64_t two_waves_cap =
        (int64_t(2) * int64_t(wave_capacity_ctas) + int64_t(base_ctas) - 1) / int64_t(base_ctas);
    const int32_t wave_s_cap = int32_t(std::min<int64_t>(
        int64_t(L0XRE_WAVEFIT_MAX_SPLITS),
        std::max<int64_t>(int64_t(lo_s), two_waves_cap)));
    s_cap = std::min<int32_t>(s_cap, wave_s_cap);
    if (s_cap <= lo_s) {
        return lo_s;
    }

    const float unit_w = work_unit_weight > 0.0f ? work_unit_weight : 1.0f;
    const float red_launch = t_red_launch >= 0.0f ? t_red_launch : 0.0f;
    const float red_step = t_red_per_split >= 0.0f ? t_red_per_split : 0.0f;
    const float mem_w = mem_penalty >= 0.0f ? mem_penalty : 0.0f;
    const float cta_wave_ratio = float(base_ctas) / float(wave_capacity_ctas);

    int32_t best_s = lo_s;
    float best_cost = FLT_MAX;

    auto eval_candidate = [&](int32_t s) {
        const int64_t total_ctas = int64_t(base_ctas) * int64_t(s);
        const int64_t work_per_cta = (int64_t(work_units) + int64_t(s) - 1) / int64_t(s);
        const int64_t full_waves = total_ctas / int64_t(wave_capacity_ctas);
        const int64_t rem_ctas = total_ctas % int64_t(wave_capacity_ctas);

        // WaveFit Sec. 4.1 wave execution model:
        //   - Full waves execute at full throughput;
        //   - A partial tail wave incurs a straggler latency floor (tail_factor in [0.65, 1.0]),
        //     penalizing slight wave spillovers;
        //   - Reduction + partial-output write/read bandwidth scales with s * (base_ctas / wave_cap).
        float eff_waves = float(full_waves);
        if (rem_ctas > 0) {
            const float fill = float(rem_ctas) / float(wave_capacity_ctas);
            const float tail_factor = 0.65f + 0.35f * fill;
            eff_waves += tail_factor;
        }
        const float t_run = eff_waves * float(work_per_cta) * unit_w;
        const float t_red = (s > 1)
            ? (red_launch + red_step * float(s) + mem_w * float(s) * cta_wave_ratio)
            : 0.0f;
        const float cost = t_run + t_red;

        // Break near-ties in favor of smaller s (lower scratch traffic & reduction error)
        if (cost + 1e-5f < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    };

    if (require_pow2 != 0) {
        for (int32_t s = lo_s; s <= s_cap; s <<= 1) {
            eval_candidate(s);
            if (s > (s_cap >> 1)) {
                break;
            }
        }
    } else {
        for (int32_t s = lo_s; s <= s_cap; ++s) {
            eval_candidate(s);
        }
    }
    return best_s;
}
