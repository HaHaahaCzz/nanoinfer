#include "nanoinfer/generation/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nanoinfer {

    void SamplingParams::validate() const {
        if (!std::isfinite(temperature) || temperature < 0) {
            throw std::invalid_argument("temperature must be finite and >= 0");
        }
        if (top_k < 0) throw std::invalid_argument("top_k must be >= 0");
        if (!(top_p > 0 && top_p <= 1)) throw std::invalid_argument("top_p must be in (0, 1]");
    }

    Sampler::Sampler(SamplingParams params) : params_(params), rng_(params.seed) {
        params_.validate();
    }

    int32_t Sampler::sample(std::span<const float> logits) {
        if (logits.empty() || logits.size() > INT32_MAX) {
            throw std::invalid_argument("Invalid logits length");
        }
        int32_t best = 0;
        const auto n = static_cast<int32_t>(logits.size());
        for (int32_t i = 0; i < n; ++i) {
            if (!std::isfinite(logits[i])) throw std::invalid_argument("Non-finite logit");
            if (logits[i] > logits[best]) best = i;
        }
        if (params_.temperature == 0 || params_.top_k == 1) return best;

        order_.resize(n);
        std::iota(order_.begin(), order_.end(), 0);
        const auto k = params_.top_k == 0 ? n : std::min(n, params_.top_k);
        auto higher = [&](int32_t i, int32_t j) {
            return logits[i] == logits[j] ? i < j : logits[i] > logits[j];
        };
        if (k < n) {
            std::partial_sort(order_.begin(), order_.begin() + k, order_.end(), higher);
        } else if (params_.top_p < 1) {
            std::sort(order_.begin(), order_.end(), higher);
        }

        // Subtract the maximum before temperature scaling. Keep unnormalized
        // weights so both nucleus truncation and sampling can use the same sum.
        weights_.resize(k);
        double mass = 0;
        for (int i = 0; i < k; ++i) {
            const double delta = double(logits[order_[i]]) - logits[best];
            weights_[i] = std::exp(delta / params_.temperature);
            mass += weights_[i];
        }
        int keep = k;
        if (params_.top_p < 1) {
            const double threshold = params_.top_p * mass;
            keep = 0;
            mass = 0;
            do {
                mass += weights_[keep++];
            } while (keep < k && mass < threshold);
        }

        // A fixed mapping to [0,1) avoids implementation-specific distributions.
        const double target = double(rng_() >> 11) * 0x1.0p-53 * mass;
        double cumulative = 0;
        for (int i = 0; i < keep; ++i) {
            cumulative += weights_[i];
            if (target < cumulative) return order_[i];
        }
        return best; // Roundoff at the upper endpoint.
    }

} // namespace nanoinfer
