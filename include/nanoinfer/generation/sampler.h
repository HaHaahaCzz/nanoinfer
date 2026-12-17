#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace nanoinfer {

    struct SamplingParams {
        double temperature = 0.0; // 0 selects greedy decoding
        int top_k = 0;            // 0 keeps all tokens
        double top_p = 1.0;
        uint64_t seed = 0;

        void validate() const;
    };

    // One sampler per request. Input is one CPU row of valid, unpadded logits.
    class Sampler {
    public:
        explicit Sampler(SamplingParams params = {});
        int32_t sample(std::span<const float> logits);

    private:
        SamplingParams params_;
        std::mt19937_64 rng_;
        std::vector<int32_t> order_;
        std::vector<double> weights_;
    };

} // namespace nanoinfer
