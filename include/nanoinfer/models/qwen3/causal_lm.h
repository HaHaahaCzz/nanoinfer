#pragma once

#include "nanoinfer/models/qwen3/model.h"

namespace nanoinfer {

    enum class LogitsMode { Last, All };

    class Qwen3ForCausalLM {
    public:
        // Tied: omit lm_head. Untied: supply a separate, long-lived [V, H] weight.
        Qwen3ForCausalLM(Qwen3Config config, const Qwen3ModelWeights& weights,
                         const Tensor* lm_head = nullptr);

        // Raw FP32 scores. Last projects only the final row to [1, V].
        // All projects every token to [T, V] for scoring and verification.
        Tensor forward_cpu(const Tensor& token_ids, const Tensor& position_ids,
                           LogitsMode mode = LogitsMode::Last) const;
        Tensor forward(CublasContext& context, const Tensor& token_ids,
                       const Tensor& position_ids, LogitsMode mode = LogitsMode::Last) const;

    private:
        Tensor project(CublasContext* context, const Tensor& hidden, LogitsMode mode) const;

        Qwen3Model model_;
        const Tensor& lm_head_;
    };

} // namespace nanoinfer
