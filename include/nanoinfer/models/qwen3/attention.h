#pragma once

#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

    struct Qwen3AttentionConfig {
        int hidden_size;
        int num_q_heads;
        int num_kv_heads;
        int head_dim;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
    };

    // Non-owning references. Keep all six weights alive for the module's lifetime.
    struct Qwen3AttentionWeights {
        const Tensor& q_proj;  // [Hq * D, hidden_size]
        const Tensor& k_proj;  // [Hkv * D, hidden_size]
        const Tensor& v_proj;  // [Hkv * D, hidden_size]
        const Tensor& o_proj;  // [hidden_size, Hq * D]
        const Tensor& q_norm;  // [D], shared across query heads
        const Tensor& k_norm;  // [D], shared across key heads
    };

    // One causal sequence, no KV cache. Input and output are FP32 [T, hidden_size].
    // INT32 position_ids [T] control RoPE. Causality follows row order.
    class Qwen3Attention {
    public:
        Qwen3Attention(Qwen3AttentionConfig config, Qwen3AttentionWeights weights);

        void forward_cpu(const Tensor& input, const Tensor& position_ids,
                         Tensor& output) const;

        // The existing CUDA kernels use the default stream.
        void forward(CublasContext& context, const Tensor& input,
                     const Tensor& position_ids, Tensor& output) const;

    private:
        void run(CublasContext* context, const Tensor& input,
                 const Tensor& position_ids, Tensor& output) const;

        Qwen3AttentionConfig config_;
        Qwen3AttentionWeights weights_;
    };

} // namespace nanoinfer
