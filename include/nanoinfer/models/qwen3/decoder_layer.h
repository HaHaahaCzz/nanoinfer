#pragma once

#include "nanoinfer/models/qwen3/attention.h"
#include "nanoinfer/models/qwen3/mlp.h"

namespace nanoinfer {

    struct Qwen3DecoderLayerConfig {
        Qwen3AttentionConfig attention;  // hidden_size and rms_norm_eps apply to the whole layer
        int intermediate_size;
    };

    // The caller owns all eleven weight tensors and must keep them alive.
    struct Qwen3DecoderLayerWeights {
        const Tensor& input_layernorm;           // [hidden_size]
        Qwen3AttentionWeights self_attn;
        const Tensor& post_attention_layernorm;  // [hidden_size]
        Qwen3MLPWeights mlp;
    };

    // One causal sequence without KV cache. Input/output: FP32 [T, hidden_size].
    // position_ids: INT32 [T]. Output may alias input. CUDA uses the default stream.
    class Qwen3DecoderLayer {
    public:
        Qwen3DecoderLayer(Qwen3DecoderLayerConfig config, Qwen3DecoderLayerWeights weights);

        void forward_cpu(const Tensor& input, const Tensor& position_ids,
                         Tensor& output) const;
        void forward(CublasContext& context, const Tensor& input,
                     const Tensor& position_ids, Tensor& output) const;

    private:
        void run(CublasContext* context, const Tensor& input,
                 const Tensor& position_ids, Tensor& output) const;

        int hidden_size_;
        float eps_;
        Qwen3DecoderLayerWeights weights_;
        Qwen3Attention attention_;
        Qwen3MLP mlp_;
    };

} // namespace nanoinfer
