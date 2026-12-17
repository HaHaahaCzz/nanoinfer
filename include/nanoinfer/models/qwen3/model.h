#pragma once

#include "nanoinfer/models/qwen3/config.h"
#include "nanoinfer/models/qwen3/decoder_layer.h"

#include <vector>

namespace nanoinfer {

    // Only the references are copied. Keep all FP32 tensors alive and at stable
    // addresses for the lifetime of the model, including every decoder weight.
    struct Qwen3ModelWeights {
        const Tensor& embed_tokens;  // [vocab_size, hidden_size]
        std::vector<Qwen3DecoderLayerWeights> layers;
        const Tensor& norm;          // [hidden_size]
    };

    class Qwen3Model {
    public:
        Qwen3Model(Qwen3Config config, const Qwen3ModelWeights& weights);

        // One sequence, no KV cache. Both inputs are INT32 [T] on the model
        // device. Returns owning FP32 [T, hidden_size] after the final RMSNorm.
        Tensor forward_cpu(const Tensor& token_ids, const Tensor& position_ids) const;
        Tensor forward(CublasContext& context, const Tensor& token_ids,
                       const Tensor& position_ids) const;

    private:
        Tensor run(CublasContext* context, const Tensor& token_ids,
                   const Tensor& position_ids) const;

        Qwen3Config config_;
        const Tensor& embed_tokens_;
        const Tensor& norm_;
        std::vector<Qwen3DecoderLayer> layers_;
    };

} // namespace nanoinfer
