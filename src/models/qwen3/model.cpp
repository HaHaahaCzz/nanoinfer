#include "nanoinfer/models/qwen3/model.h"

#include "nanoinfer/ops/embedding.h"
#include "nanoinfer/ops/rms_norm.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace nanoinfer {

    Qwen3Model::Qwen3Model(Qwen3Config config, const Qwen3ModelWeights& weights)
        : config_(config), embed_tokens_(weights.embed_tokens), norm_(weights.norm) {
        const auto& c = config_;
        if (c.vocab_size <= 0 || c.num_hidden_layers <= 0 ||
            weights.layers.size() != static_cast<size_t>(c.num_hidden_layers)) {
            throw std::invalid_argument("Invalid Qwen3 vocabulary size or decoder layer count");
        }

        const Qwen3DecoderLayerConfig layer_config{
            {c.hidden_size, c.num_attention_heads, c.num_key_value_heads,
             c.head_dim, c.rms_norm_eps, c.rope_theta},
            c.intermediate_size
        };
        // Child constructors validate dimensions, GQA grouping, epsilon and theta.
        layers_.reserve(weights.layers.size());
        for (const auto& layer : weights.layers) {
            layers_.emplace_back(layer_config, layer);
        }

        // Detect mismatched checkpoint tensors before the first inference.
        auto check = [&](const Tensor& t, const std::string& name,
                         const std::vector<int64_t>& shape) {
            if (t.shape() != shape || t.dtype() != DType::FP32 || !t.is_contiguous() ||
                t.device() != embed_tokens_.device() || !t.data()) {
                throw std::invalid_argument("Invalid Qwen3 weight: " + name);
            }
        };
        const int h = c.hidden_size;
        const int q = c.num_attention_heads * c.head_dim;
        const int kv = c.num_key_value_heads * c.head_dim;
        check(embed_tokens_, "embed_tokens", {c.vocab_size, h});
        check(norm_, "norm", {h});
        for (size_t i = 0; i < weights.layers.size(); ++i) {
            const auto& w = weights.layers[i];
            const std::string prefix = "layers." + std::to_string(i) + ".";
            check(w.input_layernorm, prefix + "input_layernorm", {h});
            check(w.self_attn.q_proj, prefix + "self_attn.q_proj", {q, h});
            check(w.self_attn.k_proj, prefix + "self_attn.k_proj", {kv, h});
            check(w.self_attn.v_proj, prefix + "self_attn.v_proj", {kv, h});
            check(w.self_attn.o_proj, prefix + "self_attn.o_proj", {h, q});
            check(w.self_attn.q_norm, prefix + "self_attn.q_norm", {c.head_dim});
            check(w.self_attn.k_norm, prefix + "self_attn.k_norm", {c.head_dim});
            check(w.post_attention_layernorm, prefix + "post_attention_layernorm", {h});
            check(w.mlp.gate_proj, prefix + "mlp.gate_proj", {c.intermediate_size, h});
            check(w.mlp.up_proj, prefix + "mlp.up_proj", {c.intermediate_size, h});
            check(w.mlp.down_proj, prefix + "mlp.down_proj", {h, c.intermediate_size});
        }
    }

    Tensor Qwen3Model::forward_cpu(const Tensor& token_ids, const Tensor& position_ids) const {
        return run(nullptr, token_ids, position_ids);
    }

    Tensor Qwen3Model::forward(CublasContext& context, const Tensor& token_ids,
                               const Tensor& position_ids) const {
        return run(&context, token_ids, position_ids);
    }

    Tensor Qwen3Model::run(CublasContext* context, const Tensor& token_ids,
                           const Tensor& position_ids) const {
        const auto device = context ? DeviceType::CUDA : DeviceType::CPU;
        if (embed_tokens_.device() != device || token_ids.device() != device ||
            position_ids.device() != device || token_ids.dtype() != DType::INT32 ||
            position_ids.dtype() != DType::INT32 || token_ids.shape().size() != 1 ||
            token_ids.shape() != position_ids.shape() || token_ids.shape()[0] <= 0 ||
            token_ids.shape()[0] > std::numeric_limits<int>::max() / config_.num_attention_heads ||
            !token_ids.is_contiguous() || !position_ids.is_contiguous()) {
            throw std::invalid_argument("Qwen3 requires matching nonempty INT32 [T] IDs on the model device");
        }

        Tensor hidden({token_ids.shape()[0], config_.hidden_size}, DType::FP32, device);
        auto embed = context ? embedding_cuda : embedding_cpu;
        embed(token_ids, embed_tokens_, hidden);

        // A decoder layer preserves its own residuals, so the stack needs one state buffer.
        for (const auto& layer : layers_) {
            if (context) {
                layer.forward(*context, hidden, position_ids, hidden);
            } else {
                layer.forward_cpu(hidden, position_ids, hidden);
            }
        }

        auto norm = context ? rms_norm_cuda_warp : rms_norm_cpu;
        norm(hidden, norm_, hidden, config_.rms_norm_eps);
        return hidden;
    }

} // namespace nanoinfer
