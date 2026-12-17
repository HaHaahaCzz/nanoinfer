#include "nanoinfer/models/qwen3/decoder_layer.h"

#include "nanoinfer/ops/add.h"
#include "nanoinfer/ops/rms_norm.h"

#include <limits>
#include <stdexcept>

namespace nanoinfer {

    Qwen3DecoderLayer::Qwen3DecoderLayer(Qwen3DecoderLayerConfig config,
                                         Qwen3DecoderLayerWeights weights)
        : hidden_size_(config.attention.hidden_size),
          eps_(config.attention.rms_norm_eps),
          weights_(weights),
          attention_(config.attention, weights.self_attn),
          mlp_({hidden_size_, config.intermediate_size}, weights.mlp) {}

    void Qwen3DecoderLayer::forward_cpu(const Tensor& input, const Tensor& position_ids,
                                        Tensor& output) const {
        run(nullptr, input, position_ids, output);
    }

    void Qwen3DecoderLayer::forward(CublasContext& context, const Tensor& input,
                                    const Tensor& position_ids, Tensor& output) const {
        run(&context, input, position_ids, output);
    }

    void Qwen3DecoderLayer::run(CublasContext* context, const Tensor& input,
                                const Tensor& position_ids, Tensor& output) const {
        const auto device = context ? DeviceType::CUDA : DeviceType::CPU;
        if (input.shape().size() != 2 || input.shape()[0] <= 0 ||
            input.shape()[0] > std::numeric_limits<int>::max() ||
            input.shape()[1] != hidden_size_ || input.shape() != output.shape() ||
            input.device() != device || output.device() != device ||
            input.dtype() != DType::FP32 || output.dtype() != DType::FP32 ||
            !input.is_contiguous() || !output.is_contiguous()) {
            throw std::invalid_argument("Decoder requires matching FP32 [tokens, hidden_size] tensors");
        }

        // The final add writes output directly, outside the child modules' alias checks.
        const auto& a = weights_.self_attn;
        const auto& m = weights_.mlp;
        if (&output == &a.q_proj || &output == &a.k_proj || &output == &a.v_proj ||
            &output == &a.o_proj || &output == &m.gate_proj || &output == &m.up_proj ||
            &output == &m.down_proj) {
            throw std::invalid_argument("Decoder output cannot overwrite projection weights");
        }

        auto norm = context ? rms_norm_cuda_warp : rms_norm_cpu;
        auto add = context ? add_cuda : add_cpu;

        // H = X + Attention(RMSNorm(X)). Q, K, V are projected before the
        // attention output is written, so the normalized branch can be reused.
        Tensor branch(input.shape(), DType::FP32, device);
        norm(input, weights_.input_layernorm, branch, eps_);
        if (context) {
            attention_.forward(*context, branch, position_ids, branch);
        } else {
            attention_.forward_cpu(branch, position_ids, branch);
        }
        Tensor residual(input.shape(), DType::FP32, device);
        add(input, branch, residual);

        // Y = H + MLP(RMSNorm(H)). Preserve H until the final sum. The caller's
        // buffer is only written here, even if input and output are the same.
        norm(residual, weights_.post_attention_layernorm, branch, eps_);
        if (context) {
            mlp_.forward(*context, branch, branch);
        } else {
            mlp_.forward_cpu(branch, branch);
        }
        add(residual, branch, output);
    }

} // namespace nanoinfer
