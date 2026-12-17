#include "nanoinfer/models/qwen3/causal_lm.h"

#include "nanoinfer/core/cuda_check.h"
#include "nanoinfer/ops/linear.h"

#include <stdexcept>

namespace nanoinfer {

    static const Tensor& select_head(bool tied, const Tensor& embedding, const Tensor* head) {
        if (tied) {
            if (head && head != &embedding) {
                throw std::invalid_argument("Tied Qwen3 LM head must use embed_tokens");
            }
            return embedding;
        }
        if (!head || head == &embedding || head->shape() != embedding.shape() ||
            head->device() != embedding.device() || head->dtype() != DType::FP32 ||
            !head->is_contiguous() || !head->data()) {
            throw std::invalid_argument("Untied Qwen3 requires a separate FP32 [vocab_size, hidden_size] LM head");
        }
        return *head;
    }

    Qwen3ForCausalLM::Qwen3ForCausalLM(Qwen3Config config, const Qwen3ModelWeights& weights,
                                       const Tensor* lm_head)
        : model_(config, weights),
          lm_head_(select_head(config.tie_word_embeddings, weights.embed_tokens, lm_head)) {}

    Tensor Qwen3ForCausalLM::forward_cpu(const Tensor& token_ids, const Tensor& position_ids,
                                         LogitsMode mode) const {
        return project(nullptr, model_.forward_cpu(token_ids, position_ids), mode);
    }

    Tensor Qwen3ForCausalLM::forward(CublasContext& context, const Tensor& token_ids,
                                     const Tensor& position_ids, LogitsMode mode) const {
        return project(&context, model_.forward(context, token_ids, position_ids), mode);
    }

    Tensor Qwen3ForCausalLM::project(CublasContext* context, const Tensor& hidden,
                                     LogitsMode mode) const {
        const int64_t rows = mode == LogitsMode::Last ? 1 : hidden.shape()[0];
        Tensor logits({rows, lm_head_.shape()[0]}, DType::FP32, hidden.device());
        auto linear = [&](const Tensor& x) {
            if (context) linear_cuda(*context, x, lm_head_, nullptr, logits);
            else linear_cpu(x, lm_head_, nullptr, logits);
        };

        if (rows == hidden.shape()[0]) {
            linear(hidden);
        } else {
            // Slice before projection. Tensor owns its storage, so copy just H floats
            // on the same device rather than materializing [T, vocab_size].
            const int64_t width = hidden.shape()[1];
            Tensor last({1, width}, DType::FP32, hidden.device());
            const float* row = hidden.data_as<float>() + (hidden.shape()[0] - 1) * width;
            if (context) {
                CUDA_CHECK(cudaMemcpy(last.data(), row, last.nbytes(), cudaMemcpyDeviceToDevice));
            } else {
                last.copy_from_host(row, last.nbytes());
            }
            linear(last);
        }
        return logits;
    }

} // namespace nanoinfer
