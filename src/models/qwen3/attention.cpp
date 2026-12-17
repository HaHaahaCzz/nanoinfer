#include "nanoinfer/models/qwen3/attention.h"

#include "nanoinfer/core/cublas_check.h"
#include "nanoinfer/ops/linear.h"
#include "nanoinfer/ops/mha.h"
#include "nanoinfer/ops/rms_norm.h"
#include "nanoinfer/ops/rope.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace nanoinfer {

    Qwen3Attention::Qwen3Attention(Qwen3AttentionConfig config, Qwen3AttentionWeights weights)
        : config_(config), weights_(weights) {
        const auto& c = config_;
        if (c.hidden_size <= 0 || c.num_q_heads <= 0 || c.num_kv_heads <= 0 ||
            c.num_q_heads % c.num_kv_heads != 0 || c.head_dim <= 0 ||
            c.head_dim % 2 != 0 ||
            c.num_q_heads > std::numeric_limits<int>::max() / c.head_dim ||
            !std::isfinite(c.rms_norm_eps) || c.rms_norm_eps <= 0 ||
            !std::isfinite(c.rope_theta) || c.rope_theta <= 0) {
            throw std::invalid_argument("Invalid Qwen3 attention configuration");
        }
    }

    void Qwen3Attention::forward_cpu(const Tensor& input, const Tensor& position_ids,
                                     Tensor& output) const {
        run(nullptr, input, position_ids, output);
    }

    void Qwen3Attention::forward(CublasContext& context, const Tensor& input,
                                const Tensor& position_ids, Tensor& output) const {
        cudaStream_t stream;
        CUBLAS_CHECK(cublasGetStream(context.handle(), &stream));
        if (stream != nullptr) {
            throw std::invalid_argument("Qwen3 attention requires the default CUDA stream");
        }
        run(&context, input, position_ids, output);
    }

    void Qwen3Attention::run(CublasContext* context, const Tensor& input,
                             const Tensor& position_ids, Tensor& output) const {
        const auto& c = config_;
        const auto& w = weights_;
        const auto device = context ? DeviceType::CUDA : DeviceType::CPU;
        const int q_width = c.num_q_heads * c.head_dim;
        const int kv_width = c.num_kv_heads * c.head_dim;

        if (input.shape().size() != 2 || input.shape()[0] <= 0 ||
            input.shape()[0] > std::numeric_limits<int>::max() / c.num_q_heads) {
            throw std::invalid_argument("Invalid Qwen3 attention input or token count");
        }
        const int64_t tokens = input.shape()[0];

        auto check = [&](const Tensor& x, const char* name,
                         const std::vector<int64_t>& shape, DType dtype = DType::FP32) {
            if (x.device() != device || x.dtype() != dtype || x.shape() != shape ||
                !x.is_contiguous() || x.data() == nullptr) {
                throw std::invalid_argument(std::string("Invalid Qwen3 attention tensor: ") + name);
            }
        };
        check(input, "input", {tokens, c.hidden_size});
        check(position_ids, "position_ids", {tokens}, DType::INT32);
        check(output, "output", {tokens, c.hidden_size});
        check(w.q_proj, "q_proj", {q_width, c.hidden_size});
        check(w.k_proj, "k_proj", {kv_width, c.hidden_size});
        check(w.v_proj, "v_proj", {kv_width, c.hidden_size});
        check(w.o_proj, "o_proj", {c.hidden_size, q_width});
        check(w.q_norm, "q_norm", {c.head_dim});
        check(w.k_norm, "k_norm", {c.head_dim});
        if (&output == &w.q_proj || &output == &w.k_proj ||
            &output == &w.v_proj || &output == &w.o_proj) {
            throw std::invalid_argument("Qwen3 attention cannot overwrite projection weights");
        }

        auto project = [&](const Tensor& x, const Tensor& weight, Tensor& y) {
            if (context) {
                linear_cuda(*context, x, weight, nullptr, y);
            } else {
                linear_cpu(x, weight, nullptr, y);
            }
        };

        // Each head has its own RMS statistic. All heads of a projection share gamma.
        auto normalize_and_rotate = [&](Tensor& x, int heads, const Tensor& gamma) {
            x.reshape({tokens * heads, c.head_dim});
            if (context) {
                rms_norm_cuda_warp(x, gamma, x, c.rms_norm_eps);
            } else {
                rms_norm_cpu(x, gamma, x, c.rms_norm_eps);
            }

            x.reshape({tokens, heads, c.head_dim});
            if (context) {
                rope_cuda(x, position_ids, c.head_dim, c.rope_theta);
            } else {
                rope_cpu(x, position_ids, c.head_dim, c.rope_theta);
            }
            x.reshape({tokens, heads * c.head_dim});
        };

        Tensor q({tokens, q_width}, DType::FP32, device);
        Tensor k({tokens, kv_width}, DType::FP32, device);
        Tensor v({tokens, kv_width}, DType::FP32, device);
        Tensor attended({tokens, q_width}, DType::FP32, device);

        project(input, w.q_proj, q);
        project(input, w.k_proj, k);
        project(input, w.v_proj, v);
        normalize_and_rotate(q, c.num_q_heads, w.q_norm);
        normalize_and_rotate(k, c.num_kv_heads, w.k_norm);

        // MHA maps each group of query heads to one KV head, without expanding K/V.
        if (context) {
            multi_head_attention_cuda(*context, q, k, v, attended,
                c.num_q_heads, c.num_kv_heads, c.head_dim, c.head_dim, true, 0);
        } else {
            multi_head_attention_cpu(q, k, v, attended,
                c.num_q_heads, c.num_kv_heads, c.head_dim, c.head_dim, true, 0);
        }
        project(attended, w.o_proj, output);
    }

} // namespace nanoinfer
