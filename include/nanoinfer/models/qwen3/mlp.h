#pragma once

#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

    struct Qwen3MLPConfig {
        int hidden_size;
        int intermediate_size;
    };

    // Non-owning references. All three weights must outlive the module.
    struct Qwen3MLPWeights {
        const Tensor& gate_proj;  // [intermediate_size, hidden_size]
        const Tensor& up_proj;    // [intermediate_size, hidden_size]
        const Tensor& down_proj;  // [hidden_size, intermediate_size]
    };

    // Bias-free SwiGLU MLP. Input and output are both [tokens, hidden_size].
    // Use the same dtype and device for all tensors. Output may alias input.
    class Qwen3MLP {
    public:
        Qwen3MLP(Qwen3MLPConfig config, Qwen3MLPWeights weights);

        // CPU reference, FP32.
        void forward_cpu(const Tensor& input, Tensor& output) const;

        // CUDA FP32 or FP16, default stream.
        void forward(CublasContext& context, const Tensor& input, Tensor& output) const;

    private:
        void run(CublasContext* context, const Tensor& input, Tensor& output) const;

        Qwen3MLPConfig config_;
        Qwen3MLPWeights weights_;
    };

} // namespace nanoinfer
