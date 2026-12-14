#pragma once

#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

    // CPU Reference
    // X: [M, K]
    // W: [N, K]
    // bias: [N] or nullptr
    // Y: [M, N]

    void linear_cpu(
        const Tensor& X,
        const Tensor& W,
        const Tensor* bias,
        Tensor& Y
    );

    // CUDA cuBLAS
    void linear_cuda(
        CublasContext& context,
        const Tensor& X,
        const Tensor& W,
        const Tensor* bias,
        Tensor& Y
    );

    // Linear Module
    class Linear {

    public:

        Linear(
            CublasContext& context,
            const Tensor& weight,
            const Tensor* bias = nullptr
        );

        void forward(
            const Tensor& input,
            Tensor& output
        ) const;

    private:

        CublasContext* context_;

        const Tensor* weight_;

        const Tensor* bias_;
    };

}