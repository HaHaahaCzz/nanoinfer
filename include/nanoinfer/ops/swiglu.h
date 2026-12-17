#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // =====================================
    // CPU Reference
    // =====================================

    void silu_cpu(
        const Tensor& X,
        Tensor& Y
    );

    void elementwise_mul_cpu(
        const Tensor& A,
        const Tensor& B,
        Tensor& Y
    );

    void swiglu_cpu(
        const Tensor& gate,
        const Tensor& up,
        Tensor& output
    );


    // =====================================
    // CUDA
    // =====================================

    void silu_cuda(
        const Tensor& X,
        Tensor& Y
    );

    void elementwise_mul_cuda(
        const Tensor& A,
        const Tensor& B,
        Tensor& Y
    );

    void swiglu_cuda(
        const Tensor& gate,
        const Tensor& up,
        Tensor& output
    );

}