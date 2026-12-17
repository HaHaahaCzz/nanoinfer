#pragma once

#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

    // =====================================
    // CPU Reference
    // =====================================

    void attention_cpu(
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,
        bool causal = true,
        int64_t query_start_pos = 0
    );


    // =====================================
    // CUDA
    // =====================================

    void attention_cuda(
        CublasContext& context,
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,
        bool causal = true,
        int64_t query_start_pos = 0
    );

}