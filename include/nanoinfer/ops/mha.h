#pragma once

#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

    // =====================================
    // CPU Reference
    // =====================================

    void multi_head_attention_cpu(
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,

        int num_q_heads,
        int num_kv_heads,

        int head_dim,
        int value_head_dim,

        bool causal = true,
        int64_t query_start_pos = 0
    );


    // =====================================
    // CUDA
    // =====================================

    void multi_head_attention_cuda(
        CublasContext& context,

        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,

        int num_q_heads,
        int num_kv_heads,

        int head_dim,
        int value_head_dim,

        bool causal = true,
        int64_t query_start_pos = 0
    );

}