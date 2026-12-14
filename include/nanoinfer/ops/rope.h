#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // CPU Reference RoPE
    //
    // X:            [tokens, heads, head_dim]
    // position_ids: [tokens]
    //
    // In-place operation

    void rope_cpu(
        Tensor& X,
        const Tensor& position_ids,
        int rotary_dim,
        float theta
    );


    // CUDA RoPE

    void rope_cuda(
        Tensor& X,
        const Tensor& position_ids,
        int rotary_dim,
        float theta
    );

}