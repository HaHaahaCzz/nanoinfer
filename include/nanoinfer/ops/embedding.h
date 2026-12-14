#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // CPU Reference
    void embedding_cpu(
        const Tensor& token_ids,
        const Tensor& weights,
        Tensor& output
    );

    // CUDA
    void embedding_cuda(
        const Tensor& token_ids,
        const Tensor& weights,
        Tensor& output
    );

}