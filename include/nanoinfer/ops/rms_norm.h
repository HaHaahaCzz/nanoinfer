#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // CPU Reference
    void rms_norm_cpu(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps = 1e-6f
    );

    // CUDA Shared Memory Reduction
    void rms_norm_cuda(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps = 1e-6f
    );

    // CUDA Warp Shuffle Reduction
    void rms_norm_cuda_warp(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps = 1e-6f
    );

}