#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // CPU Reference
    // 沿最后一个维度执行 Softmax

    void softmax_cpu(
        const Tensor& X,
        Tensor& Y
    );


    // CUDA Shared Memory Reduction

    void softmax_cuda(
        const Tensor& X,
        Tensor& Y
    );


    // CUDA Warp Shuffle Reduction

    void softmax_cuda_warp(
        const Tensor& X,
        Tensor& Y
    );

}