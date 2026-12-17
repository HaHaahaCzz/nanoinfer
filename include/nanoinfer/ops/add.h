#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {

    // Elementwise sum, no broadcasting. Output may alias either input.
    void add_cpu(const Tensor& a, const Tensor& b, Tensor& output);   // FP32
    void add_cuda(const Tensor& a, const Tensor& b, Tensor& output);  // FP32, FP16

} // namespace nanoinfer
