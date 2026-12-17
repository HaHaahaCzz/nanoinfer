#include "nanoinfer/ops/add.h"
#include "nanoinfer/core/cuda_check.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>

namespace nanoinfer {

    template<class T>
    __global__ void add_kernel(const T* a, const T* b, T* output, size_t n) {
        const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t i = start; i < n; i += stride) {
            output[i] = a[i] + b[i];
        }
    }

    void add_cuda(const Tensor& a, const Tensor& b, Tensor& output) {
        if (a.device() != DeviceType::CUDA || b.device() != DeviceType::CUDA ||
            output.device() != DeviceType::CUDA || a.dtype() != b.dtype() ||
            a.dtype() != output.dtype() ||
            (a.dtype() != DType::FP32 && a.dtype() != DType::FP16)) {
            throw std::invalid_argument("add_cuda requires matching FP32 or FP16 CUDA tensors");
        }
        if (a.shape() != b.shape() || a.shape() != output.shape() ||
            !a.is_contiguous() || !b.is_contiguous() || !output.is_contiguous()) {
            throw std::invalid_argument("add_cuda requires equal, contiguous shapes");
        }

        const size_t n = a.numel();
        if (n == 0) return;
        constexpr int threads = 256;
        const auto blocks = static_cast<unsigned>(std::min<size_t>(1 + (n - 1) / threads, 65535));
        if (a.dtype() == DType::FP32) {
            add_kernel<<<blocks, threads>>>(
                a.data_as<float>(), b.data_as<float>(), output.data_as<float>(), n);
        } else {
            add_kernel<<<blocks, threads>>>(
                a.data_as<__half>(), b.data_as<__half>(), output.data_as<__half>(), n);
        }
        CUDA_CHECK(cudaGetLastError());
    }

} // namespace nanoinfer
