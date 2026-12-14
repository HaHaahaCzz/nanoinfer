#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include "nanoinfer/ops/swiglu.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {


    // =====================================
    // Data Type Conversion
    // =====================================

    template<typename T>
    __device__ __forceinline__
        float to_float(T value);


    template<>
    __device__ __forceinline__
        float to_float<float>(float value) {

        return value;
    }


    template<>
    __device__ __forceinline__
        float to_float<__half>(__half value) {

        return __half2float(value);
    }


    template<typename T>
    __device__ __forceinline__
        T from_float(float value);


    template<>
    __device__ __forceinline__
        float from_float<float>(float value) {

        return value;
    }


    template<>
    __device__ __forceinline__
        __half from_float<__half>(float value) {

        return __float2half_rn(value);
    }

    // =====================================
    // SiLU Kernel
    // =====================================

    template<typename T>
    __global__ void silu_kernel(
        const T* X,
        T* Y,
        size_t numel
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < numel; idx += stride) {

            float value = to_float(X[idx]);

            float result =
                value / (1.0f + expf(-value));

            Y[idx] = from_float<T>(result);
        }
    }

    // =====================================
    // Elementwise Multiply Kernel
    // =====================================

    template<typename T>
    __global__ void elementwise_mul_kernel(
        const T* A,
        const T* B,
        T* Y,
        size_t numel
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < numel; idx += stride) {

            float a = to_float(A[idx]);

            float b = to_float(B[idx]);

            Y[idx] = from_float<T>(a * b);
        }
    }

    // =====================================
    // Fused SwiGLU Kernel
    // =====================================

    template<typename T>
    __global__ void swiglu_kernel(
        const T* gate,
        const T* up,
        T* output,
        size_t numel
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < numel; idx += stride) {

            // 1. Load Gate and Up
            float g = to_float(gate[idx]);

            float u = to_float(up[idx]);

            // 2. SiLU
            float silu =
                g / (1.0f + expf(-g));

            // 3. Multiply
            float result = silu * u;

            // 4. Store
            output[idx] =
                from_float<T>(result);
        }
    }

    // =====================================
// Validation
// =====================================

    static size_t validate_cuda(
        const Tensor& X,
        const Tensor& Y
    ) {

        if (X.device() != DeviceType::CUDA ||
            Y.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "CUDA operation requires CUDA tensors"
            );
        }

        if (X.dtype() != Y.dtype()) {

            throw std::invalid_argument(
                "DType mismatch"
            );
        }

        if (X.dtype() != DType::FP32 &&
            X.dtype() != DType::FP16) {

            throw std::invalid_argument(
                "Unsupported dtype"
            );
        }

        if (X.shape() != Y.shape()) {

            throw std::invalid_argument(
                "Shape mismatch"
            );
        }

        if (!X.is_contiguous() ||
            !Y.is_contiguous()) {

            throw std::invalid_argument(
                "SwiGLU requires contiguous tensors"
            );
        }

        const auto& shape = X.shape();

        if (shape.empty()) {

            throw std::invalid_argument(
                "Invalid tensor shape"
            );
        }

        size_t numel = 1;

        for (int64_t dim : shape) {

            if (dim < 0) {
                throw std::invalid_argument(
                    "Invalid dimension"
                );
            }

            if (dim == 0) {
                return 0;
            }

            if (numel >
                std::numeric_limits<size_t>::max()
                / static_cast<size_t>(dim)) {

                throw std::overflow_error(
                    "Tensor size overflow"
                );
            }

            numel *= static_cast<size_t>(dim);
        }

        return numel;
    }


    static size_t get_blocks(size_t numel) {

        constexpr size_t threads = 256;

        size_t blocks =
            numel / threads +
            (numel % threads != 0);

        return std::min(
            blocks,
            static_cast<size_t>(65535)
        );
    }

    // =====================================
// CUDA SiLU
// =====================================

    void silu_cuda(
        const Tensor& X,
        Tensor& Y
    ) {

        size_t numel =
            validate_cuda(X, Y);

        if (numel == 0) return;

        constexpr int threads = 256;

        size_t blocks = get_blocks(numel);

        if (X.dtype() == DType::FP32) {

            silu_kernel<float>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    X.data_as<float>(),
                    Y.data_as<float>(),
                    numel
                    );
        }
        else {

            silu_kernel<__half>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    X.data_as<__half>(),
                    Y.data_as<__half>(),
                    numel
                    );
        }

        CUDA_CHECK(cudaGetLastError());
    }


    // =====================================
    // CUDA Elementwise Multiply
    // =====================================

    void elementwise_mul_cuda(
        const Tensor& A,
        const Tensor& B,
        Tensor& Y
    ) {

        size_t numel =
            validate_cuda(A, Y);

        if (B.shape() != A.shape() ||
            B.dtype() != A.dtype() ||
            B.device() != DeviceType::CUDA ||
            !B.is_contiguous()) {

            throw std::invalid_argument(
                "Invalid Elementwise Multiply input"
            );
        }

        if (numel == 0) return;

        constexpr int threads = 256;

        size_t blocks = get_blocks(numel);

        if (A.dtype() == DType::FP32) {

            elementwise_mul_kernel<float>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    A.data_as<float>(),
                    B.data_as<float>(),
                    Y.data_as<float>(),
                    numel
                    );
        }
        else {

            elementwise_mul_kernel<__half>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    A.data_as<__half>(),
                    B.data_as<__half>(),
                    Y.data_as<__half>(),
                    numel
                    );
        }

        CUDA_CHECK(cudaGetLastError());
    }


    // =====================================
    // CUDA Fused SwiGLU
    // =====================================

    void swiglu_cuda(
        const Tensor& gate,
        const Tensor& up,
        Tensor& output
    ) {

        size_t numel =
            validate_cuda(gate, output);

        if (up.shape() != gate.shape() ||
            up.dtype() != gate.dtype() ||
            up.device() != DeviceType::CUDA ||
            !up.is_contiguous()) {

            throw std::invalid_argument(
                "Invalid SwiGLU input"
            );
        }

        if (numel == 0) return;

        constexpr int threads = 256;

        size_t blocks = get_blocks(numel);

        if (gate.dtype() == DType::FP32) {

            swiglu_kernel<float>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    gate.data_as<float>(),
                    up.data_as<float>(),
                    output.data_as<float>(),
                    numel
                    );
        }
        else {

            swiglu_kernel<__half>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    gate.data_as<__half>(),
                    up.data_as<__half>(),
                    output.data_as<__half>(),
                    numel
                    );
        }

        CUDA_CHECK(cudaGetLastError());
    }

}