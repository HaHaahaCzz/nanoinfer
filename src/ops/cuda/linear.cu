#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include "nanoinfer/ops/linear.h"
#include "nanoinfer/core/cublas_check.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {

    // ======================================
    // Bias Kernel FP32
    // ======================================

    __global__ void add_bias_fp32_kernel(
        float* Y,
        const float* bias,
        size_t total,
        int N
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < total; idx += stride) {

            int col = idx % N;

            Y[idx] += bias[col];
        }
    }


    // ======================================
    // Bias Kernel FP16
    // ======================================

    __global__ void add_bias_fp16_kernel(
        __half* Y,
        const __half* bias,
        size_t total,
        int N
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < total; idx += stride) {

            int col = idx % N;

            float value =
                __half2float(Y[idx]);

            float bias_value =
                __half2float(bias[col]);

            Y[idx] =
                __float2half_rn(
                    value + bias_value
                );
        }
    }


    // ======================================
    // Validation
    // ======================================

    static void validate_linear(
        const Tensor& X,
        const Tensor& W,
        const Tensor* bias,
        const Tensor& Y
    ) {

        if (X.device() != DeviceType::CUDA ||
            W.device() != DeviceType::CUDA ||
            Y.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "Linear requires CUDA tensors"
            );
        }

        if (bias != nullptr &&
            bias->device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "Bias must be CUDA tensor"
            );
        }

        if (X.dtype() != W.dtype() ||
            X.dtype() != Y.dtype()) {

            throw std::invalid_argument(
                "Linear dtype mismatch"
            );
        }

        if (X.dtype() != DType::FP32 &&
            X.dtype() != DType::FP16) {

            throw std::invalid_argument(
                "Unsupported Linear dtype"
            );
        }

        if (bias != nullptr &&
            bias->dtype() != X.dtype()) {

            throw std::invalid_argument(
                "Bias dtype mismatch"
            );
        }

        if (X.shape().size() != 2 ||
            W.shape().size() != 2 ||
            Y.shape().size() != 2) {

            throw std::invalid_argument(
                "Linear requires 2D tensors"
            );
        }

        int64_t M = X.shape()[0];
        int64_t K = X.shape()[1];

        int64_t N = W.shape()[0];

        if (M <= 0 || K <= 0 || N <= 0) {

            throw std::invalid_argument(
                "Invalid Linear dimensions"
            );
        }

        if (W.shape()[1] != K ||
            Y.shape()[0] != M ||
            Y.shape()[1] != N) {

            throw std::invalid_argument(
                "Linear shape mismatch"
            );
        }

        if (bias != nullptr) {

            if (bias->shape().size() != 1 ||
                bias->shape()[0] != N) {

                throw std::invalid_argument(
                    "Bias shape mismatch"
                );
            }
        }

        if (!X.is_contiguous() ||
            !W.is_contiguous() ||
            !Y.is_contiguous() ||
            (bias != nullptr && !bias->is_contiguous())) {

            throw std::invalid_argument(
                "Linear requires contiguous tensors"
            );
        }

        if (M > std::numeric_limits<int>::max() ||
            N > std::numeric_limits<int>::max() ||
            K > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "Linear dimensions exceed cuBLAS limits"
            );
        }
    }


    // ======================================
    // CUDA Linear
    // ======================================

    void linear_cuda(
        CublasContext& context,
        const Tensor& X,
        const Tensor& W,
        const Tensor* bias,
        Tensor& Y
    ) {

        validate_linear(
            X, W, bias, Y
        );

        const int M =
            static_cast<int>(X.shape()[0]);

        const int K =
            static_cast<int>(X.shape()[1]);

        const int N =
            static_cast<int>(W.shape()[0]);

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // ==================================
        // FP32
        // ==================================

        if (X.dtype() == DType::FP32) {

            CUBLAS_CHECK(
                cublasSgemm(
                    context.handle(),

                    CUBLAS_OP_T,
                    CUBLAS_OP_N,

                    N,
                    M,
                    K,

                    &alpha,

                    W.data_as<float>(),
                    K,

                    X.data_as<float>(),
                    K,

                    &beta,

                    Y.data_as<float>(),
                    N
                )
            );
        }

        // ==================================
        // FP16
        // ==================================

        else {

            CUBLAS_CHECK(
                cublasGemmEx(
                    context.handle(),

                    CUBLAS_OP_T,
                    CUBLAS_OP_N,

                    N,
                    M,
                    K,

                    &alpha,

                    W.data(),
                    CUDA_R_16F,
                    K,

                    X.data(),
                    CUDA_R_16F,
                    K,

                    &beta,

                    Y.data(),
                    CUDA_R_16F,
                    N,

                    CUBLAS_COMPUTE_32F,

                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                )
            );
        }

        // ==================================
        // Bias
        // ==================================

        if (bias != nullptr) {

            size_t total =
                static_cast<size_t>(M) * N;

            constexpr int threads = 256;

            size_t blocks =
                std::min(
                    (total + threads - 1) / threads,
                    static_cast<size_t>(65535)
                );

            cudaStream_t stream;

            CUBLAS_CHECK(
                cublasGetStream(
                    context.handle(),
                    &stream
                )
            );

            if (X.dtype() == DType::FP32) {

                add_bias_fp32_kernel
                    << <static_cast<unsigned int>(blocks),
                    threads, 0, stream >> > (
                        Y.data_as<float>(),
                        bias->data_as<float>(),
                        total,
                        N
                        );
            }
            else {

                add_bias_fp16_kernel
                    << <static_cast<unsigned int>(blocks),
                    threads, 0, stream >> > (
                        Y.data_as<__half>(),
                        bias->data_as<__half>(),
                        total,
                        N
                        );
            }

            CUDA_CHECK(cudaGetLastError());
        }
    }


    // ======================================
    // Linear Module
    // ======================================

    Linear::Linear(
        CublasContext& context,
        const Tensor& weight,
        const Tensor* bias
    )
        : context_(&context),
        weight_(&weight),
        bias_(bias)
    {
    }

    void Linear::forward(
        const Tensor& input,
        Tensor& output
    ) const {

        linear_cuda(
            *context_,
            input,
            *weight_,
            bias_,
            output
        );
    }

}