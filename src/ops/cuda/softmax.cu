#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "nanoinfer/ops/softmax.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {

    constexpr int SOFTMAX_THREADS = 256;


    // =====================================
    // V1: Shared Memory Softmax
    // =====================================

    __global__ void softmax_shared_kernel(
        const float* X,
        float* Y,
        int cols
    ) {

        int row = blockIdx.x;

        int tid = threadIdx.x;

        const float* x_row =
            X + static_cast<size_t>(row) * cols;

        float* y_row =
            Y + static_cast<size_t>(row) * cols;


        // =================================
        // Step 1: Local Maximum
        // =================================

        float local_max = -CUDART_INF_F;

        for (int i = tid;
            i < cols;
            i += blockDim.x) {

            local_max = fmaxf(
                local_max,
                x_row[i]
            );
        }


        // =================================
        // Step 2: Block Maximum
        // =================================

        __shared__ float shared_data[SOFTMAX_THREADS];

        shared_data[tid] = local_max;

        __syncthreads();

        for (int stride = blockDim.x / 2;
            stride > 0;
            stride >>= 1) {

            if (tid < stride) {

                shared_data[tid] = fmaxf(
                    shared_data[tid],
                    shared_data[tid + stride]
                );
            }

            __syncthreads();
        }

        float row_max = shared_data[0];
        // All warps must read the maximum before warp 0 reuses shared_data[0].
        __syncthreads();


        // =================================
        // Step 3: Handle Fully Masked Row
        // =================================

        if (row_max == -CUDART_INF_F) {

            for (int i = tid;
                i < cols;
                i += blockDim.x) {

                y_row[i] = 0.0f;
            }

            return;
        }


        // =================================
        // Step 4: Local Exponential Sum
        // =================================

        float local_sum = 0.0f;

        for (int i = tid;
            i < cols;
            i += blockDim.x) {

            local_sum += expf(
                x_row[i] - row_max
            );
        }


        // =================================
        // Step 5: Block Sum
        // =================================

        shared_data[tid] = local_sum;

        __syncthreads();

        for (int stride = blockDim.x / 2;
            stride > 0;
            stride >>= 1) {

            if (tid < stride) {

                shared_data[tid] +=
                    shared_data[tid + stride];
            }

            __syncthreads();
        }

        float row_sum = shared_data[0];

        float inv_sum = 1.0f / row_sum;


        // =================================
        // Step 6: Normalize
        // =================================

        for (int i = tid;
            i < cols;
            i += blockDim.x) {

            y_row[i] =
                expf(x_row[i] - row_max)
                * inv_sum;
        }
    }


    // =====================================
    // Validation
    // =====================================

    static void validate_softmax_cuda(
        const Tensor& X,
        const Tensor& Y
    ) {

        if (X.device() != DeviceType::CUDA ||
            Y.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "Softmax requires CUDA tensors"
            );
        }

        if (X.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "Softmax currently supports FP32 only"
            );
        }

        if (X.shape().empty() ||
            X.shape() != Y.shape()) {

            throw std::invalid_argument(
                "Invalid Softmax shape"
            );
        }

        if (!X.is_contiguous() ||
            !Y.is_contiguous()) {

            throw std::invalid_argument(
                "Softmax requires contiguous tensors"
            );
        }

        const auto& shape = X.shape();

        int64_t cols = shape.back();

        int64_t rows = 1;

        for (size_t i = 0; i < shape.size(); ++i) {

            if (shape[i] <= 0) {

                throw std::invalid_argument(
                    "Softmax does not support empty dimensions"
                );
            }

            if (i + 1 < shape.size()) {

                if (rows >
                    std::numeric_limits<int64_t>::max()
                    / shape[i]) {

                    throw std::overflow_error(
                        "Softmax shape overflow"
                    );
                }

                rows *= shape[i];
            }
        }

        if (rows > std::numeric_limits<int>::max() ||
            cols > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "Softmax dimensions too large"
            );
        }
    }


    // =====================================
    // Public Function
    // =====================================

    void softmax_cuda(
        const Tensor& X,
        Tensor& Y
    ) {

        validate_softmax_cuda(X, Y);

        int cols = static_cast<int>(
            X.shape().back()
            );

        int rows = 1;

        for (size_t i = 0;
            i + 1 < X.shape().size();
            ++i) {

            rows *= static_cast<int>(
                X.shape()[i]
                );
        }

        softmax_shared_kernel
            << <rows, SOFTMAX_THREADS >> > (
                X.data_as<float>(),
                Y.data_as<float>(),
                cols
                );

        CUDA_CHECK(cudaGetLastError());
    }

}
