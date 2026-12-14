#include <cuda_runtime.h>

#include <stdexcept>
#include <limits>

#include "nanoinfer/ops/rms_norm.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {

    constexpr int RMS_THREADS = 256;

    // =====================================
    // V1: Shared Memory Reduction
    // =====================================

    __global__ void rms_norm_shared_kernel(
        const float* X,
        const float* weight,
        float* Y,
        int hidden_size,
        float eps
    ) {
        __shared__ float buffer[RMS_THREADS];
        int row = blockIdx.x;
        int tid = threadIdx.x;
        if (tid >= hidden_size)return;
        const float* X_row = X + row * hidden_size;

        float local_sum = 0.0f;
        for (int i = tid; i < hidden_size; i += RMS_THREADS) {
            local_sum += X_row[i] * X_row[i];
        }

        buffer[tid] = local_sum;
        __syncthreads();

        for (int i = 128; i > 0; i >>= 1) {
            if (tid < i) {
                buffer[tid] += buffer[i + tid];
            }
            __syncthreads();
        }

        float sum = buffer[0];
        sum /= hidden_size;
        sum += eps;
        sum = sqrtf(sum);

        for (int i = tid; i < hidden_size; i += RMS_THREADS) {
            Y[row * hidden_size + i] = (X_row[i] / sum) * weight[i];
        }
    }
   
    // =====================================
    // V2: Warp Shuffle Reduction
    // =====================================

    constexpr int RMS_WARPS =
        RMS_THREADS / 32;

    __global__ void rms_norm_warp_kernel(
        const float* X,
        const float* weight,
        float* Y,
        int hidden_size,
        float eps
    ) {

        int row = blockIdx.x;

        int tid = threadIdx.x;

        int lane_id = tid % 32;

        int warp_id = tid / 32;

        const float* x_row =
            X + static_cast<size_t>(row) * hidden_size;

        float* y_row =
            Y + static_cast<size_t>(row) * hidden_size;

        // 1. 每个 Thread 计算局部平方和
        float local_sum = 0.0f;

        for (int i = tid;
            i < hidden_size;
            i += blockDim.x) {

            float value = x_row[i];

            local_sum += value * value;
        }

        // 2. Warp 内部 Reduction
        for (int offset = 16;
            offset > 0;
            offset >>= 1) {

            local_sum += __shfl_down_sync(
                0xffffffff,
                local_sum,
                offset
            );
        }

        // 3. 每个 Warp 的 Thread 0 写入 Shared Memory
        __shared__ float warp_sums[RMS_WARPS];

        __shared__ float shared_inv_rms;

        if (lane_id == 0) {
            warp_sums[warp_id] = local_sum;
        }

        __syncthreads();

        // 4. 第一个 Warp 负责跨 Warp Reduction
        if (warp_id == 0) {

            float block_sum =
                lane_id < RMS_WARPS
                ? warp_sums[lane_id]
                : 0.0f;

            for (int offset = 16;
                offset > 0;
                offset >>= 1) {

                block_sum += __shfl_down_sync(
                    0xffffffff,
                    block_sum,
                    offset
                );
            }

            if (lane_id == 0) {

                shared_inv_rms = rsqrtf(
                    block_sum /
                    static_cast<float>(hidden_size)
                    + eps
                );
            }
        }

        __syncthreads();

        // 5. 归一化
        float inv_rms = shared_inv_rms;

        for (int i = tid;
            i < hidden_size;
            i += blockDim.x) {

            y_row[i] =
                x_row[i] * inv_rms * weight[i];
        }
    }

    static void validate_rms_norm_cuda(
        const Tensor& X,
        const Tensor& weight,
        const Tensor& Y,
        float eps
    ) {

        if (X.device() != DeviceType::CUDA ||
            weight.device() != DeviceType::CUDA ||
            Y.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "RMSNorm CUDA requires CUDA tensors"
            );
        }

        if (X.dtype() != DType::FP32 ||
            weight.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "RMSNorm CUDA currently supports FP32 only"
            );
        }

        if (X.shape().size() != 2 ||
            weight.shape().size() != 1 ||
            Y.shape() != X.shape()) {

            throw std::invalid_argument(
                "Invalid RMSNorm shape"
            );
        }

        int64_t rows = X.shape()[0];
        int64_t hidden_size = X.shape()[1];

        if (rows <= 0 ||
            hidden_size <= 0 ||
            weight.shape()[0] != hidden_size ||
            rows > std::numeric_limits<int>::max() ||
            hidden_size > std::numeric_limits<int>::max() ||
            eps <= 0.0f) {

            throw std::invalid_argument(
                "Invalid RMSNorm parameters"
            );
        }
    }

    void rms_norm_cuda(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps
    ) {

        int rows =
            static_cast<int>(X.shape()[0]);

        int hidden_size =
            static_cast<int>(X.shape()[1]);

        rms_norm_shared_kernel
            << <rows, RMS_THREADS >> > (
                X.data_as<float>(),
                weight.data_as<float>(),
                Y.data_as<float>(),
                hidden_size,
                eps
                );

        CUDA_CHECK(cudaGetLastError());
    }

    void rms_norm_cuda_warp(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps
    ) {

        validate_rms_norm_cuda(
            X, weight, Y, eps
        );

        int rows =
            static_cast<int>(X.shape()[0]);

        int hidden_size =
            static_cast<int>(X.shape()[1]);

        rms_norm_warp_kernel
            << <rows, RMS_THREADS >> > (
                X.data_as<float>(),
                weight.data_as<float>(),
                Y.data_as<float>(),
                hidden_size,
                eps
                );

        CUDA_CHECK(cudaGetLastError());
    }
}