#include <cuda_runtime.h>

#include <stdexcept>
#include <limits>

#include "rms_norm.h"
#include "cuda_check.h"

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

}