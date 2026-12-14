#include <cuda_runtime.h>

#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <cmath>

#include "nanoinfer/ops/rope.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {


    // =====================================
    // Naive CUDA RoPE Kernel
    // =====================================

    __global__ void rope_kernel(
        float* X,
        const int32_t* position_ids,

        int tokens,
        int heads,
        int head_dim,
        int rotary_dim,

        float theta,
        size_t total_pairs
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        if (idx >= total_pairs) {
            return;
        }

        int half_dim = rotary_dim / 2;

        // 每个 Token 对应的旋转对数量
        size_t pairs_per_token =
            static_cast<size_t>(heads) * half_dim;

        // 反向映射出 Token
        int token =
            static_cast<int>(idx / pairs_per_token);

        size_t local_idx =
            idx % pairs_per_token;

        // 反向映射出 Head
        int head =
            static_cast<int>(local_idx / half_dim);

        // 反向映射出旋转维度
        int pair_idx =
            static_cast<int>(local_idx % half_dim);

        // 当前 Head 的起始地址
        size_t base =
            (static_cast<size_t>(token) * heads + head)
            * head_dim;

        // 计算频率
        float exponent =
            -2.0f * static_cast<float>(pair_idx)
            / static_cast<float>(rotary_dim);

        float inv_freq =
            powf(theta, exponent);

        // 计算旋转角度
        float position =
            static_cast<float>(position_ids[token]);

        float angle = position * inv_freq;

        float sin_val;
        float cos_val;

        __sincosf(
            angle,
            &sin_val,
            &cos_val
        );

        // 读取原始数据
        float x1 = X[base + pair_idx];

        float x2 =
            X[base + pair_idx + half_dim];

        // 执行旋转
        X[base + pair_idx] =
            x1 * cos_val - x2 * sin_val;

        X[base + pair_idx + half_dim] =
            x2 * cos_val + x1 * sin_val;
    }


    // =====================================
    // CUDA Host Wrapper
    // =====================================

    void rope_cuda(
        Tensor& X,
        const Tensor& position_ids,
        int rotary_dim,
        float theta
    ) {

        // 1. 检查设备
        if (X.device() != DeviceType::CUDA ||
            position_ids.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "rope_cuda requires CUDA tensors"
            );
        }

        // 2. 检查数据类型
        if (X.dtype() != DType::FP32 ||
            position_ids.dtype() != DType::INT32) {

            throw std::invalid_argument(
                "rope_cuda requires FP32 X and INT32 positions"
            );
        }

        // 3. 检查维度
        if (X.shape().size() != 3 ||
            position_ids.shape().size() != 1) {

            throw std::invalid_argument(
                "Invalid RoPE dimensions"
            );
        }

        int64_t tokens = X.shape()[0];
        int64_t heads = X.shape()[1];
        int64_t head_dim = X.shape()[2];

        if (tokens <= 0 ||
            heads <= 0 ||
            head_dim <= 0 ||
            position_ids.shape()[0] != tokens) {

            throw std::invalid_argument(
                "Invalid RoPE shapes"
            );
        }

        if (rotary_dim <= 0 ||
            rotary_dim > head_dim ||
            rotary_dim % 2 != 0) {

            throw std::invalid_argument(
                "Invalid rotary_dim"
            );
        }

        if (!(theta > 0.0f) || !std::isfinite(theta)) {
            throw std::invalid_argument(
                "Invalid RoPE theta"
            );
        }

        if (tokens > std::numeric_limits<int>::max() ||
            heads > std::numeric_limits<int>::max() ||
            head_dim > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "RoPE dimensions exceed supported range"
            );
        }

        int T = static_cast<int>(tokens);
        int H = static_cast<int>(heads);
        int D = static_cast<int>(head_dim);

        // 4. 计算总旋转对数量
        size_t half_dim = rotary_dim / 2;

        if (static_cast<size_t>(T) >
            std::numeric_limits<size_t>::max() / H) {

            throw std::overflow_error(
                "RoPE size overflow"
            );
        }

        size_t total_pairs =
            static_cast<size_t>(T) * H;

        if (total_pairs >
            std::numeric_limits<size_t>::max() / half_dim) {

            throw std::overflow_error(
                "RoPE size overflow"
            );
        }

        total_pairs *= half_dim;

        // 5. 配置 Kernel
        constexpr int threads = 256;

        size_t blocks =
            total_pairs / threads
            + (total_pairs % threads != 0);

        if (blocks > static_cast<size_t>(
            std::numeric_limits<int>::max())) {

            throw std::invalid_argument(
                "Too many RoPE CUDA blocks"
            );
        }

        // 6. Launch
        rope_kernel << <
            static_cast<unsigned int>(blocks),
            threads
            >> > (
                X.data_as<float>(),
                position_ids.data_as<int32_t>(),

                T,
                H,
                D,
                rotary_dim,

                theta,
                total_pairs
                );

        CUDA_CHECK(cudaGetLastError());
    }

}