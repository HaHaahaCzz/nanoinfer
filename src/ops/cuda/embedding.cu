#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <limits>
#include <algorithm>

#include "nanoinfer/ops/embedding.h"
#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {

    // =====================================
    // CUDA Embedding Kernel
    // =====================================

    template <typename T>
    __global__ void embedding_kernel(
        const int32_t* token_ids,
        const T* weights,
        T* output,

        size_t total_elements,
        int hidden_size
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        // Grid-stride loop
        for (; idx < total_elements; idx += stride) {

            // 当前输出元素属于哪个 Token
            size_t token_index =
                idx / hidden_size;

            // 当前元素在 Hidden Dimension 中的位置
            int hidden_index =
                static_cast<int>(idx % hidden_size);

            // 获取 Token ID
            int32_t token_id =
                token_ids[token_index];

            // 查找 Embedding Matrix 对应位置
            size_t weight_index =
                static_cast<size_t>(token_id)
                * hidden_size
                + hidden_index;

            // 写入输出
            output[idx] =
                weights[weight_index];
        }
    }


    // =====================================
    // CUDA Host Wrapper
    // =====================================

    void embedding_cuda(
        const Tensor& token_ids,
        const Tensor& weights,
        Tensor& output
    ) {

        // 1. 检查设备
        if (token_ids.device() != DeviceType::CUDA ||
            weights.device() != DeviceType::CUDA ||
            output.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "embedding_cuda requires CUDA tensors"
            );
        }

        // 2. 检查数据类型
        if (token_ids.dtype() != DType::INT32) {

            throw std::invalid_argument(
                "Token IDs must be INT32"
            );
        }

        if (weights.dtype() != output.dtype()) {

            throw std::invalid_argument(
                "Embedding dtype mismatch"
            );
        }

        if (weights.dtype() != DType::FP32 &&
            weights.dtype() != DType::FP16) {

            throw std::invalid_argument(
                "Unsupported embedding dtype"
            );
        }

        // 3. 检查维度
        if (token_ids.shape().size() != 1 ||
            weights.shape().size() != 2 ||
            output.shape().size() != 2) {

            throw std::invalid_argument(
                "Invalid embedding dimensions"
            );
        }

        int64_t num_tokens =
            token_ids.shape()[0];

        int64_t vocab_size =
            weights.shape()[0];

        int64_t hidden_size =
            weights.shape()[1];

        if (num_tokens < 0 ||
            vocab_size <= 0 ||
            hidden_size <= 0 ||
            num_tokens > std::numeric_limits<int>::max() ||
            hidden_size > std::numeric_limits<int>::max() ||
            output.shape()[0] != num_tokens ||
            output.shape()[1] != hidden_size) {

            throw std::invalid_argument(
                "Invalid embedding shapes"
            );
        }

        if (!token_ids.is_contiguous() ||
            !weights.is_contiguous() ||
            !output.is_contiguous()) {

            throw std::invalid_argument(
                "Embedding requires contiguous tensors"
            );
        }

        if (num_tokens == 0) {
            return;
        }

        // 4. 计算输出元素数量
        if (static_cast<size_t>(num_tokens) >
            std::numeric_limits<size_t>::max()
            / static_cast<size_t>(hidden_size)) {

            throw std::overflow_error(
                "Embedding size overflow"
            );
        }

        size_t total_elements =
            static_cast<size_t>(num_tokens)
            * static_cast<size_t>(hidden_size);

        // 5. 配置 Kernel
        constexpr int threads = 256;

        size_t blocks =
            (total_elements - 1) / threads + 1;

        // 避免单个 Grid 过大，Kernel 内使用 Grid-stride loop
        blocks = std::min(
            blocks,
            static_cast<size_t>(65535)
        );

        // 6. 根据数据类型启动不同 Kernel
        if (weights.dtype() == DType::FP32) {

            embedding_kernel<float>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    token_ids.data_as<int32_t>(),
                    weights.data_as<float>(),
                    output.data_as<float>(),
                    total_elements,
                    static_cast<int>(hidden_size)
                    );
        }
        else {

            embedding_kernel<__half>
                << <static_cast<unsigned int>(blocks), threads >> > (
                    token_ids.data_as<int32_t>(),
                    weights.data_as<__half>(),
                    output.data_as<__half>(),
                    total_elements,
                    static_cast<int>(hidden_size)
                    );
        }

        CUDA_CHECK(cudaGetLastError());
    }

}