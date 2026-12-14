#include "nanoinfer/ops/embedding.h"

#include <cstring>
#include <stdexcept>
#include <cstdint>

namespace nanoinfer {

    void embedding_cpu(
        const Tensor& token_ids,
        const Tensor& weights,
        Tensor& output
    ) {

        // 1. 检查设备
        if (token_ids.device() != DeviceType::CPU ||
            weights.device() != DeviceType::CPU ||
            output.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "embedding_cpu requires CPU tensors"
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
                "Invalid embedding tensor dimensions"
            );
        }

        const int64_t num_tokens =
            token_ids.shape()[0];

        const int64_t vocab_size =
            weights.shape()[0];

        const int64_t hidden_size =
            weights.shape()[1];

        if (num_tokens < 0 ||
            vocab_size <= 0 ||
            hidden_size <= 0 ||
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

        // 4. 获取指针
        const int32_t* ids =
            token_ids.data_as<int32_t>();

        const std::byte* weight_data =
            static_cast<const std::byte*>(weights.data());

        std::byte* output_data =
            static_cast<std::byte*>(output.data());

        // 5. 计算每一行的字节数
        const size_t element_size =
            dtype_size(weights.dtype());

        const size_t row_bytes =
            static_cast<size_t>(hidden_size)
            * element_size;

        // 6. Embedding Lookup
        for (int64_t t = 0; t < num_tokens; ++t) {

            int32_t token_id = ids[t];

            if (token_id < 0 ||
                token_id >= vocab_size) {

                throw std::out_of_range(
                    "Token ID out of vocabulary range"
                );
            }

            const std::byte* src =
                weight_data +
                static_cast<size_t>(token_id) * row_bytes;

            std::byte* dst =
                output_data +
                static_cast<size_t>(t) * row_bytes;

            std::memcpy(
                dst,
                src,
                row_bytes
            );
        }
    }

}