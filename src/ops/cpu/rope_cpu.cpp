#include "nanoinfer/ops/rope.h"

#include <cmath>
#include <stdexcept>
#include <cstdint>

namespace nanoinfer {

    void rope_cpu(
        Tensor& X,
        const Tensor& position_ids,
        int rotary_dim,
        float theta
    ) {

        // 1. 检查设备
        if (X.device() != DeviceType::CPU ||
            position_ids.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "rope_cpu requires CPU tensors"
            );
        }

        // 2. 检查数据类型
        if (X.dtype() != DType::FP32 ||
            position_ids.dtype() != DType::INT32) {

            throw std::invalid_argument(
                "rope_cpu requires FP32 X and INT32 positions"
            );
        }

        // 3. 检查维度
        if (X.shape().size() != 3 ||
            position_ids.shape().size() != 1) {

            throw std::invalid_argument(
                "Invalid RoPE tensor dimensions"
            );
        }

        const int64_t tokens = X.shape()[0];
        const int64_t heads = X.shape()[1];
        const int64_t head_dim = X.shape()[2];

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

        // 4. 获取数据
        float* x = X.data_as<float>();

        const int32_t* positions =
            position_ids.data_as<int32_t>();

        const int half_dim = rotary_dim / 2;

        // 5. RoPE
        for (int64_t t = 0; t < tokens; ++t) {

            float position =
                static_cast<float>(positions[t]);

            for (int i = 0; i < half_dim; ++i) {

                // 计算频率
                float exponent =
                    -2.0f * static_cast<float>(i)
                    / static_cast<float>(rotary_dim);

                float inv_freq =
                    std::pow(theta, exponent);

                // 计算旋转角度
                float angle = position * inv_freq;

                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);

                // 对所有 Head 执行旋转
                for (int64_t h = 0; h < heads; ++h) {

                    int64_t base =
                        (t * heads + h) * head_dim;

                    float x1 = x[base + i];

                    float x2 =
                        x[base + i + half_dim];

                    x[base + i] =
                        x1 * cos_val - x2 * sin_val;

                    x[base + i + half_dim] =
                        x2 * cos_val + x1 * sin_val;
                }
            }
        }
    }

}