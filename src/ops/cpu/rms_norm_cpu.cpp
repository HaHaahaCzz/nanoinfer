#include "nanoinfer/ops/rms_norm.h"

#include <cmath>
#include <stdexcept>

namespace nanoinfer {

    void rms_norm_cpu(
        const Tensor& X,
        const Tensor& weight,
        Tensor& Y,
        float eps
    ) {

        // 1. 检查设备
        if (X.device() != DeviceType::CPU ||
            weight.device() != DeviceType::CPU ||
            Y.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "rms_norm_cpu requires CPU tensors"
            );
        }

        // 2. 检查数据类型
        if (X.dtype() != DType::FP32 ||
            weight.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "rms_norm_cpu only supports FP32"
            );
        }

        // 3. 检查维度
        if (X.shape().size() != 2 ||
            weight.shape().size() != 1 ||
            Y.shape() != X.shape()) {

            throw std::invalid_argument(
                "Invalid RMSNorm tensor shape"
            );
        }

        const int64_t rows = X.shape()[0];
        const int64_t hidden_size = X.shape()[1];

        if (rows <= 0 ||
            hidden_size <= 0 ||
            weight.shape()[0] != hidden_size ||
            eps <= 0.0f) {

            throw std::invalid_argument(
                "Invalid RMSNorm parameters"
            );
        }

        // 4. 获取数据
        const float* x = X.data_as<float>();
        const float* w = weight.data_as<float>();

        float* y = Y.data_as<float>();

        // 5. RMSNorm
        for (int64_t row = 0; row < rows; ++row) {

            const float* x_row =
                x + row * hidden_size;

            float* y_row =
                y + row * hidden_size;

            // 计算平方和
            float sum = 0.0f;

            for (int64_t i = 0; i < hidden_size; ++i) {
                sum += x_row[i] * x_row[i];
            }

            // 计算 inverse RMS
            float mean_square =
                sum / static_cast<float>(hidden_size);

            float inv_rms =
                1.0f / std::sqrt(mean_square + eps);

            // 归一化并乘以权重
            for (int64_t i = 0; i < hidden_size; ++i) {

                y_row[i] =
                    x_row[i] * inv_rms * w[i];
            }
        }
    }

}