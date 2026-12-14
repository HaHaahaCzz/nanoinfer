#include "nanoinfer/ops/softmax.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

namespace nanoinfer {

    void softmax_cpu(
        const Tensor& X,
        Tensor& Y
    ) {

        // 1. Device Check
        if (X.device() != DeviceType::CPU ||
            Y.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "softmax_cpu requires CPU tensors"
            );
        }

        // 2. DType Check
        if (X.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "softmax_cpu only supports FP32"
            );
        }

        // 3. Shape Check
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

        // 4. Calculate rows and cols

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

        // 5. Get pointers

        const float* x = X.data_as<float>();

        float* y = Y.data_as<float>();

        // 6. Softmax

        for (int64_t row = 0; row < rows; ++row) {

            const float* x_row =
                x + row * cols;

            float* y_row =
                y + row * cols;

            // Step 1: Find Maximum

            float max_value =
                -std::numeric_limits<float>::infinity();

            for (int64_t i = 0; i < cols; ++i) {

                max_value = std::max(
                    max_value,
                    x_row[i]
                );
            }

            // 全部被 mask 的行，输出全 0
            if (max_value ==
                -std::numeric_limits<float>::infinity()) {

                std::fill(
                    y_row,
                    y_row + cols,
                    0.0f
                );

                continue;
            }

            // Step 2: Calculate Exponential Sum

            float sum = 0.0f;

            for (int64_t i = 0; i < cols; ++i) {

                sum += std::exp(
                    x_row[i] - max_value
                );
            }

            // Step 3: Normalize

            for (int64_t i = 0; i < cols; ++i) {

                y_row[i] =
                    std::exp(x_row[i] - max_value)
                    / sum;
            }
        }
    }

}