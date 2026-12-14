#include "nanoinfer/ops/linear.h"

#include <stdexcept>

namespace nanoinfer {

    void linear_cpu(
        const Tensor& X,
        const Tensor& W,
        const Tensor* bias,
        Tensor& Y
    ) {

        // 1. Device Check
        if (X.device() != DeviceType::CPU ||
            W.device() != DeviceType::CPU ||
            Y.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "linear_cpu requires CPU tensors"
            );
        }

        if (bias != nullptr &&
            bias->device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "Bias must be CPU tensor"
            );
        }

        // 2. DType Check
        if (X.dtype() != DType::FP32 ||
            W.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "linear_cpu only supports FP32"
            );
        }

        if (bias != nullptr &&
            bias->dtype() != DType::FP32) {

            throw std::invalid_argument(
                "Bias must be FP32"
            );
        }

        // 3. Shape Check
        if (X.shape().size() != 2 ||
            W.shape().size() != 2 ||
            Y.shape().size() != 2) {

            throw std::invalid_argument(
                "Linear requires 2D tensors"
            );
        }

        const int64_t M = X.shape()[0];
        const int64_t K = X.shape()[1];

        const int64_t N = W.shape()[0];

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
                    "Linear bias shape mismatch"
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

        // 4. Get Pointers
        const float* x = X.data_as<float>();

        const float* w = W.data_as<float>();

        const float* b = bias
            ? bias->data_as<float>()
            : nullptr;

        float* y = Y.data_as<float>();

        // 5. Linear Computation

        for (int64_t m = 0; m < M; ++m) {

            for (int64_t n = 0; n < N; ++n) {

                float sum = 0.0f;

                for (int64_t k = 0; k < K; ++k) {

                    sum +=
                        x[m * K + k] *
                        w[n * K + k];
                }

                if (b != nullptr) {
                    sum += b[n];
                }

                y[m * N + n] = sum;
            }
        }
    }

}