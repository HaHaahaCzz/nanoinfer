#include "nanoinfer/ops/swiglu.h"

#include <cmath>
#include <stdexcept>
#include <limits>
#include <cstdint>

namespace nanoinfer {

    static size_t get_numel(const Tensor& X) {

        const auto& shape = X.shape();

        if (shape.empty()) {
            throw std::invalid_argument(
                "Tensor shape cannot be empty"
            );
        }

        size_t numel = 1;

        for (int64_t dim : shape) {

            if (dim < 0) {
                throw std::invalid_argument(
                    "Invalid tensor dimension"
                );
            }

            if (dim == 0) {
                return 0;
            }

            if (numel >
                std::numeric_limits<size_t>::max()
                / static_cast<size_t>(dim)) {

                throw std::overflow_error(
                    "Tensor size overflow"
                );
            }

            numel *= static_cast<size_t>(dim);
        }

        return numel;
    }


    static void validate_cpu(
        const Tensor& X,
        const Tensor& Y
    ) {

        if (X.device() != DeviceType::CPU ||
            Y.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "CPU operation requires CPU tensors"
            );
        }

        if (X.dtype() != DType::FP32 ||
            Y.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "CPU SwiGLU currently supports FP32"
            );
        }

        if (X.shape() != Y.shape()) {

            throw std::invalid_argument(
                "Tensor shape mismatch"
            );
        }

        if (!X.is_contiguous() ||
            !Y.is_contiguous()) {

            throw std::invalid_argument(
                "SwiGLU requires contiguous tensors"
            );
        }
    }


    // =====================================
    // SiLU
    // =====================================

    void silu_cpu(
        const Tensor& X,
        Tensor& Y
    ) {

        validate_cpu(X, Y);

        size_t numel = get_numel(X);

        const float* x =
            X.data_as<float>();

        float* y =
            Y.data_as<float>();

        for (size_t i = 0; i < numel; ++i) {

            float value = x[i];

            y[i] =
                value / (1.0f + std::exp(-value));
        }
    }


    // =====================================
    // Elementwise Multiply
    // =====================================

    void elementwise_mul_cpu(
        const Tensor& A,
        const Tensor& B,
        Tensor& Y
    ) {

        validate_cpu(A, Y);
        validate_cpu(B, Y);

        size_t numel = get_numel(A);

        const float* a =
            A.data_as<float>();

        const float* b =
            B.data_as<float>();

        float* y =
            Y.data_as<float>();

        for (size_t i = 0; i < numel; ++i) {

            y[i] = a[i] * b[i];
        }
    }


    // =====================================
    // SwiGLU
    // =====================================

    void swiglu_cpu(
        const Tensor& gate,
        const Tensor& up,
        Tensor& output
    ) {

        validate_cpu(gate, output);
        validate_cpu(up, output);

        size_t numel = get_numel(gate);

        const float* g =
            gate.data_as<float>();

        const float* u =
            up.data_as<float>();

        float* y =
            output.data_as<float>();

        for (size_t i = 0; i < numel; ++i) {

            float value = g[i];

            float silu =
                value / (1.0f + std::exp(-value));

            y[i] = silu * u[i];
        }
    }

}