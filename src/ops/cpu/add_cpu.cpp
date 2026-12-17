#include "nanoinfer/ops/add.h"

#include <stdexcept>

namespace nanoinfer {

    void add_cpu(const Tensor& a, const Tensor& b, Tensor& output) {
        if (a.device() != DeviceType::CPU || b.device() != DeviceType::CPU ||
            output.device() != DeviceType::CPU || a.dtype() != DType::FP32 ||
            b.dtype() != DType::FP32 || output.dtype() != DType::FP32) {
            throw std::invalid_argument("add_cpu requires FP32 CPU tensors");
        }
        if (a.shape() != b.shape() || a.shape() != output.shape() ||
            !a.is_contiguous() || !b.is_contiguous() || !output.is_contiguous()) {
            throw std::invalid_argument("add_cpu requires equal, contiguous shapes");
        }

        const float* x = a.data_as<float>();
        const float* y = b.data_as<float>();
        float* z = output.data_as<float>();
        for (size_t i = 0; i < a.numel(); ++i) {
            z[i] = x[i] + y[i];
        }
    }

} // namespace nanoinfer
