
#include "nanoinfer/core/Tensor.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nanoinfer {

    size_t dtype_size(DType dtype) {
        switch (dtype) {
        case DType::FP16:
            return 2;
        case DType::FP32:
            return 4;
        case DType::INT32:
            return 4;
        case DType::INT64:
            return 8;
        default:
            throw std::invalid_argument("Unsupported DType");
        }
    }

    static size_t contiguous_layout(
        const std::vector<int64_t>& shape,
        std::vector<int64_t>& strides
    ) {
        size_t numel = 1;
        for (int64_t dim : shape) {

            if (dim < 0) {
                throw std::invalid_argument(
                    "Negative tensor dimension"
                );
            }

            if (dim == 0) {
                numel = 0;
                continue;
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

        // 计算连续内存的 Row-major Stride
        strides.resize(shape.size());

        size_t stride = 1;

        for (size_t i = shape.size(); i > 0; --i) {

            size_t index = i - 1;

            if (stride >
                static_cast<size_t>(
                    std::numeric_limits<int64_t>::max()
                    )) {

                throw std::overflow_error(
                    "Tensor stride overflow"
                );
            }

            strides[index] = static_cast<int64_t>(stride);

            size_t dim = static_cast<size_t>(shape[index]);

            if (dim != 0 &&
                stride >
                std::numeric_limits<size_t>::max() / dim) {

                throw std::overflow_error(
                    "Tensor stride overflow"
                );
            }

            stride *= dim;
        }

        return numel;
    }

    void Tensor::reshape(std::vector<int64_t> shape) {
        std::vector<int64_t> strides;
        if (contiguous_layout(shape, strides) != numel_) {
            throw std::invalid_argument("reshape must preserve the number of elements");
        }
        shape_ = std::move(shape);
        strides_ = std::move(strides);
    }

    Tensor::Tensor(std::vector<int64_t> shape, DType dtype, DeviceType device)
        : shape_(std::move(shape)), dtype_(dtype), device_(device) {
        numel_ = contiguous_layout(shape_, strides_);
        size_t element_size = dtype_size(dtype_);

        if (numel_ >
            std::numeric_limits<size_t>::max() / element_size) {

            throw std::overflow_error(
                "Tensor memory size overflow"
            );
        }

        nbytes_ = numel_ * element_size;
        if (device == DeviceType::CPU) {
            host_storage_.resize(nbytes_);
        }
        else {
            device_storage_ = GPUBuffer<std::byte>(nbytes_);
        }
    }

    void* Tensor::data() {

        if (device_ == DeviceType::CPU) {
            return host_storage_.empty()
                ? nullptr
                : host_storage_.data();
        }

        return device_storage_.data();
    }

    const void* Tensor::data() const {

        if (device_ == DeviceType::CPU) {
            return host_storage_.empty()
                ? nullptr
                : host_storage_.data();
        }

        return device_storage_.data();
    }

    void Tensor::copy_from_host(
        const void* src,
        size_t bytes
    ) {

        if (bytes != nbytes_) {
            throw std::invalid_argument(
                "Tensor copy size mismatch"
            );
        }

        if (bytes == 0) return;

        if (src == nullptr) {
            throw std::invalid_argument(
                "Source pointer is null"
            );
        }

        if (device_ == DeviceType::CPU) {
            std::memcpy(
                host_storage_.data(),
                src,
                bytes
            );
        }
        else {
            device_storage_.copy_from_host(
                static_cast<const std::byte*>(src)
            );
        }
    }

    void Tensor::copy_to_host(
        void* dst,
        size_t bytes
    ) const {

        if (bytes != nbytes_) {
            throw std::invalid_argument(
                "Tensor copy size mismatch"
            );
        }

        if (bytes == 0) return;

        if (dst == nullptr) {
            throw std::invalid_argument(
                "Destination pointer is null"
            );
        }

        if (device_ == DeviceType::CPU) {
            std::memcpy(
                dst,
                host_storage_.data(),
                bytes
            );
        }

        else {
            device_storage_.copy_to_host(
                static_cast<std::byte*>(dst)
            );
        }
    }

    const std::vector<int64_t>& Tensor::shape() const {
        return shape_;
    }

    const std::vector<int64_t>& Tensor::strides() const {
        return strides_;
    }

    DType Tensor::dtype() const {
        return dtype_;
    }

    DeviceType Tensor::device() const {
        return device_;
    }

    size_t Tensor::numel() const {
        return numel_;
    }

    size_t Tensor::nbytes() const {
        return nbytes_;
    }

    bool Tensor::is_contiguous() const {
        // 第一版只支持连续内存
        return true;
    }

} // namespace nanoinfer
