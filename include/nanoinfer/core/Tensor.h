#pragma once


#include <cstddef>
#include <cstdint>
#include <vector>
#include <type_traits>

#include "nanoinfer/core/gpu_buffer.h"

namespace nanoinfer {

    // 数据类型
    enum class DType {
        FP32,
        FP16,
        INT32,
        INT64
    };

    // 设备类型
    enum class DeviceType {
        CPU,
        CUDA
    };

    // 获取数据类型所占字节数
    size_t dtype_size(DType dtype);

    class Tensor {
    public:

        Tensor(
            std::vector<int64_t> shape,
            DType dtype,
            DeviceType device = DeviceType::CPU
        );

        // 禁止拷贝
        Tensor(const Tensor&) = delete;
        Tensor& operator=(const Tensor&) = delete;

        // 支持移动
        Tensor(Tensor&&) noexcept = default;
        Tensor& operator=(Tensor&&) noexcept = default;

        // 获取数据指针
        void* data();
        const void* data() const;

        // 获取指定类型的数据指针
        template <typename T>
        T* data_as() {
            return static_cast<T*>(data());
        }

        template <typename T>
        const T* data_as() const {
            return static_cast<const T*>(data());
        }

        // 数据拷贝
        void copy_from_host(
            const void* src,
            size_t bytes
        );

        void copy_to_host(
            void* dst,
            size_t bytes
        ) const;

        // 元数据
        const std::vector<int64_t>& shape() const;
        const std::vector<int64_t>& strides() const;

        DType dtype() const;
        DeviceType device() const;

        size_t numel() const;
        size_t nbytes() const;

        bool is_contiguous() const;

        // Change the contiguous layout in place without reallocating storage.
        void reshape(std::vector<int64_t> shape);

    private:
        std::vector<int64_t> shape_;
        std::vector<int64_t> strides_;

        DType dtype_;
        DeviceType device_;

        size_t numel_ = 0;
        size_t nbytes_ = 0;

        // CPU 存储
        std::vector<std::byte> host_storage_;

        // GPU 存储
        GPUBuffer<std::byte> device_storage_;
    };

} // namespace nanoinfer
