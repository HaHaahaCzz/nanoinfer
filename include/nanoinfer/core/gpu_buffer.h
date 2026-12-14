#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "nanoinfer/core/cuda_check.h"

namespace nanoinfer {

    template <typename T>
    class GPUBuffer {
    public:
        GPUBuffer() = default;

        explicit GPUBuffer(size_t count)
            : count_(count) {

            if (count_ == 0) {
                return;
            }

            CUDA_CHECK(
                cudaMalloc(
                    reinterpret_cast<void**>(&data_),
                    count_ * sizeof(T)
                )
            );
        }

        // 禁止拷贝，避免两个对象管理同一块显存
        GPUBuffer(const GPUBuffer&) = delete;

        GPUBuffer& operator=(const GPUBuffer&) = delete;

        // 支持移动
        GPUBuffer(GPUBuffer&& other) noexcept {
            data_ = std::exchange(other.data_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }

        GPUBuffer& operator=(GPUBuffer&& other) noexcept {
            if (this != &other) {
                reset();

                data_ = std::exchange(other.data_, nullptr);
                count_ = std::exchange(other.count_, 0);
            }

            return *this;
        }

        ~GPUBuffer() {
            reset();
        }

        void copy_from_host(const T* src) {
            if (count_ == 0) return;

            CUDA_CHECK(
                cudaMemcpy(
                    data_,
                    src,
                    count_ * sizeof(T),
                    cudaMemcpyHostToDevice
                )
            );
        }

        void copy_to_host(T* dst) const {
            if (count_ == 0) return;

            CUDA_CHECK(
                cudaMemcpy(
                    dst,
                    data_,
                    count_ * sizeof(T),
                    cudaMemcpyDeviceToHost
                )
            );
        }

        void reset() noexcept {
            if (data_ != nullptr) {
                cudaFree(data_);
                data_ = nullptr;
                count_ = 0;
            }
        }

        T* data() {
            return data_;
        }

        const T* data() const {
            return data_;
        }

        size_t size() const {
            return count_;
        }

        size_t bytes() const {
            return count_ * sizeof(T);
        }

    private:
        T* data_ = nullptr;
        size_t count_ = 0;
    };

} // namespace nanoinfer
