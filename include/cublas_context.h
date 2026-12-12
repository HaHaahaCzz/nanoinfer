#pragma once

#include <cublas_v2.h>

namespace nanoinfer {

    class CublasContext {
    public:

        CublasContext();

        ~CublasContext();

        CublasContext(const CublasContext&) = delete;

        CublasContext& operator=(
            const CublasContext&
            ) = delete;

        cublasHandle_t handle() const {
            return handle_;
        }

    private:

        cublasHandle_t handle_ = nullptr;
    };

}