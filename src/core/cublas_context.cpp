#include "nanoinfer/core/cublas_context.h"
#include "nanoinfer/core/cublas_check.h"

namespace nanoinfer {

    CublasContext::CublasContext() {

        CUBLAS_CHECK(
            cublasCreate(&handle_)
        );
    }

    CublasContext::~CublasContext() {

        if (handle_ != nullptr) {
            cublasDestroy(handle_);
            handle_ = nullptr;
        }
    }

}