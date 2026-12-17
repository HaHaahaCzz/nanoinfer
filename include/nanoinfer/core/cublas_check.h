#pragma once

#include <cublas_v2.h>
#include <stdexcept>
#include <string>

namespace nanoinfer {

    inline void cublas_check(
        cublasStatus_t status,
        const char* file,
        int line
    ) {
        if (status != CUBLAS_STATUS_SUCCESS) {

            throw std::runtime_error(
                std::string("cuBLAS Error, status = ")
                + std::to_string(static_cast<int>(status))
                + "\nFile: " + file
                + "\nLine: " + std::to_string(line)
            );
        }
    }

}

#define CUBLAS_CHECK(call) \
    nanoinfer::cublas_check((call), __FILE__, __LINE__)

