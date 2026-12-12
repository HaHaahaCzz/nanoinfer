#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#define CUDA_CHECK(call) \
    nanoinfer::cuda_check((call), __FILE__, __LINE__)
namespace nanoinfer {

    inline void cuda_check(
        cudaError_t error,
        const char* file,
        int line
    ) {
        if (error != cudaSuccess) {
            throw std::runtime_error(
                std::string("CUDA Error: ") +
                cudaGetErrorString(error) +
                "\nFile: " + file +
                "\nLine: " + std::to_string(line)
            );
        }
    }

}

