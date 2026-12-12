

#include "benchmark.h"
#include "rms_norm.h"

#include <vector>
#include <random>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <stdexcept>

#include "rope.h"
#include "cuda_check.h"

#include <vector>
#include <random>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

void test_rope() {

    using namespace nanoinfer;

    constexpr int T = 5;
    constexpr int H = 3;
    constexpr int D = 8;

    constexpr int ROTARY_DIM = 6;

    constexpr float THETA = 10000.0f;

    // 1. 准备数据
    std::mt19937 rng(42);

    std::uniform_real_distribution<float> dist(
        -1.0f, 1.0f
    );

    std::vector<float> h_input(T * H * D);

    for (auto& x : h_input) {
        x = dist(rng);
    }

    std::vector<int32_t> h_positions = {
        0, 1, 4, 7, 15
    };

    // 2. CPU Tensor
    Tensor X_cpu(
        { T, H, D },
        DType::FP32,
        DeviceType::CPU
    );

    Tensor P_cpu(
        { T },
        DType::INT32,
        DeviceType::CPU
    );

    X_cpu.copy_from_host(
        h_input.data(),
        h_input.size() * sizeof(float)
    );

    P_cpu.copy_from_host(
        h_positions.data(),
        h_positions.size() * sizeof(int32_t)
    );

    // 3. CPU Reference
    rope_cpu(
        X_cpu,
        P_cpu,
        ROTARY_DIM,
        THETA
    );

    std::vector<float> h_reference(
        T * H * D
    );

    X_cpu.copy_to_host(
        h_reference.data(),
        h_reference.size() * sizeof(float)
    );

    // 4. GPU Tensor
    Tensor X_gpu(
        { T, H, D },
        DType::FP32,
        DeviceType::CUDA
    );

    Tensor P_gpu(
        { T },
        DType::INT32,
        DeviceType::CUDA
    );

    X_gpu.copy_from_host(
        h_input.data(),
        h_input.size() * sizeof(float)
    );

    P_gpu.copy_from_host(
        h_positions.data(),
        h_positions.size() * sizeof(int32_t)
    );

    // 5. CUDA RoPE
    rope_cuda(
        X_gpu,
        P_gpu,
        ROTARY_DIM,
        THETA
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    // 6. 读取 GPU 结果
    std::vector<float> h_output(
        T * H * D
    );

    X_gpu.copy_to_host(
        h_output.data(),
        h_output.size() * sizeof(float)
    );

    // 7. 比较结果
    float max_error = 0.0f;

    for (size_t i = 0; i < h_output.size(); ++i) {

        float error = std::abs(
            h_output[i] - h_reference[i]
        );

        max_error = std::max(
            max_error,
            error
        );

        if (error > 1e-5f +
            1e-5f * std::abs(h_reference[i])) {

            std::cout
                << "Mismatch at " << i
                << ", GPU = " << h_output[i]
                << ", CPU = " << h_reference[i]
                << std::endl;

            throw std::runtime_error(
                "RoPE Test FAILED"
            );
        }
    }

    // 8. 检查未旋转的维度
    for (int t = 0; t < T; ++t) {

        for (int h = 0; h < H; ++h) {

            int base = (t * H + h) * D;

            for (int d = ROTARY_DIM; d < D; ++d) {

                int idx = base + d;

                if (std::abs(
                    h_output[idx] - h_input[idx]
                ) > 1e-6f) {

                    throw std::runtime_error(
                        "RoPE tail dimension modified!"
                    );
                }
            }
        }
    }

    // 9. 检查 position=0 的结果
    for (int h = 0; h < H; ++h) {

        int base = h * D;

        for (int d = 0; d < D; ++d) {

            if (std::abs(
                h_output[base + d] -
                h_input[base + d]
            ) > 1e-6f) {

                throw std::runtime_error(
                    "RoPE position 0 test failed!"
                );
            }
        }
    }

    std::cout
        << "RoPE CUDA Test PASSED!"
        << std::endl;

    std::cout
        << "Max Error: "
        << max_error
        << std::endl;
}
int main() {
    test_rope();

}
