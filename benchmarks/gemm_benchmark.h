#pragma once
#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#include "nanoinfer/core/cuda_check.h"
#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/ops/gemm.h"
#include "nanoinfer/ops/gemm.cuh"
#include "nanoinfer/core/cublas_context.h"

#include <random>
#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <cstdint>

namespace bench {

    void benchmark_gemm_cublas(
        int64_t M,
        int64_t K,
        int64_t N,
        int repeats = 1
    ) {

        using namespace nanoinfer;

        // ==========================================
        // 0. 参数检查
        // ==========================================

        if (M <= 0 || K <= 0 || N <= 0) {
            throw std::invalid_argument(
                "Invalid GEMM dimensions"
            );
        }

        if (repeats <= 0) {
            throw std::invalid_argument(
                "Invalid benchmark parameters"
            );
        }

        CUDA_CHECK(cudaSetDevice(0));

        // ==========================================
        // 1. 随机数生成器
        // ==========================================

        std::mt19937 gen(42);

        std::uniform_real_distribution<float> dist(
            -1.0f, 1.0f
        );

        // ==========================================
        // 2. 创建 Host 矩阵
        // ==========================================

        std::vector<float> a_data(
            static_cast<size_t>(M) *
            static_cast<size_t>(K)
        );

        std::vector<float> b_data(
            static_cast<size_t>(K) *
            static_cast<size_t>(N)
        );

        for (auto& x : a_data) {
            x = dist(gen);
        }

        for (auto& x : b_data) {
            x = dist(gen);
        }

        // ==========================================
        // 3. 创建 GPU Tensor
        // ==========================================

        Tensor A(
            { M, K },
            DType::FP32,
            DeviceType::CUDA
        );

        Tensor B(
            { K, N },
            DType::FP32,
            DeviceType::CUDA
        );

        Tensor C(
            { M, N },
            DType::FP32,
            DeviceType::CUDA
        );

        // ==========================================
        // 4. Host -> Device
        // ==========================================

        A.copy_from_host(
            a_data.data(),
            a_data.size() * sizeof(float)
        );

        B.copy_from_host(
            b_data.data(),
            b_data.size() * sizeof(float)
        );

        CUDA_CHECK(cudaDeviceSynchronize());

        // ==========================================
        // 5. 创建 cuBLAS Context
        // ==========================================

        CublasContext context;


        CUDA_CHECK(cudaDeviceSynchronize());

        // ==========================================
        // 7. 创建 CUDA Events
        // ==========================================

        cudaEvent_t start_event;
        cudaEvent_t stop_event;

        CUDA_CHECK(
            cudaEventCreate(&start_event)
        );

        CUDA_CHECK(
            cudaEventCreate(&stop_event)
        );

        // ==========================================
        // 8. 正式 Benchmark
        // ==========================================

        std::vector<double> times;

        times.reserve(repeats);

        for (int i = 0; i < repeats; ++i) {

            CUDA_CHECK(
                cudaEventRecord(start_event)
            );

            // 执行 cuBLAS GEMM
            launch_sharedM_gemm(
                A,
                B,
                C
            );

            CUDA_CHECK(
                cudaEventRecord(stop_event)
            );

            CUDA_CHECK(
                cudaEventSynchronize(stop_event)
            );

            float elapsed_ms = 0.0f;

            CUDA_CHECK(
                cudaEventElapsedTime(
                    &elapsed_ms,
                    start_event,
                    stop_event
                )
            );

            times.push_back(elapsed_ms);
        }

        // ==========================================
        // 9. 销毁 Events
        // ==========================================

        CUDA_CHECK(
            cudaEventDestroy(start_event)
        );

        CUDA_CHECK(
            cudaEventDestroy(stop_event)
        );

        // ==========================================
        // 10. 统计性能
        // ==========================================

        std::sort(
            times.begin(),
            times.end()
        );

        double median_ms;

        if (times.size() % 2 == 1) {

            median_ms = times[times.size() / 2];

        }
        else {

            median_ms = (
                times[times.size() / 2 - 1] +
                times[times.size() / 2]
                ) / 2.0;

        }

        double min_ms = times.front();

        double operations =
            2.0 *
            static_cast<double>(M) *
            static_cast<double>(N) *
            static_cast<double>(K);

        double gflops =
            operations / (median_ms * 1e6);

        // ==========================================
        // 11. GPU -> Host
        // ==========================================

        std::vector<float> c_data(
            static_cast<size_t>(M) *
            static_cast<size_t>(N)
        );

        C.copy_to_host(
            c_data.data(),
            c_data.size() * sizeof(float)
        );

        // ==========================================
        // 12. 正确性验证
        // ==========================================

        auto check_result = [&](int64_t i, int64_t j) {

            float expected = 0.0f;

            for (int64_t k = 0; k < K; ++k) {

                expected +=
                    a_data[i * K + k] *
                    b_data[k * N + j];

            }

            float actual = c_data[i * N + j];

            float tolerance =
                1e-3f +
                1e-3f * std::abs(expected);

            if (std::abs(actual - expected) > tolerance) {

                std::cout
                    << "Mismatch at ("
                    << i << ", " << j << ")\n";

                std::cout
                    << "Expected: " << expected << "\n";

                std::cout
                    << "Actual: " << actual << "\n";

                throw std::runtime_error(
                    "cuBLAS GEMM correctness test failed!"
                );
            }
            };

        // 检查矩阵三个关键位置
        check_result(0, 0);

        check_result(M / 2, N / 2);

        check_result(M - 1, N - 1);

        // 随机检查其他位置
        std::mt19937 check_gen(2026);

        std::uniform_int_distribution<int64_t>
            row_dist(0, M - 1);

        std::uniform_int_distribution<int64_t>
            col_dist(0, N - 1);

        for (int i = 0; i < 16; ++i) {

            check_result(
                row_dist(check_gen),
                col_dist(check_gen)
            );

        }

        // ==========================================
        // 13. 输出结果
        // ==========================================

        std::cout
            << "\n=================================\n";

        std::cout
            << "cuBLAS GEMM Benchmark\n";

        std::cout
            << "A: [" << M << ", " << K << "]\n";

        std::cout
            << "B: [" << K << ", " << N << "]\n";

        std::cout
            << "C: [" << M << ", " << N << "]\n";

        std::cout
            << std::fixed
            << std::setprecision(4);

        std::cout
            << "Median Time: "
            << median_ms << " ms\n";

        std::cout
            << "Min Time: "
            << min_ms << " ms\n";

        std::cout
            << "Performance: "
            << gflops << " GFLOPS\n";

        std::cout
            << "Repeats: " << repeats << "\n";

        std::cout
            << "Correctness: PASSED\n";

        std::cout
            << "=================================\n";
    }

}