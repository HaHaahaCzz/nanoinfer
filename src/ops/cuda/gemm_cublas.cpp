#include "nanoinfer/ops/gemm.h"
#include "nanoinfer/core/cublas_check.h"

#include <stdexcept>
#include <limits>

namespace nanoinfer {

    namespace {

        struct GemmShape {
            int M;
            int N;
            int K;
        };

        int checked_int(int64_t value) {

            if (value <= 0 ||
                value > std::numeric_limits<int>::max()) {

                throw std::invalid_argument(
                    "Invalid GEMM dimension"
                );
            }

            return static_cast<int>(value);
        }

        GemmShape validate_gemm(
            const Tensor& A,
            const Tensor& B,
            const Tensor& C,
            DType expected_dtype
        ) {

            if (A.device() != DeviceType::CUDA ||
                B.device() != DeviceType::CUDA ||
                C.device() != DeviceType::CUDA) {

                throw std::invalid_argument(
                    "cuBLAS requires CUDA tensors"
                );
            }

            if (A.dtype() != expected_dtype ||
                B.dtype() != expected_dtype ||
                C.dtype() != expected_dtype) {

                throw std::invalid_argument(
                    "GEMM dtype mismatch"
                );
            }

            if (A.shape().size() != 2 ||
                B.shape().size() != 2 ||
                C.shape().size() != 2) {

                throw std::invalid_argument(
                    "GEMM requires 2D tensors"
                );
            }

            if (!A.is_contiguous() ||
                !B.is_contiguous() ||
                !C.is_contiguous()) {

                throw std::invalid_argument(
                    "GEMM requires contiguous tensors"
                );
            }

            int64_t M = A.shape()[0];
            int64_t K = A.shape()[1];

            int64_t K2 = B.shape()[0];
            int64_t N = B.shape()[1];

            if (K != K2 ||
                C.shape()[0] != M ||
                C.shape()[1] != N) {

                throw std::invalid_argument(
                    "GEMM shape mismatch"
                );
            }

            return {
                checked_int(M),
                checked_int(N),
                checked_int(K)
            };
        }

    }

    // FP32 GEMM
    void gemm_cublas_fp32(
        CublasContext& context,
        const Tensor& A,
        const Tensor& B,
        Tensor& C,
        float alpha,
        float beta
    ) {

        GemmShape shape = validate_gemm(
            A, B, C, DType::FP32
        );

        const int M = shape.M;
        const int N = shape.N;
        const int K = shape.K;

        const float* a = A.data_as<float>();
        const float* b = B.data_as<float>();

        float* c = C.data_as<float>();

        /*
            Row-major:

            C[M,N] = A[M,K] * B[K,N]

            cuBLAS Column-major:

            C^T[N,M] = B^T[N,K] * A^T[K,M]
        */

        CUBLAS_CHECK(
            cublasSgemm(
                context.handle(),

                CUBLAS_OP_N,
                CUBLAS_OP_N,

                N,
                M,
                K,

                &alpha,

                b,
                N,

                a,
                K,

                &beta,

                c,
                N
            )
        );
    }

}