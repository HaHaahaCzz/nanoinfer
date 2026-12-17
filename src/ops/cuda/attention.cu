#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include <cublas_v2.h>

#include "nanoinfer/ops/attention.h"
#include "nanoinfer/ops/softmax.h"

#include "nanoinfer/core/cuda_check.h"
#include "nanoinfer/core/cublas_check.h"

namespace nanoinfer {


    // =====================================
    // Scale + Causal Mask Kernel
    // =====================================

    __global__ void scale_mask_kernel(
        float* scores,
        size_t total,
        int Tk,
        float scale,
        bool causal,
        int query_start_pos
    ) {

        size_t idx =
            static_cast<size_t>(blockIdx.x)
            * blockDim.x
            + threadIdx.x;

        size_t stride =
            static_cast<size_t>(gridDim.x)
            * blockDim.x;

        for (; idx < total; idx += stride) {

            int qi = static_cast<int>(idx / Tk);

            int ki = static_cast<int>(idx % Tk);

            if (causal &&
                ki > query_start_pos + qi) {

                scores[idx] = -CUDART_INF_F;
            }
            else {

                scores[idx] *= scale;
            }
        }
    }


    // =====================================
    // Validation
    // =====================================

    static void validate_attention_cuda(
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        const Tensor& output,
        bool causal,
        int64_t query_start_pos
    ) {

        if (Q.device() != DeviceType::CUDA ||
            K.device() != DeviceType::CUDA ||
            V.device() != DeviceType::CUDA ||
            output.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "Attention requires CUDA tensors"
            );
        }

        if (Q.dtype() != DType::FP32 ||
            K.dtype() != DType::FP32 ||
            V.dtype() != DType::FP32 ||
            output.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "Attention currently supports FP32 only"
            );
        }

        if (Q.shape().size() != 2 ||
            K.shape().size() != 2 ||
            V.shape().size() != 2 ||
            output.shape().size() != 2) {

            throw std::invalid_argument(
                "Attention requires 2D tensors"
            );
        }

        int64_t Tq = Q.shape()[0];
        int64_t D = Q.shape()[1];

        int64_t Tk = K.shape()[0];
        int64_t Dv = V.shape()[1];

        if (Tq <= 0 || Tk <= 0 ||
            D <= 0 || Dv <= 0 ||
            K.shape()[1] != D ||
            V.shape()[0] != Tk ||
            output.shape()[0] != Tq ||
            output.shape()[1] != Dv) {

            throw std::invalid_argument(
                "Attention shape mismatch"
            );
        }

        if (Tq > std::numeric_limits<int>::max() ||
            Tk > std::numeric_limits<int>::max() ||
            D > std::numeric_limits<int>::max() ||
            Dv > std::numeric_limits<int>::max() ||
            query_start_pos > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "Attention dimensions too large"
            );
        }

        if (query_start_pos < 0 ||
            (causal && query_start_pos > Tk - Tq)) {

            throw std::invalid_argument(
                "Invalid causal query position"
            );
        }

        if (!Q.is_contiguous() ||
            !K.is_contiguous() ||
            !V.is_contiguous() ||
            !output.is_contiguous()) {

            throw std::invalid_argument(
                "Attention requires contiguous tensors"
            );
        }
    }


    // =====================================
    // CUDA Attention
    // =====================================

    void attention_cuda(
        CublasContext& context,
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,
        bool causal,
        int64_t query_start_pos
    ) {

        validate_attention_cuda(
            Q, K, V, output,
            causal,
            query_start_pos
        );

        const int Tq =
            static_cast<int>(Q.shape()[0]);

        const int Tk =
            static_cast<int>(K.shape()[0]);

        const int D =
            static_cast<int>(Q.shape()[1]);

        const int Dv =
            static_cast<int>(V.shape()[1]);


        // =================================
        // Step 1: Allocate Attention Scores
        // =================================

        Tensor scores(
            { Tq, Tk },
            DType::FP32,
            DeviceType::CUDA
        );


        // =================================
        // Step 2: QK^T
        // =================================

        const float alpha = 1.0f;
        const float beta = 0.0f;

        /*
           Q:      [Tq, D]
           K:      [Tk, D]

           Scores: [Tq, Tk]

           Row-major -> Column-major trick:

           Scores^T = K * Q^T
        */

        CUBLAS_CHECK(
            cublasSgemm(
                context.handle(),

                CUBLAS_OP_T,
                CUBLAS_OP_N,

                Tk,
                Tq,
                D,

                &alpha,

                K.data_as<float>(),
                D,

                Q.data_as<float>(),
                D,

                &beta,

                scores.data_as<float>(),
                Tk
            )
        );


        // =================================
        // Step 3: Scale + Causal Mask
        // =================================

        const float scale =
            1.0f / std::sqrt(static_cast<float>(D));

        const size_t total =
            static_cast<size_t>(Tq) * Tk;

        constexpr int threads = 256;

        size_t blocks =
            std::min(
                (total + threads - 1) / threads,
                static_cast<size_t>(65535)
            );

        scale_mask_kernel
            << <static_cast<unsigned int>(blocks), threads >> > (
                scores.data_as<float>(),
                total,
                Tk,
                scale,
                causal,
                static_cast<int>(query_start_pos)
                );

        CUDA_CHECK(cudaGetLastError());


        // =================================
        // Step 4: Softmax
        // =================================

        softmax_cuda(
            scores,
            scores
        );


        // =================================
        // Step 5: Attention × V
        // =================================

        /*
           P:      [Tq, Tk]
           V:      [Tk, Dv]

           Output: [Tq, Dv]

           Row-major -> Column-major trick:

           Output^T = V^T * P^T
        */

        CUBLAS_CHECK(
            cublasSgemm(
                context.handle(),

                CUBLAS_OP_N,
                CUBLAS_OP_N,

                Dv,
                Tq,
                Tk,

                &alpha,

                V.data_as<float>(),
                Dv,

                scores.data_as<float>(),
                Tk,

                &beta,

                output.data_as<float>(),
                Dv
            )
        );
    }

}