#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include "nanoinfer/ops/mha.h"
#include "nanoinfer/ops/softmax.h"

#include "nanoinfer/core/cuda_check.h"
#include "nanoinfer/core/cublas_check.h"

namespace nanoinfer {


    // =====================================
    // Scale + Causal Mask
    // =====================================

    __global__ void mha_scale_mask_kernel(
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

    static void validate_mha(
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        const Tensor& output,

        int num_q_heads,
        int num_kv_heads,

        int head_dim,
        int value_head_dim,

        bool causal,
        int64_t query_start_pos
    ) {

        if (Q.device() != DeviceType::CUDA ||
            K.device() != DeviceType::CUDA ||
            V.device() != DeviceType::CUDA ||
            output.device() != DeviceType::CUDA) {

            throw std::invalid_argument(
                "MHA requires CUDA tensors"
            );
        }

        if (Q.dtype() != DType::FP32 ||
            K.dtype() != DType::FP32 ||
            V.dtype() != DType::FP32 ||
            output.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "MHA currently supports FP32"
            );
        }

        if (Q.shape().size() != 2 ||
            K.shape().size() != 2 ||
            V.shape().size() != 2 ||
            output.shape().size() != 2) {

            throw std::invalid_argument(
                "MHA requires 2D tensors"
            );
        }

        const int64_t Tq = Q.shape()[0];
        const int64_t Tk = K.shape()[0];

        if (Tq <= 0 || Tk <= 0 ||
            num_q_heads <= 0 ||
            num_kv_heads <= 0 ||
            head_dim <= 0 ||
            value_head_dim <= 0) {

            throw std::invalid_argument(
                "Invalid MHA dimensions"
            );
        }

        if (num_q_heads % num_kv_heads != 0) {

            throw std::invalid_argument(
                "Invalid GQA head configuration"
            );
        }

        if (Q.shape()[1] !=
            static_cast<int64_t>(num_q_heads) * head_dim ||

            K.shape()[1] !=
            static_cast<int64_t>(num_kv_heads) * head_dim ||

            V.shape()[1] !=
            static_cast<int64_t>(num_kv_heads) * value_head_dim ||

            output.shape()[0] != Tq ||

            output.shape()[1] !=
            static_cast<int64_t>(num_q_heads) * value_head_dim) {

            throw std::invalid_argument(
                "MHA shape mismatch"
            );
        }

        if (query_start_pos < 0 ||
            (causal && query_start_pos > Tk - Tq)) {

            throw std::invalid_argument(
                "Invalid query position"
            );
        }

        if (Tq > std::numeric_limits<int>::max() ||
            Tk > std::numeric_limits<int>::max() ||
            query_start_pos > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "MHA dimensions exceed supported range"
            );
        }

        const int64_t q_stride =
            static_cast<int64_t>(num_q_heads) * head_dim;

        const int64_t kv_stride =
            static_cast<int64_t>(num_kv_heads) * head_dim;

        const int64_t v_stride =
            static_cast<int64_t>(num_kv_heads) * value_head_dim;

        const int64_t out_stride =
            static_cast<int64_t>(num_q_heads) * value_head_dim;

        if (q_stride > std::numeric_limits<int>::max() ||
            kv_stride > std::numeric_limits<int>::max() ||
            v_stride > std::numeric_limits<int>::max() ||
            out_stride > std::numeric_limits<int>::max()) {

            throw std::invalid_argument(
                "MHA leading dimension overflow"
            );
        }

        if (!Q.is_contiguous() ||
            !K.is_contiguous() ||
            !V.is_contiguous() ||
            !output.is_contiguous()) {

            throw std::invalid_argument(
                "MHA requires contiguous tensors"
            );
        }
    }


    // =====================================
    // CUDA Multi-Head Attention
    // =====================================

    void multi_head_attention_cuda(
        CublasContext& context,

        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,

        int num_q_heads,
        int num_kv_heads,

        int head_dim,
        int value_head_dim,

        bool causal,
        int64_t query_start_pos
    ) {

        validate_mha(
            Q, K, V, output,

            num_q_heads,
            num_kv_heads,

            head_dim,
            value_head_dim,

            causal,
            query_start_pos
        );


        const int Tq =
            static_cast<int>(Q.shape()[0]);

        const int Tk =
            static_cast<int>(K.shape()[0]);


        // =================================
        // 1. GQA Configuration
        // =================================

        const int group_size =
            num_q_heads / num_kv_heads;


        // =================================
        // 2. Attention Scale
        // =================================

        const float scale =
            1.0f / std::sqrt(
                static_cast<float>(head_dim)
            );


        // =================================
        // 3. Temporary Scores
        // =================================

        Tensor scores(
            { Tq, Tk },
            DType::FP32,
            DeviceType::CUDA
        );


        const float alpha = 1.0f;
        const float beta = 0.0f;


        // =================================
        // 4. Loop over Query Heads
        // =================================

        for (int hq = 0;
            hq < num_q_heads;
            ++hq) {

            // GQA Mapping
            const int hkv =
                hq / group_size;


            // --------------------------------
            // Pointer Offsets
            // --------------------------------

            const float* q_head =
                Q.data_as<float>()
                + hq * head_dim;

            const float* k_head =
                K.data_as<float>()
                + hkv * head_dim;

            const float* v_head =
                V.data_as<float>()
                + hkv * value_head_dim;

            float* output_head =
                output.data_as<float>()
                + hq * value_head_dim;


            // =================================
            // Step 1: QK^T
            // =================================

            /*
              Q:
              [Tq, Hq * D]

              K:
              [Tk, Hkv * D]

              Scores:
              [Tq, Tk]

              Row-major -> Column-major:

              Scores^T = K_head * Q_head^T
            */

            CUBLAS_CHECK(
                cublasSgemm(
                    context.handle(),

                    CUBLAS_OP_T,
                    CUBLAS_OP_N,

                    Tk,
                    Tq,
                    head_dim,

                    &alpha,

                    k_head,
                    num_kv_heads * head_dim,

                    q_head,
                    num_q_heads * head_dim,

                    &beta,

                    scores.data_as<float>(),
                    Tk
                )
            );


            // =================================
            // Step 2: Scale + Causal Mask
            // =================================

            const size_t total =
                static_cast<size_t>(Tq) * Tk;

            constexpr int threads = 256;

            size_t blocks =
                std::min(
                    (total + threads - 1) / threads,
                    static_cast<size_t>(65535)
                );

            mha_scale_mask_kernel
                << <static_cast<unsigned int>(blocks),
                threads >> > (
                    scores.data_as<float>(),
                    total,
                    Tk,
                    scale,
                    causal,
                    static_cast<int>(query_start_pos)
                    );

            CUDA_CHECK(cudaGetLastError());


            // =================================
            // Step 3: Softmax
            // =================================

            softmax_cuda(
                scores,
                scores
            );


            // =================================
            // Step 4: Attention × V
            // =================================

            /*
              V_head:
              [Tk, Dv]

              Scores:
              [Tq, Tk]

              Output_head:
              [Tq, Dv]

              Column-major equivalent:

              Output^T = V_head^T * Scores^T
            */

            CUBLAS_CHECK(
                cublasSgemm(
                    context.handle(),

                    CUBLAS_OP_N,
                    CUBLAS_OP_N,

                    value_head_dim,
                    Tq,
                    Tk,

                    &alpha,

                    v_head,
                    num_kv_heads * value_head_dim,

                    scores.data_as<float>(),
                    Tk,

                    &beta,

                    output_head,
                    num_q_heads * value_head_dim
                )
            );
        }
    }

}