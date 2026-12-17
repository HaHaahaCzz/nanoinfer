#include "nanoinfer/ops/mha.h"

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace nanoinfer {

    void multi_head_attention_cpu(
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

        // =================================
        // 1. Device Check
        // =================================

        if (Q.device() != DeviceType::CPU ||
            K.device() != DeviceType::CPU ||
            V.device() != DeviceType::CPU ||
            output.device() != DeviceType::CPU) {

            throw std::invalid_argument(
                "CPU Attention requires CPU tensors"
            );
        }


        // =================================
        // 2. DType Check
        // =================================

        if (Q.dtype() != DType::FP32 ||
            K.dtype() != DType::FP32 ||
            V.dtype() != DType::FP32 ||
            output.dtype() != DType::FP32) {

            throw std::invalid_argument(
                "CPU Attention only supports FP32"
            );
        }


        // =================================
        // 3. Shape Check
        // =================================

        if (Q.shape().size() != 2 ||
            K.shape().size() != 2 ||
            V.shape().size() != 2 ||
            output.shape().size() != 2) {

            throw std::invalid_argument(
                "Attention requires 2D tensors"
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
                "Invalid Attention dimensions"
            );
        }

        if (num_q_heads % num_kv_heads != 0) {

            throw std::invalid_argument(
                "Query heads must be divisible by KV heads"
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
                "Attention shape mismatch"
            );
        }

        if (query_start_pos < 0 ||
            (causal && query_start_pos > Tk - Tq)) {

            throw std::invalid_argument(
                "Invalid query position"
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


        // =================================
        // 4. Get Pointers
        // =================================

        const float* q = Q.data_as<float>();
        const float* k = K.data_as<float>();
        const float* v = V.data_as<float>();

        float* out = output.data_as<float>();


        // =================================
        // 5. Parameters
        // =================================

        const int group_size =
            num_q_heads / num_kv_heads;

        const float scale =
            1.0f / std::sqrt(
                static_cast<float>(head_dim)
            );

        std::vector<float> scores(
            static_cast<size_t>(Tk)
        );


        // =================================
        // 6. Multi-Head Attention
        // =================================

        for (int hq = 0;
            hq < num_q_heads;
            ++hq) {

            // GQA Mapping
            const int hkv =
                hq / group_size;


            // --------------------------------
            // Query Head Pointer
            // --------------------------------

            for (int64_t qi = 0;
                qi < Tq;
                ++qi) {

                const float* q_row =
                    q +
                    qi * num_q_heads * head_dim +
                    hq * head_dim;


                // --------------------------------
                // Step 1: QK^T
                // --------------------------------

                float max_score =
                    -std::numeric_limits<float>::infinity();

                for (int64_t ki = 0;
                    ki < Tk;
                    ++ki) {

                    if (causal &&
                        ki > query_start_pos + qi) {

                        scores[ki] =
                            -std::numeric_limits<float>::infinity();

                        continue;
                    }

                    const float* k_row =
                        k +
                        ki * num_kv_heads * head_dim +
                        hkv * head_dim;

                    float score = 0.0f;

                    for (int d = 0;
                        d < head_dim;
                        ++d) {

                        score +=
                            q_row[d] * k_row[d];
                    }

                    score *= scale;

                    scores[ki] = score;

                    max_score = std::max(
                        max_score,
                        score
                    );
                }


                // --------------------------------
                // Step 2: Softmax
                // --------------------------------

                float sum = 0.0f;

                for (int64_t ki = 0;
                    ki < Tk;
                    ++ki) {

                    scores[ki] =
                        std::exp(
                            scores[ki] - max_score
                        );

                    sum += scores[ki];
                }

                for (int64_t ki = 0;
                    ki < Tk;
                    ++ki) {

                    scores[ki] /= sum;
                }


                // --------------------------------
                // Step 3: Attention × V
                // --------------------------------

                float* out_row =
                    out +
                    qi * num_q_heads * value_head_dim +
                    hq * value_head_dim;

                for (int dv = 0;
                    dv < value_head_dim;
                    ++dv) {

                    float result = 0.0f;

                    for (int64_t ki = 0;
                        ki < Tk;
                        ++ki) {

                        const float* v_row =
                            v +
                            ki * num_kv_heads * value_head_dim +
                            hkv * value_head_dim;

                        result +=
                            scores[ki] * v_row[dv];
                    }

                    out_row[dv] = result;
                }
            }
        }
    }

}