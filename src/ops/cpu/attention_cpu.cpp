#include "nanoinfer/ops/attention.h"

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace nanoinfer {

    void attention_cpu(
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V,
        Tensor& output,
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
                "attention_cpu requires CPU tensors"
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
                "attention_cpu only supports FP32"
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


        // =================================
        // 4. Get Pointers
        // =================================

        const float* q = Q.data_as<float>();

        const float* k = K.data_as<float>();

        const float* v = V.data_as<float>();

        float* out = output.data_as<float>();


        // =================================
        // 5. Attention Scale
        // =================================

        const float scale =
            1.0f / std::sqrt(static_cast<float>(D));


        // =================================
        // 6. Temporary Attention Scores
        // =================================

        std::vector<float> scores(
            static_cast<size_t>(Tk)
        );


        // =================================
        // 7. Attention Computation
        // =================================

        for (int64_t qi = 0; qi < Tq; ++qi) {

            const float* q_row =
                q + qi * D;

            // -----------------------------
            // Step 1: QK^T
            // -----------------------------

            float max_score =
                -std::numeric_limits<float>::infinity();

            for (int64_t ki = 0; ki < Tk; ++ki) {

                // Causal Mask
                if (causal &&
                    ki > query_start_pos + qi) {

                    scores[ki] =
                        -std::numeric_limits<float>::infinity();

                    continue;
                }

                const float* k_row =
                    k + ki * D;

                float score = 0.0f;

                for (int64_t d = 0; d < D; ++d) {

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


            // -----------------------------
            // Step 2: Softmax
            // -----------------------------

            float sum = 0.0f;

            for (int64_t ki = 0; ki < Tk; ++ki) {

                scores[ki] =
                    std::exp(scores[ki] - max_score);

                sum += scores[ki];
            }

            for (int64_t ki = 0; ki < Tk; ++ki) {

                scores[ki] /= sum;
            }


            // -----------------------------
            // Step 3: Attention × V
            // -----------------------------

            float* out_row =
                out + qi * Dv;

            for (int64_t d = 0; d < Dv; ++d) {

                float value = 0.0f;

                for (int64_t ki = 0; ki < Tk; ++ki) {

                    value +=
                        scores[ki] *
                        v[ki * Dv + d];
                }

                out_row[d] = value;
            }
        }
    }

}