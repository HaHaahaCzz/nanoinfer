#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/ops/gemm.h"

namespace nanoinfer {
	void gemm_cpu(
		const Tensor& A,
		const Tensor& B,
		Tensor& C) {
		if (A.device() == DeviceType::CPU) {
			if (A.dtype() != DType::FP32 ||
				B.dtype() != DType::FP32 ||
				C.dtype() != DType::FP32) {
				throw std::invalid_argument("gemm_cpu only supports FP32");
			}
			const std::vector<int64_t> shape_A = A.shape();
			const std::vector<int64_t> shape_B = B.shape();
			int64_t M = shape_A[0];
			int64_t N = shape_B[1];
			int64_t K = shape_A[1];
			int64_t K1 = shape_B[0];
			if (K != K1) {
				throw std::invalid_argument(
					"GEMM dimension mismatch"
				);
			}
			if (C.shape()[0] != M ||
				C.shape()[1] != N) {

				throw std::invalid_argument(
					"Output tensor shape mismatch"
				);
			}
			auto p = A.data_as<float>();
			auto q = B.data_as<float>();
			auto r = C.data_as<float>();
			for (int i = 0; i < M; i++) {
				for (int j = 0; j < N; j++) {
					float sum = 0.0f;
					for (int k = 0; k < K; k++) {
						sum += p[i * K + k] * q[k * N + j];
					}
					r[i * N + j] = sum;
				}
			}
		}
	}
}
