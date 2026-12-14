#include <cuda_runtime.h>
#include "nanoinfer/ops/gemm.cuh"
namespace nanoinfer {
	__global__ void naive_gemm(
		const float* A,
		const float* B,
		float* C,
		int64_t M,
		int64_t N,
		int64_t K
	) {
		int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= M * N)return;
		int64_t r = idx / N;
		int64_t c = idx % N;
		float sum = 0;
		for (int64_t k = 0; k < K; k++) {
			sum += A[r * K + k] * B[k * N + c];
		}
		C[r * N + c] = sum;
	}

	void launch_naive_gemm(
		const Tensor& A,
		const Tensor& B,
		Tensor& C) {
		if (A.device() != DeviceType::CUDA)return;
		if (A.dtype() != DType::FP32 ||
			B.dtype() != DType::FP32 ||
			C.dtype() != DType::FP32
			) {
			throw std::invalid_argument("Invalid data type");
		}
		size_t nums = C.numel();
		int64_t M = A.shape()[0];
		int64_t K = A.shape()[1];
		int64_t K1 = B.shape()[0];
		int64_t N = B.shape()[1];
		if (K != K1) {
			throw std::invalid_argument("Invalid Shape");
		}
		const float* A1 = A.data_as<float>();
		const float* B1 = B.data_as<float>();
		float* C1 = C.data_as<float>();
		int threads = 256;
		int blocks = (nums + 255) / 256;
		naive_gemm << <blocks, threads >> > (A1, B1, C1, M, N, K);

	}
}