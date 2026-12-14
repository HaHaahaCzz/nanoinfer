
#include <cuda_runtime.h>
#include "nanoinfer/ops/gemm.cuh"
#define THREAD_SIZE 32
namespace nanoinfer {

	__global__ void sharedM_gemm(
		const float* A,
		const float* B,
		float* C,
		int64_t M,
		int64_t N,
		int64_t K) {
		__shared__ float As[THREAD_SIZE][THREAD_SIZE];
		__shared__ float Bs[THREAD_SIZE][THREAD_SIZE];
		int r = blockIdx.y * blockDim.y + threadIdx.y;
		int c = blockIdx.x * blockDim.x + threadIdx.x;

		float acc = 0.0f;
		for (int k = 0; k < (K + THREAD_SIZE - 1) / THREAD_SIZE; k++) {
			int A_r = r;
			int A_c = k * THREAD_SIZE + threadIdx.x;

			int B_r = k * THREAD_SIZE + threadIdx.y;
			int B_c = c;

			if (A_r < M && A_c < K) {
				As[threadIdx.y][threadIdx.x] = A[A_r * K + A_c];
			}
			else {
				As[threadIdx.y][threadIdx.x] = 0.0f;
			}

			if (B_r < K && B_c < N) {
				Bs[threadIdx.y][threadIdx.x] = B[B_r * N + B_c];
			}
			else {
				Bs[threadIdx.y][threadIdx.x] = 0.0f;
			}
			__syncthreads();

			for (int i = 0; i < THREAD_SIZE; i++) {
				acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
			}

			__syncthreads();
		}

		if (r < M && c < N) {
			C[r * N + c] = acc;
		}
	}

	void launch_sharedM_gemm(
		const Tensor& A,
		const Tensor& B,
		Tensor& C
	) {
		if (A.device() != DeviceType::CUDA)return;
		if (A.dtype() != DType::FP32 ||
			B.dtype() != DType::FP32 ||
			C.dtype() != DType::FP32
			) {
			throw std::invalid_argument("Invalid data type");
		}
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
		dim3 threads(THREAD_SIZE, THREAD_SIZE);
		dim3 blocks((N+ THREAD_SIZE -1)/ THREAD_SIZE,
					(M+ THREAD_SIZE -1)/ THREAD_SIZE);
		sharedM_gemm << <blocks, threads >> > (A1, B1, C1, M, N, K);
	}
}