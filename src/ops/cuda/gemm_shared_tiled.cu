#include <cuda_runtime.h>
#include "nanoinfer/ops/gemm.cuh"
#define BLOCK_SIZE 64
#define THREAD_SIZE 32
#define TILE_SIZE 2
namespace nanoinfer {

	__global__ void sharedM_tiling_gemm(
		const float* A,
		const float* B,
		float* C,
		int64_t M,
		int64_t N,
		int64_t K) {
		__shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
		__shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

		float acc[TILE_SIZE][TILE_SIZE] = { { 0.0f, 0.0f },
											{ 0.0f, 0.0f } };

		for (int k = 0; k < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; k++) {
			int idx = threadIdx.y * THREAD_SIZE + threadIdx.x;
			for (int i = idx; i < BLOCK_SIZE * BLOCK_SIZE; i += THREAD_SIZE * THREAD_SIZE) {
				int ABs_r = i / BLOCK_SIZE;
				int ABs_c = i % BLOCK_SIZE;

				int A_r = blockIdx.y * BLOCK_SIZE + ABs_r;
				int A_c = k * BLOCK_SIZE + ABs_c;

				int B_r = k * BLOCK_SIZE + ABs_r;
				int B_c = blockIdx.x * BLOCK_SIZE + ABs_c;

				if (A_r < M && A_c < K) {
					As[ABs_r][ABs_c] = A[A_r * K + A_c];
				}
				else {
					As[ABs_r][ABs_c] = 0.0f;
				}

				if (B_r < K && B_c < N) {
					Bs[ABs_r][ABs_c] = B[B_r * N + B_c];
				}
				else {
					Bs[ABs_r][ABs_c] = 0.0f;
				}
			}

			__syncthreads();

			for (int i = 0; i < BLOCK_SIZE; i++) {

				float a0 = As[threadIdx.y * TILE_SIZE][i];
				float a1 = As[threadIdx.y * TILE_SIZE + 1][i];
				float b0 = Bs[i][threadIdx.x * TILE_SIZE];
				float b1 = Bs[i][threadIdx.x * TILE_SIZE + 1];

				acc[0][0] += a0 * b0;
				acc[0][1] += a0 * b1;
				acc[1][0] += a1 * b0;
				acc[1][1] += a1 * b1;
			}
			__syncthreads();
		}

		int r = blockIdx.y * BLOCK_SIZE + threadIdx.y * TILE_SIZE;
		int c = blockIdx.x * BLOCK_SIZE + threadIdx.x * TILE_SIZE;
		for (int i = 0; i < TILE_SIZE; i++) {
			for (int j = 0; j < TILE_SIZE; j++) {
				if (r + i < M && c + j < N) {
					C[(r + i) * N + c + j] = acc[i][j];
				}
			}
		}
	}

	void launch_sharedM_tiling_gemm(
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
		dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
			(M + BLOCK_SIZE - 1) / BLOCK_SIZE);
		sharedM_tiling_gemm << <blocks, threads >> > (A1, B1, C1, M, N, K);
	}
}