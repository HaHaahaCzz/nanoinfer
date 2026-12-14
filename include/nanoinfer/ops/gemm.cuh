#pragma once

#include "nanoinfer/core/Tensor.h"

namespace nanoinfer {
	void launch_naive_gemm(
		const Tensor& A,
		const Tensor& B,
		Tensor& C
	);

	void launch_sharedM_gemm(
		const Tensor& A,
		const Tensor& B,
		Tensor& C
	);

	void launch_sharedM_tiling_gemm(
		const Tensor& A,
		const Tensor& B,
		Tensor& C
	);
}