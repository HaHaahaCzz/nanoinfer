#pragma once
#include "nanoinfer/core/Tensor.h"
#include "nanoinfer/core/cublas_context.h"

namespace nanoinfer {

	void gemm_cpu(
		const Tensor& A,
		const Tensor& B,
		Tensor& C
	);

    void gemm_cublas_fp32(
        CublasContext& context,
        const Tensor& A,
        const Tensor& B,
        Tensor& C,
        float alpha = 1.0f,
        float beta = 0.0f
    );

    void gemm_cublas_fp16(
        CublasContext& context,
        const Tensor& A,
        const Tensor& B,
        Tensor& C,
        float alpha = 1.0f,
        float beta = 0.0f
    );

}