#include "nanoinfer/models/qwen3/mlp.h"

#include "nanoinfer/core/cublas_check.h"
#include "nanoinfer/ops/linear.h"
#include "nanoinfer/ops/swiglu.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace nanoinfer {

    Qwen3MLP::Qwen3MLP(Qwen3MLPConfig config, Qwen3MLPWeights weights)
        : config_(config), weights_(weights) {
        if (config.hidden_size <= 0 || config.intermediate_size <= 0) {
            throw std::invalid_argument("Qwen3 MLP dimensions must be positive");
        }
    }

    void Qwen3MLP::forward_cpu(const Tensor& input, Tensor& output) const {
        run(nullptr, input, output);
    }

    void Qwen3MLP::forward(CublasContext& context, const Tensor& input, Tensor& output) const {
        // cuBLAS projections and the existing SwiGLU kernel must run in order.
        cudaStream_t stream;
        CUBLAS_CHECK(cublasGetStream(context.handle(), &stream));
        if (stream != nullptr) {
            throw std::invalid_argument("Qwen3 MLP requires the default CUDA stream");
        }
        run(&context, input, output);
    }

    void Qwen3MLP::run(CublasContext* context, const Tensor& input, Tensor& output) const {
        const auto device = context ? DeviceType::CUDA : DeviceType::CPU;
        const auto dtype = input.dtype();
        const auto& w = weights_;
        const int hidden = config_.hidden_size;
        const int intermediate = config_.intermediate_size;

        if (dtype != DType::FP32 && !(context && dtype == DType::FP16)) {
            throw std::invalid_argument("Qwen3 MLP supports CPU FP32 and CUDA FP32/FP16");
        }
        if (input.shape().size() != 2 || input.shape()[0] <= 0 ||
            input.shape()[0] > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Invalid Qwen3 MLP input rank or token count");
        }
        const int64_t tokens = input.shape()[0];
        auto check = [&](const Tensor& x, const char* name, int64_t rows, int64_t cols) {
            if (x.shape().size() != 2 || x.shape()[0] != rows || x.shape()[1] != cols ||
                x.device() != device || x.dtype() != dtype || !x.is_contiguous() || !x.data()) {
                throw std::invalid_argument(std::string("Invalid Qwen3 MLP tensor: ") + name);
            }
        };
        check(input, "input", tokens, hidden);
        check(output, "output", tokens, hidden);
        check(w.gate_proj, "gate_proj", intermediate, hidden);
        check(w.up_proj, "up_proj", intermediate, hidden);
        check(w.down_proj, "down_proj", hidden, intermediate);
        if (&output == &w.gate_proj || &output == &w.up_proj || &output == &w.down_proj) {
            throw std::invalid_argument("Qwen3 MLP cannot overwrite projection weights");
        }

        Tensor gate({tokens, intermediate}, dtype, device);
        Tensor up({tokens, intermediate}, dtype, device);

        // SwiGLU reads each gate element once, so it can replace gate in place.
        // Both projections finish reading input before down_proj writes output.
        if (context) {
            linear_cuda(*context, input, w.gate_proj, nullptr, gate);
            linear_cuda(*context, input, w.up_proj, nullptr, up);
            swiglu_cuda(gate, up, gate);
            linear_cuda(*context, gate, w.down_proj, nullptr, output);
        } else {
            linear_cpu(input, w.gate_proj, nullptr, gate);
            linear_cpu(input, w.up_proj, nullptr, up);
            swiglu_cpu(gate, up, gate);
            linear_cpu(gate, w.down_proj, nullptr, output);
        }
    }

} // namespace nanoinfer
