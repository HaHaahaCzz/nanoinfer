#pragma once

#include "nanoinfer/generation/sampler.h"
#include "nanoinfer/models/qwen3/tokenizer.h"
#include "nanoinfer/models/qwen3/weight_loader.h"

#include <optional>

namespace nanoinfer {

    struct GenerationOptions {
        int max_new_tokens = 64;
        SamplingParams sampling;
    };

    struct GenerationResult {
        std::vector<int32_t> ids; // New tokens only, without the stop token.
        std::string text;
        std::optional<int32_t> stop_id; // Empty when the token budget ran out.
    };

    // Single CUDA sequence. Reuse the checkpoint and tokenizer across calls.
    GenerationResult generate_qwen3(CublasContext& context, const Qwen3Checkpoint& checkpoint,
                                    const Qwen3Tokenizer& tokenizer, std::span<const int32_t> prompt,
                                    const GenerationOptions& options = {});

} // namespace nanoinfer
