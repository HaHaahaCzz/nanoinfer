#include "nanoinfer/models/qwen3/generate.h"

#include <numeric>
#include <stdexcept>

namespace nanoinfer {

    GenerationResult generate_qwen3(CublasContext& context, const Qwen3Checkpoint& checkpoint,
                                    const Qwen3Tokenizer& tokenizer, std::span<const int32_t> prompt,
                                    const GenerationOptions& options) {
        const auto& config = checkpoint.config();
        const size_t limit = config.max_position_embeddings;
        if (prompt.empty()) throw std::invalid_argument("Empty prompt");
        if (options.max_new_tokens < 0 || prompt.size() > limit ||
            size_t(options.max_new_tokens) > limit - prompt.size()) {
            throw std::invalid_argument("Invalid generation budget or context length exceeded");
        }
        if (tokenizer.size() > size_t(config.vocab_size)) {
            throw std::invalid_argument("Tokenizer exceeds LM vocabulary");
        }
        for (auto id : prompt) {
            if (id < 0 || size_t(id) >= tokenizer.size()) throw std::invalid_argument("Invalid prompt ID");
        }

        Sampler sampler(options.sampling);
        GenerationResult result;
        std::vector<int32_t> sequence(prompt.begin(), prompt.end());
        std::vector<int32_t> positions(prompt.size());
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<float> scores(config.vocab_size);
        for (int step = 0; step < options.max_new_tokens; ++step) {
            // Uncached baseline: every position sees exactly the full prefix.
            const auto n = static_cast<int64_t>(sequence.size());
            Tensor tokens({n}, DType::INT32, DeviceType::CUDA);
            Tensor pos({n}, DType::INT32, DeviceType::CUDA);
            tokens.copy_from_host(sequence.data(), tokens.nbytes());
            pos.copy_from_host(positions.data(), pos.nbytes());
            auto logits = checkpoint.model().forward(context, tokens, pos, LogitsMode::Last);
            logits.copy_to_host(scores.data(), scores.size() * sizeof(float));

            // The LM head is padded beyond the tokenizer vocabulary.
            auto id = sampler.sample(std::span(scores).first(tokenizer.size()));
            if (tokenizer.is_stop_token(id)) {
                result.stop_id = id;
                break;
            }
            sequence.push_back(id);
            positions.push_back(static_cast<int32_t>(n));
        }
        result.ids.assign(sequence.begin() + prompt.size(), sequence.end());
        result.text = tokenizer.decode(result.ids);
        return result;
    }

} // namespace nanoinfer
