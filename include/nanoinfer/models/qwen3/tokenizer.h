#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nanoinfer {

    struct Qwen3Message {
        std::string role;
        std::string content;
    };

    // Text-only Qwen3 conversations ending in a user turn, ready for generation.
    std::string qwen3_chat_prompt(std::span<const Qwen3Message> messages,
                                  bool enable_thinking = true);

    class Qwen3Tokenizer {
    public:
        explicit Qwen3Tokenizer(const std::filesystem::path& directory);
        ~Qwen3Tokenizer();

        // UTF-8. Recognizes literal added tokens. No implicit BOS or EOS.
        std::vector<int32_t> encode(std::string_view text) const;
        std::string decode(std::span<const int32_t> ids, bool skip_special_tokens = false) const;

        // One token may only contain part of a UTF-8 character.
        std::string_view token_bytes(int32_t id) const;
        int32_t eos_id() const;
        bool is_stop_token(int32_t id) const;
        size_t size() const;

    private:
        struct Impl;
        std::unique_ptr<const Impl> impl_;
    };

} // namespace nanoinfer
