#include "nanoinfer/models/qwen3/tokenizer.h"
#include "../../loader/checked_json.h"

#ifdef _WIN32
#include <icu.h>
#else
#include <unicode/unorm2.h>
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#include <unicode/utf8.h>
#endif
#include <algorithm>
#include <array>
#include <fstream>
#include <functional>
#include <iterator>
#include <queue>
#include <unordered_map>

namespace nanoinfer {
namespace {
    using Json = nlohmann::json;
    using Regex = std::unique_ptr<URegularExpression, decltype(&uregex_close)>;

    Json read_json(const std::filesystem::path& file) {
        std::ifstream input(file, std::ios::binary);
        if (!input) {
            const auto name = file.u8string();
            throw std::runtime_error("Cannot open tokenizer file " + std::string(name.begin(), name.end()));
        }
        return detail::parse_json(std::string(std::istreambuf_iterator<char>(input), {}));
    }

    void check(UErrorCode status) {
        if (U_FAILURE(status)) throw std::runtime_error(std::string("Tokenizer ICU: ") + u_errorName(status));
    }

    int32_t length(size_t size) {
        if (size > INT32_MAX) throw std::length_error("Tokenizer input too long");
        return static_cast<int32_t>(size);
    }

    std::u16string utf16(std::string_view text) {
        std::u16string result(text.size(), 0);
        int32_t n = 0;
        UErrorCode status = U_ZERO_ERROR;
        u_strFromUTF8(result.data(), length(result.size()), &n, text.data(), length(text.size()), &status);
        check(status);
        result.resize(n);
        return result;
    }

    std::u16string normalize(std::string_view text) {
        auto input = utf16(text);
        UErrorCode status = U_ZERO_ERROR;
        const auto* nfc = unorm2_getNFCInstance(&status);
        check(status);
        const int32_t n = length(input.size());
        if (unorm2_isNormalized(nfc, input.data(), n, &status)) return input;
        check(status);
        const auto needed = unorm2_normalize(nfc, input.data(), n, nullptr, 0, &status);
        if (status != U_BUFFER_OVERFLOW_ERROR) check(status);
        status = U_ZERO_ERROR;
        std::u16string output(needed, 0);
        unorm2_normalize(nfc, input.data(), n, output.data(), needed, &status);
        check(status);
        return output;
    }

    // Invert ByteLevel's printable alphabet: non-printable bytes map to U+0100 onward.
    std::array<int, 512> byte_alphabet() {
        std::array<int, 512> table;
        table.fill(-1);
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            table[printable ? b : extra++] = b;
        }
        return table;
    }

    std::string raw_bytes(const std::string& symbol) {
        static const auto alphabet = byte_alphabet();
        std::string bytes;
        for (int32_t i = 0, n = length(symbol.size()); i < n;) {
            UChar32 c;
            U8_NEXT(symbol.data(), i, n, c);
            if (c < 0 || c >= 512 || alphabet[c] < 0) throw std::invalid_argument("Invalid ByteLevel symbol");
            bytes.push_back(static_cast<char>(alphabet[c]));
        }
        return bytes;
    }

    uint64_t pair_key(int32_t left, int32_t right) {
        return (uint64_t(left) << 32) | uint32_t(right);
    }

    struct Token {
        std::string bytes;
        bool special = false;
    };
    struct Merge {
        int32_t rank;
        int32_t result;
    };
} // namespace

struct Qwen3Tokenizer::Impl {
    std::vector<Token> tokens;
    std::array<int32_t, 256> byte_ids;
    std::vector<int32_t> added;
    std::unordered_map<uint64_t, Merge> merges;
    Regex pattern{nullptr, uregex_close};
    int32_t eos = -1;
    int32_t end_of_text = -1;

    explicit Impl(const std::filesystem::path& directory) {
        const auto root = read_json(directory / "tokenizer.json");
        const auto config = read_json(directory / "tokenizer_config.json");
        const auto& model = root.at("model");
        const auto& pre = root.at("pre_tokenizer").at("pretokenizers");
        const auto& split = pre.at(0);
        const auto& bytes = pre.at(1);
        if (model.at("type") != "BPE" || model.at("ignore_merges") != false ||
            model.at("byte_fallback") != false || !model.at("dropout").is_null() ||
            root.at("normalizer").at("type") != "NFC" || root.at("decoder").at("type") != "ByteLevel" ||
            pre.size() != 2 || split.at("type") != "Split" || split.at("behavior") != "Isolated" ||
            split.at("invert") != false || bytes.at("type") != "ByteLevel" ||
            bytes.at("use_regex") != false || bytes.at("add_prefix_space") != false) {
            throw std::invalid_argument("Unsupported Qwen3 tokenizer pipeline");
        }
        const auto regex = utf16(split.at("pattern").at("Regex").get<std::string>());
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(uregex_open(regex.data(), length(regex.size()), 0, nullptr, &status));
        check(status);

        const auto& vocab = model.at("vocab");
        const auto& extras = root.at("added_tokens");
        if (!vocab.is_object() || !extras.is_array()) throw std::invalid_argument("Invalid vocabulary");
        length(vocab.size() + extras.size());
        tokens.resize(vocab.size() + extras.size());
        byte_ids.fill(-1);
        std::unordered_map<std::string, int32_t> ids;
        ids.reserve(vocab.size());
        for (const auto& [symbol, value] : vocab.items()) {
            auto id = detail::unsigned_integer(value);
            if (id >= vocab.size() || symbol.empty() || !tokens[id].bytes.empty()) {
                throw std::invalid_argument("Invalid or duplicate BPE ID");
            }
            auto& raw = tokens[id].bytes;
            raw = raw_bytes(symbol);
            ids.emplace(symbol, static_cast<int32_t>(id));
            if (raw.size() == 1) byte_ids[uint8_t(raw[0])] = static_cast<int32_t>(id);
        }
        if (std::find(byte_ids.begin(), byte_ids.end(), -1) != byte_ids.end()) {
            throw std::invalid_argument("Incomplete byte vocabulary");
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array()) throw std::invalid_argument("Expected BPE merge pairs");
        merges.reserve(rules.size());
        for (const auto& pair : rules) {
            if (!pair.is_array() || pair.size() != 2) throw std::invalid_argument("Invalid BPE pair");
            const auto& a = pair.at(0).get_ref<const std::string&>();
            const auto& b = pair.at(1).get_ref<const std::string&>();
            Merge merge{length(merges.size()), ids.at(a + b)};
            if (!merges.emplace(pair_key(ids.at(a), ids.at(b)), merge).second) {
                throw std::invalid_argument("Duplicate BPE pair");
            }
        }
        for (const auto& item : extras) {
            auto id = detail::unsigned_integer(item.at("id"));
            auto text = item.at("content").get<std::string>();
            if (id >= tokens.size() || !tokens[id].bytes.empty() || !text.starts_with('<') ||
                item.at("normalized") != false || item.at("single_word") != false ||
                item.at("lstrip") != false || item.at("rstrip") != false ||
                !ids.emplace(text, static_cast<int32_t>(id)).second) {
                throw std::invalid_argument("Unsupported Qwen3 added token");
            }
            tokens[id] = {text, item.at("special").get<bool>()};
            added.push_back(static_cast<int32_t>(id));
            if (text == "<|im_end|>" && tokens[id].special) eos = static_cast<int32_t>(id);
            if (text == "<|endoftext|>" && tokens[id].special) end_of_text = static_cast<int32_t>(id);
        }
        if (eos < 0 || config.at("eos_token") != "<|im_end|>" || !ids.contains("<|im_start|>") ||
            !ids.contains("<think>") || !ids.contains("</think>")) {
            throw std::invalid_argument("Missing Qwen3 chat tokens or incompatible EOS");
        }
    }

    // Keep byte positions stable. A merge only changes the two adjacent candidate pairs.
    void bpe(std::string_view piece, std::vector<int32_t>& output) const {
        struct Node { int32_t id, prev, next; };
        const auto n = length(piece.size());
        std::vector<Node> nodes;
        nodes.reserve(n);
        for (int32_t i = 0; i < n; ++i) nodes.push_back({byte_ids[uint8_t(piece[i])], i - 1, i + 1});

        using Candidate = std::pair<int32_t, int32_t>; // lowest rank, then leftmost position
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        auto schedule = [&](int32_t i) {
            if (i < 0 || nodes[i].next == n) return;
            auto it = merges.find(pair_key(nodes[i].id, nodes[nodes[i].next].id));
            if (it != merges.end()) queue.emplace(it->second.rank, i);
        };
        for (int32_t i = 0; i < n; ++i) schedule(i);
        while (!queue.empty()) {
            auto [rank, i] = queue.top();
            queue.pop();
            auto& left = nodes[i];
            if (left.id < 0 || left.next == n) continue;
            auto& right = nodes[left.next];
            auto it = merges.find(pair_key(left.id, right.id));
            if (it == merges.end() || it->second.rank != rank) continue; // stale candidate
            left.id = it->second.result;
            right.id = -1;
            left.next = right.next;
            if (left.next != n) nodes[left.next].prev = i;
            schedule(left.prev);
            schedule(i);
        }
        for (int32_t i = 0; i < n; i = nodes[i].next) output.push_back(nodes[i].id);
    }

    void encode_text(std::string_view text, std::vector<int32_t>& output) const {
        if (text.empty()) return;
        const auto input = normalize(text);
        UErrorCode status = U_ZERO_ERROR;
        Regex matcher(uregex_clone(pattern.get(), &status), uregex_close);
        check(status);
        uregex_setText(matcher.get(), input.data(), length(input.size()), &status);
        int32_t offset = 0;
        std::string piece;
        while (uregex_findNext(matcher.get(), &status)) {
            const int32_t start = uregex_start(matcher.get(), 0, &status);
            const int32_t end = uregex_end(matcher.get(), 0, &status);
            check(status);
            if (start != offset || start == end) throw std::invalid_argument("Unexpected pre-tokenizer gap");
            piece.resize(3ull * (end - start));
            int32_t n = 0;
            u_strToUTF8(piece.data(), length(piece.size()), &n, input.data() + start, end - start, &status);
            check(status);
            bpe(std::string_view(piece.data(), n), output);
            offset = end;
        }
        check(status);
        if (offset != length(input.size())) throw std::invalid_argument("Incomplete pre-tokenizer coverage");
    }
};

Qwen3Tokenizer::Qwen3Tokenizer(const std::filesystem::path& directory)
    : impl_(std::make_unique<Impl>(directory)) {}
Qwen3Tokenizer::~Qwen3Tokenizer() = default;

size_t Qwen3Tokenizer::size() const { return impl_->tokens.size(); }
int32_t Qwen3Tokenizer::eos_id() const { return impl_->eos; }
bool Qwen3Tokenizer::is_stop_token(int32_t id) const {
    return id >= 0 && (id == impl_->eos || id == impl_->end_of_text);
}

std::vector<int32_t> Qwen3Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> result;
    size_t start = 0;
    // Split literal added tokens before NFC, preferring the longest match.
    for (size_t pos = text.find('<'); pos != text.npos; pos = text.find('<', pos)) {
        int32_t match = -1;
        size_t count = 0;
        for (auto id : impl_->added) {
            const auto& token = impl_->tokens[id].bytes;
            if (token.size() > count && text.substr(pos).starts_with(token)) {
                match = id;
                count = token.size();
            }
        }
        if (match < 0) {
            ++pos;
            continue;
        }
        impl_->encode_text(text.substr(start, pos - start), result);
        result.push_back(match);
        pos += count;
        start = pos;
    }
    impl_->encode_text(text.substr(start), result);
    return result;
}

std::string_view Qwen3Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= size()) throw std::out_of_range("Invalid Qwen3 token ID");
    return impl_->tokens[id].bytes;
}

std::string Qwen3Tokenizer::decode(std::span<const int32_t> ids, bool skip_special_tokens) const {
    std::string bytes;
    for (auto id : ids) {
        auto piece = token_bytes(id);
        if (!skip_special_tokens || !impl_->tokens[id].special) bytes += piece;
    }
    // Replace malformed sequences only after joining bytes across token boundaries.
    std::string result;
    for (int32_t i = 0, n = length(bytes.size()); i < n;) {
        auto begin = i;
        UChar32 c;
        U8_NEXT(bytes.data(), i, n, c);
        if (c < 0) result += "\xef\xbf\xbd";
        else result.append(bytes, begin, i - begin);
    }
    return result;
}

std::string qwen3_chat_prompt(std::span<const Qwen3Message> messages, bool enable_thinking) {
    if (messages.empty() || messages.back().role != "user") {
        throw std::invalid_argument("Expected a conversation ending with a user message");
    }
    std::string prompt;
    for (const auto& [role, content] : messages) {
        std::string_view body = content;
        if (role == "assistant") {
            // The Qwen3 template omits past reasoning before the latest user query.
            if (const auto end = body.rfind("</think>"); end != body.npos) {
                body.remove_prefix(end + 8);
                while (body.starts_with('\n')) body.remove_prefix(1);
            }
        } else if (role != "user" && role != "system") {
            throw std::invalid_argument("Unsupported Qwen3 chat role");
        }
        prompt += "<|im_start|>" + role + "\n";
        prompt += body;
        prompt += "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    if (!enable_thinking) prompt += "<think>\n\n</think>\n\n";
    return prompt;
}

} // namespace nanoinfer
