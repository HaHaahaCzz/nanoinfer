#ifdef _WIN32
#define NOMINMAX
#include <Windows.h>
#endif
#include "cli.h"
#include "nanoinfer/models/qwen3/weight_loader.h"
#include "nanoinfer/models/qwen3/tokenizer.h"
#include "nanoinfer/models/qwen3/generate.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string_view>

using namespace nanoinfer;

#ifdef _WIN32
std::string utf8_argument(std::wstring_view value) {
    if (value.empty()) return {};
    const int n = static_cast<int>(value.size());
    const auto size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), n,
                                          nullptr, 0, nullptr, nullptr);
    if (!size) throw std::invalid_argument("Invalid UTF-16 argument");
    std::string text(size, 0);
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), n,
                             text.data(), size, nullptr, nullptr)) {
        throw std::runtime_error("Could not convert argument to UTF-8");
    }
    return text;
}

namespace {
    // Pipes get UTF-8. Write directly to a Windows console without changing its code page.
    void print_piece(const std::string& piece) {
        auto handle = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode;
        if (!GetConsoleMode(handle, &mode)) {
            std::cout << piece;
            return;
        }
        std::wstring wide(piece.size(), 0);
        const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, piece.data(),
                                          int(piece.size()), wide.data(), int(wide.size()));
        std::cout.flush();
        DWORD written;
        if (!n || !WriteConsoleW(handle, wide.data(), n, &written, nullptr)) {
            throw std::runtime_error("Could not print token");
        }
    }
}

#else
std::string utf8_argument(std::string_view value) { return std::string(value); }

namespace {
    void print_piece(const std::string& piece) { std::cout << piece; }
}
#endif

int run_generate(int argc, ArgChar** argv) {
    if (argc < 4) throw std::invalid_argument("Expected --qwen3-generate DIR PROMPT [options]");
    GenerationOptions options;
    bool raw = false, json = false, thinking = false;
    for (int i = 4; i < argc; ++i) {
        const auto flag = utf8_argument(argv[i]);
        auto number = [&](auto& value) {
            if (++i == argc) throw std::invalid_argument("Missing value for " + flag);
            const auto arg = utf8_argument(argv[i]);
            const auto last = arg.data() + arg.size();
            const auto [end, error] = std::from_chars(arg.data(), last, value);
            if (error != std::errc() || end != last) throw std::invalid_argument("Invalid value for " + flag);
        };
        if (flag == "--raw") raw = true;
        else if (flag == "--json") json = true;
        else if (flag == "--thinking") thinking = true;
        else if (flag == "--max-new-tokens") number(options.max_new_tokens);
        else if (flag == "--temperature") number(options.sampling.temperature);
        else if (flag == "--top-k") number(options.sampling.top_k);
        else if (flag == "--top-p") number(options.sampling.top_p);
        else if (flag == "--seed") number(options.sampling.seed);
        else throw std::invalid_argument("Unknown generation option " + flag);
    }
    options.sampling.validate();
    if (options.max_new_tokens < 0) throw std::invalid_argument("Negative max_new_tokens");
    if (thinking && raw) throw std::invalid_argument("--thinking requires chat mode");

    const std::filesystem::path directory(argv[2]);
    Qwen3Tokenizer tokenizer(directory);
    auto prompt = utf8_argument(argv[3]);
    if (!raw) {
        const std::array messages{Qwen3Message{"user", prompt}};
        prompt = qwen3_chat_prompt(messages, thinking);
    }
    const auto ids = tokenizer.encode(prompt);
    CublasContext context;
    Qwen3Checkpoint checkpoint(directory, DeviceType::CUDA);
    const auto result = generate_qwen3(context, checkpoint, tokenizer, ids, options);
    if (json) {
        using Json = nlohmann::json;
        Json output = {{"input_ids", ids}, {"ids", result.ids}, {"text", result.text},
                       {"finish_reason", result.stop_id ? "eos" : "length"},
                       {"stop_id", result.stop_id ? Json(*result.stop_id) : Json(nullptr)}};
        std::cout << output.dump(-1, ' ', true) << "\n";
    } else {
        print_piece(result.text + "\n");
    }
    return 0;
}

// --qwen3 DIR ID... prints the final top five. --dump-qwen3 DIR NEW_FILE ID...
// additionally exports all FP32 logits for the offline Transformers comparison.
int run_checkpoint(int argc, ArgChar** argv) {
    const auto mode = utf8_argument(argv[1]);
    const bool dump = mode == "--dump-qwen3";
    const bool chat = mode == "--qwen3-chat";
    const bool text = chat || mode == "--qwen3-text";
    const int start = dump ? 4 : 3;
    if (text && argc != 4) throw std::invalid_argument("Expected a checkpoint directory and one quoted prompt");
    if (argc <= start) throw std::invalid_argument("Expected a checkpoint directory and token IDs");
    const auto directory = std::filesystem::path(argv[2]);
    const auto config = load_qwen3_config(directory / "config.json");
    std::vector<int32_t> ids;
    std::unique_ptr<Qwen3Tokenizer> tokenizer;
    if (text) {
        tokenizer = std::make_unique<Qwen3Tokenizer>(directory);
        std::string prompt = utf8_argument(argv[3]);
        if (chat) {
            const std::array messages{Qwen3Message{"user", prompt}};
            prompt = qwen3_chat_prompt(messages, false);
        }
        ids = tokenizer->encode(prompt);
        if (ids.empty()) throw std::invalid_argument("Empty prompt");
        if (tokenizer->size() > size_t(config.vocab_size)) throw std::invalid_argument("Tokenizer exceeds LM vocabulary");
        std::cout << "input_ids=" << nlohmann::json(ids).dump() << "\n";
    }
    for (int i = start; !text && i < argc; ++i) {
        const auto arg = utf8_argument(argv[i]);
        int32_t id;
        auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), id);
        if (error != std::errc() || end != arg.data() + arg.size() || id < 0 || id >= config.vocab_size) {
            throw std::invalid_argument("Invalid token ID: " + arg);
        }
        ids.push_back(id);
    }
    const int64_t t = static_cast<int64_t>(ids.size());
    std::vector<int32_t> positions(ids.size());
    std::iota(positions.begin(), positions.end(), 0);
    CublasContext context;
    Qwen3Checkpoint checkpoint(directory, DeviceType::CUDA);
    Tensor tokens({t}, DType::INT32, DeviceType::CUDA);
    Tensor pos({t}, DType::INT32, DeviceType::CUDA);
    tokens.copy_from_host(ids.data(), tokens.nbytes());
    pos.copy_from_host(positions.data(), pos.nbytes());

    const auto& lm = checkpoint.model();
    auto last = lm.forward(context, tokens, pos);
    std::vector<float> scores(last.numel());
    last.copy_to_host(scores.data(), last.nbytes());
    if (!std::all_of(scores.begin(), scores.end(), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("Non-finite logits");
    }
    std::vector<int> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    const auto k = std::min<size_t>(5, order.size());
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int i, int j) { return scores[i] > scores[j]; });
    std::cout << "Qwen3 layers=" << config.num_hidden_layers << " weights=" << checkpoint.weight_count()
              << " tokens=" << t << " vocab=" << scores.size() << " next=" << order.front() << "\n";
    for (size_t i = 0; i < k; ++i) {
        const auto id = order[i];
        std::cout << id << " " << scores[id];
        if (tokenizer && size_t(id) < tokenizer->size()) {
            const auto piece = tokenizer->decode(std::span(&id, 1));
            print_piece(" " + nlohmann::json(piece).dump());
        }
        std::cout << "\n";
    }

    if (dump) {
        const std::filesystem::path path(argv[3]);
        if (std::filesystem::exists(path)) throw std::invalid_argument("Logits output already exists");
        auto all = lm.forward(context, tokens, pos, LogitsMode::All);
        std::vector<float> data(all.numel());
        all.copy_to_host(data.data(), all.nbytes());
        std::ofstream out(path, std::ios::binary);
        // The last row in the file is the separate Last projection.
        out.write(reinterpret_cast<const char*>(data.data()), all.nbytes());
        out.write(reinterpret_cast<const char*>(scores.data()), last.nbytes());
        out.close();
        if (!out) throw std::runtime_error("Could not write logits");
    }
    return 0;
}
