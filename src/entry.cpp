#include "cli/cli.h"
#include <exception>
#include <iostream>
#include <string_view>

void test_sampler();
void test_qwen3_model(bool full_size);

namespace {
    constexpr auto usage = R"(nano-vllm.cpp | Qwen3 CUDA inference
Usage:
  nano-vllm --qwen3-generate DIR "PROMPT" [options]
  nano-vllm --qwen3-text DIR "TEXT"         Show raw next-token scores
  nano-vllm --qwen3-chat DIR "PROMPT"       Show chat next-token scores
  nano-vllm --qwen3 DIR ID...              Score token IDs
  nano-vllm --qwen3-tokenizer DIR          Read tokenizer requests as JSON lines
  nano-vllm --dump-qwen3 DIR NEW_FILE ID...  Export FP32 logits
  nano-vllm [--self-test]                  Run component tests without weights
  nano-vllm --qwen3-06b-smoke              Include full-size model smoke test

DIR is an absolute or relative local model directory. No automatic downloads.
Generation uses greedy chat by default. Options:
  --raw | --thinking    --max-new-tokens N (64)    --json
  --temperature T (0)   --top-k K (0)   --top-p P (1)   --seed S (0)
)";
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    const auto mode = argc >= 2 ? utf8_argument(argv[1]) : "";
    if (mode == "--help" || mode == "-h") {
        std::cout << usage;
        return 0;
    }
    if (argc == 1 || (argc == 2 && (mode == "--self-test" || mode == "--qwen3-06b-smoke"))) {
        test_sampler();
        test_qwen3_model(mode == "--qwen3-06b-smoke");
        return 0;
    }
    if (mode == "--qwen3-generate") return run_generate(argc, argv);
    if (mode == "--qwen3-tokenizer") return run_tokenizer(argc, argv);
    if (mode == "--qwen3" || mode == "--dump-qwen3" ||
        mode == "--qwen3-text" || mode == "--qwen3-chat") {
        return run_checkpoint(argc, argv);
    }
    std::cerr << "Invalid command or arguments.\n" << usage;
    return 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
