# V0.9 · 用 Qwen3 生成文本

本文命令使用 Visual Studio 和 PowerShell。Linux 和 Windows 的 CMake 构建及运行命令见 [README](../README.md)。

在 Visual Studio 中构建 Release x64。沿用 [V0.8 模型目录](qwen3-tokenizer.md)，需要 config.json、model.safetensors、tokenizer.json 和 tokenizer_config.json。运行时使用 CUDA、cuBLAS 和 ICU，无需 Python。

## 直接运行

```powershell
$exe = '.\build\x64\Release\nano-vllm.exe'
$model = Join-Path $HOME '.cache\nanoinfer\Qwen3-0.6B'

& $exe --qwen3-generate $model '中国的首都是哪里？'
& $exe --qwen3-generate $model 'The capital of France is' --raw --max-new-tokens 6 --json
& $exe --qwen3-generate $model 'Once upon a time' --raw --max-new-tokens 8 --temperature 0.8 --top-k 20 --top-p 0.9 --seed 42
```

第一条使用单轮对话模板，Qwen3-0.6B 的实测输出为“中国的首都是北京。”。第二条从原文续写，JSON 中的 text 只包含新生成的文本。第三条以固定种子随机采样。旧的 `--qwen3-text` 和 `--qwen3-chat` 仍用于查看单次前向的 Top-5。

| 参数 | 默认 | 行为 |
|---|---|---|
| `--raw` | 关闭 | 直接补全文本，不套对话模板 |
| `--thinking` | 关闭 | 为对话启用思考模式，不能和 raw 同用，思考内容也占生成预算 |
| `--max-new-tokens` | 64 | 最多采样多少步，0 返回空文本 |
| `--temperature` | 0 | 0 为贪心，正数启用随机采样 |
| `--top-k` | 0 | 仅保留分数最高的 K 个候选，0 表示不限 |
| `--top-p` | 1 | 取累计概率至少达到 P 的最短降序前缀，范围为 (0, 1] |
| `--seed` | 0 | 每次请求使用的非负整数种子 |
| `--json` | 关闭 | 打印 input_ids、ids、text、finish_reason 和 stop_id |

采样参数由调用方传入，不自动套用 generation_config.json 的随机采样默认值。温度为 0 时 Top-K、Top-P 和种子不影响输出。温度为正数时先保留 Top-K，再按温度缩放计算概率，对保留的候选应用 Top-P，最后按权重抽取。相同分数优先选择 ID 较小的候选。固定种子用于在本实现和相同推理条件下复现结果，随机序列不保证与 PyTorch 一致。

## 在 C++ 中复用权重

```cpp
#include "nanoinfer/models/qwen3/generate.h"

using namespace nanoinfer;
CublasContext context;
Qwen3Checkpoint checkpoint(directory, DeviceType::CUDA);
Qwen3Tokenizer tokenizer(directory);

// Keep the objects above alive across requests.
std::vector<Qwen3Message> messages{{"user", "What is the capital of France?"}};
auto ids = tokenizer.encode(qwen3_chat_prompt(messages, false));
GenerationOptions options;
options.max_new_tokens = 32;
auto answer = generate_qwen3(context, checkpoint, tokenizer, ids, options);
```

模型接收包含全部历史的 ID 和从零递增的位置。每一步只投影最后一行，得到 FP32 logits，再复制到 CPU 上采样。Qwen3-0.6B 输出 151936 个分数，但只有 151669 个有效 ID。采样只看有效范围。

生成遇到 `<|im_end|>` 或 `<|endoftext|>` 时，finish_reason 为 eos，stop_id 保存该 ID。两个标记都不会出现在输出 ids 或 text 里。预算耗尽时 finish_reason 为 length，stop_id 为空。所有新增 ID 一起解码，避免丢失跨 token 的 UTF-8 字符。如果长度上限正好截断一个字符，末尾可能出现替换字符。

输入长度加预算不能超过模型配置的 max_position_embeddings。当前版本按单序列执行，每步重新计算已有前缀，注意力显存开销随序列长度平方增长。配置上限并不代表当前 GPU 可用的实际长度，建议先用短输入测试。KV Cache 版本将以此实现作为逐步对照基准。

## 验证

```powershell
& $exe
python -B tests/test_checkpoint_files.py $exe
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
python -B tests/verify_qwen3_generate.py $exe $model
```

默认组件测试包含采样分布、边界、非法值和随机种子复现。Python 验证需要 NumPy、PyTorch、支持 Qwen3 的 Transformers、safetensors 和 Jinja2。它把生成序列拼回输入，利用因果掩码在一次 CPU FP32 前向中核对每个位置的贪心选择，覆盖中文对话的 EOS 和英文续写的长度限制。额外测试检查随机采样重放、零预算、非法参数、词表补齐和首步停止。
