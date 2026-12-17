# V0.8 · 从 UTF-8 文本到 Qwen3 下一 token 的候选

本文命令使用 Visual Studio 和 PowerShell。Linux 和 Windows 的 CMake 构建及运行命令见 [README](../README.md)。

在 Visual Studio 中构建 Release x64，继续使用 [V0.7 的模型目录](qwen3-checkpoint.md)。把同一版本的 [tokenizer.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json) 和 [tokenizer_config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) 放到 config.json 旁边。前者已经包含词表和合并规则。Windows 工程链接 Windows SDK 的 icu.lib，测试环境使用 SDK 10.0.26100.0。运行 C++ 程序无需 Python。

```powershell
$exe = '.\build\x64\Release\nano-vllm.exe'
$model = Join-Path $HOME '.cache\nanoinfer\Qwen3-0.6B'
& $exe --qwen3-text $model 'The capital of France is'
& $exe --qwen3-chat $model '中国的首都是哪里？'
& $exe --qwen3 $model 785 6722 315 9625 374
```

第一条原样编码，输入 ID 应与第三条一致，首选为 12095，文本是带前导空格的 ` Paris`。第二条将输入包装为单条 user 消息，关闭思考模式，补上 assistant 起始提示。三条都只执行一次前向传播，打印下一 token 的前五个候选和原始 logits。一个 token 可能只有部分 UTF-8 字节，单独显示时会出现替换字符。

## 在 C++ 中使用

```cpp
#include "nanoinfer/models/qwen3/tokenizer.h"

using namespace nanoinfer;

Qwen3Tokenizer tokenizer(directory);
std::vector<Qwen3Message> messages{
    {"system", "Answer briefly."},
    {"user", "What is the capital of France?"}
};
auto prompt = qwen3_chat_prompt(messages, false);
auto ids = tokenizer.encode(prompt);
auto text = tokenizer.decode(ids);
auto eos = tokenizer.eos_id();
```

- 在请求循环外创建并复用分词器。编码先识别附加 token，再对普通文本做 NFC 规范化，用分词文件中的 Unicode 正则切分片段。每个片段按 UTF-8 字节初始化，优先合并排名最靠前的相邻组合。原始输入不会自动附加 BOS 或 EOS。
- `decode(ids, true)` 跳过标为 special 的 token。Qwen3-0.6B 将 `<think>` 和 `</think>` 标为普通附加 token，因此仍会保留。解码应先拼接字节。需要单个 token 的原始字节时使用 `token_bytes(id)`，返回的视图依赖分词器的生命周期。
- 此版本实现上述 Qwen3 纯文本模板的生成提示，支持 system、user、assistant 历史，要求以 user 结尾。历史 assistant 内容中 `</think>` 及之前的部分会被去掉。默认开启思考，传 false 会追加空思考块。模板由 C++ 显式实现，未执行 Jinja，不支持工具调用和多模态。输入内的标记会被识别，向外部用户开放前需要定义保留标记的处理策略。
- 本模型分词器有 151669 个有效 ID，EOS 为 151645。LM Head 输出维度为 151936，尾部没有对应词条。后续采样应限制到有效 ID。无效 ID 会导致解码报错。

## 验证

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
python -B tests/verify_qwen3_tokenizer.py $exe $model --cuda
```

测试需要支持 Qwen3 的 Transformers、tokenizers 和 Jinja2。去掉 `--cuda` 可只做分词测试，使用 `--qwen3-tokenizer DIR` 通过标准输入逐行传递 JSON。测试比较文本编码、两种解码模式、对话模板和 EOS，并覆盖非法请求。加上 `--cuda` 后会额外加载真实权重，分别核对英文原文和中文对话从文本输入、从参考 ID 输入得到的 Top-5 排序及打印分数，并用 Transformers 解码核对候选文本。
