# V0.7 · 用真实 Qwen3 权重验证前向传播

打开仓库根目录的 nano-vllm.slnx，构建 Release x64。在项目目录打开 PowerShell，将 `$exe` 指向生成的程序。验证命令不依赖当前工作目录之外的模型源码。

```powershell
$exe = '.\build\x64\Release\nano-vllm.exe'
$model = Join-Path $HOME '.cache\nanoinfer\Qwen3-0.6B'
& $exe --qwen3 $model 785 6722 315 9625 374
```

上述 ID 对应原始文本 `The capital of France is`。程序从零开始生成位置，打印最后一个位置的 Top-5 Token ID 和原始 Logits。预期首选为 `12095`，解码为带前导空格的 ` Paris`。输入没有对话模板，程序不会自动分词或循环生成。

## 权重和配置

- 目录包含来自同一版本的 [config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) 和 [model.safetensors](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/model.safetensors)。本次验证的权重 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。
- 支持单文件、标准 RoPE、无偏置的稠密 Qwen3。暂不支持分片、量化、MoE 和滑动窗口。文件中的 BF16、F16、F32 均转换到 FP32。0.6B 的常驻权重约占 2.22 GiB，运行时还要给中间张量和 CUDA 库留空间。
- 如果启用权重共享，允许省略 `lm_head.weight`。显式保存时会比较两份权重的类型、形状和原始字节，只有一致才复用。未共享时必须包含独立 LM Head。
- JSON 依赖为 `third_party/nlohmann` 中的 nlohmann/json 3.12.0 头文件，来自 PyPI 的 nlohmann_json 3.12.0 包。运行 C++ 程序无需 Python。

## 在代码中使用

```cpp
#include "nanoinfer/models/qwen3/weight_loader.h"

using namespace nanoinfer;

// directory 指向模型目录。ids 和 positions 为 CUDA 上等长的 INT32 [T]。
CublasContext context;
Qwen3Checkpoint checkpoint(directory, DeviceType::CUDA);
auto last = checkpoint.model().forward(context, ids, positions);
auto all = checkpoint.model().forward(context, ids, positions, LogitsMode::All);
```

在请求循环外构造一次 `Qwen3Checkpoint`。其中的 WeightStore 拥有权重，模型引用这些 Tensor，使用期间须保持 checkpoint 存活。默认投影最后一行，输出为 [1, V]。全部位置模式返回 [T, V]，对长输入会占用更多显存。

## 复现测试

```powershell
& $exe
python -B tests/test_checkpoint_files.py $exe
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
python -B tests/verify_qwen3_generate.py $exe $model
```

第一条运行已有组件测试。第二条使用 NumPy 生成微型文件，覆盖共享和独立权重、混合精度以及损坏的文件。第三组需要 NumPy、PyTorch、支持 Qwen3 的 Transformers 和 safetensors，使用本地权重比较 CPU eager FP32 与 CUDA FP32。在中英文生成用例中同时比较全部位置和独立投影的最后一行，并验证逐步贪心选择。内部接口 `--dump-qwen3 DIR NEW_FILE ID...` 写入小端 FP32 的 [T+1, V]，额外一行来自独立执行的 Last 模式。

这些测试覆盖短序列、无 KV Cache 的前向计算。完整生成流程见 [V0.9 文本生成](qwen3-generate.md)。
