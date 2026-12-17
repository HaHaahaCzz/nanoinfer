# nano-vllm.cpp

用 C++20 和 CUDA 实现一个可以逐层检查的大语言模型推理引擎。当前版本 **V0.9** 已跑通 Qwen3-0.6B 的单请求文本生成，从读取 Safetensors、分词到 GPU 前向和采样，全程无需 Python。

```text
> nano-vllm --qwen3-generate <模型目录> "中国的首都是哪里？"
中国的首都是北京。
```

项目按模块迭代，保留 CPU 参考实现和 Transformers 对照测试，方便检查算子、模型和生成过程。当前每一步都重新计算完整前缀，适合短文本实验。下一步将用这个版本验证 KV Cache。

## 快速开始

### 1. 编译

Windows 和 Linux 共用 [CMakeLists.txt](CMakeLists.txt) 和同一套源码。需要 NVIDIA GPU、驱动、带 cuBLAS 的 CUDA Toolkit、CMake 3.24+、Ninja 及支持 C++20 的主机编译器。CUDA 源文件使用 C++17。

| 已测试平台 | 编译器 | CUDA | Unicode 支持 |
| --- | --- | --- | --- |
| Windows x64 | Visual Studio 2026，MSVC v145 | 13.4 | Windows SDK 10.0.26100.0 自带 ICU |
| Ubuntu 24.04 x86_64（WSL2） | GCC 13.3 | 13.2 | ICU 78.3（Conda） |

两套环境都在 RTX 4060 Laptop 上通过组件测试，并用同一份 Qwen3-0.6B 权重生成了相同的中文回答。原生 Linux 主机尚未单独验证。

```sh
git clone https://github.com/HaHaahaCzz/Nano-vllm.cpp.git
cd Nano-vllm.cpp
```

下面的命令从仓库根目录执行。默认按当前机器的 GPU 编译。交叉编译或构建机没有可见 GPU 时，请在 CMake 配置命令末尾添加目标架构，例如 `-DCMAKE_CUDA_ARCHITECTURES=89`。组件测试需要 GPU，无需模型文件。

#### Linux / WSL2

先安装 NVIDIA 驱动和 CUDA Toolkit，确保 `nvcc --version` 可用。Ubuntu 下可用以下命令安装其余构建依赖。

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build libicu-dev
export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --parallel 4
ctest --test-dir build/linux --output-on-failure
exe=./build/linux/nano-vllm
"$exe" --help
```

如果已通过 Conda 安装 ICU 开发文件，可省略 `libicu-dev`，在激活环境后给配置命令加上 `-DICU_ROOT="$CONDA_PREFIX"`。

#### Windows

在 Visual Studio 中安装“使用 C++ 的桌面开发”和 CMake 工具，打开 **Developer PowerShell**，确保 `cmake`、`ninja`、`cl` 和 `nvcc` 可用。

```powershell
cmake -S . -B build/windows -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/windows --parallel 4
ctest --test-dir build/windows --output-on-failure
$exe = '.\build\windows\nano-vllm.exe'
& $exe --help
```

还可以用原有的 [nano-vllm.slnx](nano-vllm.slnx) 构建 Release x64。此入口需要 CUDA 的 VS 集成，默认 CUDA 13.4 和 SM89，可通过 MSBuild 属性 `NanoCudaVersion` 和 `NanoCudaArch` 覆盖。此时使用 `$exe = '.\build\x64\Release\nano-vllm.exe'`。各平台的构建目录互相独立，切换操作系统时请勿共用 CMake 缓存。

### 2. 准备 Qwen3-0.6B

仓库不包含模型文件。程序从命令行指定的本地目录加载模型，支持绝对路径和相对于当前工作目录的路径。如果已有以下四个文件，直接将 `$model` 指向它们所在的目录即可。

```text
Qwen3-0.6B/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

可以从 [Qwen3-0.6B 的已验证版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 手动下载，或使用 Hugging Face CLI。以下命令将模型放在用户主目录下，便于多个仓库共用。

**Linux / WSL2（Bash）**

```bash
model="$HOME/.cache/nanoinfer/Qwen3-0.6B"
# 如需安装 CLI，请在 Python 虚拟环境中执行 python -m pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json tokenizer_config.json \
    --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$model"
```

**Windows（PowerShell）**

```powershell
$model = Join-Path $HOME '.cache\nanoinfer\Qwen3-0.6B'
python -m pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json tokenizer_config.json `
    --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$model"
```

也可以将 `$model` 设为 `'.\models\Qwen3-0.6B'`。仓库根目录的 `models/` 已被 Git 忽略。模型路径只在运行时传入，切换目录不需要重新编译。

权重文件约 1.50 GB，加载后转为 FP32，常驻显存约 2.22 GiB。CUDA 库、中间张量和注意力计算还需要额外显存。首次运行建议使用短提示词。

### 3. 生成文本

**Linux / WSL2（Bash）**

```bash
"$exe" --qwen3-generate "$model" '中国的首都是哪里？'
"$exe" --qwen3-generate "$model" 'The capital of France is' --raw --max-new-tokens 6 --json
```

**Windows（PowerShell）**

```powershell
# 单轮对话，默认关闭思考，使用贪心解码
& $exe --qwen3-generate "$model" '中国的首都是哪里？'

# 原文续写，查看输入 ID、生成 ID 和停止原因
& $exe --qwen3-generate "$model" 'The capital of France is' --raw --max-new-tokens 6 --json

# 随机采样
& $exe --qwen3-generate "$model" '写一句描写春天的话。' `
    --temperature 0.7 --top-k 20 --top-p 0.9 --seed 42 --max-new-tokens 48
```

默认最多生成 64 个 token，遇到 `<|im_end|>` 或 `<|endoftext|>` 提前停止。如需观察第一步的候选分数，运行 `& $exe --qwen3-text "$model" 'The capital of France is'`，预期首选为 ID 12095，解码为带前导空格的 ` Paris`。更多选项见 [文本生成与采样](docs/qwen3-generate.md)。

## 实现范围

| 模块 | 当前实现 |
| --- | --- |
| 权重加载 | 单文件 Safetensors，读取 BF16、FP16、FP32，支持共享或独立 LM Head |
| 分词 | UTF-8、NFC、Byte-Level BPE、Qwen3 纯文本多轮模板和思考开关 |
| 模型 | Embedding、RMSNorm、RoPE、GQA、SwiGLU、残差连接、LM Head |
| 推理 | 单序列 CUDA FP32，完整前缀前向，默认只投影最后一个位置 |
| 采样 | CPU 贪心、Temperature、Top-K、Top-P、固定随机种子 |

目前只验证了稠密 Qwen3-0.6B。尚未实现 KV Cache、连续批处理、量化、分片权重或多 GPU。注意力矩阵的显存占用随序列长度平方增长，模型配置中的最大上下文长度不代表本机能运行的长度。

## 正确性验证

C++ 组件测试可通过上面的 CTest 命令运行。下面的 Python 测试为可选项，需要 NumPy、PyTorch、支持 Qwen3 的 Transformers、tokenizers、safetensors 和 Jinja2。使用已下载的本地模型即可。下例使用 PowerShell，在 Bash 下将两行环境变量设置替换为 `export HF_HUB_OFFLINE=1 PYTHONUTF8=1`，其余 Python 命令相同。

```powershell
python -m pip install numpy torch transformers tokenizers safetensors jinja2
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'

python -B tests/test_checkpoint_files.py $exe
python -B tests/verify_qwen3_tokenizer.py $exe "$model" --cuda
python -B tests/verify_qwen3_generate.py $exe "$model"
```

| 入口 | 验证内容 |
| --- | --- |
| [微型权重测试](tests/test_checkpoint_files.py) | 混合精度、共享权重、无效配置和损坏的文件 |
| [分词器对照](tests/verify_qwen3_tokenizer.py) | 编解码、多轮模板、特殊 token、文本与 ID 输入的一致性 |
| [模型前向](tests/test_qwen3_model.cpp) | CPU 与 CUDA、共享和独立权重、完整与最后位置投影 |
| [采样器](tests/test_sampler.cpp) | 采样分布、参数边界与固定种子复现 |
| [生成对照](tests/verify_qwen3_generate.py) | 逐位置 logits、中英文逐步贪心结果、EOS、长度上限、随机重放和词表补齐 |

## 代码导航

```text
include/nanoinfer/       C++ 公共头文件
src/
├── entry.cpp            命令分发
├── cli/                 文本生成、分词和 logits 检查命令
├── core/                Tensor、GPU 缓冲区和 cuBLAS 上下文
├── ops/{cpu,cuda}/      CPU 参考算子与 CUDA 实现
├── loader/              Safetensors 读取和 JSON 校验
├── models/qwen3/        分词器、模型结构、权重映射与生成循环
└── generation/           与模型无关的采样器
tests/                   C++ 测试与 Python 参考验证
benchmarks/              GEMM 测试辅助代码
docs/                    分阶段实现和使用说明
third_party/nlohmann/    vendored JSON 头文件与许可证
```

阅读主流程可以从 [生成循环](src/models/qwen3/generate.cpp) 开始，依次查看 [Causal LM](src/models/qwen3/causal_lm.cpp)、[Decoder Layer](src/models/qwen3/decoder_layer.cpp)、[Attention](src/models/qwen3/attention.cpp) 和 [采样器](src/generation/sampler.cpp)。

## 开发路线

- [x] V0.7 · [真实权重加载与前向对照](docs/qwen3-checkpoint.md)
- [x] V0.8 · [原生分词与对话模板](docs/qwen3-tokenizer.md)
- [x] V0.9 · [采样与自回归生成](docs/qwen3-generate.md)
- [ ] V1.0 · 连续 KV Cache，拆分 Prefill 和 Decode，对照未缓存路径的逐步结果
- [ ] 后续 · 低精度推理、PagedAttention、连续批处理与调度

## 依赖与参考

- [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 是本项目的设计参考。
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 提供验证使用的权重与分词文件，模型文件需另行获取。
- 仓库包含 [nlohmann/json](https://github.com/nlohmann/json) 3.12.0 的头文件，保留了其 [MIT 许可证](third_party/nlohmann/LICENSE.MIT)。
