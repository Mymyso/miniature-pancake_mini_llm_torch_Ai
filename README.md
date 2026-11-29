# miniature-pancake_mini_llm_torch_Ai

一个基于 **PyTorch** 的轻量级字符级语言模型实验项目，提供模型训练、检查点续训、文本生成和若干实验性架构/训练功能。项目以单文件脚本为主，方便阅读、运行和进行结构实验。

> 当前仓库以 `miniature_mini_llm_2.1_.py` 为主程序。README 中的命令均以该文件名为例，请在仓库根目录执行。

## 功能概览

- **多种模型结构**：`modern`（默认）、`llama` 和 `super`。
- **Modern 结构组件**：GQA、RoPE、QK-Norm、门控注意力、Peri-Norm、局部/全局注意力配置，以及可选的 Value Residual、MiniMoE 和 Gated DeltaNet 混合结构。
- **训练功能**：BF16 / FP16 等精度选项、AdamW / Muon 优化器、Cosine / WSD 学习率调度、梯度累积、梯度裁剪、EMA、验证与检查点保存。
- **推理功能**：文本生成、KV Cache、采样参数控制，以及可选的权重量化和 FP8 KV Cache。
- **实验工具**：训练前检查（`--doctor`）、自动配置搜索（`--autotune`）、多轮交互学习（`--chat`）、睡眠巩固（`--sleep`）和启发式奖励自博弈（`--selfplay`）。

部分功能依赖具体 GPU、PyTorch 版本和算子支持；不同设备上的速度、显存占用及数值表现可能不同。实验性功能不代表已经在所有环境中验证。

## 环境准备

需要：

- Python 3
- PyTorch
- 与本机硬件及 PyTorch 版本匹配的 CUDA 环境（使用 NVIDIA GPU 时）

先安装适合当前设备的 PyTorch，再安装或补齐其他依赖。项目主脚本使用标准 Python 库和 PyTorch；本仓库目前没有单独的依赖锁定文件。

检查 PyTorch 是否能识别 CUDA：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

如果没有可用的 CUDA，程序可尝试使用 CPU，但训练速度会明显受到影响。

## 数据准备

基础训练输入为 **UTF-8 编码的文本文件**。准备好语料文件后，将文件路径作为位置参数传入程序：

```text
data/
└── corpus.txt
```

建议在训练前自行检查语料质量：

- 清理明显损坏、空白或重复内容。
- 统一文本编码和换行格式。
- 保留合理的标点、段落和对话边界。
- 将训练集与验证集分开管理，避免评估数据混入训练数据。

模型采用字符级词表处理文本。语料内容和质量会直接影响模型能学到的语言模式。

## 快速开始

以下命令均在仓库根目录执行。

### 1. 训练前检查

```bash
python miniature_mini_llm_2.1_.py data/corpus.txt --doctor
```

### 2. 开始训练

```bash
python miniature_mini_llm_2.1_.py data/corpus.txt --train --steps 20000 --total_steps 20000 --ckpt ckpt/model.pt
```

默认使用 `modern` 架构。训练参数可以通过命令行调整，例如模型宽度、层数、上下文长度、批大小、学习率和精度。

### 3. 继续训练

```bash
python miniature_mini_llm_2.1_.py data/corpus.txt --train --resume --ckpt ckpt/model.pt
```

续训时使用对应检查点路径。程序会从 `<ckpt>.last` 读取续训状态；请保留训练过程中生成的检查点文件。

### 4. 生成文本

```bash
python miniature_mini_llm_2.1_.py --generate ckpt/model.pt --prompt "你好，"
```

常用生成参数：

- `--max_new`：最多生成的字符数。
- `--temperature`：采样温度。
- `--top_k`：Top-K 采样；设为 0 可关闭。
- `--min_p`：Min-P 采样阈值；设为 0 可关闭。
- `--rep_penalty`：重复惩罚；默认值 1.0 表示关闭。

## 模型架构

通过 `--arch` 选择模型结构：

| 参数 | 说明 |
|---|---|
| `modern` | 默认结构，包含 GQA、RoPE、门控注意力和归一化组件，并支持若干可选结构 |
| `llama` | 经典 RoPE、RMSNorm、SwiGLU 风格结构 |
| `super` | 包含多流残差、短卷积、哈希记忆等实验性组件的组合结构 |

部分常用结构参数：

| 参数 | 作用 |
|---|---|
| `--n_layer` | 层数 |
| `--n_head` | 注意力头数 |
| `--n_embd` | 隐藏维度 |
| `--block_size` | 上下文窗口长度 |
| `--n_experts` | Modern MiniMoE 专家数；默认 1，即关闭路由专家 |
| `--hybrid_ratio` | Modern 中 Gated DeltaNet 混合配置；默认 0，即不启用 |
| `--window_size` | Modern 局部注意力窗口大小；设为 0 可关闭局部窗口 |

切换架构或改变结构参数时，建议使用与目标配置匹配的检查点。不要假定不同结构的检查点可以直接互换。

## 常用训练参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--batch` | 32 | 批大小 |
| `--grad_accum` | 1 | 梯度累积步数 |
| `--steps` | 1000 | 本次训练步数 |
| `--lr` | 1.2e-3 | 学习率 |
| `--optim` | `muon` | 优化器，可选 `muon` / `adamw` |
| `--sched` | `wsd` | 学习率调度，可选 `wsd` / `cosine` |
| `--dtype` | `auto` | 计算精度选择 |
| `--eval_every` | 500 | 验证间隔 |
| `--save_every` | 1000 | 检查点保存间隔 |
| `--seed` | 1337 | 随机种子 |

参数的适用范围和组合限制以脚本的 `--help` 输出及实际检查为准：

```bash
python miniature_mini_llm_2.1_.py --help
```

## 其他运行模式

### 自动配置搜索

```bash
python miniature_mini_llm_2.1_.py data/corpus.txt --autotune
```

用于在当前设备上搜索可用的训练配置。自动搜索结果是当前环境下的参考，不保证在其他设备上同样适用。

### 多轮交互

```bash
python miniature_mini_llm_2.1_.py --chat ckpt/model.pt --replay data/corpus.txt
```

交互模式支持脚本内置的学习与记忆命令。涉及在线更新模型权重的操作前，建议先备份检查点。

### 睡眠巩固

```bash
python miniature_mini_llm_2.1_.py --sleep ckpt/model.pt --replay data/corpus.txt
```

### 启发式奖励自博弈

```bash
python miniature_mini_llm_2.1_.py --selfplay ckpt/model.pt --rl_steps 50
```

该模式使用脚本内置的文本启发式规则评分，不是事实核验器，也不能据此证明模型输出真实或正确。

## 检查点与输出

训练时通过 `--ckpt` 指定检查点路径。建议将模型检查点、训练日志和语料分别存放，并定期备份重要检查点。

检查点通常与模型配置、词表及训练状态相关。恢复训练或生成时，应使用对应模型的检查点，不要只凭文件名判断兼容性。

## 项目边界与注意事项

- 这是一个用于学习、实验和比较模型结构/训练配置的轻量级项目，不是经过大规模基准测试的通用大语言模型。
- 架构组件名称表示代码中的实现方向，不意味着与相关论文或商业模型完全等价。
- FP8、NVFP4、量化和编译等功能受硬件与软件环境限制；遇到不支持的算子时，应根据报错调整精度或关闭相关选项。
- 训练效果需要结合独立验证集、生成样例和可复现的实验设置判断，不能只看训练损失。

## 许可证

本项目使用 [MIT License](LICENSE)。
