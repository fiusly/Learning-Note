# MPCache 论文实验复现计划

**起点**　Windows 已有 VS Code 和 WSL 扩展。建议先在 WSL2 做单机三方实验，把安全选择 KV 的开销拆开，再用有合适显卡的机器验证精度。尚未探测你的硬件，下文的版本是复现起点，所有数字均为论文参照或明确标注的建议。

**第一项可交付成果**　在同一组随机输入上，ABY3 计算出的每个头的 Top-50 值与明文参考一致，并留下可重跑的命令和真实日志。这一步无需下载 LongChat 或 LongBench。

## 1　先确定要复现的结果

以 [NeurIPS 2025 会议版](https://papers.nips.cc/paper_files/paper/2025/file/8c2df4c35cdbee764ebb9e9d0acd5197-Paper-Conference.pdf) 第 5 节和附录 F 为准。[作者仓库](https://github.com/PKU-SEC-Lab/MPCache/tree/43d54d0dd1931da2c4fac8d3ccfa630581667d56) 固定到 `43d54d0dd1931da2c4fac8d3ccfa630581667d56`。若阅读的是 [arXiv 版](https://arxiv.org/abs/2501.06807)，先按实验内容对应图表。

| 优先级 | 要回答的问题 | 实验与验收 |
|---|---|---|
| P0 | SPU 能否正确执行私密算子？ | 本机 ABY3、FM64，先做小矩阵乘法，再做 32 个头的 Top-50，核对数值和形状 |
| P1 | 相似度、排序、取回 KV 各自多贵？ | 从 `infer/operator_evaluation.py` 出发，记录延迟、通信量及误差。与完整 KV 注意力分项对照 |
| P2 | 预算减少后解码是否更快？ | 先完成 GPT-2 单步基线，再按图 10、11 增量实现缩小维度的解码和消融。标明实测范围 |
| P3 | 被选中的 KV 能否维持任务质量？ | LongChat-7B + LongBench HotpotQA。先 2 条，后完整测试集，对照表 3 的 F1 |
| 扩展 | 结论能否迁移到其他任务？ | 扩到表 3 其余数据集、图 9 静态基线、图 12 共享层数、表 6 聚类。表 4 的 XSUM、表 5 的 LLaMA-3.1、图 13 长文本检索及附录 2PC 各自立项并核对代码覆盖 |

作者用 A100 80 GB 做质量评估。安全效率实验使用 Xeon Gold 5220R、377 **MB/s** 带宽和 0.3 ms 回显时延，且把嵌入维度缩至 1024。论文没有要求在 SPU 上运行完整 LongChat-7B。笔记本或实验室单台主机上的多进程回环实验先验证正确性和趋势，原始秒数不能直接与论文比较。

## 2　Windows 上准备 WSL2

### 2.1 在管理员 PowerShell 中检查

```powershell
wsl --status
wsl --list --verbose
wsl --list --online
```

- 若 WSL 尚未启用，前两条可能只显示安装提示。Windows 11 或 Windows 10 2004（内部版本 19041）及以上可用简化安装流程。检查任务管理器 → 性能 → CPU → 虚拟化，若禁用，先在固件中启用硬件虚拟化。
- 已有 Ubuntu 且 VERSION 为 2，直接复用。下文的发行版名应换成实际 NAME。若已有其他版本 Ubuntu，可单独准备 Python 3.10，保留系统 Python。
- 新装建议选 Ubuntu 22.04 LTS，方便使用 Python 3.10。在在线列表中确认名称后执行以下命令。若直接安装仅显示帮助，先运行 `wsl --install --no-distribution`，按提示重启后再装发行版。

```powershell
wsl --install -d Ubuntu-22.04
```

按 Windows 提示重启。首次启动 Ubuntu 时设置 Linux 用户名和密码，输入密码时没有回显属正常现象。回到 PowerShell 验收。

```powershell
wsl --update
wsl --list --verbose
```

仅当目标发行版显示 VERSION 1 时，先备份其中的重要数据，再运行 `wsl --set-version Ubuntu-22.04 2`。最后用 `wsl -d Ubuntu-22.04` 进入 Linux。不要注销已有发行版。

### 2.2 在 Ubuntu 22.04 终端执行

```bash
cd ~
cat /etc/os-release
uname -m
free -h
df -h ~
nproc
sudo apt update
sudo apt install -y git curl ca-certificates build-essential cmake ninja-build pkg-config unzip zip python3.10 python3.10-venv python3.10-dev
python3.10 --version
mkdir -p ~/research/mpcache-repro
cd ~/research/mpcache-repro
code .
```

这是基础工具清单。Bazel、编译器的额外要求由选定的 SPU 源码决定。首次连接会安装 VS Code Server。看到左下角 `WSL: Ubuntu-22.04` 后，在集成终端检查下面几项。

```bash
echo "$WSL_DISTRO_NAME"
pwd
command -v python3.10
command -v git
```

目录应在 `/home/你的用户名/research/mpcache-repro`。若 `code .` 不可用，在 Windows VS Code 按 Ctrl+Shift+P，选择 WSL: Connect to WSL using Distro，再打开上述文件夹。在 WSL 窗口安装或启用 Python 扩展，运行 Python: Select Interpreter，随后按所做实验选择对应的 Linux 虚拟环境。无需给 Windows 再装实验用 Python。

### 2.3 让 Codex 在正确的环境中工作

使用 Codex 桌面端时，打开同一个 Linux 项目根目录。可在资源管理器地址栏输入 `\\wsl$`，依次进入发行版、home、Linux 用户目录、research、mpcache-repro。打开 Linux 文件夹后，仍要让 Codex 实际执行 `uname -s`、`pwd`，检查执行环境。若桌面端仍使用 PowerShell，可通过 `wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd ~/research/mpcache-repro && pwd'` 验证桥接，或直接在 WSL 终端使用 Codex CLI。

可选的 CLI 路线见 [OpenAI WSL 说明](https://learn.chatgpt.com/docs/windows/wsl)。已能在 WSL 执行 Codex 就跳过安装。

```bash
cd ~/research/mpcache-repro
# 仅在没有 Linux 版 Codex CLI 时运行安装命令
curl -fsSL https://chatgpt.com/codex/install.sh | sh
# 按安装提示重新打开终端后运行
cd ~/research/mpcache-repro
codex --version
codex
```

首次按界面登录。把配套提示词文件放到项目根目录，先执行任务 A。也可直接粘贴任务文字。GitHub 公开仓库可直接克隆，无需先 fork 或推送。

## 3　复现顺序与配置

### A　固定源码，检查资源

建议用 `src/MPCache` 和 `src/spu` 两个同级目录，另建 `.venvs/`、`scripts/`、`patches/`、`runs/`、`reports/`。Codex 会负责克隆。若手工完成，用下列命令，仅在目标目录不存在时执行。

```bash
cd ~/research/mpcache-repro
mkdir -p src
git clone https://github.com/PKU-SEC-Lab/MPCache.git src/MPCache
git -C src/MPCache switch --detach 43d54d0dd1931da2c4fac8d3ccfa630581667d56
git clone https://github.com/secretflow/spu.git src/spu
git -C src/spu switch --detach 627a7ce549f50f145b6aa11d49a7c85d200ef635
```

[作者的 infer 说明](https://github.com/PKU-SEC-Lab/MPCache/blob/43d54d0dd1931da2c4fac8d3ccfa630581667d56/infer/README.md) 只写到 SPU 0.9.1.dev，未提供精确日期或提交。[PyPI 历史](https://pypi.org/project/spu/#history) 有多个开发版。本计划选用 [0.9.1b0](https://github.com/secretflow/spu/tree/627a7ce549f50f145b6aa11d49a7c85d200ef635) 作为可定位的兼容候选。已核对该版本有 nodectl、分布式接口、EXP_TORCH、rank.cc 和 Bazel 6.5.0 版本文件。仍需本地编译和验证，报告中保留版本差异。

| 环境 | 用途 | 依赖处理 |
|---|---|---|
| `.venvs/spu` | CPU 算子 | Python 3.10。候选版本的 requirements 要求 JAX 0.4.16 至 0.4.26、protobuf 4.x。另配兼容的 Flax、jaxlib、NumPy，核对 Bazel 实际使用的解释器 |
| `.venvs/generation` | 实验性 PyTorch 转 SPU | 在验证过的 SPU 依赖基础上单独配置。候选版本的 [Torch 示例](https://github.com/secretflow/spu/blob/0.9.1b0/examples/python/ml/torch_resnet_experiment/README.md) 使用 torch 与 torch_xla 2.3.0，仍需验证 GPT-2 导出 |
| `.venvs/quality` | GPU 质量实验 | [仓库依赖](https://github.com/PKU-SEC-Lab/MPCache/blob/main/requirements.txt) 固定 datasets 2.19.1、transformers 4.31.0、flash_attn 2.5.8。PyTorch 未锁定。先安装匹配 CUDA 的 PyTorch，再处理 FlashAttention。按 [FastChat 官方说明](https://github.com/lm-sys/FastChat) 核实 fschat 包和 fastchat.model 导入 |

### B　CPU 上完成 ABY3 算子测试

1. 按 [SPU 构建说明](https://github.com/secretflow/spu/blob/0.9.1b0/CONTRIBUTING.md) 配置工具链，用 Bazelisk 读取 `.bazelversion` 或安装对应 Bazel。先构建 nodectl，避免一开始构建所有目标。
2. 复制 `infer` 到 SPU 的 `examples/python/ml/mpcache` 工作副本，保留差异补丁。原 [BUILD.bazel](https://github.com/PKU-SEC-Lab/MPCache/blob/main/infer/BUILD.bazel) 只声明 generation_evaluation。新增 operator_evaluation 的 py_binary，检查依赖能否在 Bazel 运行环境中导入。
3. [3pc.json](https://github.com/PKU-SEC-Lab/MPCache/blob/main/infer/3pc.json) 使用三个 ABY3 计算节点及两个 PYU 输入设备，均走 127.0.0.1。检查 61920–61924、61930–61932 端口。传入配置绝对路径，覆盖脚本中的作者本机路径。本阶段不执行网络限速。
4. 完成上述集成后，以下命令可作为启动模板。先在一个终端启动节点，再从第二个终端运行算子。两个终端均先进入相同虚拟环境和 SPU 源码根目录。用 Ctrl+C 结束本次启动的节点，并复查端口。

```bash
# 终端一
cd ~/research/mpcache-repro
source .venvs/spu/bin/activate
cd src/spu
CFG="$(realpath ../MPCache/infer/3pc.json)"
bazel run -c opt //examples/python/utils:nodectl -- --config "$CFG" up
```

```bash
# 终端二，先由 Codex 补好 Bazel 目标和输出校验
cd ~/research/mpcache-repro
source .venvs/spu/bin/activate
cd src/spu
CFG="$(realpath ../MPCache/infer/3pc.json)"
bazel run -c opt //examples/python/ml/mpcache:operator_evaluation -- --config "$CFG"
```

[原算子脚本](https://github.com/PKU-SEC-Lab/MPCache/blob/main/infer/operator_evaluation.py) 只默认执行 Top-k，且只返回值。按以下顺序扩展。

| 算子 | 应验证的计算 | 常见误判 |
|---|---|---|
| 相似度 | 对照明文 QKᵀ，再独立实现聚类上下界近似 | 原 compute_sim 只做点积 |
| Top-k | 32 × 512 分数，每头取 50 个值。另测返回索引的版本 | 只返回值的开销无法代表选 KV 的完整成本 |
| 索引转独热向量 | 每个被选位置对应一行，恰好一个 1 | 原代码固定 512 类，改序列长度时必须同步修改 |
| 取回 K、V | 独热矩阵乘 K 或 V，对照明文按索引取行 | 原随机数范围 [0,1) 只会取到整数 0，要用合法索引构造独热向量 |
| 组合路径 | 相似度 → 选索引 → 取回 KV → 注意力 | 组合过程中保持索引秘密，只在合成测试结束时打开允许验证的结果 |

### C　从基线扩到图 10 和图 11

[生成脚本](https://github.com/PKU-SEC-Lab/MPCache/blob/main/infer/generation_evaluation.py) 默认随机 512 个输入 token，明文预填充产生第一个 token，再由 SPU 解码一步。脚本外层计时包含额外工作。先验证该路径，再独立记录编译、预填充、分享、解码、结果恢复和端到端耗时。核实图中每一步确实执行了相应算法。

- **图 10**　先测 GPT-2（512），再测 LLaMA-2 架构（512、1024、2048）。对照 Full KV、MPCache 5% 和 10%，静态淘汰 70%。记录维度、层数、聚类大小、真实保留数和舍入方式。补齐 LongCache、Head Merging 和 ArkVale 才可称完整横向比较。
- **图 11**　LLaMA-2 架构，长度 1024。依次比较全缓存、加入动态选择、加入静态淘汰、加入聚类、加入线性近似与运算重排、加入跨层共享。前两层不共享，其后相邻两层共用索引。单层测试无法验证跨层效果。
- **优化 Top-k**　先测原始 SPU，再单独对照 [rank.cc](https://github.com/PKU-SEC-Lab/MPCache/blob/main/infer/rank.cc) 和 `libspu/kernel/hlo/rank.cc`，核实新内核确实被调用。编译成功且数值一致后再比较。若只做了算子加和估算，单列估算表。

### D　GPU 上完成表 3 的 HotpotQA

在 Windows 和 Ubuntu 各检查一次 `nvidia-smi`。WSL 中如找不到命令，可检查 `/usr/lib/wsl/lib/nvidia-smi`。驱动由 Windows 提供。[NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 提醒不要在 WSL 安装 Linux 显卡驱动。需要编译扩展时检查 Linux 的 `nvcc --version`。7B 权重按每参数 2 字节约需 14 GB，尚需缓存和工作空间。原脚本先在 CPU 加载模型，搬到 GPU 后才转 BF16，还要留意转换峰值。无法满足时将该阶段移到实验室 GPU。

1. 选 [LongChat 权重](https://huggingface.co/lmsys/longchat-7b-v1.5-32k) 和 [LongBench](https://huggingface.co/datasets/THUDM/LongBench) 的 hotpotqa 测试集，记录 revision。远程代码先审查。旧数据加载脚本失败，可使用作者链接的数据压缩包并校验题目和字段。
2. 对 [预测脚本](https://github.com/PKU-SEC-Lab/MPCache/blob/main/pred_mine.py) 增加样本数限制、独立目录及失败检查。先跑相同的 2 条样本，Full KV 与 MPCache 使用独立进程，保持模板、分词、截断及生成策略一致。原配置截断上限 31500，最多生成 32 token。完整集再报告 F1。
3. [压缩代码](https://github.com/PKU-SEC-Lab/MPCache/blob/main/llama_flash_attn_monkey_patch_compression.py) 中 HotpotQA 阈值为 1e-8，打印的 30% 是预设说明值。静态筛选后统计真实 token 数。动态默认 α=0.6、簇大小 32/16、ratio1=0.5、ratio2=0.2。第二级比例相对全部候选簇，不能把两个比例再相乘。统计真正参与注意力的去重历史位置，强制保留、补齐和新生成 token 单列。算法选择比例和物理显存分别报告。
4. 原命令如下，仅供核对。原脚本会跑完整默认数据集，[评测脚本](https://github.com/PKU-SEC-Lab/MPCache/blob/main/eval_mine.py) 会扫描目录内所有 JSONL。仓库已有历史结果，必须使用隔离的本次运行目录。

```bash
# 原版入口，工作目录为 MPCache 根目录
CUDA_VISIBLE_DEVICES=0 python pred_mine.py --model longchat-v1.5-7b-32k
python eval_mine.py --model longchat-v1.5-7b-32k
```

| 表 3 HotpotQA 参照 | Full KV | MPCache 5% | MPCache 10% |
|---|---:|---:|---:|
| F1，百分制 | 31.16 | 30.27 | 30.05 |
| 论文时延，秒 | 75.52 | 39.85 | 53.32 |

这些是论文原值。GPU 预测脚本产生质量分数，表中安全时延需要另外测量。预算有偏差时报告实际值和偏差。先固定预算策略再测评，避免按测试集分数反调参数。

## 4　判定是否复现成功

- 每次运行保存版本、参数、命令、输入种子、机器信息、网络条件、原始日志和退出码。建议预热 1 次、正式至少 5 次，报告中位数和范围，冷启动单列。
- 统一统计三方发送字节总和，保存计数器来源、统计窗口和各方明细。收发相加会重复计数。无可靠数据写 N/A。相同口径下，时延加速比为 Full 耗时除以 MPCache 耗时，通信缩减倍数同理。
- 分列明文参考、本地 SPU 回环实测、受控 LAN 实测、算子估算、论文参照。记录缺失基线或新实现部分。用 `STATUS.md` 保存进度，以便会话中断后继续。
- 最终报告应明确能复现哪些图表的哪些点，并给出重新生成每项结果的命令。硬件或代码有差异时，先解释差异，再讨论趋势。

[微软 WSL 安装指南](https://learn.microsoft.com/windows/wsl/install) · [VS Code 远程开发指南](https://code.visualstudio.com/docs/remote/wsl) · [MPCache 项目首页](https://github.com/PKU-SEC-Lab/MPCache)
