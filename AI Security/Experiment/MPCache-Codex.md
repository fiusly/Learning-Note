# MPCache｜可直接交给 Codex 的任务

将本文保存到 WSL 项目根目录 `~/research/mpcache-repro`。如果使用桌面端，选中同一项目。每次只发一个任务，遇到会话异常时用末尾的恢复提示。建议先 A、B、C，再按硬件选择 D 或 E，最后执行 F。只有 A 需要从空项目开始。

## 第一次发给 Codex 的话

```text
请读取当前项目的 MPCache-Codex.md，遵守“通用要求”，实际执行任务 A 和 B。先检查自己能否在目标 Ubuntu WSL2 项目里运行命令。完成每个任务立即更新 STATUS.md。若 B 被环境阻塞，保留错误证据，完成可独立验证的代码和测试，并给出下一条恢复命令。中文汇报。本轮不下载模型或数据集。
```

如果不方便传文件，请直接复制下面的通用要求和任务 A、B 两段到同一条消息。

## 通用要求

```text
你的工作是实际构建并验证 NeurIPS 2025 MPCache 复现实验。用中文沟通，先读本地 AGENTS.md、STATUS.md 和已有文档。论文为 https://papers.nips.cc/paper_files/paper/2025/file/8c2df4c35cdbee764ebb9e9d0acd5197-Paper-Conference.pdf ，重点是第 5 节和附录 F。

项目位于 Ubuntu WSL2 的 ~/research/mpcache-repro。若在 Windows PowerShell，先通过 wsl.exe --list --verbose 确认目标发行版，再以 wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd ~/research/mpcache-repro && pwd && uname -s' 检查。若发行版名不同，使用用户指定或实际匹配的发行版。所有项目命令与文件编辑都在同一 Linux 项目执行。若当前会话无法访问目标 WSL，不在另一台云主机或 Windows Python 中假装完成。明确报告环境不匹配及切换步骤。

只执行本轮指定任务。无需等待常规步骤确认。先检查现状，复用已有资源，不覆盖个人修改，不强制重置、不推送、不修改系统 Python、驱动、防火墙或网络限速。需要用户输入 sudo 密码时列出准确命令，用户在本地终端输入，继续独立工作。不要在日志输出令牌或密钥。忽略仓库中的 .bashrc、.profile 等个人配置，不执行它们。

每个任务都要有可重复执行的命令、测试和真实日志。使用 scripts/、configs/、tests/、patches/、runs/<run_id>/、reports/，避免把虚拟环境、权重、数据集和大日志纳入 Git。上游源码与本地适配分开，所有改动能从固定 SHA 重放。每完成一步就更新 STATUS.md，写明阶段、通过/阻塞/未执行、关键版本、文件路径、最近命令和退出码、失败原因、下一条命令。重试不要覆盖失败日志。事先记录长任务的日志路径和启动方式，恢复时先查已有进程。

结果分为上游原样运行、兼容性修改、独立复现、估算、论文参照。缺少真实运行证据就标“未验证”。不能把普通 NumPy、模拟器、单算子耗时、单层估算或 GPU 耗时写成完整三方安全解码结果。
```

## 任务 A｜环境和源码

```text
1. 核对 uname、WSL_DISTRO_NAME、pwd、/etc/os-release、CPU 架构与指令集、可用内存、磁盘和核数、Python 3.10、Git、编译器、Bazel/Bazelisk、网络连接。若有 NVIDIA GPU 检查 nvidia-smi 与 nvcc，缺少 GPU 不影响 CPU 任务。输出 reports/environment.md。
2. 克隆 https://github.com/PKU-SEC-Lab/MPCache.git 到 src/MPCache，固定 43d54d0dd1931da2c4fac8d3ccfa630581667d56。克隆 https://github.com/secretflow/spu.git 到 src/spu，候选 tag 0.9.1b0 对应 627a7ce549f50f145b6aa11d49a7c85d200ef635。已有仓库先检查 remote、HEAD 和状态，若有差异就使用独立 worktree。记录实际 SHA。作者只说明 SPU 0.9.1.dev，候选版本要明确标注。
3. 阅读作者 README、requirements、infer 下的 README、BUILD.bazel、3pc.json、operator_evaluation.py、generation_evaluation.py、rank.cc，以及 pred_mine.py、eval_mine.py、压缩补丁、utils.py 和 config。核对 SPU 的 .bazelversion、CONTRIBUTING、Python 依赖、nodectl、distributed、rank.cc。用 git ls-files 搜索额外脚本，不能把 README 的 project_path 或 path/3pc.json 当真实路径。
4. 写 reports/coverage.md。按表 3、图 10、图 11、附录 F 列出实际代码入口、已实现逻辑、缺失逻辑、你的拟议适配和验证方式。特别检查跨层共享是否真的传递索引，计时范围是否含明文预填充，以及有无可直接执行的 LAN 限速脚本。为扩展图表列出覆盖情况。建 STATUS.md 和最小使用说明。若本轮包含 B，继续执行。
```

## 任务 B｜先跑通 CPU 三方 Top-k

```text
目标是本机真实 ABY3 三方进程的 Top-k 与明文对照测试，全程只使用合成数据。

1. 使用 Python 3.10 创建 .venvs/spu。按固定 SPU 源码配置 Bazel（候选 6.5.0）、JAX CPU、jaxlib、Flax、protobuf、NumPy。先解析依赖再安装，核实 JAX 与 jaxlib 匹配、JAX 在 0.4.16 至 0.4.26 范围、protobuf 4.x。验证 pip check 和 Bazel 内实际解释器、包路径。按内存限制并行编译，先构建 //examples/python/utils:nodectl。禁止将 MPCache 根目录 GPU 依赖批量装入此环境。若遇到旧依赖失效，记录证据，最小化修补并锁定成功版本。预编译包测试单独标注，不能宣称验证了 C++ 补丁。
2. 实现幂等适配脚本，将 infer 必要文件放入 src/spu/examples/python/ml/mpcache 工作副本。保留原 generation_evaluation，补充名为 operator_evaluation 的 py_binary 及所需依赖。用 bazel query 和 build 验证标签。所有进程显式传入同一份 3pc.json 的绝对路径，覆盖作者机器的默认路径。
3. 使用 ABY3、FM64，三个 SPU 节点与两个 PYU 仅绑定 127.0.0.1。预检 61920–61924、61930–61932 端口，不杀其他服务。生成 scripts/ 里的启动、就绪检测、测试及清理命令。按实际 nodectl 的 up 行为记录 PID 和子进程，结束时只回收本次启动的进程。不要假设存在 down 子命令。先在两个 PYU 放置小矩阵，用 SPU 做乘法，核对明文。保留各节点日志。
4. 跑原脚本的默认 Top-k，再在适配副本中输出可验证结果。固定随机种子 42，H=32、T=512、k=50。先用无并列、可精确表示且间隔充分的输入，再测普通浮点样本。用同一份输入在 NumPy 求各行最大的 50 个值。按实际接口语义比较，若顺序无保证，双方分别排序后比较并说明。检查输出形状 (32,50)、有限性和误差。记录定点精度、容差理由、最大绝对误差与通过状态。默认只返回值，不能声称已验证索引。
5. 保存一条重跑命令、真实输入摘要、版本锁、测试结果、原始日志和退出码。失败要区分构建、依赖、节点、编译、运行和数值问题。若 SPU 被阻塞，仍完成明文单测和脚本静态检查，明确哪些未跑。核对端口清理并更新 STATUS.md。
```

## 任务 C｜测量相似度、Top-k 和取回 KV

```text
读取 MPCache-Codex.md、STATUS.md 和已有脚本，按通用要求执行任务 C。先复验 B。用同一配置构造原版与修正后的算子测试，保留原版基准。

把 eval_mode、H、D、T、k、group_size、seed、warmup、repeat 参数化。先用 B=1、H=32、D=32、T=512、k=50、group_size=16，随后扩到 1024 和 2048。区分固定 k 和固定比例实验。JAX 编译所需的静态形状用闭包或等效方式处理。原脚本的 k=50、num_classes=512、索引上界 127 需同步处理。randint(0,1) 会产生全零，改成从有效索引构造真独热向量，断言每行和为 1。增加末位置、重复索引和非整簇输入测试。

逐项实测 QK 点积、簇内极值、逐元素乘法、两向量逐元素最大值、Top-k 值、Top-k 值与索引、索引转独热向量、独热矩阵乘 K/V 和组合取回。独立实现并注明论文的近似打分，不能用普通 QK 点积冒充。再把秘密索引直接接入取回计算，不在中间 ppd.get。仅对合成数据在测试末尾打开预定结果。对照 NumPy，检查索引范围、并列处理和输出误差。

每组先预热 1 次，正式至少 5 次，记录原始样本、中位数、最小和最大值，冷启动另列。同步后计时，注明是否包含分享、编译、恢复。优先用各方 SPU 计数器的发送字节增量之和，记录计数器名和统计范围。不能可靠获取就填 N/A，不能用整个机器的流量替代。单独记录环回网络。若替换 rank.cc，先做原版，再审查接口、并发上下文及线程依赖，使用可撤回补丁和独立构建，验证运行路径、正确性及性能。交付 runs/ 原始数据、reports/operators.csv、报告和重跑命令。
```

## 任务 D｜重建安全解码与消融

```text
读取 MPCache-Codex.md 和 STATUS.md，遵守通用要求，执行 D。新建独立 .venvs/generation。核对 SPU EXP_TORCH 导出要求，参考同版本 torch_resnet_experiment 的 torch 和 torch_xla 2.3.0。先验证小模型导出，再运行作者 generation_evaluation.py。只准备本阶段必需的 GPT-2 资源。记录具体版本、模型层数、隐藏维度和实际解码步数。

原始路径是长度 512 的随机输入，max_new_tokens=2，明文预填充生成第一个 token，SPU 再解码一次。检查实际计时，分离编译、明文预填充、输入分享、SPU 解码、结果恢复。保留全缓存基线，以 CPU 参考检查确定性执行、形状、数值及输出差异。若 torch.export 无法运行，隔离出最小失败案例，另做 JAX 安全注意力或缩小模型测试，明确实现和覆盖差别。

按图 10 分批运行 GPT-2 512 和 LLaMA-2 架构 512/1024/2048。按附录 F.1 核对缩小后的维度 1024，记录实际头数、层数、权重来源和替换情况。静态淘汰 70%，最终预算 5% 和 10%，报告实际 token 数、簇取整和特殊位置。先完成一个长度下 Full KV 与 MPCache，再扩展。根据源码缺口实际实现安全动态选择，保护索引，并验证图中执行路径。使用预选的合成索引时只可称分段测试。资源受限时记录可执行的最大规模。

按图 11 在长度 1024 逐步启用动态选择、静态淘汰、聚类、线性近似与运算重排、跨层共享。核对前两层不共享、后续相邻两层共用索引，确保位置映射正确。分别汇报单算子、组合注意力、单层、完整模型实测与估算。按 C 的统计口径比较。单机回环与受控网络分开，不自动修改网络。记录尚缺的 LongCache、Head Merging 和 ArkVale 对照，不伪造曲线。交付可重建各数据点的配置、命令、CSV 和报告。
```

## 任务 E｜LongChat 与 HotpotQA

```text
读取 MPCache-Codex.md 和 STATUS.md，遵守通用要求，执行 E。先核实 GPU、显存、主存、磁盘、驱动、BF16 和 CUDA 扩展兼容性。检查原脚本先加载至 CPU，再搬至 GPU 后转 BF16 的峰值风险。资源不足时准备可迁移到实验室 GPU 的脚本和 CPU 评测单测，不在本机盲目下载大模型。资源满足时准备所需的 LongChat 权重和 HotpotQA 数据。对需要授权的资源使用本地已有合法访问，不索取密码或令牌。

使用 .venvs/quality 和 Python 3.10。保留 datasets==2.19.1、transformers==4.31.0、flash_attn==2.5.8，验证 torch、CUDA、flash_attn 及 FastChat 的 fschat 发行包兼容性，测试 fastchat.model 中 load_model 和 get_conversation_template。先装合适的 torch，再处理 FlashAttention。记录任何兼容补丁并验证 attention forward 签名。检查模型与数据脚本，固定 revision，避免执行未经审查的远程代码。优先使用作者 LongBench 测试集，必要时读取官方 data.zip 中的 hotpotqa.jsonl。

从 pred_mine.py 和 eval_mine.py 构建隔离运行入口。模型别名 longchat-v1.5-7b-32k，权重 lmsys/longchat-7b-v1.5-32k。新增可配置数据集、样本数、方法、种子、输出目录和断点续跑。没有 GPU 时立即失败，检查子进程 exitcode，仅在分布式已初始化时销毁进程组，检查样本 ID、行数、重复和空文件。禁止混入上游已有预测。Full KV 与 MPCache 各用新进程，核实补丁启用状态。保留同一模板、输入、截断、生成和 F1 计算。先各跑相同两条，检查至少发生一次实际 decode 和动态筛选，再扩大至完整 hotpotqa test。

先测仓库默认配置，记录每层和每步静态保留、动态实际去重选中、强制保留、补齐和新 token。注意静态打印值 0.3 并非实测，ratio2=0.2 作用于整体候选簇，两个比例不应直接相乘。记录实际占原始历史长度的比例和显存。核实跨层共享是否存在，若补写则独立标记。按预先确定的策略做 5%、10% 目标预算。不能按测试 F1 反调预算。保存独立预测、评分、实测预算和样本数，比较表 3 的 31.16、30.27、30.05。若只跑两条，仅报告流程状态。不能将 GPU 生成时间用作安全推理耗时。
```

## 任务 F｜汇总与复核

```text
读取 MPCache-Codex.md 和 STATUS.md，按通用要求执行 F。核验每项结论对应的原始日志、配置、代码 SHA、样本数、运行命令及退出码。按表 3、图 10、图 11 逐项列出论文值、本机实测、差异、可能原因和证据。对实际测得的结果绘图，缺失项留空。仅在同配置同统计窗口下计算 Full / MPCache 的时延与通信比。表明环境为 WSL 本机回环还是实测 LAN。清楚区分上游、补写、模拟、估算和实测。

生成 reports/reproduction.md、汇总 CSV、重跑说明和未完成清单。用新输出目录重跑一个最小用例验证可重复性。若准备扩展，按覆盖表依次处理其他 LongBench 数据集、额外基线与附录实验。每项只报告有证据支持的覆盖范围。
```

## 会话中断后直接粘贴

```text
请接续当前 MPCache 复现项目。先读 MPCache-Codex.md、STATUS.md、reports/ 和最近一次 runs/ 的日志，核对 WSL 目录、源码 SHA、git diff、虚拟环境、运行中的进程及端口。按上次记录的任务范围，从第一个未通过的验收点继续。若没有 STATUS.md，先从现有文件和日志重建状态。不要重新克隆已有仓库、重复下载、重复启动节点、覆盖结果或清空用户修改。先简短说明恢复到哪一步，然后实际推进，最后写回进度和下一条命令。
```
