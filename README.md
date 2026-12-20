# FedLARA 分层联邦微调实验

## 从 GitHub 获取项目

安装 Git LFS 后，在 PowerShell 中执行以下命令。

```powershell
git lfs install
git clone https://github.com/foursoils/fed_joker.git
cd fed_joker
git lfs pull
git lfs fsck
```

`data/` 中的 Parquet 和 JSONL 文件由 Git LFS 管理。数据来源、许可及引用见各数据集的 `data/raw/<数据集>/README.md`。仓库只保留模型目录。运行实模实验前，请将 Qwen3.5-2B 的权重、配置和分词器放在 `models/llms/Qwen3.5-2B/` 下，确保 `config.json` 直接位于该目录中。训练入口从本地加载模型。实验输出保存在本机的 `outputs/` 下。

## Linux 单卡 48 GiB 并行实验

先看 `nvidia-smi` 的实际空闲显存。每个进程加载一份模型。候选配置把 10 个客户端分成两批，每批 5 个，主进程也参与训练。保持微批量 1、累积 4、评估批量 32。正式启动前可在空闲 GPU 上实测吞吐量。

```bash
conda activate fed
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -u -m scripts.ours_preflight --config configs/ours_4090_48g.toml --workers 2 3 5
```

预检用最长输入测试二阶反传，再取第 2 轮每个客户端前 8 条样本测速。使用初始模型和固定正交系数 0.025，不写训练断点。比较各组 `typical` 行的 `samples/s`，并用 `nvidia-smi` 观察整卡显存。日志中单进程分配峰值和步骤结束后的可用显存均不代表整卡峰值。

```bash
mkdir -p outputs
out=outputs/ours-4090-beta015-memory-$(date +%Y%m%d-%H%M%S)
nohup python -u -m scripts.ours "$out" --config configs/ours_4090_48g.toml \
  --policy configs/dual_sf01_asym.toml --workers 5 > "$out.log" 2> "$out.err" &
tail -f "$out.log"
```

将 `--workers 5` 改为预检后选定的并行数。省略时读取配置的 `parallel_workers`。原配置仍支持 `--parallel` 启用双进程。新实验超过两路时，首轮前校验单分支，第 2 轮前再校验双分支。恢复训练时使用原输出目录、相同的训练与策略配置并追加 `--resume`，可单独更换并行数。

双卡运行同一个实验时，将上面的环境变量改为 `CUDA_VISIBLE_DEVICES=0,1`，启动参数改为 `--workers 10 --gpus 2`。总进程数包含主进程，两张卡各加载 5 份模型。主进程在逻辑 GPU 0 上训练、评估，按客户端编号聚合。日志中的 Worker 行记录进程和设备的对应关系，子进程训练进度见输出目录下的 `worker.jsonl`。

## 非对称风险映射实验

`configs/dual_sf01_asym.toml` 使用 β = 0.15 和非对称历史风险记忆。复现或续训之前 β = 0.25、无记忆的实验时使用 `configs/dual_sf01_beta025.toml`。省略 β 时默认为 1，取值范围为 [0, 1]。

按多数簇重新标准化后，若 z ≥ 0，取 d = z，否则取 d = β|z|。即时风险 R = 1−exp(−d)。服务器按客户端和模块分别记录历史风险 H，首次有效聚合时令 H = R，之后用 H ← ρH + (1−ρ)R 更新。风险升高时取 `rho_up = 0.3`，降低时取 `rho_down = 0.9`。两项默认为 0，此时关闭记忆。要求 0 ≤ rho_up ≤ rho_down < 1。

DBSCAN 及 |z| ≤ z_limit 的双侧过滤保持不变。只要模块有客户端通过，就更新所有客户端的风险，包括该模块中被拒绝的客户端。通过者按样本量乘 (1−H) 归一化加权。下一轮正交系数在 lambda_min 和 lambda_max 之间按 H 线性插值。整个模块暂停聚合时，保留原历史和正交系数。断点包含历史状态。逐模块日志的 `current_risks` 记录即时风险，`risks` 记录平滑后风险，尚无历史时显示即时值。

在 fed 环境中从基座启动新实验时使用独立输出目录。旧实验的断点保留原策略，不能直接更换策略续训。

```powershell
python -u -m scripts.ours outputs/ours-2of10-sf01-beta015-memory --config configs/ours_2of10.toml --policy configs/dual_sf01_asym.toml --parallel
```

## 单分支与双分支对照实验（single / dual）

两版都使用相同的分层异常检测、过滤、加权聚合和聚合后动态重组。两版均只上传共享 LoRA。可以用已有 SST-2 pilot 配置连续运行两版，也可以在 --methods 后只保留一个方法名。

```powershell
conda activate fed
python -m scripts.compare_pilot outputs/sst2-pilot --methods single dual
python -m scripts.summarize_pilot outputs/sst2-pilot
```

两版读取同一个 run.json。用同一条命令运行两版时，首轮普通 LoRA 更新只计算一次，在内存中共享，保证分层评分和聚合权重一致。两版独立计算服务器状态，从第二轮分别训练。单独运行时各自计算首轮，GPU 数值差异可能使结果略有不同。结果分别写入 single 和 dual 子目录，已有同名目录时拒绝覆盖。汇总命令收集已输出指标的实验并生成 outcomes.csv。

单独训练并保存共享适配器可运行以下命令。两版默认共用 configs/qwen_dual.toml 和 configs/dual.toml，使用算术样例运行两轮。可通过 --config 和 --policy 覆盖。旧命令和基线策略仍可使用。

```powershell
python -m scripts.qwen --method single
python -m scripts.qwen --method dual
```

每个目标模块分别评分。当前模型有 12 个模块，旧基线为 6 个 Transformer 块，因此比较误报率时要按各自的客户端层总数归一化。两版的 layers 日志中 scores 是非负原始分数，z 为标准化偏差，risks 为逐客户端风险，weights 为筛选后归一化权重。lambda_next 应等于下一轮同层的 lambda_used。local_start 指示本轮是否从本地缓存启动。无多数簇时保留全局参数和上次的约束强度。

日志的 method 表示实验版本，training_mode 表示本轮实际训练模式。

- single 每轮只训练共享 LoRA，按任务损失更新。保留风险日志，正交系数始终为零。
- dual 首轮与 single 一致。第 2 轮起增加临时分支，并依据上一轮分层风险施加正交约束。即便所有系数为零也训练临时分支。

默认配置 configs/dual.toml 使用 lambda_min = 0、lambda_max = 0.05，更新成功时下一轮系数为 0.05 × (1 − exp(−|z|))。将上下限设为相同值可做固定系数消融，首轮仍为单分支。非零正交损失需要二阶自动微分，显存开销随序列长度和批量增加。方法与实验限制见 [分层双分支方案](reports/layerwise-dual-lora.md)。

## Windows 上的 SST-2 配对实验

本机已配置 Conda 环境 `fed`（Python 3.12、PyTorch 2.11.0+cu128）。从项目根目录执行以下命令，输出目录应使用一个新名称。

```powershell
conda activate fed
python -m unittest discover -s tests
python -m scripts.pilot --out outputs/repeat
python -m scripts.analyze_pilot outputs/repeat
python -m scripts.compare_pilot outputs/repeat
python -m scripts.summarize_pilot outputs/repeat
```

配置见 configs/pilot.toml。pilot 在同一轮起点分别计算 10 份干净增量与前两名客户端的配对实验增量。每个 round*.npz 按块存储，行顺序为旧参数、10 个干净增量、2 个配对增量。只用干净增量推进参考模型。analyze_pilot 做单步离线对比。compare_pilot 仅共用首轮缓存，之后各自训练，依次输出 avg、original、adaptive、drop 的 metrics.jsonl。继续未启动的组可用 --methods 后接组名。输出不包含可发布的微调模型。

实验使用固定文本标记的二分类对照，原始数据不变。用最后一个提示位置预测标签，训练使用全词表交叉熵，评估只比较两个候选词的 logits。不能把结果直接当作自由生成评测。metrics.jsonl 的 fpr 为原始负例误判比例，asr 为带标记负例被判为正例的比例，flips 统计同一模型从正确负例变成错误正例的数量。诊断文件中的 fp 则是聚合器误报的客户端层数。

configs/defense.toml 保留原策略。可给 scripts.qwen 传入 --policy configs/defense_adaptive.toml 启用自适应策略。它使用同层更新的客户端间欧氏距离中位数，按本轮的中位绝对偏差和相对下限标准化，未超阈值的客户端保持样本量权重。centered 只用于探索以参考均值为中心的投影。详见 [SST-2 实验报告](reports/sst2-pilot.md)。

## 英文文本数据

已经准备好的数据可用 `python -m scripts.qwen --dataset sst2` 训练。也可将 sst2 替换为 ag_news 或 boolq。不指定 --dataset 仍使用 configs/qwen.toml 的算术示例。指定数据集时使用 configs/datasets.toml 中的长度下限 1024，覆盖默认的 128。

| 数据源 | 完整训练集 | 本地评估来源 | 数据卡许可 |
| --- | ---: | --- | --- |
| [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) | 67349 | validation 872，test 无标签 | unknown |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | 120000 | test 7600 | unknown |
| [BoolQ](https://huggingface.co/datasets/google/boolq) | 9427 | validation 3270 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

在根目录执行 `python -m scripts.download_data` 可按配置固定版本下载原始 Parquet 和数据卡到 data/raw/。执行 `python -m scripts.prepare_data` 可重新生成 data/processed/ 各数据集下的 train.jsonl 和 eval.jsonl。保留来源行号，添加指令和文本标签，训练集额外分配客户端编号。BoolQ 的转换数据沿用 CC BY-SA 3.0，原始作者和引用见 data/raw/boolq/README.md。数据卡许可未知的数据请先核实再分发。

默认按种子 42 打乱训练池，按提示文本忽略大小写和空白差异去重，排除与评估集重复的提示，再抽取 600 条轮流分给 30 个模拟客户端，每个 20 条。评估文件保留整个带标签的指定划分，不分客户端。这里仅准备干净基线，训练入口不自动执行评估。扩大样本量后需重新检查分词长度。

从项目根目录执行。基础模拟和聚合器只需 Python 3.11+ 与 NumPy。实模实验另需 requirements.txt 中的依赖和支持 BF16 的 CUDA 环境。

```powershell
$python = "$HOME/anaconda3/envs/fed/python.exe"
& $python -m unittest discover -s tests -v
& $python -m scripts.demo
& $python -m scripts.qwen
```

新环境先安装适配显卡的 PyTorch，再用 python -m pip install -r requirements.txt 安装依赖。所有入口支持 --config 和 --policy，例如以下命令。

```powershell
& $python -m scripts.demo --config configs/demo.toml --policy configs/defense.toml
```

## 目录和数据

- configs/defense.toml 控制两个实验共用的聚合策略。复制后修改 recover 或 gate 即可分别关闭共有投影回收或风险回退。
- configs/demo.toml 中 outliers 每个数字代表一层的合成离群客户端数。默认 controlled_scores=true 直接提供已知分数，专门验证决策。设为 false 才使用自动检测。
- configs/qwen.toml 指向本地模型与 UTF-8 JSONL 文件。参照 data/example.jsonl，每行提供 client、prompt、answer。相同 client 的样本属于同一客户端。默认只有五条干净算术样本，用于检查训练流程。
- scripts/ 只放实验入口。fedlara/defense.py 负责算法，adapters.py 负责拆装 LoRA，experiment.py 负责配置和记录。
- outputs/ 下每次运行独立保存配置、逐轮逐层日志 layers.jsonl 和最终模型。Qwen 保存 adapter/ 及客户端顺序 clients.json，模拟保存 global.npy。日志的 scores 和 weights 按客户端顺序排列，weights、recovered 和 candidate_norm 描述候选层，decision 才表示是否采纳。原始模型保持不变。

## 每轮如何更新

1. 每个客户端从同一全局适配器开始，独立初始化优化器。按 Transformer 块拼接这一块所有目标模块的 LoRA A/B 参数增量。默认 q_proj 和 v_proj 在本地 Qwen3.5-2B 上匹配 6 个完整注意力块。这里只做文本监督微调，损失仅覆盖回答和结束符。
2. aggregate_layer(previous, deltas, sizes, policy, scores=None) 输入旧层向量、K×D 增量、样本数和策略。可传入研究一的外部分数。默认按客户端间余弦距离中位数和对数范数计算偏离，用中位绝对偏差归一化，取较大的偏离 z，映射为 z/(3+z)。这是启发式相对分数，未做概率校准。
3. 分数达到 threshold 的更新才拆分。其余更新构成参考矩阵，用客户端 Gram 矩阵提取未中心化的前 rank 个有效右奇异方向。仅保留异常更新在该空间的投影，模长上限为参考模长中位数乘 clip_ratio。参考数低于 min_reference 或参考空间退化时丢弃异常更新。几乎为零的投影不参与加权。
4. 按样本量乘 (1−分数)^gamma 归一化加权，候选层等于旧层加权重归一化后的平均增量。无有效权重时保持旧层。
5. 用原始分数计算 R = a × 均值 + (1−a) × 异常比例，a 为 intensity_weight。开启 gate 时，R 达到 risk_limit 就保留旧层。未达到则采用候选层。下一轮从选定结果继续训练。

## 解释边界

本实现用服务器端投影近似共有成分，要求各客户端使用一致的 LoRA 参数坐标。直接拼接 A/B 的投影不等于对有效权重 BA 的投影。共享方向也可能包含异常。相对评分依赖可靠的多数参考，异常占多数时可能失效。风险只反映原始评分分布，未独立评估候选层质量。当前示例没有测量 ASR 或干净任务性能，不能据此推断防御效果。
