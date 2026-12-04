# xOneTrans

OneTrans 序列表示诊断实验（1.1–1.4 退化诊断、2.1–2.3 Task-aware Gate、实验 3 双分支 NER 正则、实验 4 连续谱变换族）。

## 环境安装

```bash
source /thuir/wangyiyao/miniconda3/etc/profile.d/conda.sh
conda activate /thuir/wangyiyao/conda_envs/r4gr
python3 -m venv .venv
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt  
# 安装依赖（torch、pandas、pyarrow、scikit-learn、matplotlib）
```

## 数据准备

```bash
bash scripts/00_link_raw_data.sh              # 建立 data/raw 下 KuaiRand-1K/27K 原始数据软链接
bash scripts/01_preprocess_kuairand.sh --dataset 1k   # 预处理 KuaiRand-1K（追加 --debug 使用小样本上限）
bash scripts/01_preprocess_kuairand.sh --dataset 27k  # 预处理 KuaiRand-27K
```

## 运行实验

```bash
bash scripts/11_run_exp_1_1.sh --dataset 1k   # 实验 1.1：非序列特征数量（K=0/3/6/9/12）
bash scripts/12_run_exp_1_2.sh --dataset 1k   # 实验 1.2：非序列特征质量（q=1.0~0.0，含字段重要性 Q_j）
bash scripts/13_run_exp_1_3.sh --dataset 1k   # 实验 1.3：非序列特征类型（User/Context/TargetItem/All/None）
bash scripts/14_run_exp_1_4.sh --dataset 1k   # 实验 1.4：历史长度（可选，默认在 config/exp_1_4_length.py 中关闭）
bash scripts/21_run_exp_2_1_task_aware_gate.sh --dataset 1k   # 实验 2.1：Task-aware Residual Gate vs Baseline
bash scripts/22_run_exp_2_2_gate_ablation.sh --dataset 1k     # 实验 2.2：Gate 机制消融（Ungated/Fixed/Learned）
bash scripts/23_run_exp_2_3_gate_analysis.sh --dataset 1k     # 实验 2.3：Gate 分布/干预与历史打乱敏感性分析
bash scripts/31_run_exp_3_dual_branch.sh --dataset 1k         # 实验 3：双分支 OneTrans 与 High/Low NER 正则（默认 5 个条件）
bash scripts/33_run_exp_3_lambda_sweep.sh --dataset 1k        # 实验 3：按配置的 λ 列表跑 high_only/low_only/dual_split
bash scripts/34_summarize_exp_3.sh                            # 重建实验 3 的 summary.json / summary.csv / paired_deltas.csv
bash scripts/35_test_exp_3.sh                                 # 实验 3 结构、可微 NER 一致性、梯度方向与隔离性检查
bash scripts/41_run_exp_4_continuous_spectral.sh --dataset 1k # 实验 4：共享 OneTrans + 连续谱变换与 alpha 融合
bash scripts/42_summarize_exp_4.sh                            # 重建实验 4 的 summary.json / summary.csv / paired_deltas.csv
bash scripts/43_test_exp_4.sh                                 # 实验 4 谱变换、identity、单调性、共享参数与梯度检查
bash scripts/44_run_exp_4_2_low_alpha.sh --dataset 1k         # 实验 4.2：alpha<=1 的低 alpha 网格与融合对比
bash scripts/45_summarize_exp_4_2.sh                          # 重建实验 4.2 的 summary.json / summary.csv / paired_deltas.csv
bash scripts/46_test_exp_4_2.sh                               # 实验 4.2 配置、wrapper 与 7-node 模型检查
bash scripts/47_run_exp_4_3_continuous_representation.sh --dataset 1k  # 实验 4.3：连续 gate 密度 + Gauss-Legendre 积分 + 单次最后 Block
bash scripts/48_summarize_exp_4_3.sh                          # 重建实验 4.3 的 summary.json / summary.csv / paired_deltas.csv
bash scripts/49_test_exp_4_3.sh                               # 实验 4.3 配置、wrapper 与连续表示融合检查
bash scripts/20_summarize_results.sh          # 汇总全部结果到 results/metrics/summary.csv
```

实验 4 / 4.2 / 4.3 需要 Exp3 `single_baseline` 的最佳 checkpoint（默认路径见对应实验配置）；缺失时会明确报错，不会随机初始化基线。

正式实验将 `--dataset 1k` 替换为 `--dataset 27k`。所有脚本支持 `--seeds`、`--device` 透传，例如 `bash scripts/11_run_exp_1_1.sh --dataset 1k --seeds 2026`。

## 多卡训练（可选）

卡数不在代码中写死，由 torchrun 的 `--nproc_per_node` 指定（2/3/4 卡均可），共享服务器用 `CUDA_VISIBLE_DEVICES` 挑空闲卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29500 -m src.experiments.run_experiment --exp 1_1 --dataset 1k  # 用指定 4 卡跑实验 1.1
CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29501 -m src.experiments.run_experiment --exp 1_2 --dataset 1k  # 同时用另外 2 张卡跑实验 1.2（注意换 master_port）
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29502 -m src.experiments.run_experiment --exp 4 --dataset 1k  # 4 卡 DDP 跑实验 4
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29503 -m src.experiments.run_experiment --exp 4_2 --dataset 1k  # 4 卡 DDP 跑实验 4.2
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29504 -m src.experiments.run_experiment --exp 4_3 --dataset 1k  # 4 卡 DDP 跑实验 4.3
```

有效 batch（config/onetrans.py 的 batch_size=2048）在任意卡数下保持不变：micro batch = batch_size ÷ 累积步数 ÷ 卡数，全局梯度一致。

## 结果位置

- 指标：`results/metrics/<experiment>/<seed>.json` 与 `results/metrics/summary.csv`
- 图表：`results/figures/`
- 检查点：`results/checkpoints/<experiment>/<seed>/best.pt`
- 日志：`results/logs/<experiment>/<seed>.log`
- 实验 3 每次运行：`results/runs/exp_3_dual_branch_ner/<condition>/seed_<seed>/`（含 config.yaml、metrics_by_epoch.csv、loss_curves.csv、metrics_test.json、checkpoint_best_mix.pt、model_summary.json）
- 实验 3 多 seed 汇总：`results/metrics/exp_3_dual_branch_ner/{summary.json,summary.csv,paired_deltas.csv}`
- 实验 4 每次运行：`results/runs/exp_4_continuous_spectral/<condition>/seed_<seed>/`（含 config.yaml、spectral_basis.pt、metrics_by_epoch.csv、loss_curves.csv、metrics_valid.json、metrics_test.json、checkpoint_best.pt、model_summary.json、alpha_node_metrics.csv、alpha_weight_stats.json）
- 实验 4 多 seed 汇总：`results/metrics/exp_4_continuous_spectral/{summary.json,summary.csv,paired_deltas.csv}` 与 `results/metrics/summary_exp_4.json`
- 实验 4.2 每次运行：`results/runs/exp_4_2/<condition>/seed_<seed>/`（文件结构同实验 4）
- 实验 4.2 多 seed 汇总：`results/metrics/exp_4_2/{summary.json,summary.csv,paired_deltas.csv}` 与 `results/metrics/summary_exp_4_2.json`
- 实验 4.3 每次运行：`results/runs/exp_4_3/<condition>/seed_<seed>/`（文件结构同实验 4）
- 实验 4.3 多 seed 汇总：`results/metrics/exp_4_3/{summary.json,summary.csv,paired_deltas.csv}` 与 `results/metrics/summary_exp_4_3.json`
- 数据侧元数据（字段顺序、质量置换映射、字段重要性、UniRank 参考）：`data/metadata/`（属于实验数据定义，随数据而非模型输出）

## 实验 5 · 谱融合在四个 ranking baseline 上的迁移

在已预处理的 KuaiRand-1K 上运行以下命令。默认依次训练 HyFormer、MixFormer、EST、TokenFormer，每个模型使用 2026、2027、2028 三个种子。入口使用单进程单设备；多卡可用 `--models` 将不同模型分配到不同设备。

```bash
bash scripts/51_run_exp_5.sh --device cuda --skip-existing
```

每个模型先端到端训练，以验证集 AUC 选择 checkpoint，保存原始 baseline 的验证和测试指标。随后只用训练集有效历史 token 拟合该模型的谱基。各条件从同一模型、同一种子的 checkpoint 出发，冻结前缀，按相同训练预算更新末层和 CTR tower。数据切分、可用字段、点击标签、4 层深度和 64 维 token 沿用本项目配置。

| Backbone | 谱变换的位置 | 末层如何利用变换结果 |
| --- | --- | --- |
| HyFormer | 末层序列自注意力编码之前 | Global queries 读取编码后的历史，再与字段 token 做 query boosting。对 global tokens 取均值预测。 |
| MixFormer | 末层 cross-attention 内的序列 FFN 之前 | 字段 query 读取变换后的历史 K/V，经 output fusion 后取均值预测。 |
| EST | 末层 lightweight cross-attention 之前 | 历史同时进入字段交叉注意力和共享 FFN。读出拼接字段表示和有效历史的均值。 |
| TokenFormer | 最后一个滑窗注意力层之前，仅取两个分隔符之间的行为表示 | 将历史放回原位，由 target token 预测。每个样本的 SEP2 和 target 紧接有效历史，滑窗可读到最近行为。 |

模型交互层参考本项目已锁定的 [UniRank 源码](https://github.com/salmon1802/UniRank/tree/90bb99a60724e975ec565836266fd86dcad0039d/model_zoo)。输入适配本项目的历史 item/action 和当前样本字段，注意力排除历史 padding。EST 采用 UniRank 面向结构化特征的版本，省略依赖多模态特征的 Content Sparse Attention。TokenFormer 默认使用两层全因果注意力和窗口为 32、16 的两层滑窗注意力。

默认运行三个条件：

- `baseline_frozen_prefix` 用 α=1 做恒等变换，是检验谱融合增益的配对对照。
- `global_learned_expert_mix` 在 7 个 α 节点上分别执行同一个末层与预测塔，学习全局权重并融合点击概率，节点辅助损失权重为 0.1。
- `continuous_representation_mix` 用样本上下文计算 32 个 Gauss–Legendre 节点的权重，在谱基中融合表示，每个样本执行一次末层与预测塔。

默认 `--grid low` 对应 exp4_2 / exp4_3 的 α ∈ [0.125, 1]；`--grid wide` 使用 exp4 的 [0.5, 4]，连续积分也覆盖所选区间。两组共用原始 baseline checkpoint，分别汇总。可通过 `--conditions` 选择相应网格的固定 α、均匀或上下文专家融合、无辅助损失的专家条件、离散表示融合等。例如：

```bash
bash scripts/51_run_exp_5.sh --device cuda --models est --seeds 2026 --debug
bash scripts/51_run_exp_5.sh --device cuda --models hyformer mixformer --grid wide \
  --conditions baseline_frozen_prefix fixed_alpha_0.5 uniform_expert_mix \
  global_learned_expert_mix_noaux contextual_learned_expert_mix contextual_representation_mix
```

原始 baseline 指标位于 `results/runs/exp_5_1k_<model>/baseline/seed_<seed>/metrics.json`。查看 `results/metrics/exp_5_1k_<model>_<grid>/paired_deltas.csv` 中 `scope=test` 的 `primary.auc` 与 `primary.logloss` 行；差值按同一种子计算，AUC 为正、logloss 为负分别表示改善。`per_seed` 列保留每个种子的差值。`--debug` 使用独立目录。模型边界与梯度检查可用 `python -m tests.test_baseline_transfer` 运行。

## 实验 5.2 · 可微的条件谱变换

默认在预处理后的 KuaiRand-1K 上依次运行 OneTrans、HyFormer、MixFormer、EST、TokenFormer，种子为 2026、2027、2028。

```bash
bash scripts/52_run_exp_5_2.sh --device cuda --skip-existing
```

可以按模型分开运行。例如，先在 Mac 上用 MixFormer 和一个种子检查流程。

```bash
bash scripts/52_run_exp_5_2.sh --device mps --models mixformer --seeds 2026 --debug
```

各条件从同一 backbone、同一种子的预训练 checkpoint 出发。配置与数据签名匹配时复用实验 5 的对应 checkpoint，其他情况在实验 5.2 下预训练。谱基只用训练集的有效历史 token 拟合。微调时冻结前缀，用点击损失更新末层、预测塔和可学习的 α 参数。三个条件使用相同的末层和预测塔训练预算：

- `baseline_frozen_prefix` 固定 α=1，历史表示经过恒等变换。
- `global_learned_alpha` 为每个独立训练的模型学习一个 α。
- `contextual_learned_alpha` 根据每条曝光在前缀处的表示预测一个 α。推理只执行该 α 对应的谱变换和一次末层。

两个可学习条件都从 α=1 初始化。默认 α 的范围约为 0.125 到 8，参数在对数尺度上对称。使用 `--conditions` 可选择上述条件。入口按单进程单设备运行，`--models` 可用来把不同模型分配给不同设备。

每个模型的 `results/metrics/exp_5_2_1k_<model>/paired_deltas.csv` 记录同种子配对的 AUC 和 logloss 差值。表中还比较由上下文预测的 α、全局学习的 α，以及打乱样本间 α 后的预测。打乱时保留同一切分内的 α 分布，差值按原预测减打乱后的预测计算。每个可学习条件的 `alpha_stats.json` 记录验证集和测试集上的 α 分布。`--debug` 使用独立目录。

### RTX 3090 高吞吐运行

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/52_run_exp_5_2.sh --device cuda \
  --models onetrans --cuda-throughput --skip-existing
```

`--cuda-throughput` 从 micro-batch 512 和 4 次梯度累积起步，有效 batch 为 2048。此模式在 baseline 预训练和谱变换微调阶段都启用 BF16、fused Adam 和批量数据组装，评估沿用 FP32。可以用 `--cuda-micro-batch 256` 或 `--cuda-micro-batch 1024` 调整显存与吞吐，训练日志每轮提供 `train throughput`。服务器缺少可匹配的 baseline checkpoint 时，脚本会从头训练。此模式的结果和 checkpoint 目录带有 `_cuda_mb512` 等后缀，续跑时沿用同一 micro-batch 即可复用已完成的记录。

## 实验 5.3 和 5.4 · 谱形状消融与分段残差

在保存有 exp_5_2 原运行目录的服务器上执行以下命令。默认使用 KuaiRand-1K、种子 2026／2027／2028 与 CUDA micro-batch 512。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/53_run_exp_5_3.sh --device cuda --cuda-throughput --skip-existing
CUDA_VISIBLE_DEVICES=1 bash scripts/54_run_exp_5_4.sh --device cuda --cuda-throughput --models onetrans --skip-existing
CUDA_VISIBLE_DEVICES=2 bash scripts/54_run_exp_5_4.sh --device cuda --cuda-throughput --models mixformer --skip-existing
```

两组实验从 exp_5_2 的**预训练 checkpoint**重新微调末层，直接复用该实验保存的 **α=1 指标、训练集谱基与训练配置**。运行参数应选中同一套数据、种子和设备配置。脚本会检查源文件和签名，缺少或不匹配时停止。源运行目录需保留预训练 checkpoint、对应 `metrics.json`，以及 `baseline_frozen_prefix` 的配置、指标和谱基。每个新实验的 `reused_control.json` 记录复用来源。

**exp_5_3** 针对 OneTrans。三个新条件都以同一训练集中心为基准，谱变换用 FP32。

- `fixed_alpha_0.70710678` 使用旧的固定 α 变换。
- `matched_rms_scale` 整体缩放中心化表示，使校准集 RMS 与固定 α 条件一致。
- `preserved_rms_spectrum` 保留固定 α 所产生的谱形状，将校准集 RMS 恢复到原值。

**exp_5_4** 默认覆盖 OneTrans 和 MixFormer。两组各自学习三个全局增益，从 1 初始化，限制在约 0.9–1.1。真实谱基按显著奇异方向的排序分成三段。随机对照在同一个显著子空间内随机做正交旋转，使用相同的分段大小和增益上限。两个条件都保留非显著方向。

查看 `results/metrics/exp_5_3_1k_onetrans_cuda_mb512/paired_deltas.csv` 和 `results/metrics/exp_5_4_1k_<model>_cuda_mb512/paired_deltas.csv`。5.3 同时汇总三组与 α=1 的配对差值，以及三组之间的配对差值。5.4 汇总两种基底相对 α=1 的差值及真实基底相对随机基底的差值。`summary.json` 的 `transform_stats` 记录校准 RMS、实际残差强度和学出的分段增益。

## 实验 5.5 · OneTrans checkpoint 与末层微调流程交叉对照

在保存原预训练权重和 KuaiRand-1K 数据的机器上，先跑一个配对种子，再补齐三个种子。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/55_run_exp_5_5.sh --device cuda --seeds 2026 --skip-existing
CUDA_VISIBLE_DEVICES=0 bash scripts/55_run_exp_5_5.sh --device cuda --skip-existing
```

`--arm old_on_5_3` 读取 exp3 的 `single_baseline/seed_{seed}/checkpoint_best_mix.pt`，使用 exp_5_3 的单卡 CUDA BF16、micro-batch 上限 512 配置。`--arm new_on_4_2` 读取 exp_5_2 CUDA mb512 的 OneTrans 预训练权重，优先按原 identity 运行的 config.yaml 定位，使用 exp_4_2 的梯度累积、校准和评估配置。可单独用 torchrun 启动后一组以匹配原 exp_4_2 的卡数。默认依次运行两组，第二组沿用同一张卡。迁移权重后可传 `--old-checkpoint '/path/seed_{seed}/checkpoint_best_mix.pt'` 和 `--new-checkpoint '/path/seed_{seed}/checkpoint.pt'`。两组的输入均为谱干预前的权重。`--debug` 使用同一批权重，在小数据子集上微调并写入独立目录。

每个种子重新训练 α=1 和 α=0.70710678 两个条件，共享从本组 checkpoint 的训练集前缀拟合的谱基。两组各自输出 `results/metrics/exp_5_5_1k_<arm>*/paired_deltas.csv` 与 `summary.json`。查看 `primary.auc` 和 `primary.logloss` 的 valid/test 同种子差值，正值表示固定 α 的指标高于 identity。新权重搭配旧流程的目录名还记录设备类型和进程数。

## 实验 6 · 五种排序模型共用的可学习谱增益

OneTrans、MixFormer、TokenFormer、EST、HyFormer 都在最后一个 block 前对历史 token 使用同一个增益模块。每个模型和种子各自用训练集的有效历史 token 拟合谱基。训练时冻结前缀，用 CTR 损失训练末层、预测头和增益模块。谱增益由一个幂律和两个平滑修正项控制，另有一个独立参数控制中心化表征的 RMS。

| 条件 | 干预 |
| --- | --- |
| `baseline_frozen_prefix` | α=1 恒等变换 |
| `fixed_alpha_0.70710678` | exp_4_2 的固定谱变换 |
| `learned_spectral_gain` | 从恒等变换开始学习谱增益和整体 RMS |
| `warm_started_spectral_gain` | 从固定 α=0.70710678 开始学习同一族谱增益 |
| `learned_random_basis_gain` | 从恒等变换开始，在同一有效子空间的随机正交基上学习同样数量的参数 |
| `learned_scale_only` | 从恒等变换开始，只学习中心化表征的统一缩放 |

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/61_run_exp_6.sh --device cuda --cuda-throughput --seeds 2026 --skip-existing
CUDA_VISIBLE_DEVICES=0 bash scripts/61_run_exp_6.sh --device cuda --cuda-throughput --skip-existing
```

默认依次覆盖五种模型和三个种子。单进程使用一张卡，可用 `--models onetrans mixformer` 将模型分配到不同进程。匹配当前数据和训练配置时复用 exp_5_2 的预训练权重，缺少匹配文件时训练一套。也可通过 `--checkpoint-template 'results/runs/exp_3_dual_branch_ner/single_baseline/seed_{seed}/checkpoint_best_mix.pt' --models onetrans` 使用旧 OneTrans 权重。通用路径模板可以使用 `{model}` 和 `{seed}`。用 `--conditions` 选子集，或用 `--debug` 跑小规模检查。

每个模型输出 `results/metrics/exp_6_1k_<model>*/summary.json` 和 `paired_deltas.csv`。先逐模型看可学习谱增益相对恒等变换的配对 ΔAUC 和 Δlogloss。随机基和纯缩放对照用来判断收益是否来自谱方向的选择。汇总还记录实测 NER、校准 RMS 比值和学到的增益曲线系数。

### 四张 RTX 3090 并行运行

```bash
bash scripts/61_run_exp_6.sh --gpus 0 1 2 3 --cuda-micro-batch 512 --skip-existing
```

`--gpus` 启用单卡 CUDA BF16 训练，并将 5 个模型 × 3 个种子拆成 15 个独立任务。每张卡一次跑一个任务，结束后自动领取下一项。每个任务包含该模型和种子下的所有选定条件，共用预训练权重和训练集参考谱。GPU 编号使用 `CUDA_VISIBLE_DEVICES` 的编号，默认按 PCI 总线排序。任务失败会列在最后，可用 `--models`、`--seeds` 和 `--skip-existing` 补跑。

有效 batch 保持 2048，学习率保持 0.001。micro-batch 512、1024、2048 分别对应 4、2、1 次梯度累积。512 有利于复用匹配的 exp_5_2 CUDA mb512 权重。要测更大 batch 的收益，可在固定同一份预训练权重后，用一个较慢的 backbone、一个 seed 和一个条件试 1024 或 2048。比较日志的 `train throughput` 和峰值显存，再用同一批量设置跑齐各对照。不同 micro-batch 会写入不同结果目录，也会影响默认预训练权重的复用。

### 实验 6.1 和 6.2 · 旧 OneTrans 正对照与 EST 强度匹配

```bash
bash scripts/62_run_exp_6_followups.sh --gpus 0 1 2 3 --cuda-micro-batch 512 --skip-existing
```

这个命令把两个实验的 6 个「实验 × seed」任务放进同一个四卡队列。每个任务独占一张卡，完成后领取下一项。沿用 CUDA BF16、有效 batch 2048 和种子 2026／2027／2028。也可在脚本后指定 `--exp 6_1` 或 `--exp 6_2` 单独跑，单个实验默认有三个 seed 任务。

- **exp_6_1** 使用 exp3 的旧 OneTrans `single_baseline/seed_{seed}/checkpoint_best_mix.pt`，保持 exp6 CUDA mb512 微调流程，比较恒等、固定 α=0.70710678、从恒等开始学谱增益和从固定 α 热启动四组。旧权重路径迁移后，可单独启动 6.1 并传 `--checkpoint-template '/path/seed_{seed}/checkpoint_best_mix.pt'`。
- **exp_6_2** 在 EST 上做两档配对。对每档分别运行真实谱基和两种固定随机旋转，各学习两个形状参数。所有变换组的中心化训练参考 RMS 比值固定为 1，变换残差的参考 RMS 比值固定为 5% 或 10%。恒等组提供相同整体 RMS 的零形状基线。验证和测试集额外记录实际 RMS，便于检查匹配是否迁移到评估集。优先复用匹配的 exp6 或 exp_5_2 EST 预训练权重。

查看 `results/metrics/exp_6_1_1k_onetrans_cuda_mb512/paired_deltas.csv` 和 `results/metrics/exp_6_2_1k_est_cuda_mb512/paired_deltas.csv`。6.2 表内还包含每档真实谱基与两种随机旋转的同种子直接比较。

### 实验 6.3 和 6.4 · 固定方向扫描与可学习强度

```bash
bash scripts/63_run_exp_6_strength.sh --gpus 0 1 2 3 --cuda-micro-batch 512 --skip-existing
```

默认用 CUDA BF16、有效 batch 2048 和三个种子。6.3 的 EST 与 6.4 的 EST、新 OneTrans 共九个任务，由四张卡动态领取。也可在脚本后指定 `--exp 6_3` 或 `--exp 6_4` 单独运行。

- **exp_6_3** 在 EST 上用 6.2 的初始谱方向，比较 0%、2.5%、5%、10% 的校准残差 RMS。每组重训末层和预测头。另有一组从同一个 5% 变换起步，仅在固定强度下继续学习形状。用它和固定 5% 的配对差值判断学习方向是否带来额外收益。
- **exp_6_4** 从精确恒等开始学习有符号强度。零强度处的梯度可以更新强度，训练后也可以回到零。真实谱基和随机基都测试 5%、10% 两档上限，保持整体参考 RMS 比值为 1。正增益约束可能收紧个别校准谱上的有效上限，实际值与学到的强度均写入汇总。模块支持全部五个 backbone，默认先在 EST 和沿用 exp6 权重的新 OneTrans 上验证。可用 `--exp 6_4 --models onetrans --checkpoint-template '/path/seed_{seed}/checkpoint_best_mix.pt'` 单独验证旧 OneTrans。

各组输出 `summary.json` 与 `paired_deltas.csv`。6.4 的 `validation_selection` 对每个 seed 用验证 AUC 在恒等和两档真实谱基间选出 checkpoint，平局选恒等，再报告所选 checkpoint 的测试差值。随机基作为同档配对对照。

### 实验 6.5 · 分离强度学习、方向学习与验证集回退

```bash
bash scripts/64_run_exp_6_5.sh --gpus 0 1 2 3 --cuda-micro-batch 2048 --skip-existing
```

默认覆盖 EST 和新 OneTrans 各三个 seed。六个任务共用四卡队列。每个模型和种子的所有条件共用预训练 checkpoint、训练集参考谱和末层训练预算。优先复用匹配的 exp_6_4、exp6 或 exp_5_2 预训练权重，也可用 `--checkpoint-template` 固定来源。

四个真实谱基条件从同一个 **2.5%** 参考残差 RMS 起步，分别固定变换、只学强度、只学方向、联合学习。四组共用相同的 5% 强度上限和方向约束。另有恒等对照、同为 2.5% 的随机基只学方向对照，以及从恒等起步的联合学习组。所有变换保持整体训练参考 RMS 比值为 1。

各模型的结果在 `results/metrics/exp_6_5_1k_<model>_cuda_mb2048/`。在 `paired_deltas.csv` 核对各学习因素相对固定变换的收益和联合学习相对单因素的收益。汇总里的 `validation_selection` 只在恒等和 2.5% 起步的联合学习组间用验证 AUC 选择，平局回退恒等。`test_delta_vs_ungated` 使用同一联合学习 checkpoint 作对照，直接记录加上回退策略后的变化。

### 实验 6.6 · 五模型同强度方向对照

```bash
bash scripts/65_run_exp_6_6.sh --gpus 0 1 2 3 --cuda-micro-batch 2048 --skip-existing
```

默认覆盖 OneTrans、MixFormer、TokenFormer、EST、HyFormer 和种子 2026／2027／2028，共 15 个四卡排队任务。每个模型和种子从同一个预训练 checkpoint 开始，四组都微调末层和预测头。优先复用匹配的 exp_6_5 预训练权重，权重迁移后可用 `--checkpoint-template` 指定来源。

- `baseline_frozen_prefix` 使用恒等变换。
- `fixed_spectral` 使用固定的初始谱方向。
- `learn_direction_only` 从同一个真实谱方向起步，只学习方向。
- `learn_random_direction_only` 在同一显著子空间的随机正交基上学习方向。

后三组沿用 exp_6_5 的增益参数化，在训练参考谱上保持 **2.5%** 残差 RMS 和 **1.0** 整体 RMS 比值。结果写入 `results/metrics/exp_6_6_1k_<model>_cuda_mb2048/`。`paired_deltas.csv` 汇总四组的六种两两比较，`summary.json` 还记录验证集、测试集的实测扰动强度。
