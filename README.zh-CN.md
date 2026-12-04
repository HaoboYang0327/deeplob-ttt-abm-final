# DeepLOB + Multi-signal TTT：ABM 历史 seed_1337

本项目以 **Puhti 历史 seed_1337 的 multi-signal v_next 实验**作为最终主结果。
保留 R0 基线、Plain、三种测试时训练策略和有监督 fine-tune 上界，覆盖
`r1/r2/r3` 三个偏移场景。主结果中的 S3 Macro F1 分别为 **0.600167、
0.424401、0.422090**。

历史输出已恢复 **56 份**，包括 15 份逐窗口预测、643,860 条预测记录和四个
已拟合辅助生成器。**四份历史模型权重未能恢复，因此不能直接加载历史模型
做新推理**；本仓库提供存档核验、分析和从头重新训练的完整入口。

这里的方案是 `legacy_vnext`：OFI、depletion、quote revision、pressure
persistence 四个当前窗口辅助任务。源码主体采用原研究仓库的可用归档快照
[`805270305b5d9f2663a48fab64b3d22c5345443e`](https://github.com/HaoboYang0327/Deeplob_ttt/tree/805270305b5d9f2663a48fab64b3d22c5345443e)
中的 `src/` 及四个 ABM train/infer/summarize/common 入口，并按最终单方案
做依赖裁剪。该 publication snapshot 是可核验的保留代码
基线，**不能称为已经证实的历史实际执行 commit**。

本文按上述保留实现说明模型与数据语义；原始设计中
的 microprice/QI/spread 四任务不是本版本的训练任务组合。

这是一个固定种子的实验交付，不据此宣称跨种子稳健性。**历史结果来源、保留
代码版本、数据来源和可执行环境分别记录**；当前代码能够执行该协议，不代表
已知历史精确执行 commit、完整软件环境，或保证重新训练得到相同权重和数字。

统一定稿方案见[项目最终设计计划](docs/plan_abm_ttt_final.md)，涵盖模型、数据、
辅助任务、流式 TTT、实验与验证设计。

当时的模型架构、数据处理和方案演进计划已收录在
[docs 文档导航](docs/README.md)，包括
[`plan_abm_ttt_v_next.md`](docs/archive/8052703/plan_abm_ttt_v_next.md) 和
[`v_next 四辅助任务工程设计`](docs/archive/8052703/plan_abm_vnext_aux_engineering.md)。
[归档索引](docs/archive/8052703/README.md)说明各篇历史计划与最终实现的对应关系及参数差异。

## 1. 目录和使用入口

以下目录仅保留历史 seed_1337 方案、数据、保留源码和已核验的历史输出。
模型权重缺失状态单独记录，不用重新训练的权重替代历史模型。

```text
README.md
pyproject.toml / uv.lock / .python-version
configs/final_seed1337.json             # 显式固定参数；通用 Python 默认值不全相同
data/results/                          # 固定 ABM 数据快照
  test_r0/episode_000 ... episode_079/
  test_r1/ ... test_r2/ ... test_r3/
vendor/lob_abm/                         # 固定版本的模拟器源码、上游 README 和 LICENSE
src/
  config/defaults.py
  data/{abm_dataset,mars_dataset,preprocessing}.py
  models/{deeplob,heads,combined}.py
  training/{multi_signal_aux_label,multi_signal_bundle,losses,trainer,metrics}.py
  ttt/{infer_multisignal,multi_signal_adapter,shift_detection,lr_gating,...}.py
scripts/
  train_abm_multisignal.py
  infer_abm_multisignal_ttt.py
  summarize_abm_results.py
  verify_historical_metrics.py          # 数据重建标签并核验全部历史主指标；无需权重
  final_seed1337.py / final_seed1337_exec.py
roihu/                                # 当前平台的 runtime、预检和 Slurm 入口
tests/                                # 所选数据、模型、训练、TTT 和命令检查
reference/seed_1337/                    # 历史指标、训练摘要及来源校验记录
results/seed_1337/                      # 56份已恢复历史输出；raw JSON以无损gzip存储
provenance/                             # 数据/源码/结果来源、缺失权重与压缩校验记录
SHA256SUMS                             # 实际交付文件校验；不包含此文件自身
```

本仓库使用 **uv**。安装与检查：

```bash
uv sync --locked
ABM_SAMPLE_SPLIT_DIR="$PWD/data/results/test_r0" uv run pytest -q
sha256sum -c SHA256SUMS
```

`uv.lock` 说明交付代码的可安装环境；它不能补全未保存的历史 Puhti 环境。
当前 Roihu runtime、FP32 wrapper 和编排脚本与归档数值源码分开记录来源，
其版本和导出哈希以 `provenance/source_manifest.json` 为准。
GPU 训练和流式推理在 Slurm 分配的计算节点执行，本地只做编排、单元测试和
轻量 smoke 检查。

## 2. 数据来源、目录和 schema

数据来自 [HaoboYang0327/lob_abm 的固定 results 快照](https://github.com/HaoboYang0327/lob_abm/tree/b547f508834860259e7ee29aced481da05e2a904/results)，
commit 为 `b547f508834860259e7ee29aced481da05e2a904`。该快照有 **968 个
文件**，包括四个 regime 的 320 个 episode，以及全局规则、汇总和诊断文件。
数据文件名、字节数和 SHA-256 应与 `reference/dataset/dataset_provenance.json`
逐项核对，不能只检查目录存在。

```text
data/results/test_r0/episode_000/
  lob.parquet                 # 模型输入的 LOB snapshots
  order_messages.parquet      # 完整委托消息；本方法不从该文件生成模型输入
  episode_meta.parquet        # episode 诊断与 validation_passed 统计
```

`lob.parquet` 的实际 schema 为 **45 列**：

| 列组 | 列名 | 类型与用途 |
| --- | --- | --- |
| 行标识与时间 | `snapshot_index`、`snapshot_time` | int64；时间单位不被当作标签 horizon |
| 顶层便利字段 | `best_bid`、`best_ask`、`mid_price` | float64；预处理从逐档 quote 重算所需值 |
| 十档报价 | `bid_k_price`、`ask_k_price`，k=1…10 | float64 |
| 十档数量 | `bid_k_size`、`ask_k_size`，k=1…10 | int64 |

读取保持 parquet 中的行顺序，episode 按目录名排序。`horizon=50` 指的是
**未来 50 个 snapshot**，不是 50 毫秒或 50 条 order message。

模拟器价格步长约为 0.01；代码仍通过 `infer_tick_size()` 从前两档有限价格
的最小正差推断实际 tick，不把文本中的 0.01 直接覆盖到计算结果上。

### 固定划分

每个 regime 的 80 个 episode 均使用相同的连续编号划分：

| 子集 | episode 编号 | 数量 |
| --- | --- | ---: |
| train | `000`–`059` | 60 |
| validation | `060`–`069` | 10 |
| test | `070`–`079` | 10 |

R0 用于训练公共基线；r1/r2/r3 的测试窗口用于 Plain 和 TTT。目标 regime
的 train/validation 只有在明确标为 supervised fine-tune 的上界分支中使用。

历史 R0 summary 记录 train 为 215,999 个窗口、validation 为 35,694 个窗口；
locked test counts 为：

| test regime | 窗口数 |
| --- | ---: |
| r0 | 35,994 |
| r1 | 33,158 |
| r2 | 26,982 |
| r3 | 68,632 |

## 3. 数据处理和主标签

数据路径是 `AbmDataset → MarsDataset → preprocess_episode`。`MarsDataset`
在此作为共享窗口实现使用；ABM 默认数量压缩系数为 10，不能误用其他数据源
的默认 2000。

### 40 维输入

每一行的特征按以下四个 **10 列块**拼接，不是买卖价格和数量交错排列：

```text
0:10   bid distance, levels 1–10
10:20  bid volume,   levels 1–10
20:30  ask distance, levels 1–10
30:40  ask volume,   levels 1–10
```

价格特征采用相对另一侧最优 quote 的 tick 距离：

```python
# bid 档位以 best ask 为参照，ask 档位以 best bid 为参照
tick_diff_bid = rint((best_ask - bid_k_price) / tick)
tick_diff_ask = rint((ask_k_price - best_bid) / tick)
distance = min(abs(tick_diff - 1), 20) / 20
volume = 1 - exp(-max(raw_size, 0) / 10)
```

最终特征为 float32。缺失价格距离使用 `-1`；数量缺失使用 `0`；特征块内的
正负无穷也按块的规则归一化处理。模型输入不包含绝对价格或 snapshot 时间。

### 三分类主标签

从窗口末行 `t` 的最优买卖价计算以 tick 为单位的 midprice，比较未来
`t+1` 到 `t+50` 的 **平均 midprice** 与当前 midprice：

```python
mid_tick[t] = (best_ask[t] + best_bid[t]) / (2 * tick)
diff = mean(mid_tick[t + 1 : t + 51]) - mid_tick[t]
tau = round(100 * log2(50 / 10)) / 1000   # 0.232，单位为 tick
label = 0 if diff < -tau else 2 if diff > tau else 1
```

主任务类别顺序为 `0=down`、`1=neutral`、`2=up`。标签使用的是未来均值，
不是第 50 个未来点的终值。临时 midprice 数组按源码执行非有限值填充。

窗口长度为 100、步长为 1，标签取窗口末行；窗口不跨 episode。T 行的
episode 最多有 `T - 100 - 50 + 1` 个候选窗口。默认仅保留输入 100 行中
best bid 和 best ask 都有限的窗口。该过滤不额外要求未来 50 行全部有效。

单个样本是 `x: (1,100,40)`、标量主标签，以及 `meta: (100,7)`；经
DataLoader 后分别为 `(B,1,100,40)`、`(B,)`、`(B,100,7)`。

### 当前窗口 side-channel

`compute_micro_meta()` 在归一化前计算七个原始/派生通道：

| 下标 | metadata 通道 |
| ---: | --- |
| 0 | microprice：由 best bid/ask 和对侧加权数量计算 |
| 1 | spread：best ask 减 best bid |
| 2 | 三档 queue imbalance：买侧三档深度减卖侧三档深度，再除以总深度加 epsilon |
| 3 / 4 | 原始 best bid size / best ask size |
| 5 / 6 | 原始 best bid price / best ask price |

metadata 在 episode 内以 float64 保存，返回窗口时转为 float32。它供辅助
标签构造使用，没有把七个通道拼成额外模型输入；主模型始终只接收 40 维。
缓存如启用，会记录预处理版本与参数，参数不兼容的 `.npz` 不直接复用。

## 4. 模型架构和参数

实现类为 `DeepLobWithMultiAux`，共享编码器为 `DeepLobBackbone`。以下
shape 以窗口 100、40 个输入特征为准，`B` 为 batch size。

每个 CNN block 包含三个卷积。各卷积后均为 BatchNorm2d(32) 和
LeakyReLU(negative_slope=0.01)；九个 CNN 卷积均 `bias=False`，不做 padding。

| 层序列 | kernel / stride | 输出 shape |
| --- | --- | --- |
| 输入 | — | `(B,1,100,40)` |
| block1 conv1，1→32 | `(1,2)` / `(1,2)` | `(B,32,100,20)` |
| block1 conv2，32→32 | `(4,1)` / 1 | `(B,32,97,20)` |
| block1 conv3，32→32 | `(4,1)` / 1 | `(B,32,94,20)` |
| block2 conv1，32→32 | `(1,2)` / `(1,2)` | `(B,32,94,10)` |
| block2 conv2，32→32 | `(4,1)` / 1 | `(B,32,91,10)` |
| block2 conv3，32→32 | `(4,1)` / 1 | `(B,32,88,10)` |
| block3 conv1，32→32 | `(1,10)` / 1 | `(B,32,88,1)` |
| block3 conv2，32→32 | `(4,1)` / 1 | `(B,32,85,1)` |
| block3 conv3，32→32 | `(4,1)` / 1 | `(B,32,82,1)` |

Inception 有 **四个分支**：

| 分支 | 实际层 | 输出 shape |
| --- | --- | --- |
| pool | MaxPool2d `(3,1)`、stride 1、padding `(1,0)` | `(B,32,82,1)` |
| 1×1 | Conv 32→64，kernel `(1,1)` | `(B,64,82,1)` |
| 3×1 | Conv 32→64 `(1,1)`；Conv 64→64 `(3,1)`、padding `(1,0)` | `(B,64,82,1)` |
| 5×1 | Conv 32→64 `(1,1)`；Conv 64→64 `(5,1)`、padding `(2,0)` | `(B,64,82,1)` |

这些 Inception 卷积保留 bias；分支内部没有额外 BN 或激活。按通道拼接后
是 **224 通道**：32 + 64 + 64 + 64。随后去掉末尾宽度维并转置，得到
`(B,82,224)`，输入单层、单向、hidden size 64 的 LSTM。取最终 hidden
state `(B,64)`，送入五个独立的 `Linear(64,3)`：一个 main head 与四个
auxiliary heads。输出为 logits；分类时才执行 softmax/argmax。

| 模块 | 参数数量 |
| --- | ---: |
| CNN block1 / block2 / block3 | 8,448 / 10,432 / 18,624 |
| Inception | 39,232 |
| LSTM | 74,240 |
| 共享 backbone 合计 | 150,976 |
| main head | 195 |
| 四个 auxiliary heads 合计 | 780 |
| 整个模型 | **151,951** |

模型没有加入额外 dropout、注意力层或残差结构。参数数量不包含 BatchNorm
running statistics 等 buffer。

## 5. 四个辅助任务和 100/80 双视图

每个完整窗口有 100 行。主任务使用全部 100 行；辅助输入将下标
`80:100` 的 20 行置零，保持 `(B,1,100,40)` shape。辅助标签由同一完整
窗口内部的 suffix 构造，不读取窗口之后的主任务结果。

```mermaid
flowchart LR
    X[当前100行窗口] --> FULL[完整视图]
    X --> MASK[80行prefix + 20行零mask]
    X --> LABEL[同窗口suffix伪标签]
    FULL --> BB[共享CNN + Inception + LSTM]
    MASK --> BB
    BB --> MAIN[主分类head]
    BB --> AUX[四个辅助heads]
    LABEL --> LOSS[辅助交叉熵]
    AUX --> LOSS
```

辅助 head 顺序固定，所有任务都是三分类 bucket：

| head | 任务 | 代码中的 score | 权重 |
| ---: | --- | --- | ---: |
| 0 | OFI | suffix 内十档买卖数量差分的深度加权和 | 0.15 |
| 1 | depletion | bid best queue 最大消耗减 ask best queue 最大消耗 | 0.35 |
| 2 | quote revision | suffix 中 best bid 与 best ask 逐步价格变化符号的总和 | 0.30 |
| 3 | pressure persistence | suffix 后10行平均 QI 减前10行平均 QI | 0.20 |

每个 score 按 `< -threshold → 0`、`> threshold → 2`、其余 `→ 1` 映射。
辅助类别表示该 score 的负、中性、正，不能把它们全部直接解释成主任务的
未来 down/neutral/up。

OFI 的实现先反变换 `volume = 1-exp(-raw/10)`，再按档位权重 `1/level`
累加买侧数量变化减卖侧数量变化；suffix 20 行贡献 19 个相邻变化。depletion
以第79行数量为锚，减去第80–99行的最小数量，分别截断到不小于零再取两侧差。
quote revision 累加价格变化的 `sign`，不是累加价格变化绝对幅度。

OFI、depletion、quote revision 的 neutral threshold 在训练子集上，以
绝对 score 的 0.33 分位数拟合；pressure persistence 固定为 0.03。
历史 R0 生成器记录：

```text
ofi_threshold       = 0.6250420808792114
depletion_threshold = 0.0
quote_revision_threshold = 0.0
pressure_persistence_threshold = 0.03
```

训练目标是主任务 CE 加上四个按表加权的辅助 CE。主 CE 使用完整视图，
辅助 CE 使用 masked 视图，二者共享 backbone 并在同一次 backward 中累加
梯度。不是把完整视图产生的辅助 logits 直接拿来代替 masked 视图损失。

## 6. 基线和 fine-tune 训练

| 参数 | 固定值 |
| --- | --- |
| seed | 1337 |
| optimizer | Adam |
| batch size / DataLoader workers | 64 / 0 |
| learning rate / weight decay | 0.0001 / 0.00001 |
| 最大 epoch / early-stop patience | 20 / 10 |
| scheduler | ReduceLROnPlateau，监测 validation 主任务 Macro F1，factor 0.5、patience 5 |
| gradient clipping | 全模型参数的 max norm 1.0 |
| checkpoint 选择 | validation 主任务 Macro F1 严格提高时保存 |

脚本依次设置 Python/NumPy/PyTorch seed、构造 loader、拟合辅助阈值、执行
标签分布审计，再构造模型和训练器。完整入口的执行顺序属于可重复运行协议，
不应把相同 seed 编号理解为可以任意重排这些随机数消耗步骤。

训练入口还检查各 regime 的当前窗口辅助类别分布。该审计使用 pseudo-label
分布；不以目标测试集 Accuracy/F1 调整参数。训练 loader shuffle，验证和测试
不 shuffle。

只训练一个 R0 baseline，供全部 Plain 和 TTT 分支共用。E2/E3/E4 分别在
r1/r2/r3 的 train/validation 上训练，初始化自 R0 权重，使用新训练优化器，
并在各自训练子集拟合辅助生成器。因此它们是 **目标标签可用时的有监督上界**。

## 7. 流式 TTT：检测、更新、接受与回滚

S1/S2/S3 使用相同主模型、数据、辅助生成器、检测与更新配置，只改变可更新
的参数集合：

| 策略 | `adapt_target` | 可更新参数 | 参数数 |
| --- | --- | --- | ---: |
| S1_BN | `bn_affine` | backbone 九个 BN 的 weight/bias | 576 |
| S2_BN_HEADS | `bn_aux_heads` | S1 + 四个 auxiliary heads | 1,356 |
| S3_BN_INC_HEADS | `bn_inception_aux_heads` | S2 + Inception 卷积 | 40,588 |

主 head 和 LSTM 参数冻结。整个推理模型保持 `eval()`，所以 BN 的 running
mean/variance 不更新；BN affine 参数仍可通过梯度更新。适配 backward 在
`cudnn.flags(enabled=False)` 内执行，保留通过 eval-mode LSTM 到所选参数的
梯度路径。

### 每个窗口的实际顺序

1. 从当前 x/meta 生成四个伪标签，对 masked 视图求加权辅助损失。
2. Plain 直接用完整视图预测；TTT 将辅助损失送入滚动检测器。
3. 检测器已处于 shifted/recovering 状态时，按当前 z-score 确定适配学习率。
4. 保存目标参数快照，尝试一步辅助更新，检查接受条件。
5. 接受时保留参数并更新 online pullback anchor；拒绝时恢复目标参数快照。
6. 将安全候选反馈给检测器，必要时重锚定；再用完整视图输出当前窗口预测。

因此主结果记录的是**当前窗口更新或回滚之后的预测**。适配函数不接收主任务
gold label；gold label 只用于离线计算测试指标。

### 固定控制参数

| 组件 | 配置 |
| --- | --- |
| detector | quantile；onset 0.99，release 0.80 |
| rolling buffer / warmup | 50 / 10 |
| onset freeze / confirm / recover | 5 / 1 / 1 |
| reanchor candidate capacity / blend | 10 / 1.0 |
| LR gating | `clip(z/3,0,1)`；eta 为 `max(1e-6,3e-5*gate)`；未激活shift时不更新 |
| 更新 | 每次触发创建新的 Adam，1 step，目标参数 gradient clip 1.0 |
| pullback | 所选参数相对 anchor 的平方差之和，系数 0.001；接受后更新 anchor |
| legacy 接受门 | 加权辅助损失严格降低；主预测 KL(post‖pre) 严格小于 0.1 |
| margin criterion | 关闭；不额外启用其他策略的类别平衡/翻转限制 |

检测状态为 `normal → shift_confirming → shifted → recovering → normal`。
阈值来自此前的滚动损失；warmup 之前不触发。在正常状态接纳损失，在 shift
阶段保护原 buffer；累计足够的已接受安全候选后，用候选重建基线。容量配置
为 10，统计文件中的 `candidate_buffer_size` 则是结束时的实际占用。

每个 regime/策略从相同基线新建独立运行实例。一个实例内部保持 episode 和
窗口次序，**不在 episode 边界重置 detector 或已接受的模型参数**。不能把
单条 TTT 流切成多个并行 shard，再当成同一个有状态实验汇总。

## 8. 历史 seed_1337 主结果

以下 15 行来自已与历史 Git LFS SHA-256 和大小核验的 `reference/seed_1337`
真实 `metrics.json`，Accuracy 和 Macro F1 都以 0–1 显示、保留六位小数。
它们不是当前平台重新训练后替换得到的数值。

| regime | 方法 | Accuracy | Macro F1 | 测试窗口数 |
| --- | --- | ---: | ---: | ---: |
| r1 | E0 / Plain | 0.580554 | 0.587451 | 33,158 |
| r1 | S1_BN | 0.587219 | 0.592126 | 33,158 |
| r1 | S2_BN_HEADS | 0.594728 | 0.603071 | 33,158 |
| r1 | S3_BN_INC_HEADS | 0.593643 | 0.600167 | 33,158 |
| r1 | E2 / Fine-tune | 0.661258 | 0.698288 | 33,158 |
| r2 | E0 / Plain | 0.387110 | 0.340664 | 26,982 |
| r2 | S1_BN | 0.465347 | 0.462650 | 26,982 |
| r2 | S2_BN_HEADS | 0.454229 | 0.450917 | 26,982 |
| r2 | S3_BN_INC_HEADS | 0.446446 | 0.424401 | 26,982 |
| r2 | E3 / Fine-tune | 0.690831 | 0.710095 | 26,982 |
| r3 | E0 / Plain | 0.273196 | 0.274358 | 68,632 |
| r3 | S1_BN | 0.433602 | 0.347027 | 68,632 |
| r3 | S2_BN_HEADS | 0.432495 | 0.343882 | 68,632 |
| r3 | S3_BN_INC_HEADS | 0.491316 | 0.422090 | 68,632 |
| r3 | E4 / Fine-tune | 0.757402 | 0.790162 | 68,632 |

S3 相对 Plain 的 Macro F1 增量分别为 +1.271563、+8.373716、+14.773193
个百分点。各 regime 最高的 TTT Macro F1 分别来自 r1 的 S2、r2 的 S1 和
r3 的 S3，因此同时保留三种策略的完整对照。fine-tune 的优势包含额外目标
训练标签，不与无目标主标签适配混为一谈。

除这两个主指标，原始 JSON 还保留辅助任务准确率、辅助损失与主错误的
Spearman、检测/适配/接受/回滚率、学习率、损失降低、KL 和预测类别计数。
当前实现的 loss–error 诊断将更新前辅助损失与最终主预测错误配对；辅助准确率
在该窗口更新前统计。诊断不是用测试主标签反向传播的适配目标。

已恢复的 **56 份历史输出**包括 15 份逐窗口 raw prediction JSON，解压后
合计约 **648 MB**、**643,860 条预测记录**，以及四个已拟合的辅助标签
生成器。raw JSON 在交付中以无损 gzip 存储，解压后恢复原始字节；其余
历史产物保持原始字节不变。来源与压缩前后校验值见 provenance manifest。
逐窗口 schema 本身未保存主任务 gold labels；本仓库已结合固定数据集独立
重建标签，完成全部主指标核验。核验读取数据的四个价格列，使用 8052703
归档实现的精确主标签与有效索引函数，严格按历史 raw 的 `sample_idx` 配对
标签和预测。**15 组评估、643,860 个样本的 30 个 Accuracy/Macro F1
均与历史 metrics 中的 Python float 精确相等**，不是仅在六位显示精度下
相等。这项核验无需模型权重、不执行模型推理，也不构建输入窗口张量。

在仓库根目录执行 CPU 核验；默认使用随包相对路径，并支持无损 gzip raw：

```bash
uv run -m scripts.verify_historical_metrics
# 另存本次核验报告（不会改写历史产物）
uv run -m scripts.verify_historical_metrics --output new_results/metric_check.json
```

该证据验证历史存档预测、随包数据重建标签与已报告指标的一致性。单独 raw
文件仍不足以重算主指标；完整核验依赖上述数据和标签/索引实现。

四份历史模型权重经过原仓库 Git LFS 的精确 SHA 请求和已知备份路径查询
仍未恢复；对应 LFS payload 请求返回 404。**本交付无法直接加载历史模型
进行新推理**。历史结果可按存档核验，也可按下述协议从头训练新模型；新训练
权重和结果应保存在新的输出目录，并保留其独立来源。

## 9. 在当前环境重新执行协议

先验证数据与已收录历史产物，再使用新的输出目录。下面的命令描述当前保留
实现的执行方式，不将一次新执行冒充为产生上述历史表格的原始运行。

```bash
# 本地/CPU：只打印固定 R0 训练命令，不执行训练
uv run -m scripts.final_seed1337 train --regime r0 \
  --data-root "$PWD/data/results" \
  --out-root "$PWD/new_results/seed_1337" --dry-run
```

Roihu 使用项目 `project_2022841`、ARM/aarch64 GPU 节点。代码与数据部署
之后，安装已校验的固定 uv，并通过 GPU 预检：

```bash
export PROJECT_ROOT=/scratch/project_2022841/deeplob_ttt
cd "$PROJECT_ROOT"
bash roihu/install_uv.sh
sbatch --export=ALL roihu/preflight.slurm
```

查看预检的 Slurm 状态、日志和 JSON，确认预检成功后再提交实验矩阵。
训练和推理通过 `roihu/runtime.sh` 的固定 PyTorch/Apptainer 环境与 uv 执行。
当前移植明确关闭 CUDA matmul/cuDNN TF32、使用 `highest` FP32，并记录
`precision.json`；这是当前可核查的运行设置，不是补写一份未知的历史环境。

在 **Roihu 登录节点的宿主机环境**预览完整依赖图对应的提交命令，再提交
**19 个单 GPU 数值任务**。`sbatch` 由宿主机调用，不放进 Apptainer 容器；
每个实际训练/推理任务再通过 Slurm 入口使用容器及 FP32 wrapper。

```bash
ABM_DATA_ROOT="$PROJECT_ROOT/data/results"
ABM_NEW_OUT=/scratch/project_2022841/deeplob_ttt_outputs/new_historical_seed1337_protocol

# 预览，不提交
tools/uv-0.11.6/uv run --no-project --python /usr/bin/python3 \
  python -m scripts.final_seed1337 submit \
  --data-root "$ABM_DATA_ROOT" --out-root "$ABM_NEW_OUT" --dry-run

# 正式提交；必须使用尚未提交过的全新输出目录
tools/uv-0.11.6/uv run --no-project --python /usr/bin/python3 \
  python -m scripts.final_seed1337 submit \
  --data-root "$ABM_DATA_ROOT" --out-root "$ABM_NEW_OUT"
```

依赖关系如下。`afterok` 使下游只在其上游成功后运行，R0 权重不在各评估
任务内重复训练：

```text
R0 baseline training (1 GPU task)
  ├─ r1/r2/r3 Plain evaluations (3 GPU tasks)
  ├─ r1/r2/r3 × S1/S2/S3 streamed TTT (9 GPU tasks)
  └─ r1/r2/r3 supervised fine-tune training (3 GPU tasks)
       └─ corresponding fine-tune evaluations (3 GPU tasks)
all 15 evaluations completed → CPU summary
```

合计四次训练、十五次评估。R0 完成后最多可有十五个互不依赖的单 GPU 任务
并行，实际并发取决于 Slurm 账户配额、队列和可用资源。单条 TTT 流始终按
顺序处理，不通过增大 batch 或切分窗口来占用多张 GPU。

确认全部十九个数值任务成功后，汇总使用 CPU，不另外提交 GPU 汇总任务：

```bash
source roihu/runtime.sh

ROIHU_USE_GPU=0 roihu_python -m scripts.summarize_abm_results \
  --out-root "$ABM_NEW_OUT"
```

`final_seed1337` 会将完整参数展开给 train/infer，显式固定 1337、窗口、辅助
阈值配置、权重和检测参数。不要以脚本通用默认参数替换该固定配置。若使用
本地 CPU 汇总，应先完整下载这次新执行的输出，再运行
`uv run -m scripts.summarize_abm_results --out-root <新执行输出目录>`。

这些现代入口用于重新执行协议。历史 Puhti 的精确环境未知，本次迁移到
Roihu 后的实际重跑也未获得与历史主结果一致的数值，因此当前命令不构成
重现历史表格的成功声明，也不承诺新训练的模型等于缺失的历史权重。

## 10. 结果、代码与数据的 provenance

| 来源层 | 应保存的证据 | 能说明什么 |
| --- | --- | --- |
| 历史指标 | 原始 metrics/stats/train summary、原 LFS OID/大小、恢复 manifest | 历史 seed_1337 报告的数值和配置记录 |
| 独立指标核验 | 固定数据重建标签、按 raw sample_idx 严格配对、30 个指标精确相等的核验报告 | 存档预测与随包数据的主指标一致；无需历史模型权重 |
| 历史权重/预测 | 已恢复预测与辅助生成器 payload、原 checkpoint SHA 或 LFS OID、恢复/缺失状态 | 预测已恢复，四份权重未恢复；不能用同名文件替代 |
| 保留代码 | 8052703 归档基线、逐文件 hash、导出后 hash 和裁剪/可移植转换说明 | 本交付数值代码的来源；不是历史执行 commit 的证明 |
| 固定数据 | lob_abm commit、968 文件的大小/SHA-256、episode/window/audit 指纹 | 本交付使用的数据快照 |
| 当前运行环境 | 独立版本的 runtime/wrapper/编排、Python/依赖锁、Roihu image/module、GPU/精度预检、命令和 job IDs | 在当前平台实际执行时的条件 |

历史 R0 summary 中，baseline checkpoint 的**期望 SHA-256**为：

```text
53a5c1e10e5ace2f8a147fc9ce683234541a683205e135abf609075a5c7a3874
```

这是**尚未恢复的历史 baseline 权重**的身份依据，不表示仓库内存在该权重，
也不表示任意名为 `best_checkpoint.pt` 的文件属于它。四份权重的精确 LFS
请求均返回 404，已知路径查询也未找到 payload；缺失清单与恢复查询证据
独立保存。不得将新平台训练权重放进旧模型名下。

已恢复的 56 份历史产物保持原始内容，其中 `train_summary.json` 中的
绝对 checkpoint/aux 路径原样保留。这些路径属于历史运行记录，在当前机器
上通常不存在，不能当作本地可用文件位置。独立 manifest 映射原来源路径与
交付存储路径；不改写 summary，也不生成 `train_summary.original.json`
副本。唯一的存储转换是 raw JSON 的无损 gzip，manifest 同时记录原始字节
及压缩文件的大小、SHA-256，并核验解压后哈希与原始文件一致。

历史实际执行的精确 commit、完整软件环境尚不能从现有小 JSON 唯一恢复。
发布后的代码 commit 不能反写成历史执行 commit。数据快照与旧运行之间有
episode、窗口数和辅助标签指纹支持，但没有记录的旧逐文件字节证据不补写
成已知。当前 README 的模型说明属于保留实现的事实，不是对未知旧环境的
准确重建承诺。

## 11. 对应代码和许可

- 架构：`src/models/deeplob.py`、`combined.py`、`heads.py`。
- 特征、主标签和有效窗口：`src/data/preprocessing.py`；样本索引与 metadata
  返回：`mars_dataset.py`；ABM 默认值和 episode 选择：`abm_dataset.py`。
- 辅助任务与顺序：`multi_signal_aux_label.py`、`multi_signal_bundle.py`。
- 双视图训练与 checkpoint 选择：`src/training/trainer.py`、`losses.py`，
  以及 `scripts/train_abm_multisignal.py`。
- 适配和接受/回滚：`src/ttt/multi_signal_adapter.py`；检测状态与重锚定：
  `shift_detection.py`；学习率：`lr_gating.py`；窗口时序：`infer_multisignal.py`。
- 评估指标和产物：`scripts/infer_abm_multisignal_ttt.py`、
  `summarize_abm_results.py`，以及历史 `reference/seed_1337`。
- 从数据重建标签、独立核验历史主指标：`scripts/verify_historical_metrics.py`。

`vendor/lob_abm/LICENSE` 保留模拟器源码的上游 MIT 原文及 copyright。
数据与代码来源见各自 manifest 和 `THIRD_PARTY_NOTICES.md`；不能由模拟器
的许可替本项目其他部分擅自设定一份新许可。
