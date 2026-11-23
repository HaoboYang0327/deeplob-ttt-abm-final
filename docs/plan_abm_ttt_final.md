# 项目最终设计计划：ABM DeepLOB 多信号 TTT（历史 seed_1337）

本计划将[十篇历史设计文档](archive/8052703/README.md)归并为一套定稿设计，
描述本仓库保留的 `legacy_vnext` 实现和历史 Puhti `seed_1337` 主结果。
它给出各阶段实际采用的接口、算法、参数和验证方式，供阅读代码、核验存档及
重新执行协议使用。

具体计算以保留源码为依据，显式运行参数见
[final_seed1337.json](../configs/final_seed1337.json)，历史数值见
[结果汇总](../results/seed_1337/summary/abm_results.csv)。旧计划中的不同默认值、
候选任务和早期实验编号按本文的决策记录归并。

## 1. 目标与最终范围

研究目标是在 ABM 订单簿分布发生变化时，用当前已观测窗口中的自监督信息，
触发受约束的测试时参数更新，改善未来 mid-price 三分类。

最终实验保留五类对照：R0 模型的直接推理 Plain、三种参数范围的 TTT，以及
使用目标 regime 训练标签的 supervised fine-tune。每个 `r1/r2/r3` 有五行
评估，合计十五行；主随机种子固定为 **1337**。

纯 TTT 分支使用当前窗口的 `x/meta`，不把窗口之后的主标签传给 adapter。
fine-tune 使用额外目标训练标签，单独标为有监督上界对照；这是一种实验角色，
并非其性能必然高于所有 TTT 的理论保证。

最终辅助任务按固定顺序为：

```text
OFI sign → depletion → quote_revision → pressure_persistence
weights = 0.15, 0.35, 0.30, 0.20
```

任务选择的动机是同时保留数量变化、最佳队列消耗、报价移动和压力变化四种
局部动态，用于学习与未来价格分类有关的共享表示。它们与主任务的相关性和
适配收益需要由实际诊断与对照实验检验，不能仅凭微观结构动机视为已证结论。
S1→S2→S3 逐步增加可更新参数，用于比较归一化校准、辅助头重估和局部特征
调整的作用；检测、pullback 与接受门共同约束更新频率和幅度。

本方案没有采用 delayed-label、first-passage、multi-horizon、boundary-repair
或 advanced 分支。早期 microprice/QI/spread 任务和 OFI acceleration 建议保留在
历史设计档案中，当前训练与 TTT 使用上述四任务。

## 2. 数据与信息流

### 2.1 数据身份与划分

数据为 `lob_abm` 提交
`b547f508834860259e7ee29aced481da05e2a904` 的固定 `results` 快照，包含
968 个文件、四个 regime、每个 regime 80 个 episode。`lob.parquet` 有
45 列；完整原始数据、委托消息和 episode metadata 均随仓库保存。

| 集合 | episode 编号 | 用途 |
| --- | --- | --- |
| train | `000–059` | R0 公共基线；或对应目标 regime 的 supervised fine-tune |
| validation | `060–069` | 对应训练分支的 checkpoint 选择和学习率调度 |
| test | `070–079` | 顺序评估 Plain、TTT 和 fine-tune 模型 |

R0 基线在 r0 训练。r1/r2/r3 的每个 Plain、S1、S2、S3 分支共用该 R0 模型和
R0 训练子集拟合的辅助生成器。每个目标 fine-tune 从 R0 权重初始化，但在自身
目标训练子集重新拟合辅助生成器，并使用自身 validation 选择模型。

固定测试窗口数为 r0 **35,994**、r1 **33,158**、r2 **26,982**、r3 **68,632**。
R0 训练与验证窗口数分别为 **215,999**、**35,694**。保持 episode 和原始行的
顺序；本协议不另按旧计划中的质量筛选建议删除固定数据中的 episode。

### 2.2 40 维模型输入与 7 维 side-channel

每个 snapshot 的 40 维输入由四个十列块组成：

```text
bid_distance[1..10] | bid_volume[1..10] | ask_distance[1..10] | ask_volume[1..10]
```

tick 从各 episode 的原始前两档有限价格推断。价格特征是相对另一侧最优报价的
tick 距离，经四舍五入、减一、取绝对值、截断至 20 后除以 20；缺失价格距离
记为 -1。数量采用 `1 - exp(-max(raw_size, 0) / 10)`，缺失数量记为零。
输出特征为 float32，不拼入绝对价格、时间或未来标签。

额外 metadata 顺序固定为：

```text
microprice, spread, QI,
raw_bid1_size, raw_ask1_size, raw_bid1_price, raw_ask1_price
```

QI 使用原始前三档数量计算买卖不平衡；metadata 在预处理时以 float64 计算，
Dataset 返回窗口时转 float32。它用于构造辅助标签，**不作为新增七列输入送入
backbone**。单样本接口为 `x=(1,100,40)`、标量 `y_main`、`meta=(100,7)`。

### 2.3 主标签与有效窗口

窗口长度 W=100，步长为一；在窗口末帧 t 对未来 H=50 个 snapshot 的平均
midprice 分类。midprice 和阈值均以 tick 为单位：

```python
mid_tick[t] = (ask1[t] + bid1[t]) / (2 * tick)
score = mean(mid_tick[t + 1 : t + 51]) - mid_tick[t]
tau = 0.232
y_main = 0 if score < -tau else 2 if score > tau else 1
```

类别顺序为 down / neutral / up，相等归 neutral。H 表示 snapshot 数；标签
不是未来第 50 帧终值，也不是收益率。非有限 midprice 按源码填充。

候选 start 为 `0…T-W-H`，窗口不跨 episode。默认有效性只要求输入 100 帧的
best bid/ask 价格有限；不额外要求未来 50 帧全部有效，也不把所有档位、正价差
或完整非空订单簿作为新增筛选条件。主标签用于训练和离线评估，纯 TTT 不使用它。

## 3. 模型架构

模型采用共享 `DeepLobBackbone` 和五个独立分类头，总参数 **151,951**。

```mermaid
flowchart LR
    X[Current window 100 x 40] --> FULL[Full view]
    X --> MASK[Prefix 80 plus zero suffix 20]
    X --> LABEL[Four current-window labels]
    FULL --> ENC[CNN plus Inception plus LSTM]
    MASK --> ENC
    ENC --> MAIN[Main head 64 to 3]
    ENC --> AUX[Four auxiliary heads 64 to 3]
    LABEL --> LOSS[Weighted auxiliary CE]
    AUX --> LOSS
```

| 阶段 | 结构 | 输出 shape |
| --- | --- | --- |
| 输入 | 四组 LOB 特征 | `(B,1,100,40)` |
| CNN block1 | 首卷积 `(1,2)`、stride `(1,2)`；再两次 `(4,1)` | `(B,32,94,20)` |
| CNN block2 | 首卷积 `(1,2)`、stride `(1,2)`；再两次 `(4,1)` | `(B,32,88,10)` |
| CNN block3 | 首卷积 `(1,10)`；再两次 `(4,1)` | `(B,32,82,1)` |
| Inception | 四分支：pool 保留 32 通道，其余三分支各 64 通道 | `(B,224,82,1)` |
| LSTM | 转成 `(B,82,224)`；单层、单向，hidden size 64 | 最终 hidden `(B,64)` |
| 分类头 | 一个 main、四个 auxiliary，均为 `Linear(64,3)` | 每头 `(B,3)` logits |

九个 CNN 卷积均无 bias，每层后接 BatchNorm2d 和 LeakyReLU(0.01)。Inception
三条卷积分支分别为 1×1、1×1 后接 3×1、1×1 后接 5×1；卷积保留 bias，
分支内不另加 BN 或激活。拼接通道为 `32+64+64+64=224`。

LSTM 每次 forward 独立处理一个窗口，没有跨窗口传入 hidden/cell。后续所述
流式状态连续性指 detector、参数、候选损失及 anchor，而非 LSTM 隐状态。

## 4. 四个辅助任务与双视图

主任务使用完整 100 帧。辅助分支复制 x 并把 `[80:100)` 全部置零，仍保持
100 帧 shape；辅助标签则从同一个已观测完整窗口及其 metadata 构造。
因此辅助目标让前 80 帧的表示预测该窗口后 20 帧中的动态；到推理时刻，整个
100 帧都已经观测到，可以取得该自监督信号，未来主标签仍不可用。

以下索引从零开始，prefix=`[0:80)`，suffix=`[80:100)`：

| head | 分数定义 | 权重 |
| ---: | --- | ---: |
| 0 / OFI | 近似反变换 suffix 的十档压缩数量，累计每档相邻 `Δbid−Δask`，档位权重 `1/level` | 0.15 |
| 1 / depletion | `max(bid_size[79]−min(bid_size[80:100]),0)` 减去 ask 侧同式 | 0.35 |
| 2 / quote_revision | suffix 内两侧最佳价相邻变化符号之和 | 0.30 |
| 3 / pressure_persistence | `mean(QI[90:100])−mean(QI[80:90])` | 0.20 |

OFI 和 quote revision 仅包含 suffix 内部的 19 步变化，不含 `79→80`。
OFI 在本实现中是数量变化代理，没有按报价变化条件计算标准逐事件 OFI。
数量近似反变换保留 float32 压缩与饱和的影响；实现中的逐步累计不改写成原始
数量直接计算或端点相减。`ofi_mode=cumulative` 时，`ofi_tail_len=50` 不参与该
分数计算。quote revision 累加变化方向，不累加变化幅度。

depletion 使用原始最佳档数量，正分数表示 bid 侧相对 prefix 锚点的数量下降
更大；pressure persistence 使用 suffix 两半的平均 QI 差。四个辅助类别统一为
score 的负 / 中性 / 正，不能全部直接解释为主任务的未来跌 / 平 / 涨。

OFI、depletion、quote revision 的阈值分别取训练有效窗口 `abs(score)` 的
0.33 分位数，包含零值并按窗口汇集；pressure persistence 阈值固定为 **0.03**。
映射规则为 `< -threshold → 0`、`> threshold → 2`、其余 `→ 1`。
推理只加载已拟合生成器，不在测试流重新拟合标签阈值。

训练中用完整视图计算主 CE，用 masked 视图计算四个辅助 CE；一次 backward
共同更新共享模型：

```text
L_train = CE_main + 0.15*CE_ofi + 0.35*CE_depletion
                     + 0.30*CE_quote_revision + 0.20*CE_pressure_persistence
```

## 5. 离线训练与模型路由

| 配置 | 最终值 |
| --- | --- |
| seed / batch / workers | `1337 / 64 / 0` |
| optimizer / learning rate / weight decay | `Adam / 1e-4 / 1e-5` |
| max epochs / early-stop patience | `20 / 10` |
| scheduler | validation 主 Macro F1，ReduceLROnPlateau，factor 0.5、patience 5 |
| gradient clipping | 全模型 max norm 1.0 |
| checkpoint 选择 | validation 主 Macro F1 严格提高时保存 |

入口先设置 Python/NumPy/PyTorch seed，建立 loader，拟合辅助阈值并做标签
分布审计，再构造模型及训练器。训练 shuffle，validation/test 保持顺序。
保留入口在训练前还对 r0/r1/r2/r3 的 test 子集（070–079）做跨 regime 辅助标签
审计：读取这些窗口的 `x/meta`，不使用未来主标签。该审计中任一辅助类别占比
低于 0.10 时，入口保存检查结果并停止训练；neutral 占比超过 0.60 等情况记录
为 soft warning。这个 hard gate 不适用于另行记录的 train/validation 标签审计。
四份历史训练摘要中的 hard check 均为 passed，同时保留若干 neutral 占比较高
的警告；不将其写成所有类别都理想均衡。

R0 训练一次，供全部九个 TTT 和三个 Plain 评估共用。三个目标 fine-tune
各自从 R0 权重初始化，建立新训练优化器，在各自 `000–059` 拟合新的辅助
生成器、用 `060–069` 验证。它们的测试只加载对应模型与生成器，不与 R0 路由混用。

## 6. 流式 TTT 算法

### 6.1 参数范围

| 策略 | `adapt_target` | 更新范围 | 参数数 |
| --- | --- | --- | ---: |
| S1_BN | `bn_affine` | 九个 BN 的 affine weight/bias | 576 |
| S2_BN_HEADS | `bn_aux_heads` | S1 加四个辅助 heads | 1,356 |
| S3_BN_INC_HEADS | `bn_inception_aux_heads` | S2 加 Inception 卷积 | 40,588 |

主 head 与 LSTM 始终冻结，S1/S2 的 Inception 也冻结。TTT 全程保持 `eval()`，
BN running statistics 不更新；对辅助损失的 backward 临时关闭 cuDNN，以支持
梯度通过 eval-mode LSTM 到达所选参数。训练阶段仍按正常 train/eval 模式切换。

### 6.2 当前窗口的执行顺序

以下为逻辑伪代码，实际入口见 `MultiSignalTTTInference.process_window`：

```text
m_pre = weighted_aux_CE(masked_view(x), aux_labels(x, meta))
if mode == 'plain':
    return predict_main(full_view(x))

det = detector.detect(m_pre)        # 先推进当前窗口的状态
gate = lr_gating(det.z_score, det.is_shifted)
if gate.should_adapt:
    snapshot = clone(selected_parameters)
    aux_before, p_before = evaluate_current_window()
    optimizer = new_Adam(selected_parameters, lr=gate.eta)
    step(weighted_aux_CE + 0.001 * pullback_loss)   # 固定一步
    aux_after, p_after = evaluate_current_window()
    accepted = aux_before - aux_after > 0 and KL(p_after || p_before) < 0.1
    if accepted:
        pullback_anchor = clone(selected_parameters)
    else:
        restore_selected_parameters(snapshot)
    detector.observe_outcome(aux_after if accepted else m_pre, accepted)
else:
    detector.observe_outcome(None, False)
return predict_main(full_view(x))  # 更新或回滚之后的预测
```

这里的 `evaluate_current_window()` 同时计算 masked 视图的辅助 CE 和完整视图
的主概率。KL 使用按源码下限截断后的概率；辅助接受门不把 pullback 正则项算入
辅助 CE。拒绝恢复到本次尝试之前的所选参数，不恢复到初始 checkpoint，也不
回滚 detector 的状态。每次新建 Adam，不跨尝试保留优化器动量。

### 6.3 检测、学习率和重锚定

| 配置 | 最终值或含义 |
| --- | --- |
| 推理 batch / window 顺序 | `1`；不 shuffle、不分片单条状态流 |
| rolling buffer / warmup | `50 / 10`；用此前已接纳的损失统计量检测 |
| onset / release | 当前辅助损失 `> Q99` 进入 shift；`<= Q80` 释放 |
| confirm / recover | `1 / 1`；固定协议通常直接 `normal ↔ shifted` |
| LR gating | `g=clip(z/3,0,1)`；shift 激活时 `eta=max(1e-6,3e-5*g)` |
| adapt steps / optimizer / clip | `1 / 新建 Adam / 所选参数 max norm 1.0` |
| pullback / online anchor | 系数 `0.001`；接受后将 anchor 更新到已接受参数 |
| legacy 接受门 | 当前窗辅助 CE 严格降低，且主概率 `KL(post‖pre)<0.1` |
| margin / 其他 anti-collapse 门 | 关闭或不参与当前 legacy 判定 |
| candidate capacity / blend | `10 / 1.0` |

当前窗口先 detect，再决定是否适配：onset 当窗即可更新；release 当窗回到 normal
便停止更新。实现还支持 `shift_confirming/recovering`，但固定 confirm/recover=1
不会停留在这两个中间状态。shift 激活时，即使 g 为零，仍使用 eta_min 更新。

`freeze_k=5` 指五次 `maybe_append` 调用，不等同于接下来五个时间窗口。
shift 活跃时保护原 rolling buffer，倒计时只有在调用该接纳函数时推进。

在 shift 期间累计十个已接受更新的 post-update masked 辅助损失后重锚定；
拒绝更新不会清空已有候选，回到 normal 或成功重锚定时清空。blend=1 用这十个值替换
rolling baseline，不补满五十项；同时清除 freeze。它不改变当前 detector state，
新的 baseline 从下一窗检测起生效。该候选缓冲与 adapter 的 gate-window 历史
结构不同，当前 legacy 接受门只检查当前窗口。

每个 regime/策略都从其 R0 模型新建独立状态。单次运行内部跨 episode 保留
检测器、候选、已接受权重和 anchor，`reset_on_episode_boundary=false`。

## 7. 实验矩阵、执行与产物

| 阶段 | 数量 | 依赖与作用 |
| --- | ---: | --- |
| R0 baseline | 1 次训练 | 产生公共初始化和 R0 辅助生成器 |
| 目标 fine-tune | 3 次训练 | 依赖 R0；使用对应目标 train/validation 标签 |
| Plain | 3 次评估 | R0 模型，分别在 r1/r2/r3 直接推理 |
| TTT S1/S2/S3 | 9 次评估 | R0 模型和生成器；独立顺序状态流 |
| E2/E3/E4 fine-tune | 3 次评估 | 依赖对应目标模型；有监督上界对照 |

合计 **4 次训练、15 次评估、19 个数值任务**。R0 完成后，可并行运行三个
fine-tune 训练和十二个 R0 评估；对应 fine-tune 评估在其训练完成后放行。
每条计算流使用单 GPU，保持训练 batch64、推理 batch1。汇总为 CPU JSON/CSV
操作，不占 GPU。执行命令与 Slurm 使用方式见[运行说明](../README.md#9-在当前环境重新执行协议)。

每行保留主任务 Accuracy/Macro F1、辅助准确率、检测/适配/接受/回滚统计、
学习率、辅助损失变化、主概率 KL 和预测类别计数。Spearman 诊断为标签相关，
以及逐样本更新前辅助损失与最终主预测错误相关，不是参数梯度向量的相关性。

## 8. 历史主结果与验证要求

主结果固定为历史 Puhti seed_1337。以下为存档 Macro F1：

| 方法 | r1 | r2 | r3 |
| --- | ---: | ---: | ---: |
| Plain | 0.587451 | 0.340664 | 0.274358 |
| S1_BN | 0.592126 | 0.462650 | 0.347027 |
| S2_BN_HEADS | 0.603071 | 0.450917 | 0.343882 |
| S3_BN_INC_HEADS | 0.600167 | 0.424401 | 0.422090 |
| Supervised fine-tune | 0.698288 | 0.710095 | 0.790162 |

S3 相对 Plain 的 Macro F1 提升分别为 **1.271563、8.373716、14.773193 个
百分点**。r1、r2 的最佳 TTT 分别为 S2、S1，所以三种适配范围均保留完整对照，
不把 S3 写成每个 regime 都最优，也不据固定单 seed 推断跨 seed 稳健性。

交付与核验要求为：

- 固定数据 968 文件、episode/窗口顺序及哈希匹配来源清单。
- 十五行评估、四份训练摘要与四个辅助生成器的身份和路由可追溯。
- 56 份历史输出保留原始内容；十五份 raw 以无损 gzip 存储，合计 643,860 条预测。
- 使用固定数据和保留的主标签/索引函数重建标签，按连续 sample_idx 配对历史预测；
  30 个 Accuracy/Macro F1 已全部与存档 Python float 精确相等。
- 源码及包级兼容性检查已通过 87 项测试，数据和原始结果不因整理文档改写。

CPU 指标核验入口：

```bash
uv sync --locked
uv run -m scripts.verify_historical_metrics
sha256sum -c SHA256SUMS
```

此核验不加载模型。四份历史 checkpoint 没有从可访问来源恢复，历史实际执行
commit 与完整软件环境也未记录；可核验存档预测和指标，仍不能直接载入旧模型
进行新推理。数值源码来自 publication snapshot `8052703`，现代 Roihu runtime
与 FP32 wrapper 独立记录来源。新运行使用新目录，并记录环境、命令、真实 seed
与权重哈希；新训练不承诺重现同一历史权重或数值。

当前迁移执行采用 PyTorch2.10 容器及 IEEE FP32/noTF32，保持固定 batch 和状态
协议。迁移复跑没有通过原历史一致性检查；选择历史主结果定稿不会把该检查改成
通过。配置中的迁移容差也不属于 TTT 的逐窗口接受门。

## 9. 十篇历史设计到最终规范的决策记录

| 历史文档 | 继承的设计 | 定稿决策 |
| --- | --- | --- |
| [plan_model_baseline](archive/8052703/plan_model_baseline.md) | 模块化 CNN/Inception/LSTM 和分类头 | 使用 224 通道 Inception、hidden64；扩展为主头加四辅助头；诊断按实际样本指标定义。 |
| [plan_data_preprocessing](archive/8052703/plan_data_preprocessing.md) | tick、特征变换、未来均值标签和有效窗口 | ABM volume scale10、H50、tau0.232、7 通道 metadata；主输入保持40维。 |
| [plan_abm_dataset](archive/8052703/plan_abm_dataset.md) | ABM 列名适配和 ordered episode 子集 | 实际45列、编号000–079、60/10/10划分；不采用旧文额外过滤建议。 |
| [plan_abm_experiments](archive/8052703/plan_abm_experiments.md) | R0、Plain、TTT、有监督 fine-tune 比较框架 | 采用十五行最终矩阵；目标标签仅在相应监督分支用于训练。 |
| [ttt_parameter_strategy](archive/8052703/ttt_parameter_strategy.md) | 控制 BN/Inception/LSTM 适配容量 | 保留 S1/S2/S3；冻结 LSTM、主头和 BN running statistics。 |
| [ttt_implementation](archive/8052703/ttt_implementation.md) | 滚动检测、LR gating、pullback 与回滚 | 使用 masked 四任务损失、q0.99、candidate10 和严格 legacy 接受门。 |
| [plan_abm_ttt_v_next](archive/8052703/plan_abm_ttt_v_next.md) | 固定 seed、共享基线和 BN/Inception 归因 | 从旧 OFI-only E12–E14 衔接至四任务 S1–S3；Plain/TTT 统一使用 R0 生成器。 |
| [plan_abm_multisignal_microstructure_ttt](archive/8052703/plan_abm_multisignal_microstructure_ttt.md) | 100/80 双视图、共享骨干、四辅助头及三适配臂 | 将 microprice/QI/spread 替换为最终四任务组合，metadata 从3扩为7。 |
| [plan_abm_aux_task_candidates](archive/8052703/plan_abm_aux_task_candidates.md) | depletion、quote revision、persistence 的选择动机 | 保留 cumulative OFI sign，persistence 固定0.03；不启用 acceleration 等候选。 |
| [plan_abm_vnext_aux_engineering](archive/8052703/plan_abm_vnext_aux_engineering.md) | 四任务顺序、7通道接线与前三任务阈值拟合 | 权重固定 .15/.35/.30/.20；以0.03覆盖提案0.05；标签平衡以真实audit为证据。 |

历史十篇正文保持原样；本计划承担统一说明最终选择的作用。

## 10. 代码与证据追踪

| 设计部分 | 对应实现或证据 |
| --- | --- |
| 特征、主标签与有效索引 | [preprocessing.py](../src/data/preprocessing.py)、[mars_dataset.py](../src/data/mars_dataset.py)、[abm_dataset.py](../src/data/abm_dataset.py) |
| 骨干与五个分类头 | [deeplob.py](../src/models/deeplob.py)、[combined.py](../src/models/combined.py)、[heads.py](../src/models/heads.py) |
| 四任务、阈值与双视图 | [multi_signal_aux_label.py](../src/training/multi_signal_aux_label.py)、[multi_signal_bundle.py](../src/training/multi_signal_bundle.py) |
| 训练目标与 checkpoint 选择 | [losses.py](../src/training/losses.py)、[trainer.py](../src/training/trainer.py)、[训练入口](../scripts/train_abm_multisignal.py) |
| 检测、LR、适配与当前窗顺序 | [shift_detection.py](../src/ttt/shift_detection.py)、[lr_gating.py](../src/ttt/lr_gating.py)、[multi_signal_adapter.py](../src/ttt/multi_signal_adapter.py)、[infer_multisignal.py](../src/ttt/infer_multisignal.py) |
| 固定参数与任务依赖 | [final_seed1337.json](../configs/final_seed1337.json)、[final_seed1337.py](../scripts/final_seed1337.py) |
| 历史主结果与重建证明 | [结果CSV](../results/seed_1337/summary/abm_results.csv)、[指标重建报告](../provenance/metrics_reconstruction.json)、[核验入口](../scripts/verify_historical_metrics.py) |
| 来源和设计原文 | [源码清单](../provenance/source_manifest.json)、[设计文档清单](../provenance/design_documents_manifest.json)、[十篇历史计划索引](archive/8052703/README.md) |
