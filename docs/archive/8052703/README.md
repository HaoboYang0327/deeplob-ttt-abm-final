# 历史架构与方案计划

十篇计划的统一定稿结论见[项目最终设计计划](../../plan_abm_ttt_final.md)。

这里保存历史 seed_1337 方案形成过程中相关的 10 篇设计原文。此次遍历了原研究
仓库本地 `docs` 下全部 34 篇 Markdown，再依据模型、数据和 TTT 实现之间的
关系筛选。归档文件与 publication snapshot
[`805270305b5d9f2663a48fab64b3d22c5345443e`](https://github.com/HaoboYang0327/Deeplob_ttt/tree/805270305b5d9f2663a48fab64b3d22c5345443e/docs)
及当前本地原文逐字节一致，正文没有改写。

这些是历史设计和工程提案，包含后来调整的参数、早期实验、旧 Puhti 命令与
尚未采用的建议。它们记录当时的上下文；当前运行方式、实际实现和历史主结果
以[项目 README](../../../README.md)、[冻结配置](../../../configs/final_seed1337.json)、
保留源码及[历史结果](../../../results/seed_1337/summary/abm_results.csv)为依据。
`8052703` 是可核验的发布快照，历史实际执行 commit 仍未记录。

## 建议阅读顺序

1. 阅读模型基线、通用预处理和 ABM 数据接入，了解骨干与输入协议。
2. 阅读参数更新策略、TTT 实现笔记和 `plan_abm_ttt_v_next.md`，了解从 LSTM
   适配转向 BN/Inception 的设计过程。
3. 阅读多信号原始架构、辅助任务候选及 v_next 工程规格，了解四辅助头、
   100/80 双视图及最终辅助任务组合的来源。
4. 对照项目 README 和冻结配置，确认最终 seed_1337 采用的任务、参数和实验矩阵。

## 文件及适用范围

| 文档 | 阅读用途 | 与最终实现的衔接 |
| --- | --- | --- |
| [plan_model_baseline.md](plan_model_baseline.md) | DeepLOB 三组 CNN、四分支 Inception、LSTM 和分类头的逐层工程规格 | 前置基线使用单 OFI、双头；最终为主头加四个辅助头。文中的梯度向量 Spearman 解释属于旧设计，最终实际诊断记录标签相关及逐样本辅助损失与主错误相关。 |
| [plan_data_preprocessing.md](plan_data_preprocessing.md) | 40 维特征、tick 推断、主标签、有效窗口和缓存的基础设计 | 包含早期 MarS/Nasdaq 接入及 `k=2000` 等默认值；最终 ABM 的 volume scale 为 10，并返回辅助任务所需的 metadata。 |
| [plan_abm_dataset.md](plan_abm_dataset.md) | ABM 列名适配、episode 子集选择与数据接口 | 旧文中的列数、episode 编号及过滤建议已演变；最终数据为 45 列、每 regime `000–079`，按 `000–059 / 060–069 / 070–079` 划分，保留全部固定 episodes。 |
| [plan_abm_experiments.md](plan_abm_experiments.md) | Plain、TTT 与使用目标训练标签的 fine-tune 对照框架 | 属于早期单 OFI 的 E6/E11/E12 批次，旧 episode 范围和命令用于追溯背景；最终矩阵是每个偏移 regime 的 Plain、S1/S2/S3、fine-tune。 |
| [ttt_parameter_strategy.md](ttt_parameter_strategy.md) | BN、Inception、LSTM 适配范围及其研究动机 | 记录前置双头模型及当时结果；最终参数总数为 151,951，S2/S3 还包含辅助 heads。文中的风险排序和因果解释属于设计判断。 |
| [ttt_implementation.md](ttt_implementation.md) | 滚动检测、状态机、学习率门控、pullback 和回滚的早期实现笔记 | 单 OFI、无 mask、默认 LSTM、quantile 0.95 和 candidate buffer 0 属于旧链路；最终使用四任务、100/80 masked view、冻结 LSTM、quantile 0.99、candidate capacity 10，以及严格辅助损失降低的接受条件。 |
| [plan_abm_ttt_v_next.md](plan_abm_ttt_v_next.md) | 用户指定的 v_next 参数位置归因计划 | 这里的 v_next 指前置 OFI-only 的 BN/Inception 批次，实验名为 E12/E13/E14，使用按 regime 匹配的累计或 tail50 OFI，且该批不重跑 fine-tune。最终四任务 S1/S2/S3 从后续设计衔接。 |
| [plan_abm_multisignal_microstructure_ttt.md](plan_abm_multisignal_microstructure_ttt.md) | 共享骨干、四辅助头、100/80 双视图及 S1/S2/S3 的完整原始架构设计 | 原任务是 OFI/microprice/QI/spread，权重为 `0.20/0.35/0.25/0.20`，metadata 为 3 通道；最终辅助任务已替换并扩展 metadata 到 7 通道。 |
| [plan_abm_aux_task_candidates.md](plan_abm_aux_task_candidates.md) | depletion、quote revision、pressure persistence 的选择动机和候选比较 | 包含 OFI acceleration、额外候选和只优先两种适配臂等建议；最终保留 cumulative OFI sign，并实际运行 S1/S2/S3 三种策略。 |
| [plan_abm_vnext_aux_engineering.md](plan_abm_vnext_aux_engineering.md) | 最终四任务的直接工程设计：7 通道 metadata、标签拟合、四头及损失接线 | 文中 persistence 默认写为 `0.05`，最终冻结值为 `0.03`；权重注释曾提到 OFI acceleration，正文与最终实现采用保持不变的 OFI sign。标签平衡门是当时的设计要求，是否满足应查看实际历史 label audit。 |

## 最终配置核对

| 项目 | 历史 seed_1337 采用的实现 |
| --- | --- |
| task bundle | `legacy_vnext` |
| 辅助任务顺序 | OFI sign、depletion、quote revision、pressure persistence |
| 辅助权重 | `0.15 / 0.35 / 0.30 / 0.20` |
| 窗口 / 前缀 / 主标签 horizon | `100 / 80 / 50` |
| volume scale / persistence 阈值 | `10 / 0.03` |
| 适配策略 | S1：BN affine；S2：BN affine + auxiliary heads；S3：再加入 Inception；LSTM 与主 head 冻结 |
| detector onset quantile / candidate capacity | `0.99 / 10` |
| episode 状态 | 同一运行内跨 episode 保留 detector 与已接受的模型参数 |

上述归档用于解释方案的形成过程。独立的 delayed-label、first-passage、
multi-horizon、boundary-repair、advanced、DSLOB 和 partial-horizon 方案，
以及后续其他 seed 的比较报告，均未作为本目录的方案原文收录。

逐文件来源、Git blob、原文 SHA-256、大小和完整检索清单见
[design_documents_manifest.json](../../../provenance/design_documents_manifest.json)。
