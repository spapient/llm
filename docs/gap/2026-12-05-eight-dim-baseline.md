# 八维差距体系化分析（R122 基线，2026-12-05）

> 对象：NN 层、autodiff、优化器、调度、指标、数据集、图 IR、内核 DSL（合计权重 20）。
> 口径：全部结论回链源码锚点（审计基线 R121 `0bd8278`：L.code=40859、prod_unsafe=14）；
> 未实现能力一律标注「源码未体现」，不把提案写成事实。对标取自 vLLM / SGLang / Burn /
> PyTorch / TVM Relax 的公开能力面；未对外部框架做新版本深度复勘，对标为「能力面存在性」。

## 0. 总览评分

| 维 | 文件与行数 | 测试块 | untested_pub | 当前分(10) | 权重(20 分制) | 核心缺口 |
| --- | --- | --- | --- | --- | --- | --- |
| NN 层 | nn/ 约 7.9k | 116 | 10 | 6.5 | 2.5* | SSM 递归状态通道未接；LayerCore 轨 P2；缺 Conv/Dropout/RoPE 层 |
| autodiff | train/autodiff.rs 327 | 5 | (train 计 7) | 4.0 | 2.5* | 自动图登记未落地；js_div 梯度 NotImplemented |
| 优化器 | train/optimizer.rs 932 | 16 | | 6.0 | 2.5* | 缺参数分组 / 梯度裁剪 / 状态持久化 |
| 调度 | engine/scheduler.rs 329 + train/scheduler.rs 729 | 14+14 | | 7.0 | 2.5* | 服务侧缺抢占 / chunked prefill |
| 指标 | train/metric.rs 102 | 5 | | 3.0 | 2.5* | 仅 accuracy / top_k |
| 数据集 | data/ 466 | 14 | 3 | 4.0 | 2.5* | 仅内存 Vec 数据集；缺流式 / 文本 / 多机 |
| 图 IR | graph.rs 2450 | (test 内含) | | 7.0 | 2.5* | 融合 / 内存规划 pass 缺位 |
| 内核 DSL | tile/ 1143 | 37 | 4 | 2.5 | 2.5* | 生产零 lowering；TileLowering 唯一实现是测试桩 |

\* 用户未给定每维权重，按 20/8=2.5 均分假设；实际权重由用户回填后重算。
均分假设下加权得分 = Σ(分/10 × 2.5) = **(0.65+0.40+0.60+0.70+0.30+0.40+0.70+0.25)×2.5 = 10.0 / 20**。

## 1. NN 层（6.5/10）

**现状（强项）**：`LayerKind` 14 族（Linear/Embedding/RmsNorm/LayerNorm/Softmax/Gelu/
GatedMlp/Sequential/Residual/MambaMixer/MimoMixer/MambaBlock/MimoBlock/MambaLayer/Custom）
【`src/nn/kind.rs:8`】；档案驱动装配（spec.rs 941 行、assembly.rs 1837 行）支持 Mamba-3
MIMO 几何对账与 RoPE 角度参数【`src/nn/assembly.rs:216`】；测试 116 块为八维之首。

**缺口（按优先级）**
- P0：SSM 序列递归状态通道未接——`MambaBlock/MimoBlock` 前向返回「未接状态」，跨调用
  状态 carry 不成立【`src/nn/ssm.rs:29`】。单步前向经参考内核可跑（R116 e2e 已对账 L2m
  logits），但流式逐 token 推理的递归状态接线缺位。
- P1：`LayerCore` 后端泛型轨 P2 未落地，无内置实现、无生产调用方【`src/nn/layer.rs:120`】。
- P1：无 Conv / Dropout / 独立 RoPE 层（全仓 nn/ 无对应结构，源码未体现）。
- P2：LayerNorm 无 bias（注明留 P2）【`src/nn/basic.rs:389`】。

## 2. autodiff（4.0/10）

**现状**：GradFn 节点图 + AccumulateGrad 叶子累积 + 拓扑逆序传播已落地，图每迭代重建
【`src/train/autodiff.rs:1-8`】；前向内核经 `Operator::adjoint` 挂反向实现。

**缺口**
- P0：自动图登记未落地——「层前向同步挂 adjoint、算子反向规则、损失梯度接图」属
  P1/P2，Trainer 要求闭包手工交付 `TrainStep`（图+根梯度），编排层「不伪造未落地的
  自动微分链」【`src/train/trainer.rs:6-8`】。即：对任意 `Module` 的自动反向在源码未体现，
  对标 PyTorch `loss.backward()` / Burn autodiff 明显落后。
- P1：JS 散度梯度显式 `NotImplemented("js_div gradient via autodiff")`
  【`src/train/loss.rs:313`】。

## 3. 优化器（6.0/10）

**现状**：SGD【`src/train/optimizer.rs:171`】、AdamW（含状态）【`:335`】、快照
`OptimizerSnapshot`【`:567`】；运算下沉注册内核。

**缺口**
- P1：参数分组与状态持久化「留后续」【`src/train/optimizer.rs:8`】。
- P1：无全局 / 逐参数梯度裁剪（全仓 optimizer.rs 无 clip 字样，源码未体现）。
- P2：Adam / RAdam / LAMB 等变体未覆盖（仅 Sgd/AdamW，源码未体现）。

## 4. 调度（7.0/10）

**现状（强项）**：训练侧 lr 调度器家族完整（Constant/Linear/Cosine/Step/Warmup/
Exponential/Noam + Composed/Sequential 嵌套）【`src/train/scheduler.rs:1`】。服务侧
连续批处理三策略（Fcfs / Priority / CacheAwareLongestPrefix）+ 批大小与新 token 双预算
【`src/engine/scheduler.rs:1-15`】。

**缺口**
- P1：无抢占（preemption）——全仓 scheduler.rs 无 Preempt 字样，对标 vLLM 抢占 /
  swap 落后。
- P2：chunked prefill 未显式落地（预算内有 prefill 混排，无分块机制证据）。

## 5. 指标（3.0/10）——最薄维

**现状**：仅 `accuracy`【`src/train/metric.rs:28`】与 `top_k_accuracy`【`:42`】。

**缺口（P0）**：perplexity / F1 / precision / recall / MSE / MAE / AUC 全部缺失
（源码未体现），对标 Burn / PyTorch 指标面全面落后；且指标未接配置档案 / 训练回传面板。

## 6. 数据集（4.0/10）

**现状**：内存 `VecDataset`【`src/data/dataset.rs:26`】、`DistributedSampler`
【`src/data/loader.rs:13`】、批切分器 `BatchConfig`【`src/data/batcher.rs:10`】、shuffle
与 epoch 管理【`loader.rs:48,94`】。

**缺口**
- P1：无流式 / 迭代式数据集 trait（`StreamDataset` 源码未体现），大数据集须全量驻内存。
- P1：无文本 / 分词数据集（tokenizer 在 engine 侧，data 未接）。
- P2：无数据增强、无多机数据加载分片协议。

## 7. 图 IR（7.0/10）

**现状（强项）**：TVM Relax 式图 + Relax VM 寄存器解释器：Graph/Node/Edge、形状推导、
PassPipeline、CSE、死分支回收、常量折叠、lower → Executable、VMExecutor（含 If 跳转）
【`src/graph.rs:1-16`】。`ConstantFolding` 已实现 `Pass` 并有测试【`src/graph.rs:993,1003`】。

**缺口**
- P0：算子融合 pass 缺位（无 Fusion 结构，源码未体现）——这是图 IR 与内核 DSL 的
  结合点，也是性能主线（bias+act 融合、elementwise 链融合）。
- P1：内存规划 pass 缺位（lower 内仅有寄存器槽位 liveness 注释【`src/graph.rs:274`】，
  无独立 pass）。
- P3（文档漂移）：模块头「融合 / 常量折叠 / 内存规划仍为预留轨」【`src/graph.rs:7`】已
  过时——常量折叠实已落地，待随本轮更正。

## 8. 内核 DSL（2.5/10）——最大结构性缺口

**现状**：数据流语句 IR（TileStmt：Alloc/Copy/Compute…）+ 内核描述 + `TileKernel::validate`
良构审计 + ScheduleAnnot 注解【`src/tile/dsl.rs:1-16,200`】；`TileLowering` trait 契约
【`dsl.rs:103`】；测试 37 块。

**缺口（P0）**：「真实内核映像、发射调度与设备执行属 P2 后端边界，本层不落地」
【`src/tile/mod.rs:4`】——生产零 lowering 实现，`impl TileLowering` 唯一出现在测试段
桩【`src/tile/dsl.rs:548`】。即 DSL 目前只验证不执行，对标 TVM / Halide 的
「描述→lowering→设备执行」闭环完全缺位；与参考内核 146 个手写 fn【`src/reference.rs`】
互不相通。

## 9. 交叉发现

1. **诚实面小**：生产 `NotImplemented` 仅集中在 protocol（RPC/NCCL 等通信后端）与
   loss js_div 少数点；八维的落后主要不是「报错」而是「未做」——以声明式缺口
   （P2 预留轨 / 留待后续）为主。
2. **图 IR 是八维枢纽**：融合 pass 同时是「图 IR」提分与「性能」主线（与 R122 建议的
   fp 权重常驻并列为后续性能两大杠杆）；DSL lowering 一旦落地，图融合即可消费 DSL 产物。
3. **训练闭环断点链**：指标（3.0）→ 数据集（4.0）→ autodiff 自动登记（4.0）→ 优化器
   增量（6.0）——按依赖序补齐即打通「真实模型端到端训练」叙事。
4. **既有审计缺口**：untested_pub 八维合计 24 项（nn 10 / train 7 / data 3 / tile 4），
   与能力缺口无强相关（是公开面测试覆盖问题，单独口径处理）。

## 10. 优化轮次规划（R123 起，按「分/行比 + 依赖序」排序）

| 轮 | 目标 | 动作要点 | 预期分变化 |
| --- | --- | --- | --- |
| R123 | 指标补齐 | perplexity/F1/precision/recall/MSE/MAE 主机纯函数 + 对拍 + 配置档案登记 | 3.0→7.0 |
| R124 | 优化器增量 | 参数分组 + 全局梯度裁剪 + 状态持久化接 checkpoint | 6.0→7.5 |
| R125 | 数据集流式化 | StreamDataset trait + 文本/分词数据集 + 流式 loader | 4.0→6.0 |
| R126 | 图 IR pass | elementwise 链 / bias+act 融合最小集 + 内存规划 pass（更正模块头） | 7.0→8.0 |
| R127 | 服务调度 | preemption（抢占）策略 + 优先级权重落实 | 7.0→8.0 |
| R128 | DSL lowering | TileLowering 首个生产后端（host/reference）闭环 + 对拍 | 2.5→5.5 |
| R129 | NN 接线 | SSM 递归状态通道接线（先于 LayerCore，与 R128 协同） | 6.5→7.5 |
| R130 | autodiff 自动登记 | 层前向同步挂 adjoint + js_div 梯度补齐 | 4.0→6.0 |

每轮按既有宪法跑：fmt/clippy 净、lib/bin/testkit 门禁全绿、审计快照归档、涉及设备 /
桥路径真机复测并统计 mcc/nvcc 报错；均分假设下目标加权分 10.0/20 → 15.5/20。

## 11. 更正与轮次进展（滚动更新）

**#correction（R123 轮，对 R122 基线的两处过度宣称）**
- 指标维基线「MSE / MAE / perplexity 缺失」不成立：三者已在损失侧落地
  （`src/train/loss.rs:579` mse、`:584` mae、`:771` perplexity）。真实缺口是 F1 系、
  AUC、回归指标门面与档案化。
- 优化器维「无梯度裁剪」不成立：`clip_grad_norm` 已在 `src/train/loss.rs:870` 并导出。
  优化器维真实缺口收敛为参数分组、状态持久化与变体覆盖。

**R123 落地（指标维 3.0 → 7.0）**
- `metric.rs` 新增：`Average::{Binary, Macro}`、`precision` / `recall` / `f1`（逐类混淆
  计数核，0/0 分母计 0 不 NaN）、`auc`（Mann-Whitney 秩和，并列取平均秩，非有限分数拒绝）、
  `mse_metric` / `mae_metric`（复用 loss 数学，零重复实现）。
- 档案化：`MetricConfig`（`top_k`）接 `TrainConfig.metrics`，经 `[train.metrics]` 装载
  （`TRAIN_KEYS` 白名单、缺段回退默认、未知键拒绝），`.cargo/llm.toml` 增示例段。
- 对拍：6 个新 lib 用例（F1 系手工混淆核算、AUC 手工秩和 3 例、回归 0/1 边界、配置
  roundtrip）+ profile 解析用例（含缺段回退与未知键拒绝）。lib 1182/0。
- 审计：`L.code 40859→41056`、`L.test 25672→25743`、prod_unsafe 14、untested_pub 294
  不变。均分假设下加权得分 10.0 → 11.0 / 20。

**R124 落地（优化器维 6.0 → 7.5）**
- 参数分组：`ParamGroup { names, lr_mult, weight_decay }` 经 `[[train.param_groups]]` 档案
  装载（`names` 必填、跨组重名拒绝、lr 乘子与调度器乘子复合、wd 绝对覆盖）；`Sgd` / `AdamW`
  的 `step` 按参数名解析有效 lr / wd，其余超参全量基线。
- 续训闭环：`Optimizer` trait 增 `snapshot` / `restore`；`OptimizerConfig::hydrate` 从快照
  重建并回填状态（kind 标签 / 状态载体双校验）；`Trainer::resume(config, snapshot, step)`
  回填状态并拨全局步数——与 `Checkpoint.optimizer` 槽（既有）拼成断点续训最后一环。
- 对拍：SGD / AdamW 分组覆盖手工数值核算、SGD 动量轨迹「连续 vs 快照重建」双轨一致 +
  手工步 2 值钉死、kind / 载体不匹配拒绝、分组档案 roundtrip、Trainer::resume 冒烟。lib 1189/0。
- 审计：`L.code 41056→41209`、`L.test 25743→25938`、prod_unsafe 14 不变。均分加权 11.0 → 11.375 / 20。
