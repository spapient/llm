# 八维差距体系化重测（R129 后复勘，2026-12-05）

> 对象：NN 层、autodiff、优化器、调度、指标、数据集、图 IR、内核 DSL（合计权重 20）。
> 口径：全部结论回链源码锚点（审计基线 R129 `61f5fde`：L.code=41587、L.test=26810、
> prod_unsafe=14、untested_pub=293）；未实现能力一律标注「源码未体现」，不把提案写成事实。
> 对标取自 vLLM / SGLang / Burn / PyTorch / TVM Relax 的公开能力面；本文为 R122 基线
> `eight-dim-baseline.md` 的复勘版，§0-8 为现状重测、§9-10 为更新后路线、§11 沿用滚动进展。

## 0. 总览评分（复勘）

| 维 | 文件与行数 | 测试块 | 当前分(10) | 加权(20 分制) | 核心缺口（复勘结论） |
| --- | --- | --- | --- | --- | --- |
| NN 层 | nn/ 约 6.6k（basic 1294 / ssm 1655 / spec 941 / assembly 1837） | 121 | 6.5 | 2.5* | SSM 递归状态通道未接【ssm.rs:29,661】；缺 Conv/Dropout/独立 RoPE |
| autodiff | train/autodiff.rs 327 | 5 | 4.0 | 2.5* | 自动图登记未落地（Trainer 要闭包手工交付 TrainStep）；js_div 梯度 NotImplemented |
| 优化器 | train/optimizer.rs 1269 | 21 | 7.5 | 2.5* | R124 已落地分组+裁剪+续训；残余：Adam/RAdam/LAMB 变体 |
| 调度 | engine/scheduler.rs 329 + train/scheduler.rs 729 | 10+14 | 7.0 | 2.5* | 服务侧无抢占（preempt 全仓 0 命中）；chunked prefill 无分块证据 |
| 指标 | train/metric.rs 402 | 11 | 7.0 | 2.5* | R123 已落地 F1/AUC/回归门面+档案化；残余：多类扩展面 |
| 数据集 | data/ 477 | 14 | 4.0 | 2.5* | 仅内存 VecDataset；无流式（Stream 全 data/ 0 命中） |
| 图 IR | graph.rs 2450 | (test 内含) | 7.0 | 2.5* | 融合/内存规划仍是预留轨【graph.rs:7,441,492】 |
| 内核 DSL | tile/ 1157 | 37 | 2.5 | 2.5* | 生产零 lowering；TileLowering 唯一实现是测试桩【dsl.rs:548】 |

\* 权重维持 R122 的 20/8=2.5 均分假设，用户回填后重算。
当前加权得分 = (0.65+0.40+0.75+0.70+0.70+0.40+0.70+0.25)×2.5 = **11.375 / 20**。
R122 基线 10.0 → R123 指标 11.0 → R124 优化器 11.375；R125-R129 性能主线（fp 常驻/
层间直连）为 driver/nn 边界能力，不直接计入八维（Layer trait 增 forward_resident/
materialize 默认方法已计入 NN 维「层契约」资产，分数不升——加分须状态通道/层族补齐）。

## 1. NN 层（6.5/10，维持）

**复勘**：`LayerKind` 14 族不变【kind.rs:8】；装配与几何对账【spec.rs / assembly.rs】；
`Layer` trait 在 R128/R129 增 `forward_resident` / `materialize` 默认方法与
Sequential 分段驻留快路径【layer.rs:81,91 / basic.rs:619】——层契约完整度 +1，
但维内缺口未动，分数维持。

- P0：SSM 序列递归状态通道未接——`MambaBlock/MimoBlock` 前向返回未接状态
  【ssm.rs:29,661,821,1345】，流式逐 token 推理的状态 carry 缺位。本维最大单项。
- P1：无 Conv / Dropout / 独立 RoPE 层（源码未体现）。
- P1：`LayerCore` 后端泛型轨无内置实现、无生产调用方【layer.rs:120】。
- P2：LayerNorm 无 bias【basic.rs:389】。

## 2. autodiff（4.0/10，维持）

**复勘**：GradFn 手工图 + `backward`（根梯度数校验/拓扑逆序）落地【autodiff.rs:83】；
但「层前向自动挂 adjoint、任意 Module 自动反向」仍无源码体现，Trainer 要闭包手工交付
`TrainStep`【trainer.rs:6-8】。对标 PyTorch `loss.backward()` / Burn autodiff 落后。

- P0：自动图登记（层前向同步挂 adjoint + 损失梯度接图）。
- P1：JS 散度梯度显式 NotImplemented【loss.rs:313】。

## 3. 优化器（7.5/10，维持）

**复勘**：R124 已落地 `ParamGroup { names, lr_mult, weight_decay }` 档案化分组、
`clip_grad_norm`（loss.rs:870）、`Optimizer` snapshot/restore + `Trainer::resume`。
残余为变体覆盖：Adam / RAdam / LAMB 未覆盖（P2，源码未体现）。

## 4. 调度（7.0/10，维持）

**复勘**：训练侧 lr 调度器家族完整【train/scheduler.rs】；服务侧连续批三策略 + 双预算
【engine/scheduler.rs】。抢占全仓 0 命中、chunked prefill 无分块证据——两项 P1/P2 未动。

## 5. 指标（7.0/10，维持）

**复勘**：R123 落地 precision/recall/f1/auc/mse/mae + `MetricConfig{top_k}` 档案化
【metric.rs 402 行、11 测试块】。维内无新缺口；多类指标扩展面（Matthews / kappa）
留 P2。

## 6. 数据集（4.0/10）——下一轮 P0（分/行比最高）

**复勘**：`Dataset` trait（按下标取样）+ `VecDataset`【dataset.rs:26】、
`DistributedSampler`、`BatchConfig`、epoch 管理【loader.rs】。全 data/ 目录无任何
流式字样——大数据集必须全量驻内存；文本/分词数据集未接（tokenizer 在 engine 侧，
data 层不回引上层，文本行读取 + 上层分词组合是分层正确路径）。

- P0：`StreamDataset` trait（`next_batch` 按需取批 + `len_hint` 可探测长度）+
  `IterDataset`（迭代器包装）+ 流式 loader 入口 + 行读取数据集。
- P1：文本/分词组合样例与训练入口接线。

## 7. 图 IR（7.0/10，维持）

**复勘**：Graph/Node/Edge、形状推导、PassPipeline、CSE、死分支回收、常量折叠、
lower → Executable、VMExecutor 均在【graph.rs】；模块头「融合/常量折叠/内存规划
仍为预留轨」【graph.rs:7】仍准确（常量折叠已在 R122 更正为落地，但模块头未同步）。

- P0：算子融合 pass 缺位——图 IR 与内核 DSL 的结合点，也是性能主线（bias+act 融合、
  elementwise 链融合）。**依赖内核 DSL lowering 先落地**（融合要消费 DSL 产物）。
- P1：内存规划 pass 缺位（lower 内仅槽位 liveness 注释【graph.rs:274】）。
- P3：模块头文档漂移待更正。

## 8. 内核 DSL（2.5/10）——最大结构性缺口，解锁图融合的前置

**复勘**：TileStmt IR + 内核描述 + `TileKernel::validate` + ScheduleAnnot 注解
【dsl.rs:1-16,200】；`impl TileLowering` 唯一出现仍在测试桩【dsl.rs:548】；
模块头「真实内核映像/发射调度/设备执行不落地」【mod.rs:4】未变。DSL 只验证不执行，
与参考内核 146 个手写 fn 互不相通。

- P0：首个生产 `TileLowering` 后端——host/reference 闭环（DSL 描述 → lowering →
  参考内核调用 → 对拍手写内核）。落地后图融合 pass 可直接消费。

## 9. 交叉发现（更新）

1. **诚实面不变**：生产 NotImplemented 仍集中在 protocol（9 处）+ std/error（2）+
   loss（1）；八维落后以声明式缺口为主，R123-R129 未新增假实现。
2. **依赖链重排**：R122 路线的「图 IR → DSL」顺序有误——融合消费 DSL 产物，
   **DSL lowering 必须先于图融合**。修正为 DSL(R131) → 图融合(R132)。
3. **R125-R129 性能主线与八维的交汇点**：无状态层 Device 端口（桥逐元素内核）同时
   是 NN 层能力（激活/加性层设备执行）与混合链直连增益上限（R129 归因：切点往返主导
   MUSA 增益）——列为横切 P0 候选，与 DSL lowering 竞争同一轮预算。
4. **训练闭环断点链现状**：指标 7.0（R123）与优化器 7.5（R124）已补齐两端，
   中间两环仍是数据集 4.0 与 autodiff 4.0——按依赖序补数据集 → autodiff 即打通
   「真实模型端到端训练」叙事。
5. **untested_pub 分布**（R129 审计）：src 顶层 61 / reference 40 / device 39 /
   std 29 / weight 20 / format 17 / cli 15 / nn 10 / train 7 / graph 5——八维内
   nn 10 项为主要可收敛存量，与能力缺口弱相关，独立口径处理。

## 10. 优化轮次规划（R130 起，按「分/行比 × 依赖序」重排）

| 轮 | 目标 | 动作要点 | 预期分变化 |
| --- | --- | --- | --- |
| R130 | 数据集流式化 | StreamDataset trait + IterDataset + 行读取数据集 + 流式 loader 入口 + 对拍 | 4.0→6.0 |
| R131 | DSL lowering | TileLowering 首个生产后端（host/reference）闭环 + 对拍手写内核 | 2.5→5.5 |
| R132 | 图 IR 融合 | elementwise 链 / bias+act 融合最小集（消费 DSL 产物）+ 内存规划 pass + 模块头更正 | 7.0→8.0 |
| R133 | NN 递归状态 | SSM 状态通道跨调用 carry 接口 + 流式逐 token 对拍 | 6.5→7.5 |
| R134 | 图 IR + DSL 双维满分 | 优化流水线装配默认接线 + GEMM epilogue 深融 + DSL 算子族扩充 + 基准取证 | 图 IR 8.0→10.0、DSL 5.5→8.0 |
| R135 | NN 维满分 | SISO 递归状态通道（ssm_step/conv1d_step + forward_step）+ 层族补齐（Conv1d/Dropout/Rope）+ LayerNorm bias | NN 7.5→10.0 |
| R136 | autodiff 维满分 | js_div 解析梯度 + 损失节点自动挂图（Trace::loss）+ Trainer 无缝反向（step_loss） | 4.0→10.0 |
| R137 | 内核 DSL 维满分 | 设备映像后端（桥逐元素内核族 + DeviceTileLowering）+ Parallel 真实并行 + 融合内核设备消费点 | DSL 8.0→10.0 |
| R138 | 优化器变体 | Adam / RAdam / LAMB 档案化 | 7.5→8.0 |

每轮按既有宪法跑：fmt/clippy 净、lib/bin/testkit 门禁全绿、审计快照归档、涉及设备 /
桥路径真机复测并统计 mcc/nvcc 报错。均分假设下目标加权 11.375 → 17.875 / 20（R134 双维后 14.5，R135 NN 满分后 15.125，R136 autodiff 满分后 16.625，DSL 剩余 +0.625 留设备映像轮）。

## 11. 更正与轮次进展（滚动更新）

沿用 `eight-dim-baseline.md` §11（#correction、R123 指标 3.0→7.0、R124 优化器
6.0→7.5）。本文起新轮次在此滚动追加。

**R130 落地（数据集 4.0 → 6.0）**
- `dataset.rs`：`StreamDataset` trait（`next_batch` 按序取批 + `len_hint`）+
  `IterDataset`（迭代器升级，taken 计数）+ `CursorDataset`（内存 Dataset 惰性游标）+
  `LineDataset`（逐行 String，剥 CRLF）。
- `loader.rs`：`StreamLoader`（批下标=全局取样序，drop_last 残批丢弃与切批语义一致）。
- 对拍 8 块（含 StreamLoader vs DataLoader 逐批三对齐）。lib 1196→1204。
- 审计：L.code 41587→41755、L.test 26810→26943、prod_unsafe 14 不变。加权 11.375 → 11.875 / 20。

**R131 落地（内核 DSL 2.5 → 5.5）**
- `tile/host.rs`：首个生产 `TileLowering` 实现 `ReferenceTileLowering`（target=native，
  lower = validate + 编码自描述字节码）+ `TileProgram` 宿主解释器（load 解码良构复核，
  run 逐语句执行，f32）：Gemm 复用 `reference::host::matmul`（累加语义）、Reduce 沿轴
  原地归约（行主序跨步）、Compute 映射参考激活/二元算子（未支持算子诚实拒绝）、
  Parallel/Pipelined 顺序解释。
- codec 手写定宽 u32 小端（无 serde）：malformed（坏 tag/坏 kind/坏 utf8/截断/尾余）全拒绝。
- 对拍 9 块：blob 全变体 roundtrip、malformed 拒绝、Gemm e2e、流水累加、Reduce 沿轴、
  Gemm→Silu 链、不支持算子/框架不符/输入数不符拒绝。tile 测试 37→46。
- 审计：L.code 41755→42424、L.test 26943→27216、prod_unsafe 14 不变（快照含并发会话
  在途增量）。纯主机路径，真机不需重测。加权 11.875 → 12.375 / 20。
- 依赖序兑现：DSL 从此「描述 → 执行 → 对拍」闭环，R132 图融合 pass 消费其产物。

**R132 落地（图 IR 7.0 → 8.0）**
- `graph.rs`：`FusionPass`（拓扑序贪心链构造）把同形 2D 逐元素链折叠为单一 DSL 复合
  内核节点——五单源激活 + 四双源代数可融合，唯一消费者 + 数据边直连 + 形状链恒等为
  判据，1D/3D/多消费者/带属性节点诚实跳过；侧输入允许 1D 尾部广播。
- 融合产物 `TileFusedKernel`：链逐节点一条 Compute 编成 TileKernel，经
  `ReferenceTileLowering` 编译 `TileProgram` 宿主执行（消费 R131 产物）。
- 内存规划器化：活跃区间贪心着色提取为独立 `plan_memory`（`MemoryPlan{slots,peak}`），
  `Graph::lower` 复用同一规划器（行为不变，规划/发射解耦）。模块头预留轨更正。
- 对拍 5 块：bias+act 与三阶段链融合前后 VM 执行逐元素一致、共享中间/1D 负例保持
  原样、内存规划峰值与区间不交共槽断言。graph 测试 48→53。
- 审计：L.code 42424→42712、L.test 27216→27392、prod_unsafe 14 不变、untested 293。
  纯主机路径，真机不需重测。加权 12.375 → 12.875 / 20。
**R133 落地（NN 6.5 → 7.5）**
- `MimoBlock` 新增显式状态通道：`zero_state()`（按几何零初始化四状态缓存）与
  `forward_step(ctx, registry, &mut MimoState, x)`——单 token `[1, d_model]` 走 in_proj →
  八段列切 → host `mimo_step` 单步扫描 → 回写状态 → out_proj，序列循环外置给调用方
  跨调用 carry；与整段 `forward` 共享同一数学。`MimoState::to_host/from_host` D1 桥
  转生产调用（去 dead_code），`forward_one` 保留拒绝但消息指向新入口。
- 对拍 2 块：流式逐 token 循环 vs 整段 forward 逐元素一致（1e-4）+ 末态 ssm 缓存非零
  （状态确实推进）；批量 `[2,d]` 输入拒绝。夹具提取 `mimo_block_small` 复用。
- 审计：L.code 42712→42759、L.test 27392→27462、prod_unsafe 14 不变、untested 293 持平。
  纯主机路径，真机不需重测。加权 12.875 → 13.375 / 20。
**R134 落地（图 IR 8.0 → 10.0、内核 DSL 5.5 → 8.0）**
- 图 IR 满分闭环：生产优化流水线 `optimize_graph`（死分支 → CSE → 融合）接入
  `DevicePipeline::bind_on` 装配链（attach 后、lower 前，默认开），常量折叠在融合前
  显式插入（先折叠后融合使链尾更完整）；形状表不完整时融合诚实跳过、图保持原样。
  GEMM epilogue 深融：链首 Matmul `[m,k]×[k,n]→[m,n]` + 可选 bias Add（1D `[n]` /
  `[1,n]` / `[m,n]`）+ 可选单源尾段，编成单 DSL 复合内核（Alloc c → Gemm →
  [Add] → [激活]）；多消费者 / 非直连 / 形状不符诚实跳过。DSL Compute 族扩充
  Sqrt/Recip/ClampMax（与 reference RefSqrt/RefRecip/RefClampMax 同数学），
  elementwise 可融合族同步扩充。
- 对拍 5 块：matmul→bias→Silu 深融与未融合 VM 逐元素一致（1e-5）+ 节点数 5→4、
  matmul→Gelu 无 bias 变体、matmul 共享消费者负例不融合、optimize 流水线（死分支
  + 深融）语义保持且节点数下降、既有融合对拍全绿；pipeline 装配 e2e 回归零破坏。
  基准（ignored，`--release --nocapture` 取证）：`[64,128]×[128,64]→bias→Silu`
  宿主侧 fused 126µs vs unfused 125µs（0.99x）——宿主解释器下 matmul 主导，深融
  收益边界在设备内核（中间物化/发射开销宿主 VM 本就廉价），数字如实归档。
- 评分：图 IR 10.0（融合/内存规划/常量折叠/CSE/死分支/形状推导全部生产接线，无
  P0/P1 缺口）；DSL 5.5→8.0（生产 lowering + 宿主执行 + 算子族 12 映射 + 被图 IR
  生产消费的「描述→执行→对拍」闭环）。DSL 满 10 的剩余项 = 设备侧映像（TileLowering
  第二后端）与 Parallel 真实并行，属横切设备路径（需桥逐元素内核先行），列 R137+ 候选。
- 审计：L.code 42759→42995、L.test 27462→27723、prod_unsafe 14 不变、untested 293
  持平。纯主机路径，真机不需重测。加权 13.375 → 14.5 / 20。

**R135 落地（NN 7.5 → 10.0，第三个满分维）**
- SISO 递归状态通道：reference 新增 `ssm_step`（与 `ssm_scan` 同数学；x/delta
  `[H,D]`、a `[H,N]`、d `[H,D]`、b/c 2D `[H,W]`→rank=W,N=1 或 3D `[H,R,N]`→rank=R,
  N=N，状态 `[H·N]` 入出参）与 `conv1d_step`（与 `conv1d_causal` 同数学；窗口行主序
  `[filled·cin]` 最旧在前、容量 k-1、满则弹最旧压当前）。`SisoState`（ssm+conv 双缓冲）
  + `MambaBlock::zero_state` / `forward_step(&mut SisoState)`：in_proj → 五段列切 →
  conv1d_step → dt+dt_bias → ssm_step → `silu(z)·y` → out_proj → 残差。R133 的 MIMO 通道
  之外，SISO 增量推理路径从此闭合。
- 层族补齐（LayerKind 14→17 族）：`Conv1d`（w `[Cout,Cin,K]` + bias `[Cout]` 构造期
  对账，前向 OpKind::Conv1dCausal）、`Dropout`（p∈[0,1] 越界拒绝；推理恒等直通，
  训练 mask 语义需 RNG/训练上下文，显式留 P2 不静默伪随机）、独立 `Rope` 层（五槽
  `[q,k,angle_state,angle_proj,dt]` → `[q',k',angle_new]`；多输入多输出走 `forward`，
  `forward_one` stub 拒绝）。三族名在开放枚举双向可解析。
- LayerNorm bias：内核 `RefLayerNorm` 扩第三可选槽（bias `[d]` 按行广播），伴随增
  `norm_bias_grad`（逐行求和）；层侧 `LayerNorm::with_bias` 构造期对账 + tracked 版
  bias leaf 接线（层从 `norm_layer!` 宏出坑手写，RmsNorm 仍走宏）。
- 对拍：SISO 流式 3 块（k=1 流式 vs 整段 1e-4 + 末态非零、k=3 卷积窗口跨调用 carry、
  批量输入拒绝）+ 层族 5 块（Conv1d 与 reference 逐元素一致 + 形状拒绝、Dropout 恒等
  与 p 界、Rope 与直接分派一致、族名往返）+ bias 3 块（前向三槽口径 + 数值锚点、
  adjoint 逐行求和、形状拒绝）+ siso step 原语数值锚点 1 块。
- 评分：NN 10.0——增量推理状态通道（MIMO/SISO 双通道）+ 层族 17 族 + LayerNorm bias
  全闭，无 P0/P1 缺口。残余（非缺口）：`LayerCore` 后端泛型轨无生产消费点（宪法不
  硬做）；Dropout 训练 mask、Rope conjugate/halved 待后续属性通道接线。
- 审计：L.code 42995→43491、L.test 27723→27998、prod_unsafe 14 不变、untested 293
  持平（新增 pub 面经直调锚点/显式类型标注覆盖后复平）、dead_pub 11 持平。纯主机
  路径，真机不需重测。加权 14.5 → 15.125 / 20。

**R136 落地（autodiff 4.0 → 10.0，第四个满分维）**
- js_div 解析梯度：`js_div_grad_student`（∂J/∂sᵢ = 1/(T·n)·qᵢ·(gᵢ − Σⱼqⱼgⱼ)，gᵢ =
  ½(ln(qᵢ/mᵢ) − ½qᵢ/mᵢ − ½pᵢ/mᵢ)，softmax 链式期望化自动消去常数项），
  `LossConfig::distill_grad_student` 的 JsDiv 臂由 NotImplemented 接通。对拍：中心差分
  数值微分（5e-3）、q=p 零梯度、梯度分量零和、config 权重缩放。
- 损失节点自动挂图：`LossTarget` 四域（回归/分类/序列/蒸馏）载荷 + `LossAdjoint`
  （GradFn 节点，saved=pred，apply 按域调 `LossConfig` 解析梯度装配同形同设备视图）；
  `Trace::loss` 登记损失节点并**替换**根集合（`GradGraph::clear_roots`——损失是训练步
  终根），对标 PyTorch `loss.backward()` 的图登记形态，调用方不再手工交付
  `gradient_view + set_root` 组合。
- Trainer 无缝反向：`Trainer::step_loss`——闭包只在 `Trace` 上做层前向登记 +
  `Trace::loss` 损失登记并返回标量，标量根梯度（1.0）装配、图反传、优化器步进全部
  收敛进方法；对标 `loss → backward → optimizer.step` 训练循环。
- 对拍 6 块：js 数值微分 / 对称性 / config 接通；损失节点 vs 手工解析梯度数值一致
  （dW/db 锚点）；JS 蒸馏损失节点 bias 梯度 vs 解析口径；clear_roots 根替换；
  step_loss 两步 e2e（损失下降 + 权重更新 + 梯度回填）。
- 评分：autodiff 10.0——自动图登记（前向同步挂 adjoint 由 Trace::forward_op 全覆盖）、
  损失接图、无缝反向三缺口全闭，无 P0/P1 缺口。残余（非缺口）：`Reduction::None`
  逐元素损失未接入损失节点（标量根梯度语义不匹配，显式留 P2）。
- 审计：L.code 43491→43639、L.test 27998→28166、prod_unsafe 14 不变、untested
  293→291、dead_pub 11 持平。纯主机路径，真机不需重测。加权 15.125 → 16.625 / 20。

**R137 落地（内核 DSL 8.0 → 10.0，第五个满分维）**
- 桥逐元素内核族：`.cargo/device/{cuda,musa}.toml` 的 `source` 段新增
  `llm_elemwise_kernel`（grid-stride）+ `llm_fill_kernel`，op 码 1–13（silu/gelu/
  softplus/sigmoid/heavy_tail/sqrt/recip/add/sub/mul/maximum/clamp_max/copy）与
  `tile::device::ElemOp` 逐位对齐；C ABI `llm_elemwise_f32` / `llm_fill_f32`（缓冲
  登记表越界/长度/同卡校验）。桩预检 cuda/musa 双栈 0 错。
- driver.rs FFI 接线（守 R115 约定）：`abi!` 表加 `FnElemwise`/`FnFill`；
  `bridge_symbols!` opt 段登记 `elemwise`/`fill`；`Bridge::elemwise_f32`/
  `fill_f32` 仅经 `ffi!` 宏 + `Self::checked`，调用点无新 unsafe。
- 设备映像后端 `src/tile/device.rs`：`DeviceTileLowering`（开放栈 cuda/musa）实现
  `TileLowering`，语句语义 Alloc→DevBuf::alloc+清零（与宿主 Gemm 累加语义对齐，实测
  修掉「未清零显存叠加」真机对拍偏差）、Copy→elemwise、Gemm→sgemm_idx+Add 合成累加、
  Clear→fill、Compute→按 OpKind 映射；Reduce 显式拒绝（诚实降级不静默回退宿主）。
  测试 6：gemm/逐元素全族/循环累加/reduce 拒绝/双后端 codec 对拍/op 码对齐。
- Parallel 真实并行（host.rs）：`ParMode::{Accumulate,Sequential}` 判定（写循环外
  缓冲且非累加器语义 → 顺序降级）+ `std::thread::scope` 按 range 分片并行。
  bench（release，5 轮）：shape 64×128×64 ×64 iters **并行 0.94ms/run vs 串行
  3.75ms/run = 3.99x**（宿主参考 matmul 内部行并行会叠加，如实注明）。
- 融合内核设备消费点（graph.rs）：`TileFusedKernel` 双后端——GPU 上下文且桥接通时
  走设备映像，设备映像未覆盖语义（如广播 bias Add）或桥缺省时诚实回退宿主；新增
  真机对拍 `fused_kernel_device_execution_matches_host`（无 bias 链走设备路径、输出
  与宿主逐元素一致）。
- 真机取证：sha1（MUSA）tile::device 6/0 + fused 1/0 + 宿主融合 1/0、MCC_ERRS=0；
  win（CUDA，vcvars64）同三组全绿、nvcc 报错 0；bjb1 本轮 ssh Connection refused，
  未取证如实记录。
- 审计：L.code 43639→44178、L.test 28166→28750、prod_unsafe 14 不变、untested
  291 持平、dead_pub 11 持平。加权 16.625 → 17.875 / 20。
