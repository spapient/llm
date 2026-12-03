# train — 自动微分 · 优化器 · 检查点

训练子系统的中性契约与可执行闭环：反向图按拓扑逆序传播链式法则，优化器持有状态
生命周期与偏差校正，检查点描述快照内容并留编解码适配点。逐元素张量运算下沉到注册
内核，本层不绑定具体后端；真实设备梯度累积、跨设备状态与文件格式落地属 P2。

## 文件职责（扁平布局，按职责命名）

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `autodiff.rs` | 反向图：算子伴随节点、入边、保存张量；叶子 `AccumulateGrad` 累积；逆序反向传播与多路径汇聚 | `GradGraph`、`GradNode`、`GradEdge`、`GradFn`（= `Adjoint` 别名） |
| `trace.rs` | 自动图录制器：前向执行同步选核、取回内核 adjoint 并登记反向节点；参数叶子 / 常量输入 / 图根登记；损失 f32 梯度装配为根梯度视图 | `Trace`、`gradient_view` |
| `optimizer.rs` | 优化器契约；SGD（动量 / Nesterov / 耦合衰减）与 AdamW（解耦衰减 / 偏差校正 / AMSGrad）；状态快照 | `Optimizer`、`Sgd`、`SgdConfig`、`AdamW`、`AdamWConfig`、`AdamWState`、`OptimizerSnapshot` |
| `scheduler.rs` | 学习率调度：global step → 乘子纯函数族（Constant/Linear/Cosine/Step/Warmup/Exponential/Noam）+ Composed（乘/均归约）/Sequential（分段）组合器；档案装配与递归不变量校验 | `LrScheduler`、`LrSchedulerConfig`、`LrScheduleKind`、`CombineOp`、`SegmentConfig` |
| `trainer.rs` | 单步编排门面：清梯度 → 前向闭包产图与根梯度 → 反向传播 → 调度器回填 lr → 优化器步进；配置经工厂装配 | `Trainer`、`TrainStep` |
| `checkpoint.rs` | 检查点快照：参数张量 + 优化器状态 + 元数据；读写 provider 契约 | `Checkpoint`、`CheckpointIo` |
| `mod.rs` | 模块聚合与公共再导出 | — |

## 不变量（构造入口收敛，错误走 `Result` / `FrameError`）

- 图节点按前向记录顺序排列，逆序即反向拓扑序；节点下标即图身份，`GradEdge.node` 指向该下标。
- 多路径汇聚的同输出梯度经注册表 `Add` 内核逐元素累加；叶子已有梯度同样叠加，不取首份、不覆盖丢弃。
- 录制器一次选核既跑前向又取内核 adjoint；无 adjoint 钩子的算子登记不反传空节点，前向结果照常返回；冻结参数与特征常量不回流梯度，仅占图拓扑槽位。
- 反向传播入口校验 `root_grad.len() == roots.len()`，数量不符报 `InvalidState`，不静默截断配对。
- 空梯度分支报 `InvalidState`；形状 / 精度不符的视图相加走 `shape_mismatch` / `UnsupportedDtype`，不静默广播或降级。
- AdamW 解耦权重衰减：一阶 / 二阶矩只由数据梯度 `g` 估计；参数先乘性收缩 `θ(1−ηλ)`，再减学习率步长，衰减不进矩估计。
- 偏差校正 `m̂ = m/(1−β1^t)`、`v̂ = v/(1−β2^t)`；每参数状态步数独立计数；AMSGrad 以 `vmax = max(vmax, v̂)` 替代 `v̂` 进预条件器。
- SGD 耦合衰减 `g ← g + λ·p`；动量 `v ← μ·v + (1−dampening)·g`；Nesterov 方向 `g + μ·v`；动量为零时直通梯度。
- 优化器只面向 `KernelRegistry` 派发逐元素内核，状态缓冲（动量 / 一阶矩 / 二阶矩 / vmax）由本层持有。

## 抽象边界

- `Optimizer`、`CheckpointIo` 均 `Send + Sync` 对象安全；新优化器实现 `Optimizer::step/zero_grad/name` 挂入主干，注册表按设备 / 精度替换内核。
- `GradFn` 是 `prof::operator::Adjoint` 在反向图侧的别名；前向内核经 `Operator::adjoint` 挂出同一伴随实现，不在训练层重复定义伴随契约。
- 状态快照 `OptimizerSnapshot` 按参数名承载各 kind 状态（`OptimizerParamState::Sgd` 动量速度项 / `AdamW` 矩状态）；`Checkpoint` 只描述内容，落盘格式由 `CheckpointIo` provider 选择（原生格式 / safetensors / gguf）。

## 冻结边界（P2，本层不落地）

参数分组（分组学习率 / 衰减）、学习率调度、梯度裁剪、稀疏 / 量化优化器状态、快照恢复回写优化器、跨设备优化器状态迁移、自动追踪根节点与控制流图重建、检查点文件格式的具体编解码实现，均属执行层与上层装配；本层只产出可反传、可步进、可快照、可审计的中性闭环。
