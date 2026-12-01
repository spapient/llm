# train 自动微分 / 优化器 / 检查点层 — 三轮自主反思优化与复评报告

> 对象：`src/train/`（反向图、SGD/AdamW 优化器、状态快照、检查点契约）。
> 取证 → 落地 → 闸门复核，三轮自主反思；评分只对层内可验证项给分，冻结的 P2 执行面在
> 子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 文件 | `autodiff.rs` 188 · `checkpoint.rs` 43 · `mod.rs` 12 · `optimizer.rs` 536；`README.md` 空（0 字节） |
| 规模 | 生产 **649** 行 / 测试 130 行；**5 条 `rstest!`**（全部在 optimizer），0 裸 `#[test]` |
| 锁定公共面 | testkit `OptimizerStep`：`Sgd::new(SgdConfig::default())`、`AdamW::new(AdamWConfig::default())`、`Optimizer::step(params, ctx, registry)`；`reference.rs`：`GradGraph::default`、`record/record_leaf/set_root/backward`、`GradEdge{node,slot}` |
| 内部面（无外部生产调用） | `Checkpoint/CheckpointIo/OptimizerSnapshot/AdamWState/SgdConfig/AdamWConfig/Sgd/AdamW/Optimizer`，P2 持久化与装配骨架 |
| 已具备 | 反向图逆序拓扑传播、多路径汇聚 Add 累加、叶子梯度叠加；SGD 动量/Nesterov/耦合衰减；AdamW 解耦衰减/偏差校正/AMSGrad；状态缓冲按参数登记；类型化 `FrameError` |

### 基线缺口（取证结论）

1. **冗余身份字段**：`GradNode.id` 与节点在 `nodes` 向量中的下标完全重复，record/record_leaf 双份维护，backward 再按该字段取梯度桶。
2. **零调用检视访问器**：`Sgd::config()`、`AdamW::state()` 在生产与测试均 0 调用；配置与状态读取没有外部消费方。
3. **EMA 块三处重复**：SGD 动量、AdamW 一阶矩、二阶矩各写一遍「标量缩放旧值 + 标量缩放梯度 + Add」六行块，系数与标签不同，结构同构。
4. **根梯度配对无校验**：`backward` 用 `zip` 配对 roots 与 root_grad，数量不符时静默截断，失配梯度被丢弃而不报错。
5. **槽位初始化越界隐患**：根梯度入桶时 `resize_with(1, …)` 后直接索引 `slots[edge.slot]`，slot>0 会越界；与输入边入桶的 resize 口径不一致。
6. **测试覆盖薄**：autodiff 图结构、checkpoint 内存字段往返无用例；Nesterov、zero_grad、AMSGrad 多步与快照步数未锁定。
7. **文档缺位**：README 空白；状态生命周期、解耦衰减口径、累加不变量只散在代码注释。

## 2. 三轮迭代记录

### round1 — 结构精简与死代码清除

- **删除冗余 `GradNode.id`**：节点下标即图身份，`GradEdge.node` 指向该下标；record 返回下标，backward 改用 `enumerate().rev()` 的下标取梯度桶，消除双份身份维护。
- **收窄节点字段可见性**：`GradNode` 字段由 `pub` 改为私有，仅 record/record_leaf 构造、backward 同模块读取；外部只能经 `GradEdge` 引用节点。
- **移除零调用访问器**：`Sgd::config()`、`AdamW::state()` 删除；配置仍经构造器传入，状态快照由 `OptimizerSnapshot::capture` 直读内部表。
- **根梯度数量校验**：`backward` 入口比对 `root_grad.len() == roots.len()`，不符报 `FrameError::InvalidState`，不再静默 zip 截断。
- **修复槽位越界**：根梯度入桶统一按 `edge.slot + 1` resize，与输入边入桶口径一致。

### round2 — 抽象去重与测试补强

- **抽出 EMA 助手**：`ema_update(ctx, registry, old, coeff_old, grad, coeff_grad, label)` 收口「`coeff_old·old + coeff_grad·grad`」结构；SGD 动量缓冲、AdamW 一阶矩、二阶矩三处内联缩放+相加块改走助手，标签随调用点传入。
- **内联 `zero_grad_all`**：trait 默认 `zero_grad` 直接遍历 `iter_mut` 调 `zero_grad()`，删除仅一层转发的私有助手。
- **测试补强**（全量 `crate::rstest!`，0 裸 `#[test]`）：
  - autodiff：record 后节点计数（叶子 + 算子节点）；根梯度数量失配返回 `Err`。
  - checkpoint：`Checkpoint::new(step)`、参数插入、元数据写入、优化器状态缺省在内存往返可读回。
  - optimizer：Nesterov 方向 `g + μ·v` 首步数值；`zero_grad` 清空梯度槽；AMSGrad 两步跑通，快照 `kind="AdamW"`、`step==2`、`vmax` 已登记。

### round3 — 反思复核与文档收口

- 全仓检索旧符号残留：`node.id`、`config()`、`state()` 方法在生产代码 0 命中；`docs/glm.md` 训练行同步移除 `id` 字段描述并校正行号；历史快照报告保留时点原状不改写。
- README 落地：定位、四文件职责表、八条不变量、抽象边界、P2 冻结面。
- 全量闸门复核（见 §4），clippy / fmt / check 净，0 failed。

## 3. 标杆对照

| 能力 | PyTorch autograd | AdamW (Loshchilov & Hutter 2019) | 本层现状 |
| --- | --- | --- | --- |
| 叶子梯度累积 | 多次 backward 梯度累加到 leaf `.grad`，不覆盖；入队前需 `zero_grad` | — | AccumulateGrad 节点吸收上游梯度；已有梯度经 Add 内核叠加；`Optimizer::zero_grad` 清空槽 |
| 反向拓扑 | 按 `grad_fn` 逆序从 loss 向叶子传播链式法则 | — | 节点按前向记录顺序排列，逆序即反向拓扑序；多路径汇聚按分量累加 |
| 矩估计 | — | 一阶 / 二阶矩只由数据梯度估计 | `m ← β1·m + (1−β1)·g`、`v ← β2·v + (1−β2)·g²`，EMA 助手共用 |
| 权重衰减 | SGD 耦合 `g ← g + λ·p` | AdamW 解耦：衰减不进矩估计，参数先乘性收缩 | SGD 耦合衰减；AdamW 解耦衰减 `θ(1−ηλ)` 后减 lr 步长 |
| 偏差校正 | — | `m̂ = m/(1−β1^t)`、`v̂ = v/(1−β2^t)` | 每参数步数独立计数，入口校正；AMSGrad `vmax` 替代 `v̂` |
| 状态持久化 | `state_dict` 分参数保存优化器状态 | 快照含 m/v/step | `OptimizerSnapshot` 按 kind 承载 AdamW m/v/vmax/step 与 SGD 动量速度项；恢复回写仍属 P2 |

**主动规避的标杆缺点**：
- 优化器只面向 `KernelRegistry` 派发逐元素内核，不绑定具体后端；状态生命周期与校正系数留在本层，张量运算下沉注册内核。
- 不把伴随契约在训练层重复定义；`GradFn` 直接别名 `prof::operator::Adjoint`，前向内核经 `Operator::adjoint` 挂出同一实现。
- 衰减口径显式分立：SGD 耦合进梯度、AdamW 解耦进参数收缩，不混用两种正则口径。
- 根梯度失配显式报错，不靠 zip 静默丢弃；槽位 resize 按实际 slot 口径，不靠固定长度赌越界。

## 4. 闸门证据（round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error、0 warning |
| `cargo clippy --workspace --all-targets` | train 子系统 0 warning、0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **457** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| train `rstest!` | **12** 条（autodiff 2、checkpoint 1、optimizer 9），0 裸 `#[test]` |
| train 代码量 | 生产 **703** 行 / 测试 266 行 / README 35 行；基线生产 649 行、测试 130 行 |

> 注：基线 lib 450 passed；本轮新增 autodiff 2、checkpoint 1、optimizer 4（含 SGD 快照动量捕获）共 7 条后 457 passed，0 failed。
> 生产代码增量来自根梯度校验守卫、EMA 共享助手与泛化快照枚举；删除的冗余身份字段、零调用访问器、转发助手与三处内联重复块已抵消大部分；测试 +136 行为覆盖投资。reference.rs 已锁定的两次反传累加用例回归通过。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.4 | 8.6 | `Optimizer` trait 端口 + 注册表派发、`GradGraph` 拓扑逆序、`GradFn` 伴随别名、快照/检查点契约分层清晰；EMA 同构块收进共享助手；快照已泛化为 `OptimizerParamState` 枚举，SGD 动量与 AdamW 矩状态同表承载。扣 0.6：参数分组缺位；根节点靠手动 `set_root`，无自动追踪；叶子仍装箱一个从不 apply 的 AccumulateGrad func。 |
| 质量 | 9.3 | 8.5 | 根梯度数量显式校验；形状/精度不符走类型化错误；多路径与已有梯度均经 Add 叠加不覆盖；空分支报 `InvalidState`。扣 0.7：`bias_correction` 的 `step as i32` 缺饱和保护，校正系数未防 0 除；无梯度裁剪；快照与状态无一致性回读校验。 |
| 命名规范 | 9.7 | 9.4 | `GradFn` 别名语义在文档点明；EMA 助手名与系数口径一致；`SgdState` 私有内聚；快照枚举变体名 `Sgd/AdamW` 与优化器 kind 对齐。扣 0.3：`g2` 缩写可再语义化。 |
| 可维护性 | 9.4 | 8.8 | 三处 EMA 块单点维护；README 不变量齐备；clippy/fmt 净；死访问器与冗余字段清除后公共面无空转；新增优化器只需扩快照枚举变体。扣 0.6：配置字段公开可变，无构造期校验收口。 |
| 可扩展性 | 9.2 | 8.4 | 新优化器实现 `Optimizer` 三方法即可挂入；注册表按设备/精度替换内核；新伴随经 `Operator::adjoint` 接入。扣 0.8：无优化器注册表/工厂注入；不支持参数分组、稀疏/量化状态、lr 调度器挂载。 |
| 可测试性 | 8.9 | 8.4 | 12 条用例覆盖 SGD 直通/衰减/动量/Nesterov/清梯度/快照动量捕获、AdamW 首步数值/AMSGrad 两步/快照步数与 vmax、图计数/失配报错、检查点内存往返；reference.rs 锁定两次反传累加。扣 1.1：二阶矩/校正系数只在首步数值断言；无 property 测试、无跨优化器一致性对拍；快照回读未校验张量等值。 |
| 性能 | 8.7 | 6.3 | 状态缓冲 `get_or_insert` 复用；EMA 共享减少一份结构定义；AdamW 大变体装箱收敛枚举体积。子系统扣 2.4：每个逐元素运算经一次注册表派发与视图 clone；真实设备梯度累积、跨设备状态迁移、融合优化器内核均属 P2 冻结边界，层内不可验证吞吐。 |
| **综合** | **9.23** | **8.34** | 去冗余、收重复、补校验与覆盖后闭环更紧，快照已跨优化器 kind 泛化；距满分差距集中在 P2 执行面、参数分组、快照恢复回写与真实设备状态运算，非本层可在不越界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：快照恢复回写优化器（当前仅捕获）；自动追踪 loss 根节点与控制流图重建；叶子节点不必装箱无 apply 的 func；优化器注册表/工厂注入。
- **质量 → 10**：`bias_correction` 步数饱和与校正系数防 0 除；梯度裁剪入口；快照参数张量与当前状态等值回读校验；配置构造期范围校验（lr/β/ε 合法区间）。
- **性能 → 10**：融合优化器内核（矩更新 + 预条件 + 衰减单 kernel 发射）；状态缓冲零拷贝视图；跨设备优化器状态迁移；减少逐元素派发的视图 clone。
- **可扩展性 → 10**：参数分组（分组 lr/衰减/β）；学习率调度器挂载；稀疏 / 量化优化器状态；新优化器状态随快照结构自动序列化。
- **可测试性 → 10**：AdamW 二阶矩与校正系数多步数值断言；优化器 property 与跨实现一致性对拍；快照保存/恢复往返等值；反传图 property（连通性、无环、叶子齐备）。

## 7. 参考来源

- PyTorch `torch.autograd.backward`：梯度累加到叶子、需先 `zero_grad`：<https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.md>
- PyTorch autograd 机制：leaf `.grad` 累积与梯度布局：<https://docs.pytorch.org/docs/main/notes/autograd.html>
- AdamW 解耦权重衰减正则化（Loshchilov & Hutter, 2019, arXiv:1711.05101）：<https://arxiv.org/pdf/1711.05101v3.pdf>
- AdamW 算法口径与解耦衰减讨论（Cornell Optimization Wiki）：<https://optimization.cbe.cornell.edu/index.php?title=AdamW>
