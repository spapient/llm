# prof 算子 / 模块 / 参数契约层 — 两轮六轮迭代优化与复评报告

> 对象：`src/prof/`（算子族与签名、单态内核契约、参数持有、模块树与 state dict）。
> 取证 → 落地 → 闸门复核，两轮各三轮自主反思；评分只对层内可验证项给分，冻结边界
> 在子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 文件 | `mod.rs` 15 · `module.rs` 170 · `operator.rs` 264 · `param_bag.rs` 71 · `parameter.rs` 144；`README.md` 空（0 字节） |
| 规模 | 生产 664 行，**3 条 `rstest!`**（operator 1、module 2），0 裸 `#[test]` |
| 对外引用 | `OpKind/OpLabel/OpDef/AttrMap/AttrValue` 被 registry、nn/spec、nn/layers、graph、profile 使用；`Module/ParameterSet/ParamStore/Parameter/GradEntry` 被 nn/contract、nn/layers、train/autodiff、train/optimizer、nn/spec 使用 |
| 已具备 | 参数 / 子模块递归树；路径键 state dict；`KernelOp<B,E>` 编译期单态核心；`Adjoint` 局部反向契约；`Send + Sync` 对象安全 |

### 基线缺口（取证结论）

1. **文档漂移**：operator.rs 旧注释把擦除态 `Operator` 当成本层类型引用；该 trait 实际定义在 `src/contract.rs:88`，本层 `KernelOp` 是编译期单态核心，二者经装配桥对接。
2. **泄漏内部可变槽的冗余 API**：`Parameter::grad_mut` 直接暴露 `&mut Option<TensorView>`，无任何外部调用方；梯度写回应统一走 `set_grad`。
3. **命名偏离惯用法 / 语义过载**：`ParamBag::params()` 返回裸 `Vec` 切片访问器；`Bag` 一词同时承担 `WeightBag`（磁盘权重包）与运行期参数所有者两种含义，标签口径不清。
4. **测试覆盖薄**：参数标志、梯度槽资格、集合查找 / 过滤、登记下标、递归路径、缺键跳过、属性覆盖与空表、族名往返、标签 Display 均无用例锁定。
5. **文档与不变量缺位**：README 空白；参数唯一所有者、梯度资格收口、路径拼接规则、容器角色分立等约束只散在代码里。

## 2. 第一轮：质量 / 命名 / 测试补强

### round1 — 质量 / 结构

- **文档校准**：operator.rs 模块文档、`Adjoint`、`KernelOp` 三处把本不存在的 `Operator` 引用改为 `crate::contract::Operator`；`nn/contract.rs:61` 断裂链接同步修正。
- **删除冗余泄漏 API**：移除 `Parameter::grad_mut`；梯度读 `grad()`、写 `set_grad()`、清槽 `zero_grad()` 收口。
- **命名收敛**：`ParamBag::params()` → 惯用法切片访问器（第二轮进一步移除，见下）。

### round2 — 抽象 / 测试

- **测试补强**（全量 `crate::rstest!`，0 裸 `#[test]`）：族名往返 + `Custom` 回退；`OpLabel` 三种 Display；属性覆盖与空表；参数标志与梯度槽；集合查找 / 过滤；登记下标；递归路径 `net.blk.w`；缺键跳过；路径拼接规则。
- **抽象边界复核**：模块所有者与优化器 / 注册表按名视图角色分立，不抽共享内层访问器，避免抽象税。

### round3 — 自反思复核

- 清零 prof 相关 rustdoc 警报（宏体内 `$Custom` 链接改行内代码）；补齐 `ParameterSet` 遍历 / 查找文档与复杂度去向；README 落地定位、职责表、不变量、边界与冻结面。

## 3. 第二轮：更名与代码精简（本轮）

### round1 — 语义更名 `ParamBag` → `ParamStore`

- **问题**：`Bag` 与 `WeightBag`（磁盘权重包）语义过载；`ParamBag` 字面「袋」非 Rust 惯用语义。取证确认其真实角色是**模块侧参数唯一所有者**：持模块身份 + 参数表，`add_param` 返回登记下标，实现 `Module` 参数侧委托。
- **更名落地**（仓内全量一致替换，无外部 crate 依赖）：
  - 类型 `ParamBag` → `ParamStore`；文件 `param_bag.rs` → `param_store.rs`；模块路径 `prof::param_bag` → `prof::param_store`；`lib.rs` 再导出同步。
  - nn 侧镜像：字段 `bag` → `store`；轨 trait `LeafBag` → `LeafStore`；取出器 `bag()/bag_mut()` → `store()/store_mut()`；宏 `leaf_bag!` → `leaf_store!`。
  - 活文档 `nn-design.md` 6.5 节代码块与全部引用同步；历史快照报告（kimi/glm/deepseek/audit/round4）保留时点原状不改写。
- **辨析保留**：`WeightBag` 是磁盘格式中间表示，与运行期 `ParamStore` 不复用同一词；`ParameterSet` 仍是优化器 / 注册表的按名视图，三者命名各守其义。

### round2 — 死 API 清除与结构去重

取证逐方法核对生产侧调用点后，移除**零外部调用方**的公共接口及其绑定用例：

| 移除项 | 归属 | 判定依据 |
| --- | --- | --- |
| `Parameter::into_tensor` | parameter.rs | 全仓 0 调用；owned 排空无消费方 |
| `Parameter::with_prefix` | parameter.rs | 仅自有测试；路径拼接在 `Module::collect/load` 遍历期经 `join_path` 完成，不回写参数名 |
| `ParameterSet::trainable()` | parameter.rs | 0 生产调用；可训练资格已由 `grad_entries` 收口，过滤视图重复 |
| `ParameterSet::validate_shapes()` | parameter.rs | 占位钩子 0 调用；形状比对在 `Module::load` 回填处按名完成，占位 API 误导 |
| `ParamStore::as_slice()` | store.rs | 0 外部调用；`parameters()` 已提供等价视图 |
| `ParamStore::param_mut()` | store.rs | 0 调用；嵌入方按下标只取只读引用，可变侧走 `parameters_mut()` |
| `AttrMap::get()`（原始取值） | operator.rs | 0 外部调用；收为私有 `pick` 内部依赖，公共面只留五个类型化取值器 |

- **构造器去重**：`Parameter::trainable / frozen` 抽出私有 `new(name, tensor, requires_grad)`，消除两份重复字段初始化。
- **保留判定**：`OpLabel::named`（族:名复合标签，支撑 `(Some, Some)` Display 态）、`AttrMap` 五个类型化取值器族、`ParameterSet::iter`（与 `iter_mut` 对称的只读遍历）、`ModuleTree`（`Module` trait 的参考组合实现）虽当前生产调用少，属契约完整性与对称 API，不删。

### round3 — 闸门复核与文档同步

- README 职责表、不变量、抽象边界、冻结面按新命名与精简后的公共面重写；移除已删 API 的描述。
- 全量闸门复核（见 §5）。

## 4. 标杆对照

| 能力 | PyTorch `nn.Module` | Burn `ModuleRecord` | 本层现状 |
| --- | --- | --- | --- |
| 参数 / 子模块树 | 递归树，`children / parameters` 迭代，`named_*` 带前缀 | derive `Module`，参数按路径入 Record | `Module` trait + `ModuleTree`，`parameters / children / children_mut` 递归遍历 |
| 状态序列化 | `state_dict` 点分键，`load_state_dict(strict=)` | `into_record / load_record`，`allow_partial` | `state_dict` 点分路径；`load` 缺键跳过、形状不符报错中止；无 strict/partial 模式枚举（P2） |
| 可训练标记 | `Parameter` 包裹张量，`requires_grad`，`requires_grad_()` 原地冻结 | Record 区分参数 / 常量 | `Parameter::trainable / frozen`，`requires_grad`，`grad_entries` 资格收口 |
| 后端解耦 | 张量绑后端，模块不显式泛型 | 模块泛型 `Backend`，Record 后端无关 | `KernelOp<B,E>` 单态核心；擦除态 `contract::Operator` 经装配桥适配 |
| 非学习持久态 | persistent / non-persistent buffer | Record 承载 | 未建模 buffer（P2） |
| 注册机制 | 属性反射自动登记 | derive 宏字段扫描 | 显式 `add_param / add_child` + 登记下标，无反射 / 宏魔法 |

**主动规避的标杆缺点**：
- 不引入 PyTorch 式属性反射自动登记；参数归属显式写进 `ParamStore`，嵌入方只存下标，梯度槽与张量写回落到同一份参数。
- 不把梯度槽与模块纠缠；梯度累积由 autodiff AccumulateGrad 完成，`Parameter` 只持槽，不做相加。
- 不复刻 Burn derive 宏对字段扫描的隐式耦合；`Module / Forward` 为显式 trait，遍历与回填主干可读可测。
- 开放枚举 `OpKind::Custom` 避免为新算子反复改枚举重编内核链；白名单拼写校验收在装配层。

## 5. 闸门证据（第二轮 round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `rustfmt --check --edition 2021 src/prof/*.rs` | 通过 |
| `cargo clippy --workspace --all-targets` | prof 子系统 0 warning、0 error |
| `cargo test --workspace` | lib **448** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| prof `rstest!` | **13** 条，0 裸 `#[test]` |
| prof 代码量 | 生产 **584** 行 / 测试 177 行 / README 52 行；基线生产 664 行（生产代码 −80 行） |

> 注：第一轮末 lib 449 passed；第二轮移除 1 条死 API 绑定用例（`with_prefix`）后 448 passed，0 failed。
> 闸门期间曾出现一次 Sequential / Residual `E0119` 瞬时冲突，复核为并发在途改动的中间态，
> 重编后 `impl Module` 边界（叶子走 `LeafStore` blanket、组合容器显式 impl）无重叠，全仓回归 0 failed。

## 6. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.5 | 9.0 | `Module/Forward` 树、`KernelOp` 单态 ↔ `contract::Operator` 擦除、`ParamStore` 所有者 / `ParameterSet` 视图三层分立清晰。扣 0.5：未建模 buffer 非学习持久态；`Module` trait 公共 API 与内部递归 `collect/load/children_mut` 混在同一层级；缺 strict / partial 加载模式枚举。 |
| 质量 | 9.5 | 9.0 | 形状不符走 `FrameError::shape_mismatch`，梯度资格在 `grad_entries` 收口，无 `unwrap` 穿透；死 API 与占位钩子清除后公共面无空转方法。扣 0.5：`OpDef` 无名称 / 形状实质校验、参数重名未拒绝（P2）。 |
| 命名规范 | 9.7 | 9.5 | `Bag` 语义过载解除：`ParamStore`（运行期参数所有者）/ `WeightBag`（磁盘权重包）/ `ParameterSet`（按名视图）三名分立；字段、轨 trait、取出器、宏一致更名；访问器对齐惯用法，族名蛇形名表单点维护。扣 0.3：历史快照文档仍保留旧名（时点证据，不改写）。 |
| 可维护性 | 9.5 | 9.0 | 公共面收窄到有调用方的方法，构造器内部去重；README 职责 / 不变量 / 边界齐备，名表单源，clippy / fmt 净。扣 0.5：buffer 缺位时持久非学习态需绕路；递归回填错误在首个形状不符处中止，缺批量报告。 |
| 可扩展性 | 9.5 | 9.0 | 新后端实现 `KernelOp<B,E>`，新模块实现 `Module/Forward`；`OpKind::Custom` 开放扩展。扣 0.5：内核注册表 / 工厂注入属 P2；新增容器需补 trait 遍历臂。 |
| 可测试性 | 9.0 | 8.5 | 13 条用例覆盖构造 / 查找 / 梯度资格 / 递归路径 / 缺键跳过 / 形状拒绝 / 名表往返 / Display；死 API 绑定用例随接口一并移除。扣 1.0：缺 property / 序列化往返 / 跨后端同拓扑语义对拍（P2）。 |
| 性能 | 9.0 | 7.0 | 层内为元数据遍历，一次性 O(n)；`get/get_mut` 线性扫描（参数表规模小，哈希索引 P2）；`state_dict` 克隆视图为设计内行为，无热路径。子系统扣 2.0：真实设备张量写回、内核发射、梯度累积接入 AccumulateGrad 均属 P2 冻结边界。 |
| **综合** | **9.40** | **8.85** | 层内契约在更名去重后更紧、公共面更窄；距满分差距集中在 P2 执行面、buffer / strict 态与 property 测试，非本层可在不越界前提下闭合。 |

## 7. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：persistent / non-persistent buffer 建模；`load` 引入 strict / allow_partial / 缺键与多余键报告模式；`Module` 公共 trait 与内部递归实现分层（sealed 或独立 helper）。
- **质量 → 10**：`OpDef` 名称非空 / 输入输出形状良构校验；参数 / 子模块同级重名拒绝；`ParameterSet` 逐参数形状比对落地。
- **性能 → 10**：参数按名哈希索引（`get/get_mut` O(1)）；state_dict 视图零拷贝 / 懒引用；优化器状态挂接与梯度累积进 AccumulateGrad；设备张量写回由后端 Kernel 落地。
- **可扩展性 → 10**：内核注册表与工厂注入；档案驱动的模块默认拓扑；新算子族与新后端的装配桥自动适配。
- **可测试性 → 10**：参数 / 模块树 property 与序列化往返；跨后端同拓扑 state dict 一致性对拍；strict / partial 加载模式用例。

## 8. 参考来源

- PyTorch 模块状态、参数 / buffer 与 `state_dict`：<https://docs.pytorch.org/docs/main/notes/modules.html>
- PyTorch `nn.Module` 参数、`requires_grad`、`state_dict` 前缀：<https://docs.pytorch.org/docs/stable/generated/torch.nn.Module>
- PyTorch `load_state_dict(strict)` 键匹配语义：<https://docs.pytorch.org/rl/main/reference/generated/torchrl.objectives.llm.RayMCAdvantage.html>
- Burn `ModuleRecord` 路径键记录与 `allow_partial`：<https://burn.dev/books/burn/building-blocks/record.html>
- Burn 后端无关 Record 与权重存储：<https://burn.dev/books/burn/saving-and-loading.html>

> 注（2026-12-02）：本轮记录的是 `param_bag.rs → param_store.rs` 的历史更名链，正文保留原状；其后 `param_store.rs` 又更名为 `store.rs`，表中文件列已按现行名对齐，类型名 `ParamStore` 未变。
