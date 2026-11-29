# 整体架构审计：分层 · 耦合 · 职责 · 命名 · 泛型/配置

> 范围：工作区三成员 `llm2`（生产 lib，`src/`）、`testkit`（测试/门禁工具 lib，单向路径依赖 `llm2`）、`xtask`（门禁编排 bin，依赖 `llm2` + `testkit`）。
> 方法：剥离 `#[cfg(test)]` 块后抽取生产 `use crate::…` 依赖边；扫描生产路径 `unwrap/expect/panic/unreachable`；按 README §1 分层表核对方向；大文件按类型/trait/函数清单判断职责聚合。所有结论可回链到具体文件行。
> 立场：骨架期不引新依赖；P0 为已落地修复，P1 为边界清晰、可纯搬迁不改行为的候选，P2 为既有文档已登记的真实实现占位。

## 1. 基线实测（门禁全绿）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace --all-targets` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace --all-targets` | 234 passed（llm2 175 + testkit 52 + xtask 7）+ 10 ignored（6 bench + 4 iai）/ 0 failed |
| deny / audit / machete / orphans / dupes / typos | 默认 10 阶段全过 |
| 生产路径裸 `unwrap/expect/panic/unreachable` | 扫描为 0（仅 `cfg(test)` 夹具内允许） |

## 2. 分层与依赖方向

### 2.1 依赖层级（自底向上，依赖只能指向下层）

```text
std(scalar/shape/convert/toml/error/name)
  → dtype → storage → device(framework/registry) → tensor
  → weight / format → prof(operator/module/parameter) → config / tile
  → graph → train(autodiff/optimizer/checkpoint) → nn
  → pipeline(context/dispatch/compare/reference/pipeline) → engine
comm  中立并行基础设施契约，pipeline / train 共同依赖，不挂在任一业务子系统下
exec  中立执行接缝契约（ExecutionContext / ExecutableKernel），graph / pipeline 共同依赖，不挂在装配子系统下
```

### 2.2 已核对的生产边（无回边）

- `tensor` 生产依赖仅 `device/dtype/std/scalar/shape/storage`；`pipeline/prof/train` 引用均在 `cfg(test)` 桩后端内。
- `device::framework` 生产依赖仅 `device::registry/device/dtype/std`；`config` 引用在测试块内。
- `train → pipeline::context`、`train → pipeline::dispatch::KernelRegistry`：train 位于 pipeline 上层，向下依赖允许。
- `graph → exec`：图编译产物与 VM 只持中立执行句柄，不反向引用 pipeline 上下文 / 注册表；pipeline 具体 `Context` 装配实现 `ExecutionContext`。
- `testkit → llm2`、`xtask → llm2 + testkit`：单向，主 crate 不反向依赖工具层。

## 3.  Findings 与处置

### P0 — 本轮已修复

#### F1 通信契约误挂训练子系统，造成下层 → 上层反向依赖

- **现象**：`Communicator` / `CommunicatorOf` / `ReduceOp` 原定义在 `src/train/comm.rs`；`pipeline::pipeline::DevicePipeline::forward` 为流水并行传入 `Option<&dyn Communicator>`，使 pipeline（下层）反向依赖 train（上层），形成 sibling 模块环。
- **判定**：集合通信是并行基础设施契约，服务数据 / 张量 / 流水三种并行，不专属训练；与 `autodiff / optimizer / checkpoint` 不是同一变化轴。
- **处置**：契约下沉为中立模块 `src/comm.rs`；`lib.rs` 声明并在 prelude 导出 `Communicator / CommunicatorOf / ReduceOp`；`train/mod.rs` 移除 comm 模块与再导出；`pipeline.rs`、`tensor.rs` 测试桩改指 `crate::comm`。README §1 分层表与 §5 模块清单同步。
- **验证**：pipeline 生产路径不再 `use crate::train`；门禁全绿；孤儿扫描 llm2 / testkit 均 No orphans。

#### F2 图 IR 向上引用 pipeline 上下文与内核句柄，反向依赖上层装配

- **现象**：`src/graph.rs` 生产导入 `pipeline::context::Context`、`pipeline::dispatch::Kernel`；`Executable` 持 `Vec<Arc<dyn Kernel>>`，`VMExecutor` 持 `Context`。
- **判定**：图编译产物只需要设备标识与擦除前向句柄，不接触适配、流队列、缓存池等装配细节；执行接缝属中立契约，下层图 IR 不应反向依赖上层 pipeline 装配。
- **处置**：新增中立模块 `src/exec.rs`——`ExecutionContext`（`device()` 最小访问面，`Send + Sync`）与 `ExecutableKernel`（`forward` 擦除句柄）；`Context` 实现 `ExecutionContext`；`Operator::forward` 形参改 `&dyn ExecutionContext`，并以 blanket `ExecutableKernel for K: Operator` 泛型桥接；`Executable` 改持 `Vec<Arc<dyn ExecutableKernel>>`，`VMExecutor` 持 `Box<dyn ExecutionContext>`（构造器收 `impl ExecutionContext + 'static`）；reference / testkit / optimizer 桩内核签名同步中立化。graph 生产路径不再 `use crate::pipeline`（测试夹具仍构造具体 `Context`）。README §1 分层表与 §5 模块清单同步。
- **验证**：门禁 10 阶段全绿，222 passed / 0 failed；orphans 无残留；生产依赖边 grep 确认 graph 无 `crate::pipeline` 引用。

#### F3 双通信 trait 方法表重复，泛型参数未进签名

- **现象**：`src/comm.rs` `Communicator` 与 `CommunicatorOf<E: Numeric>` 各列同一组 7 个方法（all_reduce / all_gather / reduce_scatter / broadcast / send / recv / barrier）；`E` 边界未出现在任何方法签名上（入参仍是 `TensorView`），两套签名靠人工保持同步。
- **判定**：骨架期真实 comm 后端与类型化缓冲均未落地，类型化通道属 P2；当前预埋的泛型 trait 不承载单态化收益，反而是重复方法表这一独立变化轴。取向 (b)：收敛为擦除单体，类型化对应物待后端落地再补。
- **处置**：删除 `CommunicatorOf<E>` 及其 `Numeric` 边界；prelude 只导出 `Communicator / ReduceOp`；`tensor.rs` 测试桩移除 `StubComm` 与泛型边界 `C: CommunicatorOf<E>`；README §4.1 双层表移除通信行，模块清单注明类型化通道留 P2。
- **验证**：`check --workspace --all-targets` 无 warning；门禁全绿；grep 无 `CommunicatorOf` 残留。

#### F4 大文件职责聚合偏厚，按职责拆子模块

- **现象**：`reference.rs` 约 797 行混合标量编解码 / 物化视图 / 纯数学 / oracle 内核 / 装配桥；`dispatch.rs` 约 769 行混合契约 trait 与 `Dispatcher` 装配选核。
- **判定**：契约定义与装配实现是两个变化轴；主机边界、内核实现、装配桥三类职责应分文件；跨模块项收 `pub(crate)`，不外泄到上层。
- **处置**：`dispatch/` 拆 `contract`（`Operator`/`Kernel`/`OpKey`/`KernelRegistry`）+ `registry`（`Dispatcher`/候选解析/资格过滤/redispatch），`mod.rs` 再导出保持 `crate::pipeline::dispatch::{…}` 公共路径不变；`reference/` 拆 `host`（`HostScalar`/`Slice`/数学 helper）+ `kernels`（`ReferenceKernel`/各族 oracle/adjoint）+ `bridge`（`HostKernel` 装配桥/`register_reference`）；rstest 真值表原样搬迁，不改行为。
- **验证**：门禁全绿，222 passed / 0 failed；外部公共路径与导入点不变；orphans 无残留。

#### F5 pipeline 解码职责上收 + 双轨候选表泛型化 + 族路径策略链配置化

- **现象**：`compare.rs` 内 17 臂主机字节→f64 解码 match 属 dtype 职责却滞留比对器；`Dispatcher` 双轨各持“候选队列 + 回退”两张同构 HashMap，字段与 entry/insert/get 样板重复；族路径 `kind_candidates` 写死 `[Reference]` 策略链，未读算子配置的 `policy.strategy_chain()`，与按名路径配置化口径不一致。
- **判定**：解码单事实源上收 dtype，比对 / 对拍 / 统计可复用；双轨“队列 + 回退”是同一结构轴，泛型表收敛键类型差异；族路径策略链应与按名路径同走配置派生，缺省回退参考档。
- **处置**：新增 `DType::decode_host_f64` 主机标量解码入口（checked 偏移 / 截断报错），compare.rs 改委托、删本地 match 与 `le`；`CandidateTable<K, F>` 泛型表（`push` / `insert_fallback` / `list` / `fallback`，`Borrow` 兼容 `&str` 查 `String`）替换四条 HashMap；`config_by_kind` 按算子族反查配置派生策略链，未登记退回 `[Reference]`。不改公共路径，rstest 真值表保持。
- **验证**：门禁 10 阶段全绿，222 passed / 0 failed；clippy 0 warning；orphans 无残留。

#### F6 registry 测试桩重复收敛

- **现象**：`StubKernel` 与 `FlakyKernel` 结构同构，仅 forward 是否返回派发错误不同，两套 `Operator` / `Kernel` impl 重复；5 处测试内联重复构造 `OpDef` / `OpKey`。
- **判定**：失败是桩的一个布尔配置轴，不是独立类型；定义与选核键构造应收口到测试助手。
- **处置**：合并为单一 `StubKernel { def, key, fail }`，forward 按 `fail` 分支；新增 `stub_def_key` / `stub_kernel` 助手，测试构造改走助手。仅动 `#[cfg(test)]` 代码，生产路径与真值表不变。
- **验证**：门禁全绿，222 passed / 0 failed；registry 测试段 −48 行，exact 重复单元 190→186。

#### F7 删除装饰性泛型 `ParameterOptimizer<E: Float>`

- **现象**：`ParameterOptimizer<E: Float>` 与擦除 `Optimizer` 方法表重复（`step` / `zero_grad` / `name`），但 `E` 未出现在任何方法签名（入参仍是擦除 `ParameterSet` / `&dyn KernelRegistry`），边界不承载单态化收益；无生产 impl，仅 `tensor.rs` 测试桩 `StubOpt` 与编译期断言引用。
- **判定**：与 F3 `CommunicatorOf<E>` 同构——骨架期类型化优化器 / 逐元素内核未落地，预埋泛型 trait 是重复方法表这一独立变化轴；类型化对应物留 P2。
- **处置**：删除 `ParameterOptimizer` trait 与未用 `Float` 导入；`StubOpt` 桩与断言 `P` 约束一并移除；`train/mod.rs` 导出清理。擦除 `Optimizer` 保留，生产 `Sgd` / `AdamW` 实现不变。
- **验证**：门禁全绿，222 passed / 0 failed；`grep` 无 `ParameterOptimizer` 残留。

#### F8 取首输出助手上收中立层，统一错误口径

- **现象**：`nn.rs` 与 `optimizer.rs` 各有一份同构 `first_output`（取 `Vec<TensorView>` 首元素，空则报错），错误类型分叉为 `Internal` 与 `InvalidState`。
- **判定**：“内核产出空输出”属内核契约不变量违约，应统一 `Internal`；该取值助手中立于 nn / train，归属 `tensor` 层符合依赖方向。
- **处置**：新增 `crate::tensor::first_view(outs, label)`，统一 `FrameError::Internal`；两侧删本地副本改委托。
- **验证**：门禁全绿，222 passed / 0 failed；净减重复，错误口径一致。

#### F9 paged KV 同键双表内聚为单一请求条目

- **现象**：`PagedKvManager` 以 `tables: HashMap<u64, Vec<usize>>` 与 `filled: HashMap<u64, usize>` 两份同键表承载块表与填充进度，`alloc` / `fork` / `free` / `slot_map` 四处需同步维护；同键双份状态有漂移风险，与 `request.rs` “块表不在请求上重复保存”的口径相悖。
- **判定**：块表与填充进度是同一请求块状态的两个字段，应内聚进单一条目；属职责收口，不新增抽象层或假想变化轴。
- **处置**：新增内部 `ReqEntry { table, filled }`，`entries: HashMap<u64, ReqEntry>` 取代双表；公开口 `alloc / fork / free / slot_map / table / available` 保持不变，既有测试桩与断言无需改。
- **验证**：门禁全绿，222 passed / 0 failed；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

#### F10 单输出执行助手跨层收口到 pipeline 中立面

- **现象**：nn 私有 `run_one`（`registry.run` + `first_view`）与 optimizer 内联的两段同构序列（`registry.run(..., RowMajor)?` + `first_view(...)`）重复；行主序布局与取首输出标签口径两处各写一遍。
- **判定**：“选核 → 前向 → 取首视图”是 nn 与训练优化器共用的执行边界，归属 pipeline（`Context` / 注册表同层）；形参仍用 `&Context`，不回灌中立 `ExecutionContext`（沿用 F2 分层决策）。
- **处置**：pipeline 新增 `pub fn run_one<R: KernelRegistry + ?Sized>(ctx, registry, op, inputs, label)`，`?Sized` 同时接受具体注册表与 `&dyn KernelRegistry`；nn 删本地副本改委托，optimizer 两段内联改调用；两侧清未用的 `MemoryLayout` 导入。
- **验证**：门禁全绿，222 passed / 0 failed；clippy / fmt 干净。

#### F11 nn 擦除层前向收口到 `Layer` 契约，派生维度不再缓存

- **现象**：四层 `forward` 靠约定保持签名一致（`ctx / registry / x → 视图`），无 trait 约束；`Linear` / `Embedding` 把权重形状派生的 `in_dim / out_dim / vocab / dim` 缓存进结构体，与视图形状存在漂移可能。
- **判定**：前向是与参数树 [`Module`] 正交的独立职责轴，应显式契约化；注册表形参擦除为 `&dyn KernelRegistry`，trait 方法不带泛型形参，对象可分派。维度是权重形状的纯派生量，访问器现取即可，无需缓存。
- **处置**：新增 `pub trait Layer: Module + Send + Sync`，`forward(&self, ctx, &dyn KernelRegistry, x) -> Result<TensorView>`；四层 impl `Layer`，原泛型 `<R: KernelRegistry>` 前向改擦除 dyn；删四个派生维度字段，访问器改读 `weight.tensor().shape().dim(..)`；`weight_dims2` 收敛为 `ensure_rank2` 秩校验，期望形状对齐仓内 `[R]` 秩占位惯例。
- **验证**：门禁全绿，223 passed / 0 failed（新增 `layer_object_safe` 对象安全断言）；`cargo clean -p llm2` 后 check / clippy / fmt 干净；`Box<dyn Layer>` 类型级装箱编译通过。

#### F12 组合容器落地：顺序级联 + 残差包装，参数收集口径收敛到 children 递归

- **现象**：`Layer` 已可 dyn 装箱，但缺少可混搭的组合构件；`GatedMlp` 同时在 `parameters()` 平铺孙参数与 `children()` 递归，`collect` 双重遍历同一批参数引用。
- **判定**：组合职责轴独立于叶子层——`Sequential` 对应 PyTorch `Sequential`（级联单入单出），`Residual` 封装 skip connection；二者只持有 `Box<dyn Layer>`，前向经注册表选核，容器内不写具体类型分支。参数树口径应统一为：叶子层返回直接参数，组合层 `parameters()` 留空、子件参数走 `children()` 递归，避免双份遍历。内核策略插拔复用既有 `KernelRegistry` + 资格谓词 + 候选顺延，nn 层不重造第二套注册表。
- **处置**：新增 `Sequential{name, layers: Vec<Box<dyn Layer>>}`（`new` / `push<L: Layer + 'static>` / `len` / `is_empty`，前向把上一输出喂下一输入，空链原样返回）；`Residual{name, inner: Box<dyn Layer>}`（前向 `y = x + f(x)`，残差相加走 `run_one(OpKind::Add, ...)`）；两容器 `Module` 实现子件经 trait upcast 为 `&dyn Module`，参数留空走 children。`GatedMlp` 收敛到同口径：`parameters` / `parameters_mut` 置空，保留三子件 children。容器入 prelude。
- **验证**：门禁十阶段全绿，226 passed / 0 failed；新增 3 个 rstest 用例——顺序链参数递归收集（`seq.a.w` / `seq.b.w` 扁平路径）、双恒等层级联前向、残差包装经参考 `Add` 内核得 `x+x`；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

#### F13 测试夹具收口：f32 视图 / 参考注册表 / f32 读取上收 test.rs 共享位

- **现象**：按元素列表构造连续 F32 视图、读回 F32 列表、装配 CPU 参考注册表三个 `#[cfg(test)]` 夹具在 `nn` / `train::optimizer` / `pipeline::reference` 三处同构重复；字节编码、LE 解码、注册表登记样板各写一遍。
- **判定**：lib 测试树自包含夹具归属 `src/test.rs` 共享位（与既有 `fixture_view` / `assert_dims` 同位）；单向依赖约束下测试夹具不上收 `testkit`（否则 llm2 → testkit 反向依赖）。reference 侧读取走 `host::read_view` 类型化路径（尊重步长 / 元素偏移），与连续视图手解口径不同，保留本地不并轨。
- **处置**：`test.rs` 新增 `pub(crate) fn fixture_f32(dims, elems)`、`read_f32(view)`、`fixture_reference_registry()` 三个 `#[cfg(test)]` 夹具；nn / optimizer 删本地副本改委托，清理随之失效的 `Dispatcher` / `Storage` / `Shape` / `register_reference` 导入（`Operator` trait 因 `adjoint()` 调用需在作用域，保留导入）；reference `view_f32` 改一行委托，`view_i32` 与 `read_f32`（read_view 路径）保留。
- **验证**：门禁十阶段全绿，226 passed / 0 failed（纯收口无新增用例）；exact 重复单元 201 → 194、exact 重复行 724 → 689；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

#### F14 补齐 LayerNorm / Softmax / Gelu 主机参考内核并落地对应 nn 层

- **现象**：三族 `OpKind` 枚举与档案条目（`layer_norm` eps、`softmax` axis=-1、`gelu` approx=erf）在位，但参考内核未实现，nn 层无对应封装；前向只能经其他族间接拼装。
- **判定**：归一化 / 激活是主机 CPU 参考路径可独立起步的算子族，不依赖设备后端句柄；沿用既有 `HostScalar` 单态 helper → `ReferenceKernel` → `HostKernel` 装配桥 → 注册表回退的既有链路，不另造选核机制。GELU 复用 `Float::erf` 精确口径（档案 `approx=erf`），不引 tanh 近似；LayerNorm 先落 weight-only，bias 留 P2（与 RmsNorm eps 属性下沉同一档）。
- **处置**：`host.rs` 新增 `layer_norm`（均值中心化 + 方差归一 + 权重缩放，按最后一维）、`softmax`（减行内最大值的数值稳定归约）、`gelu`（`0.5·x·(1+erf(x/√2))`）纯数学 helper；`kernels.rs` 补 `RefLayerNorm` / `RefSoftmax` / `RefGelu`，`bridge.rs` 登记回退；`nn.rs` 补 `LayerNorm`（weight + eps）/ `Softmax` / `Gelu` 擦除 `Layer` 封装，无参数层 `parameters` 留空；三族入 prelude。单输入切片按既有惯例用 `std::slice::from_ref` 零拷贝，不克隆视图。
- **验证**：门禁十阶段全绿，232 passed / 0 failed；新增 6 个 rstest——reference 三族数值对拍（LayerNorm 标准化分量、Softmax 概率和为 1 且单调、Gelu erf 口径 0/1/−1 三点）+ nn 三层经参考注册表前向；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

#### F15 补 Silu 激活 adjoint 反传链路

- **现象**：autodiff 反传链路（`GradGraph`/`record`/`backward`/`AccumulateGrad`）已就绪，既有 adjoint 仅 Add（梯度直通）与 Mul（chain rule）两个样本；已落地的激活 / 归一化族均未挂反向，训练闭环在逐元素激活处断链。
- **判定**：Silu 是公式最独立的逐元素激活，反传不含行内归约或复合嵌套，适合作为第一个激活 adjoint 样本，沿用 `MulAdjoint` 的精度下钻模板；LayerNorm / Softmax / Gelu 的归约 / 复合反传留后续。骨架阶段 saved 由测试直接构造传入，前向自动保存链路属 P2 装配。
- **处置**：`host.rs` 新增 `silu_grad`（`grad_x = grad_out · σ(x)·(1 + x·(1 − σ(x)))`）；`kernels.rs` 补 `SiluAdjoint: Adjoint`（`apply` 取 `grad_out` 首元素与 saved `[x]`，F32/F64 下钻 `silu_backward_grad_typed`，其余精度 `UnsupportedDtype`），`RefSilu::adjoint()` 返回 `Some(Box::new(SiluAdjoint))`；adjoint 经 `HostKernel::adjoint()` 自动透出，bridge 无需改。
- **验证**：门禁十阶段全绿，233 passed / 0 failed；新增 1 个 rstest——Silu adjoint 链式梯度对拍（x=[0,1]、grad_out=[1,1]，grad_x≈[0.5, 0.9276707]）并断言 `RefSilu` 暴露 name=`silu` 的 adjoint；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

#### F16 补 Gelu 激活 adjoint 反传链路

- **现象**：F15 闭合 Silu 反传后，Gelu 前向已落地但仍无 adjoint；其导数由 erf CDF 项与高斯 PDF 项复合，是逐元素激活族里最后一个可独立起步的样本。
- **判定**：Gelu 反传仍属纯逐元素（无行内归约、无跨元素依赖），可沿用 F15 的 `Adjoint` 结构与 F32/F64 精度下钻模板；CDF/PDF 所需 `erf`/`exp`/`sqrt`/`from_f64` 均在既有 `Float` 能力栈内，不新增标量原语。LayerNorm / Softmax 含行内归约与梯度广播，反传留后续。
- **处置**：`host.rs` 新增 `gelu_grad`（`grad_x = grad_out · [0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π)]`）；`kernels.rs` 补 `GeluAdjoint: Adjoint`（同 `SiluAdjoint` 取首 `grad_out` 与 saved `[x]`，下钻 `gelu_backward_grad_typed`，其余精度 `UnsupportedDtype`），`RefGelu::adjoint()` 返回 `Some(Box::new(GeluAdjoint))`；bridge 无需改。
- **验证**：门禁十阶段全绿，234 passed / 0 failed；新增 1 个 rstest——Gelu adjoint 链式梯度对拍（x=[0,1,−1]、grad_out=[1,1,1]，grad_x≈[0.5, 1.0833155, −0.0833155]，erf 近似下容差 1e-4）并断言 `RefGelu` 暴露 name=`gelu` 的 adjoint；`cargo clean -p llm2` 后 check / clippy / fmt 干净。

### P2 — 既有占位（README §7 已登记，本轮不启动）

真实后端句柄 / FFI / 内核注册；设备侧与 BLAS / 厂商加速内核；量化身份轴枚举登记；MXFP4/NVFP4 微缩放；JSON/二进制编解码、mmap、校验和；优化器逐元素张量更新变体；采样器数值实现与分词器词表；分布式通信后端；i18n 环境语言解析与字典缓存；xtask 阶段表改读自有 TOML 注册表。

### P2 — 本轮评估后搁置的 pipeline 候选（附取舍，不在骨架期预埋）

- **精度单态分发助手**：`bridge::forward` 与 `mul_grad` 各有一份 f32/f64 下钻 match。Rust 泛型闭包不能携带类型形参，统一需 trait 回调或宏；当前仅两标量、方法与自由函数混用，抽取会引入间接层，待新增第三种原生精度（f16/bf16 单态路径）时再收口。
- **Add/Mul 二元参考内核合并**：前向模板同形，但一族一内核的对应更清晰，且 adjoint 规则不同；合并收益有限，保持每族独立结构体。
- **`KernelRegistry::run/run_named` 中立化**：便捷执行需读 `Context::capability()`，而中立 `ExecutionContext` 接缝刻意只暴露 `device()`；把能力画像回灌中立接口违反 F2 分层决策，保留 `&Context` 形参。
- **`MemoryPool` 容量上限 / 释放记账**：`cap()` 占位 `usize::MAX/4`，释放不回收 `allocated_bytes`；真实指针 / VA 由 framework 适配托管，待设备侧存储落地再补。
- **`Context::stream()` 锁中毒口径**：当前 `read().ok()?` 把 poison 静默降级为 `None`；与 `graph.rs` 显式报错口径不一致，但该访问器暂无生产调用方，待多流并发落地时一并改 `Result`。
- **`config_by_kind` 索引化**：族选核反查配置当前线性扫描；骨架配置数极少，待算子清单增长后再建 kind→config 索引。

### P2 — 本轮评估后搁置的 engine 候选（附取舍，不在骨架期预埋）

- **调度策略与显存下限占位**：`Engine::new` 把策略写死为 `CacheAwareLongestPrefix`，`estimate_blocks` 用固定 1GB 下限；策略回写 `EngineConfig` 与显存 profiling 探测属设备侧 P2，骨架期不为未接线路径预埋配置字段。
- **`max_new_tokens` 双份存储**：`Request` 顶层字段与 `SamplingConfig.max_new_tokens` 同值双存；待采样 / 终止边界落地后再收敛单一事实源。
- **采样器 / 状态机契约桩**：`GreedySampler` / `TopPSampler` 返回 `NotImplemented`，`WaitingForMem` / `Aborted` / `total_tokens` / `status()` / `TopPSampler` 暂无生产调用方；属接线 P2，`Engine` 整体 `#[allow(dead_code)]`，保留契约桩不删。
- **`step` 结束回收双路径**：`batch.all` 内 `is_finished` 回收与 `take_finished()` 回收并存，`free` 虽幂等，但状态机待前向 / 采样落地后理顺。

### P2 — 本轮评估后搁置的 nn 候选（附取舍，不在骨架期预埋）

- **未接线层访问器**：`Embedding` / `RmsNorm` / `GatedMlp` 无生产引用，`in_dim` / `out_dim` / `vocab_size` / `dim` 访问器暂无调用方；属模型装配 P2 契约桩，保留不删（维度已改为按视图形状现取，不缓存）。`Sequential` / `Residual` 已入 prelude（F12）。
- **擦除前向与 `Forward<B,E>` 单态对接**：`Layer` 擦除轨服务骨架阶段；后端单态张量路径落地后，经装配桥在边界转换 `B::Tensor<E>` ↔ `TensorView`。
- **权重初始化 / Embedding padding_idx**：随权重格式与词表通道 P2 落地。
- **RmsNorm eps 属性下沉**：`eps` 构造期接收但未传内核（`let _ = self.eps`），待归一化内核属性通道落地后随输入 / 配置下沉。
- **`subset_state` 段边界前缀**：当前字符串 `strip_prefix` 会误匹配兄弟层名（如 `layer1` 命中 `layer10`）；待 state dict 加载落地后按点分路径段边界匹配。
- **叶子参数样板**：单 weight 层的 `parameters` / `parameters_mut` 同构；Rust trait 无字段继承，抽私有叶子包装收益不足，待层数增长或出现第三种参数拓扑再评估。

## 4. 正向结论（保持不变）

- **单一事实源**：封闭单元枚举的 `as_str` / `from_name` 由 `std::name::name_enum!` 同表生成，新增变体不会漏同步；算子/设备档案走键白名单与 schema 版本锚定。
- **泛型核心 + 擦除 facade 双层**：`KernelOp<B,E>` / `Forward<B,E>` 在装配边界单态化；dyn 注册表侧用擦除 `TensorView`，vtable 不分派泛型方法，边界清晰。通信当前只落擦除 `Communicator`，类型化对应物留 P2；优化器当前只落擦除 `Optimizer`，类型化单态对应物留 P2。
- **配置化三层合并**：内置默认 → 档案覆盖 → 运行时覆写；资格判定收敛为 `KernelEligibility` 结构化谓词，选核先资格过滤、再策略档位、最后 autotune 代价；启动期对账拒绝漂移。
- **测试纪律**：唯一登记入口 `rstest!`（主 crate）+ `bench!` / `iai!`（testkit），无裸 `#[test]`；脏字节路径只返回 `Result`。
- **依赖单向**：工具层不被生产 lib 反向依赖；配置取值导航收敛在 `std::toml`，外部 `toml` crate 引用只在该模块直连。

## 5. 命名规范复核

- 模块 / 文件蛇形小写，类型 / trait 大驼峰，常量全大写，档案键 / 算子名蛇形；clippy 0 warning，无编译器命名违规。
- 未发现隐晦缩写或自描述不足的公开类型名；`OpKey / KernelPolicy / TensorSpec / BenchSpec / ToleranceSpec` 等名字与职责对齐。
- 后续新增模块沿用本报告 §2.1 层级归属，新公开类型先入 prelude 再在 README §5 登记。
