# 整体架构审计：分层 · 耦合 · 职责 · 命名 · 泛型/配置

> 范围：工作区三成员 `llm`（生产 lib，`src/`）、`testkit`（测试/门禁工具 lib，单向路径依赖 `llm`）、`xtask`（门禁编排 bin，依赖 `llm` + `testkit`）。
> 方法：剥离 `#[cfg(test)]` 块后抽取生产 `use crate::…` 依赖边；扫描生产路径 `unwrap/expect/panic/unreachable`；按 README §1 分层表核对方向；大文件按类型/trait/函数清单判断职责聚合。所有结论可回链到具体文件行。
> 立场：骨架期不引新依赖；P0 为已落地修复，P1 为边界清晰、可纯搬迁不改行为的候选，P2 为既有文档已登记的真实实现占位。

## 1. 基线实测（门禁全绿）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace --all-targets` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace --all-targets` | 529 passed（llm 405 + bin 12 + testkit 93 + xtask 19）+ 8 ignored（llm 6 + testkit 2）/ 0 failed |
| deny / audit / machete / orphans / dupes / typos | 默认 10 阶段全过 |
| 生产路径裸 `unwrap/expect/panic/unreachable` | 扫描为 0（仅 `cfg(test)` 夹具内允许） |

## 2. 分层与依赖方向

### 2.1 依赖层级（自底向上，依赖只能指向下层）

```text
std(scalar/shape/convert/toml/json/error/name/compress/weight)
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
- `testkit → llm`、`xtask → llm + testkit`：单向，主 crate 不反向依赖工具层。

## 3.  Findings 与处置

### P0 — 本轮已修复

#### F1 通信契约误挂训练子系统，造成下层 → 上层反向依赖

- **现象**：`Communicator` / `CommunicatorOf` / `ReduceOp` 原定义在 `src/train/comm.rs`；`pipeline::pipeline::DevicePipeline::forward` 为流水并行传入 `Option<&dyn Communicator>`，使 pipeline（下层）反向依赖 train（上层），形成 sibling 模块环。
- **判定**：集合通信是并行基础设施契约，服务数据 / 张量 / 流水三种并行，不专属训练；与 `autodiff / optimizer / checkpoint` 不是同一变化轴。
- **处置**：契约下沉为中立模块 `src/comm.rs`；`lib.rs` 声明并在 prelude 导出 `Communicator / CommunicatorOf / ReduceOp`；`train/mod.rs` 移除 comm 模块与再导出；`pipeline.rs`、`tensor.rs` 测试桩改指 `crate::comm`。README §1 分层表与 §5 模块清单同步。
- **验证**：pipeline 生产路径不再 `use crate::train`；门禁全绿；孤儿扫描 llm / testkit 均 No orphans。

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
- **验证**：门禁全绿，222 passed / 0 failed；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F10 单输出执行助手跨层收口到 pipeline 中立面

- **现象**：nn 私有 `run_one`（`registry.run` + `first_view`）与 optimizer 内联的两段同构序列（`registry.run(..., RowMajor)?` + `first_view(...)`）重复；行主序布局与取首输出标签口径两处各写一遍。
- **判定**：“选核 → 前向 → 取首视图”是 nn 与训练优化器共用的执行边界，归属 pipeline（`Context` / 注册表同层）；形参仍用 `&Context`，不回灌中立 `ExecutionContext`（沿用 F2 分层决策）。
- **处置**：pipeline 新增 `pub fn run_one<R: KernelRegistry + ?Sized>(ctx, registry, op, inputs, label)`，`?Sized` 同时接受具体注册表与 `&dyn KernelRegistry`；nn 删本地副本改委托，optimizer 两段内联改调用；两侧清未用的 `MemoryLayout` 导入。
- **验证**：门禁全绿，222 passed / 0 failed；clippy / fmt 干净。

#### F11 nn 擦除层前向收口到 `Layer` 契约，派生维度不再缓存

- **现象**：四层 `forward` 靠约定保持签名一致（`ctx / registry / x → 视图`），无 trait 约束；`Linear` / `Embedding` 把权重形状派生的 `in_dim / out_dim / vocab / dim` 缓存进结构体，与视图形状存在漂移可能。
- **判定**：前向是与参数树 [`Module`] 正交的独立职责轴，应显式契约化；注册表形参擦除为 `&dyn KernelRegistry`，trait 方法不带泛型形参，对象可分派。维度是权重形状的纯派生量，访问器现取即可，无需缓存。
- **处置**：新增 `pub trait Layer: Module + Send + Sync`，`forward(&self, ctx, &dyn KernelRegistry, x) -> Result<TensorView>`；四层 impl `Layer`，原泛型 `<R: KernelRegistry>` 前向改擦除 dyn；删四个派生维度字段，访问器改读 `weight.tensor().shape().dim(..)`；`weight_dims2` 收敛为 `ensure_rank2` 秩校验，期望形状对齐仓内 `[R]` 秩占位惯例。
- **验证**：门禁全绿，223 passed / 0 failed（新增 `layer_object_safe` 对象安全断言）；`cargo clean -p llm` 后 check / clippy / fmt 干净；`Box<dyn Layer>` 类型级装箱编译通过。

#### F12 组合容器落地：顺序级联 + 残差包装，参数收集口径收敛到 children 递归

- **现象**：`Layer` 已可 dyn 装箱，但缺少可混搭的组合构件；`GatedMlp` 同时在 `parameters()` 平铺孙参数与 `children()` 递归，`collect` 双重遍历同一批参数引用。
- **判定**：组合职责轴独立于叶子层——`Sequential` 对应 PyTorch `Sequential`（级联单入单出），`Residual` 封装 skip connection；二者只持有 `Box<dyn Layer>`，前向经注册表选核，容器内不写具体类型分支。参数树口径应统一为：叶子层返回直接参数，组合层 `parameters()` 留空、子件参数走 `children()` 递归，避免双份遍历。内核策略插拔复用既有 `KernelRegistry` + 资格谓词 + 候选顺延，nn 层不重造第二套注册表。
- **处置**：新增 `Sequential{name, layers: Vec<Box<dyn Layer>>}`（`new` / `push<L: Layer + 'static>` / `len` / `is_empty`，前向把上一输出喂下一输入，空链原样返回）；`Residual{name, inner: Box<dyn Layer>}`（前向 `y = x + f(x)`，残差相加走 `run_one(OpKind::Add, ...)`）；两容器 `Module` 实现子件经 trait upcast 为 `&dyn Module`，参数留空走 children。`GatedMlp` 收敛到同口径：`parameters` / `parameters_mut` 置空，保留三子件 children。容器入 prelude。
- **验证**：门禁十阶段全绿，226 passed / 0 failed；新增 3 个 rstest 用例——顺序链参数递归收集（`seq.a.w` / `seq.b.w` 扁平路径）、双恒等层级联前向、残差包装经参考 `Add` 内核得 `x+x`；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F13 测试夹具收口：f32 视图 / 参考注册表 / f32 读取上收 test.rs 共享位

- **现象**：按元素列表构造连续 F32 视图、读回 F32 列表、装配 CPU 参考注册表三个 `#[cfg(test)]` 夹具在 `nn` / `train::optimizer` / `pipeline::reference` 三处同构重复；字节编码、LE 解码、注册表登记样板各写一遍。
- **判定**：lib 测试树自包含夹具归属 `src/test.rs` 共享位（与既有 `fixture_view` / `assert_dims` 同位）；单向依赖约束下测试夹具不上收 `testkit`（否则 llm → testkit 反向依赖）。reference 侧读取走 `host::read_view` 类型化路径（尊重步长 / 元素偏移），与连续视图手解口径不同，保留本地不并轨。
- **处置**：`test.rs` 新增 `pub(crate) fn fixture_f32(dims, elems)`、`read_f32(view)`、`fixture_reference_registry()` 三个 `#[cfg(test)]` 夹具；nn / optimizer 删本地副本改委托，清理随之失效的 `Dispatcher` / `Storage` / `Shape` / `register_reference` 导入（`Operator` trait 因 `adjoint()` 调用需在作用域，保留导入）；reference `view_f32` 改一行委托，`view_i32` 与 `read_f32`（read_view 路径）保留。
- **验证**：门禁十阶段全绿，226 passed / 0 failed（纯收口无新增用例）；exact 重复单元 201 → 194、exact 重复行 724 → 689；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F14 补齐 LayerNorm / Softmax / Gelu 主机参考内核并落地对应 nn 层

- **现象**：三族 `OpKind` 枚举与档案条目（`layer_norm` eps、`softmax` axis=-1、`gelu` approx=erf）在位，但参考内核未实现，nn 层无对应封装；前向只能经其他族间接拼装。
- **判定**：归一化 / 激活是主机 CPU 参考路径可独立起步的算子族，不依赖设备后端句柄；沿用既有 `HostScalar` 单态 helper → `ReferenceKernel` → `HostKernel` 装配桥 → 注册表回退的既有链路，不另造选核机制。GELU 复用 `Float::erf` 精确口径（档案 `approx=erf`），不引 tanh 近似；LayerNorm 先落 weight-only，bias 留 P2（与 RmsNorm eps 属性下沉同一档）。
- **处置**：`host.rs` 新增 `layer_norm`（均值中心化 + 方差归一 + 权重缩放，按最后一维）、`softmax`（减行内最大值的数值稳定归约）、`gelu`（`0.5·x·(1+erf(x/√2))`）纯数学 helper；`kernels.rs` 补 `RefLayerNorm` / `RefSoftmax` / `RefGelu`，`bridge.rs` 登记回退；`nn.rs` 补 `LayerNorm`（weight + eps）/ `Softmax` / `Gelu` 擦除 `Layer` 封装，无参数层 `parameters` 留空；三族入 prelude。单输入切片按既有惯例用 `std::slice::from_ref` 零拷贝，不克隆视图。
- **验证**：门禁十阶段全绿，232 passed / 0 failed；新增 6 个 rstest——reference 三族数值对拍（LayerNorm 标准化分量、Softmax 概率和为 1 且单调、Gelu erf 口径 0/1/−1 三点）+ nn 三层经参考注册表前向；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F15 补 Silu 激活 adjoint 反传链路

- **现象**：autodiff 反传链路（`GradGraph`/`record`/`backward`/`AccumulateGrad`）已就绪，既有 adjoint 仅 Add（梯度直通）与 Mul（chain rule）两个样本；已落地的激活 / 归一化族均未挂反向，训练闭环在逐元素激活处断链。
- **判定**：Silu 是公式最独立的逐元素激活，反传不含行内归约或复合嵌套，适合作为第一个激活 adjoint 样本，沿用 `MulAdjoint` 的精度下钻模板；LayerNorm / Softmax / Gelu 的归约 / 复合反传留后续。骨架阶段 saved 由测试直接构造传入，前向自动保存链路属 P2 装配。
- **处置**：`host.rs` 新增 `silu_grad`（`grad_x = grad_out · σ(x)·(1 + x·(1 − σ(x)))`）；`kernels.rs` 补 `SiluAdjoint: Adjoint`（`apply` 取 `grad_out` 首元素与 saved `[x]`，F32/F64 下钻 `silu_backward_grad_typed`，其余精度 `UnsupportedDtype`），`RefSilu::adjoint()` 返回 `Some(Box::new(SiluAdjoint))`；adjoint 经 `HostKernel::adjoint()` 自动透出，bridge 无需改。
- **验证**：门禁十阶段全绿，233 passed / 0 failed；新增 1 个 rstest——Silu adjoint 链式梯度对拍（x=[0,1]、grad_out=[1,1]，grad_x≈[0.5, 0.9276707]）并断言 `RefSilu` 暴露 name=`silu` 的 adjoint；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F16 补 Gelu 激活 adjoint 反传链路

- **现象**：F15 闭合 Silu 反传后，Gelu 前向已落地但仍无 adjoint；其导数由 erf CDF 项与高斯 PDF 项复合，是逐元素激活族里最后一个可独立起步的样本。
- **判定**：Gelu 反传仍属纯逐元素（无行内归约、无跨元素依赖），可沿用 F15 的 `Adjoint` 结构与 F32/F64 精度下钻模板；CDF/PDF 所需 `erf`/`exp`/`sqrt`/`from_f64` 均在既有 `Float` 能力栈内，不新增标量原语。LayerNorm / Softmax 含行内归约与梯度广播，反传留后续。
- **处置**：`host.rs` 新增 `gelu_grad`（`grad_x = grad_out · [0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π)]`）；`kernels.rs` 补 `GeluAdjoint: Adjoint`（同 `SiluAdjoint` 取首 `grad_out` 与 saved `[x]`，下钻 `gelu_backward_grad_typed`，其余精度 `UnsupportedDtype`），`RefGelu::adjoint()` 返回 `Some(Box::new(GeluAdjoint))`；bridge 无需改。
- **验证**：门禁十阶段全绿，234 passed / 0 failed；新增 1 个 rstest——Gelu adjoint 链式梯度对拍（x=[0,1,−1]、grad_out=[1,1,1]，grad_x≈[0.5, 1.0833155, −0.0833155]，erf 近似下容差 1e-4）并断言 `RefGelu` 暴露 name=`gelu` 的 adjoint；`cargo clean -p llm` 后 check / clippy / fmt 干净。

#### F17 MUSA 栈调研核对与骨架层质量降噪

- **现象**：MUSA（摩尔线程）骨架声明档已在位——`feature = "musa"` 门控位、`KernelEntry.musa` 厂商函数名、`driver.rs` `musa` 子模块经 `native_l3!/native_l4!` 宏装配、`moore_threads` 厂商标签、`musa.toml` 内嵌 native 桥源码；本轮对照 MUSA SDK 5.2 官方文档核对桥 API 口径，并清理骨架层编译 / 拼写 / 依赖三处噪音。
- **调研核对**：头文件 `musa_runtime.h` / `musa_fp16.h` / `mublas.h`、运行库 `libmusart.so` / `libmublas.so`、编译开关 `mcc -x musa`、同步拷贝 `musaMemcpy` 与 `musaMemcpyHostToDevice` / `musaMemcpyDeviceToHost` 枚举、`musaDeviceProp.name`、`mublasSgemm` 列主序参数序（对换 m/n、a/b）均与桥内一致。公开文档中 fp16 GEMM 示例走 **muBLASLt**（`mublasLtMatmul` + `MUSA_R_16F`），桥内 `mublasHgemm` 常规接口名与 `musaHostRegister` / `musaHostUnregister` / `musaHostRegisterDefault` 符号未在公开文档逐一证实，留真机 SDK 头文件校准（见 P2）。
- **处置**：`driver.rs` 给 `native_l4!` 宏补 `#[allow(unused_macros)]`（与既有 `native_l3!` 同款），消除零后端构建的 unused_macros 警告；OpenCL 段局部变量 `nd`（设备计数）改名 `ndev`，消 typos 把缩写误判为 `and`；`Cargo.toml` 聚合轴注释「六条」更正为「七条」，并新增 `[package.metadata.cargo-machete] ignored = ["cudarc", "objc2-metal"]`，声明这两个绑定 crate 为骨架期预留（Rust 侧经 libloading 自编译 native 桥接通，未直连 crate），不被当未用依赖误删。
- **验证**：门禁十阶段全绿，529 passed / 0 failed；default `cargo check` 0 warning；本轮未增删用例；基线计数按 `--workspace --all-targets` 实测校正。

#### F18 设备手动基准下沉 test.rs 测试基座，消除裸 `#[test]`

- **现象**：`src/device/bench.rs` 是全 lib 唯一的独立 test-only 基准文件，内聚 6 个裸 `#[test] #[ignore]` 手动真机基准（metal / cuda / musa / sycl / opencl / cpu）与 `GpuCtx`、`bench_matmul`、`run` 跨后端夹具；既违反「测试只经登记宏生成」纪律，又把跨层基准 harness 错放在设备生产模块目录。
- **判定**：设备真机基准必须挂后端 feature 才能编译设备桥，而 `testkit` 依赖 `llm` 不挂任何 feature，故不能外置 testkit；按既定 lib 测试基座边界，夹具与入口就近下沉 `src/test.rs`，与主机 CPU 夹具同属 lib 测试树。
- **处置**：删除 `src/device/bench.rs` 与 `device/mod.rs` 的 `mod bench;` 声明；夹具迁入 `test.rs`（`cfg(test)`），设备夹具与 CPU 参考夹具分段注释；新增 `bench_case!` 登记宏（生成 `#[test] #[ignore]`），6 个入口一律经宏登记，消除裸 `#[test]`；CPU 基线夹具更名 `cpu_baseline` 避免与入口 `bench_cpu` 同名重定义；零后端未引用的 `bench_matmul` / `run` 补 `#[allow(dead_code)]`；补 `cfg(test)` 导入；README / audit 测试纪律口径补 `bench_case!`，顺带修正 `src/test.rs` 路径笔误。
- **验证**：门禁十阶段全绿；529 passed（llm 405 + bin 12 + testkit 93 + xtask 19）+ 8 ignored / 0 failed；default 与 `backends-all` `--all-targets` check 干净（仅已知 `cudarc` / `objc2-metal` 预留依赖 manifest 警告）。

#### F19 MUSA 真机闭环：SDK 符号核对 + 桥编译 + sgemm/hgemm 对拍基准

- **现象**：F17 仅文档层核对，桥内 `mublasHgemm`、`musaHostRegister/Unregister/Default` 等符号与端到端数值未经真机验证；本轮在 sha1 云主机 Moore Threads 真机集群（MTT S4000，cc 2.2，MUSA SDK 5.2.0 / mcc 5.2.0 封装 clang-14）完成桥 native 层真机闭环。
- **真机核对**：SDK 根 `/usr/local/musa`，库目录是 `lib`（非 `lib64`）；Runtime 族（`musaGetDeviceCount/Properties/Malloc/Free/Memcpy/Success/HostRegister/HostUnregister/HostRegisterDefault`）、muBLAS（`mublasSgemm`/`mublasHgemm`、`mublasHandle_t`、`mublasStatus`、`MUBLAS_OP_N=111`、`MUBLAS_STATUS_SUCCESS=0`）与 `__half`/`__float2half` 均在位；host 编译 `mcc -x musa` 不依赖 `MUSA_HOME` 环境变量，内置头/库搜索可达。基础 muBLAS 无独立 bf16 GEMM（bf16 走 `mublasGemmEx` 泛型入口）。
- **编译 / 对拍**：从 `musa.toml` `source` 抽出桥源码，mcc 编成 `libmusa_bridge.so`，7 个统一契约符号导出齐全，`ldd` 把 `libmublas.so.1`/`libmusart.so.5` 解析到 SDK lib；C 驱动 `dlopen` 后 `dev_count=1`、`dev_name=MTT S4000`，2×3×2 形状 `sgemm` 与 `hgemm` 结果与主机参考矩阵 MATCH（fp16 精度容差内）。
- **基准**：端到端（含 H2D/D2H 同步拷贝、桥内缓冲复用/持久 pin）多档位实测——f16 大尺寸显著领先 f32；4096³ f16 ≈31.4 TFLOPS、f32 ≈5.0 TFLOPS（含拷贝与调度噪声，非纯 kernel 峰值；官方规格 FP16/BF16 张量理论峰值 100 TFLOPS、FP32 25T）。小档位受 kernel 启动开销占比影响，数字抖动大。
- **处置**：Linux flags 去掉 nvcc 风格 `-Xcompiler`（mcc/clang-14 不认，触发 unused-command-line-argument 告警），`-fPIC` 直传；保留 `-x musa`（去掉后内置头路径失效、`musa_runtime.h` not found）；档案头注释补真机校准结论与库目录事实；hgemm 注释 100T 标注为官方理论峰值；bf16 能力位澄清为硬件能力声明、桥算子路径属 P2。
- **验证**：门禁十阶段全绿，529 passed / 8 skipped；本轮未增删 Rust 用例。

#### F20 MUSA 真机性能路径定位：带宽/注册开销实测与 staging 回程否决

- **现象**：F19 桥 native 闭环后，本轮在 sha1 真机定位端到端性能瓶颈。环境更正：远端其实已装 Rust 1.100.0（`~/.cargo/bin`，非交互 ssh 默认 PATH 不含，故初判"无工具链"），并有 `llm-verify`/`llm-vk` 等仓副本（落后 #112 前，仍含旧 `bench.rs`）与 `probe_musa1–6` 探针系列；本轮在裸 C 层补分段探针复核。
- **探针实测（S4000，4096³）**：纯 kernel 基线 `sgemm` 15.5T、`hgemm` 74.5T（GEMM 异步提交，kernel 等待并入后续同步拷贝）。拷贝带宽（64MB）：paged H2D 14.9 / D2H 17.6 GB/s，pinned H2D 50.8 / D2H 52.6 GB/s；`HostRegister`×2 56.6ms、`HostUnregister`×2 23.2ms——注册/注销昂贵，不能进每轮热路径。
- **输出路径分段对照**：staging 中转（`musaHostAlloc` 或普通 malloc）+ CPU `memcpy` 到每轮新建的 paged C，64MB memcpy 段 ~59ms（~1.1GB/s）；设备直拷 paged C 无此段。普通 warmed `memcpy` 12.7GB/s（gcc 与 mcc 生成持平，排除编译器代码生成）；慢在每轮新缓冲经 staging 的回程，而非源内存属性。
- **端到端旧桥**（输出 C 每轮新建 free，贴近真实推理）：f32 2048³ 6.2T / 4096³ 10.0T；f16 2048³ 18.0T / 4096³ 38.8T。
- **处置 / 否决**：① staging 回程路径分段实测反慢 ~10×，否决——初版曾依未拆段的裸探针均值误判为最优，分段计时后推翻，桥 C++ 回退到 HEAD 行为。② 输出 C 去注册改 paged 直拷：中小 f32 矩阵稳定回归（2048³ 6.2→3.0–4.4T，paged D2H 带宽低、小矩阵拷贝占比高），4096³ 持平；故保留旧桥 pin a/b/c + 直拷，不为小矩阵牺牲 pinned 输出。③ 桥逻辑相对 HEAD 无净改动，仅保留 F19 的 flags 修正。
- **验证**：门禁十阶段全绿，529 passed / 8 skipped；新桥候选 sgemm/hgemm 对拍均 MATCH。

#### F21 muBLASLt A/B 否决；端到端开销构成量化（H2D 为主瓶颈）

- **现象**：F20 定位到拷贝开销后，本轮在 S4000 真机验证两条剩余路径：① muBLASLt 启发式算法 + 工作区能否逼近内核峰值；② 把端到端拆成 full（H2D A/B + GEMM + D2H C）/ noH2D（A/B 常驻设备，仅 GEMM + D2H C）/ kernel（仅 GEMM）三场景，量化各段占比。
- **muBLASLt vs 基础 muBLAS**（纯内核、列主序、`AlgoGetHeuristic` 取 `algo[0]`、workspace 上限 64MB，两轮中位数）：

  | 精度 | 尺寸 | base | Lt | Lt/base |
  |---|---|---|---|---|
  | f32 | 2048³ | 12.8T | 11.6T | 0.90 |
  | f32 | 4096³ | 14.9T | 14.6T | 0.97 |
  | f16 | 2048³ | 41.2T | 33.2T | 0.81 |
  | f16 | 4096³ | 74.3T | 60.0T | 0.81 |

  默认 heuristic 选中的算法不优于基础 muBLAS，f16 反慢约 19%；**否决 Lt 接入**（至少当前默认 heuristic + 64MB workspace 配置）。基础 hgemm 74.3T 与官方博客基础库同档（78.5T 中位数，差值在 DVFS ±3% 浮动内）。
- **分段构成**（探针主机缓冲为 paged）：f32 4096³ full 42.8ms → noH2D 11.7ms → kernel 9.84ms，即 H2D A+B ≈31.1ms、D2H C ≈1.9ms、kernel ≈9.8ms；f16 4096³ full 52.8ms → noH2D 3.31ms → kernel 1.85ms，即 H2D ≈49.5ms、D2H ≈1.46ms、kernel ≈1.85ms。**每轮 H2D A/B 是绝对主瓶颈**，D2H 回程开销很小，印证 F20「输出去注册回归」结论。
- **处置**：桥维持基础 `mublasSgemm`/`mublasHgemm`，不预埋 Lt。再提吞吐须让权重/激活设备常驻（Storage / 接线层 P2），桥内持久 pin 已把 H2D 拉到 pinned 带宽上限；本探针 full 走 paged 主机缓冲偏悲观，旧桥 pinned 端到端（F20 perf2）f32 4096³ 10.0T / f16 38.9T 介于 paged full 与 noH2D 之间。
- **代码质量**：`native` mod 内 4 处与父 mod 同集（metal/cuda/musa/sycl/opencl）的重复 `cfg(any(...))` 删除，父 mod 门控已覆盖；校正两处过时「metal/cuda 共享」注释；`libloading` 依赖从 `metal-mps` 子能力上提到 `metal` 主栈（依赖归属修正）。
- **验证**：门禁十阶段全绿，529 passed / 8 skipped；default / musa / backends-all 三配置 check 与 clippy 干净；单开 musa 的 dead_code 警告为既有骨架占位（基线同 12 行，非本轮引入）。

#### F22 CUDA V100 真机闭环：sm70 须走 CUDA12.6，13.x cuBLAS 创建即 NOT_SUPPORTED

- **现象**：region41（Tesla V100-SXM2-32GB，sm70，80 SM，驱动 580.105.08）`cargo test --features cuda` 编译干净，但 410 passed / 1 failed：`cuda_matmul_matches_reference` 报 `native sgemm rc=-1`。设备枚举/属性用例（count/name/handle/cap_flags）全过，仅 GEMM 段失败。
- **裸探针定位**：独立 `probe.cu`（`cudaGetDeviceCount → cublasCreate → cudaMalloc → cublasSgemm`）复现 `cublasCreate status=8 handle=(nil)`，未进入 malloc/sgemm；`ldd` 解析到 `libcublas.so.13`/`libcudart.so.13`/`libcublasLt.so.13` 均在位、无 not found，排除缺库。status=8 为 `CUBLAS_STATUS_NOT_SUPPORTED`。
- **根因（对照实验）**：环境双装 CUDA 12.6（cuBLAS 12.6.4.1 / cudart 12.6.77）与 13.0（cuBLAS 13.1.1.3 / cudart 13.0.88）。13.0 库 `cublasCreate` 即返回 8；换 12.6 库后 `cublasCreate=0`、`cublasSgemm=0`、数值正确；13.0 nvcc + 12.6 库同样通过——**编译器版本无关，运行/链接的 cuBLAS/cudart 库必须为 12.6**，13.1.1.3 不支持 sm70。
- **处置**：① 远端默认 CUDA alternatives 切到 `/usr/local/cuda-12.6`（manual mode，13.0 保留未删）。② `cuda.toml` 桥句柄改为模块级静态：首次 `cublasCreate` 保留原始 `cublasStatus_t`，句柄为空时回传 `-(3000+status)`，替代原先抹平一切的 `-1`，失败可直接反推 cuBLAS 错误码。
- **验证**：远端 cuda 配置 411 passed / 0 failed（含 `cuda_matmul_matches_reference` 真机 MATCH）；默认配置 529 passed / 8 ignored / 0 failed；本机 check / clippy / fmt 干净。多 CUDA 版本选库路径（lib dir / rpath）属 P2 真机后端配置扩展，骨架期不预埋。

#### F23 样板宏收敛：逐元素算子与叶子层取出器去重复，LOC 净降

- **现象**：`reference.rs` 7 个简单逐元素算子（Add/Mul/Sub/Scale/Maximum/Sqrt/Recip）各重复一份「解包输入 → read_view → binary/unary helper → write_view → kind」样板；`nn/layers.rs` 6 个叶子层（Linear/Embedding/RmsNorm/LayerNorm/Softmax/Gelu）各写一份同构 `LeafBag` 取出器（`&self.bag` / `&mut self.bag`，字段名统一 `bag: ParamBag`）。
- **处置**：沿用仓内既有宏驱动传统（`ref_kernel_factory!`/`name_enum!`/`open_label!`），新增 `ref_binary!`/`ref_unary!`（算子只给族名/策略闭包/可选 adjoint）与 `leaf_bag!`（字段名固定 `bag`）。**保留 `Ref*` 类型名**，工厂宏、测试 use 清单与直接构造内核的引用全部零改动；Add/Mul 的 `AddAdjoint`/`MulAdjoint` 独立保留不进前向骨架。
- **数据**：`reference.rs` 83 增 159 删、净减 76 行；`layers.rs` 21 增 54 删、净减 33 行；Rust 总 LOC 35259 → 35158。本机默认 529 passed / 0 failed、clippy 0 warning、fmt 干净；远端默认 529 全绿、`--features cuda` 411 全绿（V100 sgemm 对拍 MATCH），数值与遍历行为不变。

#### F24 配置 overlay 合并轨泛化：映射类字段并入 `OverlayMerge`，消除特例空表分支

- **现象**：`OperatorSetConfig::merge` 的字段叠加已走 `OverlayMerge` 泛型轨（`Option<T>` 覆写层 `Some` 才覆盖、`Vec<T>` 非空才覆盖），但 `attrs: AttrMap` 与 `tolerances: HashMap` 两处仍在 `merge_operator` 内联 `if !is_empty()` 判断，是同轨特例分支。
- **处置**：补 `HashMap<K: Eq+Hash+Clone, V: Clone>` 与 `AttrMap` 两个 `OverlayMerge` 实现（空表保留基线），两处内联判断替换为 `overlay()` 调用；新增映射字段默认进泛型轨，不再写按类型条件。
- **数据**：`profile.rs` 19 增 6 删；本机默认 529 全绿、clippy/fmt 干净；远端默认 529、`--features cuda` 411 全绿，合并语义（空表保留基线）不变。

#### F25 测试夹具复用：CPU 上下文与优化器步入口去重复样板

- **现象**：各 `#[cfg(test)] mod tests` 重复 `Context::new(DeviceId::cpu(), Framework::native())` 构造（reference 13、registry 3、layers 5、graph 1、optimizer 1）；optimizer 三个 SGD 用例与一个 AdamW 用例重复两参数 + 梯度 + 注册表 + 上下文的整段 setup。
- **处置**：`test.rs` 补 `fixture_cpu_ctx()` 主机 CPU 原生上下文夹具；optimizer 抽 `two_param_case()` 共用夹具（权重 `[1.0,2.0]`、梯度 `[0.5,1.0]` + 注册表 + 上下文），用例只声明配置与期望步长；替换后清理各模块失效的 `Context`/`Framework`/`DeviceId` use。
- **数据**：六文件 36 增 40 删；本机默认 529 全绿、clippy/fmt 干净；远端默认 529、`--features cuda` 411 全绿，步长断言与对拍行为不变。

#### F26 testkit 配置取值回退样板收敛：`CaseSpec` 五级回退统一到 `resolve`

- **现象**：`gate.rs` 五个取值方法（rounds/warmup/seed/samples/mutations）各写一遍 `self.field.or(defaults.field).unwrap_or(...)` 三级回退；下限 1 仅 rounds/samples/mutations 需要。
- **处置**：抽 `resolve(field, default, fallback)` 单点三级回退，`.max(1)` 留在需下限的调用方；回退口径（用例显式 > 档案缺省 > 门禁/内置兜底）不变。
- **数据**：`gate.rs` 19 增 16 删；本机默认 529 全绿、clippy/fmt 干净；远端默认 529 全绿，取值行为不变。

#### F27 格式族单一事实源：`REGISTRY` 归一五张映射与第二份族清单

- **现象**：`weight/mod.rs` 的 `FormatKind` 五个 match（magic/short_name/extensions/tier/category）与 `REGISTRY` 表各维护一份格式映射；`format.rs` 另立 `FORMAT_KINDS` 族清单，与注册表第三份同源枚举，三处易漂移。
- **处置**：描述符补 `magic` 字段，五方法改查表委托 `descriptor()`；删 `FORMAT_KINDS`，`kind_of` 与 format 测试遍历统一走 `REGISTRY`。`naming.rs` 顺带把 `WeightEntry` 逐字段恢复改为 derive `clone()`，`RemapRule` 双侧路径校验抽 `validated` 构造器。
- **数据**：`weight/mod.rs` 21 增 32 删、`naming.rs` 13 增 19 删、`format/mod.rs` 6 增 5 删；本机默认 529 全绿、clippy/fmt 干净；远端默认 529、`--features cuda` 411 全绿，探测/扩展名/档位/拓扑判定不变。

#### F28 压缩择优口径归一：单块与块级聚合共用 `rans::pick_entropy`

- **现象**：`frame.rs::compress_single` 与 `parallel.rs::encode_block` 各写一遍同口径择优——`encode_rans` 帧严格更短则走熵编码，否则原样存储；阈值（`<`）与「不放大输入」口径双份，未来调阈值需改两处。
- **处置**：择优内核上提到 `rans::pick_entropy(block) -> (bool, Vec<u8>)`，返回 `(是否熵编码, 产出体)`；两处只做码位映射（RANS/STORE、KIND_RANS/KIND_STORE）。阈值与长度比较单一事实源留在 rANS 内核侧。
- **数据**：`rans.rs` +11（helper）、`frame.rs` 2 增 5 删、`parallel.rs` 2 增 6 删；本机 lib 406 / bin 12 / testkit 93 / xtask 19 全绿，clippy 0 warning、fmt 干净；熵编码/原样存储判定与帧体字节不变。
- **搁置**：`compress/wire.rs` 轻量切片游标与 `std/wire.rs` `Cursor` 有意分层（错误标签前缀、状态机能力不同），不强行合并；`crc`/`sha2` 一次性入口已委托增量结构体；`zip` 查找经 `entry_where → data` 单份委托；`rans` 频率表/重归一化/车道编码本体各异，无同构样板。

#### F29 std 装载/配置样板收敛：整数源 impl 宏化 + 并行配置构造委托

- **现象**：`std/toml.rs` 的 `u32/u64/usize` 三个 `FromSource` impl 各 5 行同构委托 `integer()`；`parallel.rs::CompressParallelConfig::new` 与 `from_fields` 各写一遍 `validate` + 字段装配，仅 `enabled` 取值不同。
- **处置**：toml 抽 `int_source!` 宏展开三个整数 impl，i64 保留恒等 `as_integer` 直连；parallel `new` 委托 `from_fields(true, …)`，校验与装配单一入口留在 `from_fields`（profile 装配侧仍传 `enabled`）。
- **数据**：`toml.rs` 9 增 15 删、`parallel.rs` 1 增 7 删；本机 lib 406 / bin 12 / testkit 93 / xtask 19 全绿，clippy 0 warning、fmt 干净；整数越界/缺失判定、并行边界校验口径不变。
- **搁置**：`f32/f64` 经 `as` 收窄且无统一 `From` 边界，不泛型合并；`shape` 行/列主序步长循环方向相反，抽方向参数会引入分支选择，两实现各 4 行可读，保留；ZIP 局部头/中央目录定长字段偏移属格式固有双份，不抽偏移 helper；`rans` 频率表位图读写为编解码对偶，不跨向合并。

#### F31 nn 同构层族宏化：无参数激活与归一化双族收敛

- **现象**：`Softmax`/`Gelu` 两个无参数激活层结构体、`new`、`Layer::kind/forward_one`、`leaf_bag!` 完全同构，仅族标识 / 算子 / 标签不同；`RmsNorm`/`LayerNorm` 四字段（袋 / 权重索引 / eps / 属性表）、构造、权重取出器、`eps` 访问器、`attrs`、前向 `(x, weight)` 同构，仅族 / 算子 / 标签不同。
- **处置**：抽 `stateless_layer!`（激活族）与 `norm_layer!`（归一化族）两个宏，族 / 算子 / 标签 / 文档串作参数；宏内生成结构体、`new`、`Layer` impl 与 `leaf_bag!`，doc 经 `#[doc = $doc]` 入展开不丢 rustdoc。`Linear`/`Embedding`/容器族前向或参数结构各异，保留手写。
- **数据**：`layers.rs` 128 增 180 删，净减 52 行；本机 lib 406 / bin 12 / testkit 93 / xtask 19 全绿，clippy 0 warning、fmt 干净；各层 `new`/`eps`/`attrs`/`kind` 公开面与前向算子路由不变。
- **搁置**：engine 调度策略 / 块池分配 / 采样内核本体各异，`read_logits` 的 F32/F64 解码宽度与 cast 类型不同，不泛型合并；容器层 `children` 遍历形态（固定三子层 / 迭代 / 单层）各异，未抽容器轨。

#### F30 adjoint 前置解包样板收敛：上游梯度 / saved 输入助手去重复

- **现象**：`reference.rs` 9 个 `Adjoint` 实现（Matmul/Add/Mul/Silu/RmsNorm/Embedding/LayerNorm/Softmax/Gelu）各重复一份「取上游梯度首元素 + arity 报错」与「解包 saved（1 或 2 个）+ arity 报错」前置样板，算子名文案在取数与解包两处各写一遍。
- **处置**：`kernels` 内抽 `first_grad` / `saved_one` / `saved_two` 三个带生命周期助手（返回引用借用输入切片）；各 adjoint 只传族名文案，解包与 arity 报错口径单一入口；变量绑定顺序与反传内部使用保持不变。
- **数据**：`reference.rs` 42 增 50 删、净减 8 行；本机 530 passed / 8 skipped / 0 failed，clippy 0 warning、fmt 干净；远端 musa lib 409 passed / 6 ignored、bin 12 passed / 0 failed，`musa_matmul_matches_reference` 真机对拍 ok；arity 报错文案、反传数值与遍历行为不变。

#### F31 nn 层宏化：无参数激活族与归一化族样板收敛到 `stateless_layer!` / `norm_layer!`

- **现象**：`nn/layers.rs` 内 Softmax/Gelu（无参数单输入激活）与 RmsNorm/LayerNorm（持权重 + `eps` 归一化）四组手写 `Layer` 实现重复袋装配、`kind`、`forward_one` 与 `LeafBag` 取出器样板；归一化族另重复 `eps` 属性表装配与权重参数索引。
- **处置**：沿用 `leaf_bag!` 宏驱动传统，抽 `stateless_layer!`（族 / 算子 / 标签作参，单入前向）与 `norm_layer!`（袋持单权重、`eps` 进属性表、前向 `(x, weight)`）；四层迁入宏，公开 `new` / `eps` / `attrs` 签名与档案装配调用保持不变。
- **数据**：`layers.rs` 128 增 180 删、净减 52 行；exact 重复 115 → 110 groups；本机 530 passed / 8 skipped / 0 failed，clippy 0 warning、fmt 干净；远端 musa lib 409 passed / 6 ignored、bin 12 passed / 0 failed，真机对拍 ok；层前向数值、参数收集与 `eps` 属性对账不变。

#### F32 后端七站接入盘点：L3 设备层 / L4 内核桥分层对账（只读，不改动接线）

- **口径**：`native` 为常驻主机参考回退（无 feature、无原生依赖）。七张原生栈各一条 Cargo feature，接入分两层——**L3 设备层**（`context` 探测枚举 / `handle` 句柄 / `measure` 能力 / `ports` 固件端口）；**L4 内核桥**（`native_l4!` 标签映射缓存 + 厂商内核工厂，`registry.toml` 精确键，真机对拍用例）。两条通用引擎只写一次：`libload`（`driver.rs` 310）负责读档案 → dlopen → 按符号名取原语；`native`（410）负责把 `<backend>.toml` 内嵌源码运行期编译 → 哈希缓存 → dlopen → 统一 C ABI（`llm_dev_count/name/handle/cap_flags/sgemm/hgemm/softmax/host_unregister`）。装载/编译桥各站零专属加载码。

- **七站矩阵**（行号基于当前工作区 `src/device/driver.rs`；登记状态取 `.cargo/device/framework.toml`）：

| 栈 | feature / 登记 | 绑定族 · 依赖 | 桥源码归档 | L3 设备层 | L4 内核桥 | registry 精确键 | factory 导出 | 对拍实测 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | `cuda` / preview / linux·windows | libloading；cudarc 0.19.10 optional（**Rust 侧零 use**，P2 预留） | `cuda.toml` 113 行；符号 `cap/dev/sgemm`（无 hgemm/softmax） | `native_l3!`（1480）桥 ctx | `native_l4!` cublas（1484） | `cuda-matmul` f32 | `cuda_factory`（2852） | region41 V100 sm70：CUDA 12.6 sgemm 对拍 MATCH；13.x cuBLAS 创建即 `NOT_SUPPORTED(8)`（F22） |
| metal | `metal` / preview；`metal-mps` / preview；`metal-mpsgraph` / placeholder / apple | system-framework；objc2·foundation·metal·block2 optional（零 use）+ libloading | `metal.toml` 221 行；符号 `cap/dev/hgemm/sgemm/softmax`（最全） | `native_l3!`（1167）桥 ctx | `native_l4!` mps（1183，仅 `metal-mps`） | `metal-matmul` f32·f16；`metal-softmax` f32 | `metal_factory`（2854，需 metal-mps + apple） | 本机 Apple Silicon：桥七符号齐备断言 + matmul 对拍 |
| musa | `musa` / preview / linux·windows | libloading（不依赖 cudarc） | `musa.toml` 197 行；符号 `cap/dev/hgemm/host_unregister/sgemm` | `native_l3!`（1669）桥 ctx | `native_l4!` musa（1673） | `musa-matmul` f32·f16 | `musa_factory`（2856） | S4000 SDK 5.2：sgemm/hgemm 对拍 MATCH，bf16 `mublasGemmEx` 小矩阵 MATCH；4096³ 性能分段已测（F19–F21） |
| opencl | `opencl` / preview / linux·win·android·macos | libloading | `opencl.toml` 956 行（最大；内嵌 xe/block/baseline OpenCL C 内核）；符号 `cap/dev/hgemm/sgemm` | 手写 libloading 枚举（`clGetPlatformIDs/DeviceIDs/DeviceInfo`，1892）；`measure` 回退档案不实测 | `native_l4!` opencl（2012） | `opencl-matmul` f32·f16 | `opencl_factory`（2858） | Win UHD750 f32 `sgemm_xe`；f16 网格对齐口径搁置待真机复核（290） |
| sycl | `sycl` / **登记 placeholder** / linux·win·macos | libloading | `sycl.toml` 146 行；符号 `cap/dev/sgemm`（无 hgemm/softmax） | native 桥 `count/enumerate/handle/measure`（2604） | `native_l4!` sycl（2593） | `sycl-matmul` f32 | `sycl_factory`（2860） | 无 oneAPI/icpx，桥 `.cpp` 未本机构建；仅静态符号核对，编译验证留真机 P2 |
| rocm | `rocm` / placeholder / linux | libloading | 无桥源码；`hipGetDeviceCount/hipDeviceGetName` 探针符号 | 手写 libloading 枚举（2288）；`measure` 回退档案 | **无** | **无** | **无导出** | 无 |
| vulkan | `vulkan` / placeholder / linux·win·android·macos | libloading | 无桥源码；`vkEnumeratePhysicalDevices/vkGetPhysicalDeviceProperties` 探针符号 | 手写 libloading 实例→物理设备→属性枚举（2453）；`measure` 回退档案 | **无**（注释 2360：生态无 BLAS C ABI，须手写 SPIR-V，违背零手写约束） | **无** | **无导出** | 无 |

- **装配对账**：ports 分派（2819–2848）七栈全在位，未匹配回 `Ports::new(None,None,None)`；factory 公开导出仅五站——cuda / metal-mps / musa / opencl / sycl，**rocm、vulkan 无工厂**（与 L4 缺席一致：设备可被枚举命中，但内核工厂缺席，算子回退 native reference）。子能力位 `cuda-cudnn` / `cuda-nccl` / `metal-mpsgraph` 全部 placeholder，`src/` 仅 `registry.rs` 档案对账引用 `requires`，无真实接线；唯一已接线子能力是 `metal-mps`。

- **门禁实测（本轮只读盘点，未改代码）**：本机 `cargo check --workspace` 0 error；`cargo check --features backends-all` 0 error；默认 `cargo test --workspace --all-targets` lib 406 passed / 6 ignored、bin 12、testkit 93 / 2 ignored、xtask 19，0 failed；clippy 默认与 `backends-all` 双闸 0 warning，`fmt --check` 干净。

- **落差与风险（不回浸，仅登记）**：
  1. **sycl 登记口径偏保守**：`framework.toml` 标 `placeholder`（仅门控/绑定声明），代码骨架实际已到 L3 桥 + L4 工厂 + registry 键 + 对拍用例；缺的是真机编译/运行库验证，而非代码空壳。建议阶段口径细分「代码骨架 preview / 运行库 placeholder」，避免重演旧仓教训——mkl_sycl_blas 缺失回退 OpenCL 仍挂 Sycl 标签被误记已验证。
  2. **L3 完备度不齐**：cuda / metal / opencl 有 probe + real_handle + firmware 三类独立用例；musa / sycl 仅经桥 `context()` 判定，无独立枚举/句柄/固件用例；rocm / vulkan 仅枚举轨，能力 `measure` 直接回退档案，不实测 fp16/bf16。
  3. **预留绑定 crate 未直连**：cudarc、objc2 系在 Rust 侧零 `use`（`cargo-machete` 与 `unused_dependencies` 已 ignore）；当前后端全部经 libloading + 配置内嵌源码运行期编译 dlopen，真实 crate 直连 / 设备侧内核注册属 P2 冻结边界。
  4. **文档漂移**：`src/device/README.md` 386 段仍描述 CUDA 经 `cudarc` 直连 FFI（`CudaProbe`/`cuDeviceGetCount`），与当前 native 桥实现不一致，待接线层回浸时一并改正。
  5. **算子 / 精度覆盖**：L4 精确键仅 matmul（metal 另加 softmax），其余算子族由 native reference 兜底；设备内核精度 cuda / sycl 仅 f32，musa / metal / opencl f32 + f16；设备侧 bf16 / i8 内核未接（musa bf16 `llm_bgemm` 桥入口留 P2）。
  6. **画像预留标签**：`device.toml` 中 `odnn/zdnn/qdnn/ov/coreml/cann/ethos/neuware/qnn/ttnn/neuron/mtia/openexplorer/hip` 等无对应 feature 与代码，仅画像目录条目，不在七主栈接线轴内。

#### F33 后端对拍断言上收测试基座：`assert_close` 单一容差 / 口径入口

- **现象**：`driver.rs` 五个后端 mod（metal / cuda / musa / opencl / sycl）测试内联同构 `assert_close`：长度断言 + 逐元素绝对 / 相对容差比较，仅容差（metal `1e-4`，其余 `1e-3`）与后端文案标签不同。
- **处置**：`test.rs` 新增 `assert_close(actual, expected, tol, label)` 共享夹具；五处局部实现改为一行薄委托，逐后端保留原容差与标签；调用点与对拍数值不变。
- **数据**：`driver.rs` 35 删 / `test.rs` +12，净减 18 行；exact 重复行 `1841 → 1811`；本机 530 passed / 8 skipped / 0 failed，clippy 0 warning、fmt 干净；远端 musa lib 409 passed / 6 ignored、bin 12 passed / 0 failed，真机对拍 ok。
- **搁置**：各后端 `f32_view` 包装设备侧 `write_view(gpu())`，与基座 CPU `fixture_f32` 设备归属不同，不上收；五处档案 `get` 为不同类型 `Vec` 线性查找委托，Rust 无共享基类，泛型化需闭包键且可读性下降，保留手写。

#### F34 SYCL / OpenCL 两站真机闭环：桥编译装载 → 设备探测 → 厂商内核对拍 MATCH

- **目标**：解冻 F32 盘点遗留的两站真机接线项——`opencl`（f32 + f16）与 `sycl`（f32 oneMKL）在可及真机上把桥编译装载、L3 设备探测、L4 厂商内核与主机 oracle 对拍跑到非 skip 的 MATCH。本机 macOS aarch64 无 Intel iGPU / oneAPI / OpenCL 编译器，两站真机测试在本机必 skip，仅过编译闸；真机能对拍机为 Win 对拍机（`ssh win`，192.168.0.65，副本 `D:\llm-ocl`）。
- **环境事实更正（相对旧归档记录）**：
  1. **oneMKL 实际已装**：旧偏好记录称 oneMKL / oneDNN 未装；实测 oneAPI 2026.0 base kit 含 mkl / tbb / dpl / umf / compiler（icx-cl / icpx / sycl-ls / intelocl64.dll / ocloc），`mkl_sycl_blas` 系列在位。
  2. **SYCL runtime 仅 OpenCL 后端暴露 UHD750**：`sycl-ls` 枚举 Level-Zero UHD750 + OpenCL 后端；本机可见设备走 OpenCL 后端，无独立 Level-Zero 设备路径。
  3. **mkl 库目录**：实际在 `C:\Program Files (x86)\Intel\oneAPI\mkl\2026.0\lib\`（非 `lib/intel64` 子目录）；`setvars.bat` 已把 mkl / tbb 库目录注入 `LIB` 环境变量，裸 `.lib` 名即可链接。
  4. **icx-cl 库目录参数**：clang-cl 驱动既忽略 `/LIBPATH:` 也忽略 `-L<dir>`（均报 `unknown argument ignored in clang-cl`）；库目录依赖 setvars `LIB`，故 `sycl.toml` windows flags 内两条路径移除并注释说明。
  5. **桥编译缓存陷阱**：native 桥编译缓存键仅按 source 字符串 `fnv1a(source)` 哈希，**不含 build cfg（flags / libs / env）**；改编译配置后必须手动清 `%TEMP%\llm-native\<name>\` 强制重编，否则旧产物命中缓存、新配置不生效。
- **OpenCL 处置**：`opencl.toml` 归档 `KernelEntry` dtypes 由仅 F32 扩为 `[F32, F16]`；新增 `opencl_hgemm_matches_reference` rstest 用例——对齐形状 128×32×16 走 `sgemm_xe_f16` 内核，非对齐 3×5×7 由桥内转 fp32 回退 sgemm；u16 视图经 `Storage::from_host_u16`，输出 2 字节 chunk 转 f32，相对容差 5e-2。桥日志 `dev=Intel(R) UHD Graphics 750 intel=1 fp16=1`。
- **SYCL 处置**：`sycl.toml` 桥头 `#include <CL/sycl.hpp>` 改 `<sycl/sycl.hpp>`（消 deprecated）；`_WIN32` 段加 `#define _CRT_SECURE_NO_WARNINGS`（消 strncpy / CRT insecure 警告）；windows flags 移除两条库目录路径。sgemm 走 `oneapi::mkl::blas::row_major::gemm`，queue 静态单例 USM shared 缓冲复用 + mutex；**桥仅 sgemm，无 hgemm / softmax 符号**。`sycl_production_assembly_wires_gpu_and_cpu` 与 `sycl_matmul_matches_reference` 均非 early-return skip：`context()` 非 None，证明 oneMKL gemm 真跑通而非空桥回退。
- **真机实测（Win UHD750 / oneAPI 2026.0）**：

  | 栈 | 命令 | 全量 lib | 过滤用例 | 真机对拍 |
  | --- | --- | --- | --- | --- |
  | opencl | `cargo test --features opencl --lib` | 411 passed / 0 failed / 6 ignored | opencl 过滤 8 passed / 1 ignored bench | f32 四形状（2×2×2、3×5×7、127×129×33、128×64×64）sgemm_xe MATCH；f16 对齐 hgemm MATCH |
  | sycl | `cargo test --features sycl --lib` | 406 passed / 0 failed / 6 ignored | sycl 过滤 3 passed / 1 ignored bench | f32 oneMKL row_major::gemm MATCH；装配线 gpu+cpu 非 skip |

- **本机门禁**：默认 `cargo test --workspace --all-targets` lib 406 / bin 12 / testkit 93 / xtask 19，0 failed；`cargo check --features opencl,sycl` 0 error；`clippy` 默认与 `backends-all` 双闸 0 warning；`fmt` 干净。
- **lint 清扫（本轮顺手）**：f16 读回 `chunks_exact(2)` 改 `as_chunks::<2>().0.iter()`（opencl 新用例 + 既有 metal f16 用例同构两处）；metal 两处冗余 `as f32`（sin/cos 结果本就 f32）去除；`test.rs::assert_close` 补 `#[allow(dead_code)]`——仅各后端 feature 测试 mod 调用，零后端默认构建下无引用。
- **状态变迁（推翻 F32 历史时点描述）**：
  - F32 表 sycl 行「桥 `.cpp` 未本机构建；编译验证留真机 P2」→ 本轮 oneAPI icx-cl 真机编译链接成功、oneMKL gemm 对拍 MATCH。
  - F32 表 opencl 行与 §3 搁置项「f16 网格对齐口径待真机复核」→ 经读码确认内核 `nt=(N+XE_BN-1)/XE_BN` 自算列块数，host 对齐判定 `m%128/n%32/k%16` 与 `XE_BM/BN/BK` 一致；真机 f16 对齐形状对拍 MATCH，该搁置项关闭。
- **范围边界（不回浸，仅登记）**：SYCL 桥无 hgemm，registry `sycl-matmul` 仅 f32，sycl f16 不属本轮闭环（P2）；OpenCL f16 已真机对拍；rocm / vulkan 本轮未触及（仍无 L4 工厂 / 内核桥）；其余算子族与 bf16 / i8 设备内核维持 native reference 兜底。

#### F35 Vulkan L4 闭环：离线 SPIR-V compute shader 桥编译装载 → 设备探测 → f32 内核对拍 MATCH

- **目标**：解冻 F34 遗留的 vulkan 站。标准 Vulkan 生态无 cuBLAS 式通用 BLAS C ABI，GEMM 只能手写 compute shader；按 OpenCL 双轨模式落地——L3 保留现有 libloading 直读系统 loader 的 instance→物理设备枚举不动，L4 叠加 native 内嵌桥。在 Win 对拍机把桥现场编译装载、设备探测、compute GEMM 与主机 oracle 对拍跑到非 skip 的 MATCH。本机 macOS aarch64 无 MoltenVK / Vulkan 头与 shaderc，桥段 `[build.macos]` 省略 → `build_cfg` 取平台段 None → bridge None → 测试 skip，本机仅过编译闸。
- **架构决策（相对 SYCL/OpenCL 桥的异同）**：
  1. **内核形态**：无厂商 BLAS 库可调，桥内为手写 GLSL compute shader（`local_size 16×16`，push constant `{M,N,K}` 12B，binding 0=A / 1=B / 2=C，std430，行主序）。GLSL 离线经 `glslangValidator -V` 编成 SPIR-V，673 words / 2692 字节以 `static const uint32_t GEMM_SPV[]` 字节数组内嵌桥 source；运行期 `vkCreateShaderModule` 装载，桥**不链接 shaderc / glslang 运行期库**，仅依赖系统 `vulkan-1` loader。
  2. **接口口径**：桥走官方头 `<vulkan/vulkan.h>` 并静态链 `vulkan-1.lib`；**不手写 Vulkan 结构体 / 函数指针镜像**（Vulkan 层级深、原型庞杂，随 SDK 漂移易错）——这与 OpenCL 能手写扁平 C ABI 镜像的前提不同。
  3. **精度与符号**：桥仅导出 `llm_dev_count / llm_dev_name / llm_dev_handle / llm_cap_flags / llm_sgemm`；不导出 `llm_hgemm / llm_softmax`，`cap_flags` 返 0（无 fp16 位），f16 / softmax 走 native reference 兜底。
  4. **生命周期**：进程级 Engine 单例 + `std::mutex`；instance / physical device / device / queue / shader module / pipeline / descriptor pool / command pool 只建一次；A/B/C 缓冲 `Buf{buffer, memory, cap}` 按需扩容复用；host visible coherent 缓冲直通 A/B/C，每帧重录 command buffer、submit、`vkQueueWaitIdle` 同步读回。
- **环境事实更正（相对旧归档记录）**：
  1. **VulkanSDK 实际已装**：旧偏好记录称「无 VulkanSDK」；实测 Win 已装 `C:\VulkanSDK\1.4.363.1`，`Include`（`vulkan/vulkan.h`、`vulkan_core.h`、`shaderc/shaderc.h`）、`Lib`（`vulkan-1.lib` 66KB 导入库、shaderc 系列）、`Bin`（`glslangValidator.exe`）齐全，`VULKAN_SDK` 环境变量已设。
  2. **cl 忽略 `/LIBPATH:`**：MSVC 驱动把 `/LIBPATH:<dir>` 报 D9002 未知选项忽略（库目录属 link 阶段，未透传）；导入库不能靠 LIBPATH 解析，须在 `libs` 写绝对路径 `"C:\VulkanSDK\1.4.363.1\Lib\vulkan-1.lib"` 直交链接器输入。
  3. **桥编译缓存陷阱同 F34**：缓存键仅 `fnv1a(source)` 哈希，不含 build cfg；本轮两次改编译配置（变量重定义、库路径）后均手动清 `%TEMP%\llm-native\vulkan\` 强制重编。
- **探针踩坑（仓内桥已规避）**：MSVC 对 Vulkan 聚合初始化极严，结构体一律 `memset` 置零后逐字段赋值，不用花括号聚合初始化；`vkUpdateDescriptorSets` 是 5 参数 `(device, writeCount, pWrites, copyCount, pCopies)`，漏 copyCount 报 C2660；buffer 句柄须同时保存 `VkBuffer` 与 `VkDeviceMemory`，map/unmap 用 memory 而非 buffer；`VkCommandBufferAllocateInfo.level` 须显式 `VK_COMMAND_BUFFER_LEVEL_PRIMARY`；descriptor pool `maxSets / poolSizeCount / pPoolSizes` 字段顺序勿反；compute pipeline 与 command pool 的 create info 变量名不得复用（`cpci` 重定义报 C2371）。
- **Rust 接线处置**：`KernelEntry` 新增 `vulkan: Option<String>` 字段，`parse_kernel` 抽取并传入，`KERNEL_ENTRY_KEYS` 白名单加 `"vulkan"`；五处既有 `KernelEntry` 构造点（metal / cuda / musa / opencl / sycl）补 `vulkan: None`；`Op::from_label` 白名单加 `"vkSgemm" => MatMul`；`native` mod 与 `native::vendor` mod 的 `cfg(any(...))` 门控补 `feature = "vulkan"`；vulkan mod 内叠加 L4 `native_l4!` 段（`backend="vulkan"`, `prefix="vulkan-"`, factory `vulkan_factory`, map `vulkan_map`）；factory 公开导出补 `vulkan_factory`；`pipeline::assemble_dispatcher` 补 vulkan `register_kernels` 段（挂 `gpu:intel:0`，与桥枚举首块 compute 设备一致）。档案：`registry.toml` 加 `vulkan-matmul` 精确键（vendor / f32 / `vulkan="vkSgemm"`）；`framework.toml` vulkan `placeholder → preview`；`vulkan.toml` 写 source 桥 + `[build.windows]`（cl + vcvars + `/I` SDK Include + 绝对 `vulkan-1.lib`）+ `[build.linux]`（g++ `-shared -fPIC` + `-lvulkan`），保留原 `[driver]` L3 段。
- **真机实测（Win UHD750，VulkanSDK 1.4.363.1）**：桥日志 `vulkan bridge: dev=Intel(R) UHD Graphics 750`。

  | 栈 | 命令 | 全量 lib | 过滤用例 | 真机对拍 |
  | --- | --- | --- | --- | --- |
  | vulkan | `cargo test --features vulkan --lib` | 406 passed / 0 failed / 6 ignored | vulkan 过滤 3 passed | f32 四形状（2×2×2、3×5×7、127×129×33、128×64×64）compute shader GEMM MATCH；装配线 gpu Vendor + cpu Reference 双跑命中，非 early-return skip |

- **本机门禁**：`cargo check --features vulkan` 0 error（仅既有 `host_unregister` dead_code 警告）；`clippy --features vulkan` 0 新增 warning；`fmt` 本轮文件干净；默认 `cargo test --lib` 429 passed / 0 failed，`--features vulkan --lib` 432 passed / 0 failed / 6 ignored。
- **状态变迁（推翻 F34 范围边界）**：F34「rocm / vulkan 本轮未触及（仍无 L4 工厂 / 内核桥）」→ vulkan f32 L4 桥本轮真机编译链接成功、compute GEMM 四形状对拍 MATCH、生产装配 Vendor 档命中。
- **范围边界（不回浸，仅登记）**：当前为朴素 16×16 每线程单元素累加 shader，tile 分块、向量化、`SPV_KHR_cooperative_matrix` / coopmat2 张量核路径、f16 / bf16 / i8 精度、softmax / 其余算子族、独显 A3000 的 staging buffer（当前 host-visible coherent 直通两台设备均 MATCH）均属 P2；rocm 本轮未动工——rocBLAS 有 C99 ABI（`rocblas_sgemm / hgemm`，`librocblas.so`），可照搬 cuda / musa 同构 native 桥调厂商 BLAS，模式近 sycl 而非 vulkan 手写 shader。

#### F37 region41 V100 + sha1 MTT S4000 双站真机回归：V100 画像补录，CUDA / MUSA 对拍 MATCH

- **目标**：在 `device.toml` 补录 NVIDIA V100 画像条目，并在 `region41`、`sha1` 两台云真机把 CUDA / MUSA 栈跑通「档案解析 → 桥现场编译装载 → L3 设备探测 → L4 厂商 GEMM 与主机 oracle 对拍」全链路非 skip 回归。
- **画像补录（`device.toml`）**：既有 NVIDIA 条目仅 T600（sm75/4GB）与 RTX A3000M（sm86/12GB），缺 V100。在 A3000M 后插入 `Tesla V100-SXM2-32GB`：`vendor=nvidia`、`frameworks=["cuda"]`、`arch="sm70"`、`memory_mb=32768`、`compute_units=80`、`accelerator="tensor_core"`、`dtypes=["f32","f16","i8"]`、`isas=["vendor"]`、`optimal_dtype="f16"`。V100 硬件无 BF16 张量路径，`dtypes` 不含 `BF16`。`profile.rs` 归档断言设备总数 23→24，补 V100 型号包含与画像字段断言（arch sm70 / memory 32768 / 80 SM / 不含 BF16）。
- **S4000 画像归正（`device.toml` + `profile.rs`）**：既有 `MTT S4000` 条目三处与真机 / 接线不符——① `vendor` 误写 `moore_threads`，而桥 / 管线 / `DeviceId` 接线标签与 S80 条目均为开放标签 `mthreads`（Vendor 不做别名归一，两串不等会导致画像挂不到实例），归正为 `mthreads`；② `dtypes` 漏 `bf16`，官方规格 FP16/BF16 Tensor 100 TFLOPS，补登 `bf16`；③ 补 `memory_mb=49152`（官方 48GB）、`compute_units=56`（探针 `multiProcessorCount`）、`accelerator="tensor_core"`。`profile.rs` 同构补 S4000 字段断言（vendor / arch mu2 / memory 49152 / 56 组 / 含 BF16）。
- **环境事实更正（相对旧归档与初判）**：
  1. **region41**：Tesla V100-SXM2-32GB，compute cap 7.0（sm70），驱动 580.105.08，32768 MiB；CUDA 经 `/etc/alternatives/cuda` 指向 **12.6**（nvcc V12.6.85，libcublas.so.12.6.4.1），符合 sm70 必须 12.6 库的硬约束（13.x cuBLAS 在 sm70 `cublasCreate` 返 status=8 NOT_SUPPORTED，见 F22）；rustc/cargo 1.100.0 在 `~/.cargo`。非交互 ssh 的 `PATH` 不含 `/usr/local/cuda/bin`、`LD_LIBRARY_PATH` 为空，测试外层显式 `export PATH=/usr/local/cuda/bin:$PATH`、`LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH` 注入；`cuda.toml` linux 段本身无 `env` / `-L`，nvcc 内置头/库搜索，运行期桥 .so 依赖 cuBLAS/cudart 库目录经 `LD_LIBRARY_PATH` 解析。
  2. **sha1**：初判「无 NVIDIA / CUDA、Vulkan ICD 空」，实测实为**摩尔线程 MUSA 真机**——`lspci` 8 个 `1ed5:0327`（4 卡 + 音频），`musaGetDeviceCount=1`，设备名 **MTT S4000，cc 2.2，49049 MiB**；MUSA SDK 5.2.0 在位（`/usr/local/musa`，mcc 5.2.0 封装 clang-14，`libmusart.so.5.2.0` / `libmublas.so.1.13.0` 在 `lib/` 非 `lib64/`，头 `musa_runtime.h`/`mublas.h`/`musa_fp16.h` 齐全）。该机走 `--features musa`；Vulkan 侧 `musaicdconf.json` 为 0 字节空文件，无可用 Vulkan ICD 枚举设备，vulkan 站在该机不可及（不跑）。
- **真机对账（独立 native 探针回读，与画像字段逐项核对）**：

  | 站 | 探针回读 | 画像条目 | 结论 |
  | --- | --- | --- | --- |
  | region41 | `name=Tesla V100-SXM2-32GB`，`multiProcessorCount=80`，`cc=7.0`，`totalGlobalMem=32494 MiB`（驱动预留后；`nvidia-smi memory.total=32768 MiB` 标称），80×64=5120 CUDA cores | model 一致 / `compute_units=80` / `arch=sm70` / `memory_mb=32768` / 不含 BF16 | 全字段对账一致 |
  | sha1 | `name=MTT S4000`，`cc=2.2`，`multiProcessorCount=56`，`totalGlobalMem=49049 MiB`（驱动预留后；官方标称 48GB） | `vendor="mthreads"` / `model="MTT S4000"` / `arch="mu2"` / `frameworks=["musa"]` / `memory_mb=49152` / `compute_units=56` / `accelerator="tensor_core"` / `dtypes` 含 `bf16` | vendor/model/framework/arch 一致；显存按官方 48GB 标称、核数按探针 56 组，BF16 经官方规格（FP16/BF16 Tensor 100 TFLOPS）补登 |

- **真机实测**：

  | 栈 | 主机 | 命令 | 全量 lib | 过滤用例 | 真机对拍 |
  | --- | --- | --- | --- | --- | --- |
  | cuda | region41 V100 sm70 | `cargo test --features cuda --lib` | 455 passed / 0 failed / 6 ignored | cuda 过滤 6 passed / 1 ignored（`bench_cuda` release 基准） | `cuda_matmul_matches_reference` 2×3×2 f32 sgemm 对拍 MATCH；探测枚举 / real handle / 固件健康 / gpu Vendor + cpu Reference 装配 / cublas 映射配置驱动均非 early-return skip |
  | musa | sha1 MTT S4000 cc2.2 | `cargo test --features musa --lib` | 452 passed / 0 failed / 6 ignored | musa 过滤 3 passed / 1 ignored（`bench_musa` release 基准） | `musa_matmul_matches_reference` f32 sgemm 对拍 MATCH；配置驱动映射 / gpu Vendor + cpu Reference 装配命中，非 skip |

- **本机门禁**：默认 `cargo test --lib` 449 passed / 0 failed / 6 ignored；画像解析测试随 V100 条目在本机与两台远端均通过。
- **范围边界（不回浸，仅登记）**：cuda 桥当前仅导出 f32 `llm_sgemm`，无 hgemm / softmax，fp16 / 其余算子走 native reference 兜底；S4000 画像 `compute_tops`（Tensor TFLOPS）未登，留目录估算 P2；两台远端源码副本分别置于 `~/llm`（region41 / sha1），为对拍工作副本，不代表远端 git 状态。

#### F36 `src/std` 基座六维评审：分层 / 可测试性收口，定向补契约与数值内核单测

- **范围**：`src/std` 16 个文件（error / scalar / shape / toml / json / name / i18n / wire / zip / sha2 + `compress/{mod,wire,crc,rans,frame,parallel}`），叶子中立基座。生产路径零上层反向依赖：唯一跨层引用 `scalar.rs:187` 在 `cfg(test)` 守卫内做名字一致性核对。
- **六维评分（证据口径，10 分制）**：
  1. **架构 9.5**：mod.rs 按正交职责切 11 子模块；error 只持中性值；scalar 自底向上 trait 分层（Zero/One→Scalar→Arithmetic→Float）；compress 子模块正交（位流线序 / 校验和 / 熵编码 / 帧壳 / 并行）。未到满分：`std/wire.rs` Cursor 与 `compress/wire.rs` 切片游标两套读取抽象并存（有意分层，见 F29 搁置行）。
  2. **可维护性 9.5**：错误文案单一入口（`bad!` 宏 + compress/wire 错误工厂）；命名一致；常量集中；文档头说明口径。未到满分：zip 写端定长字段偏移手工 `copy_from_slice`（格式双份，既有取舍）。
  3. **可扩展性 9.5**：`scalar_impl! / float_impl!` 宏登记新精度一行；`name_enum! / open_enum! / open_label!` 收敛枚举双向映射；`FromSource` 新类型实现一份。未到满分：f32/f64 窄化各写一份（F29 已判不泛型合并）。
  4. **可测试性 8.5 → 9.5**：评审前公开契约 `MemoryLayout` 名往返、`dim_checked` 越界、`Strides` 维数匹配、`as_usize` 数值边界、rans 归一化总和 / 定点商余 / 八 lane 直方图仅经 roundtrip 间接覆盖；本轮补 9 个定向单测直打这些不变量。
  5. **性能 9.0**：crc 八路查表 const 生成；sha2 标准调度；rans 八 lane 打断统计依赖链；位流定宽打包；全线 checked 算术无回绕。未到满分：骨架期非 GPU 热路径，`is_contiguous` 重算期望步长、i18n 线性 `find` 不在关键路径，不强改。
  6. **综合 9.3 → 9.6**：基座边界清楚、错误可追溯、测试主路径 + 关键边界覆盖到位；剩余满分差距属骨架期刻意保留的格式双份与跨类型委托，非缺陷。
- **本轮处置（行为不变）**：`toml.rs` `table_array` 消除与泛型 `extract_array` 的逐字重复包装，签名与全部 13 处调用点不变；`shape.rs` 补布局名往返 / 轴越界 / 步长维数匹配；`json.rs` 补 `as_usize` 负数 / 小数 / 非数值 / 空拒绝；`rans.rs` 补归一化总和恰为 `TOTAL_FREQ`、定点 `divrem` 整除与余、直方图八 lane 合并计数不变量。
- **数据**：std 测试 70 → 78；exact 重复组 110 → 109、重复行 1813 → 1807；本机门禁 562 passed / 8 skipped / 0 failed，十阶段全绿。
- **搁置（刻意不抽）**：定宽整数原语 `le_u16/u32/u64`、`put/read_u16/u32` 各自映射标准库固有 `from_le_bytes`，无统一定长字节 trait，强抽需自定义 trait 或闭包且可读性下降；enum 三变体访问器变体类型不同不可泛化；三处生产 `clone` 均为哈希键所有权 / store 块按值回退 / 开放文本边界必要语义。

#### F37 `src/std` 二轮减量复核：宏化去重 / 源类型归并，八维复评到 9.8

- **范围**：`src/std` 16 文件全树二轮只读扫描 + 零行为变更裁剪；交叉核查 dupes 报告、孤立 fn/const 脚本、外部引用计数。结论：生产代码经 F29/F36 等多轮收敛已接近最紧——无零调用私有函数、无孤立常量、无未用依赖（machete/orphans 门禁干净），其余重复均为 Rust 无继承下的一行委托样板或 audit 已登记的骨架期保留边界，不具备大额安全删除空间。
- **八维评分（证据口径，10 分制；括号为 F36 账本）**：
  1. **质量 9.8（9.6）**：生产路径 0 `unwrap/expect/panic`，脏字节只返 `Result`；本轮把 `i64` 从独立 `FromSource` impl 并入既有 `int_source!` 宏参数清单，消除新整数源漏登记的手写分叉；check/clippy/fmt 0 warning。
  2. **命名规范 10（10）**：模块蛇形、类型大驼峰、常量全大写、档案键蛇形；clippy 0 命名违规。本轮修 `name.rs` 一处失效 doc-link：`$Custom` 是宏占位符而非真实变体名，原链接在展开后指向不存在项，改纯文本描述。
  3. **架构 9.8（9.5）**：正交子模块分层与 error 中性值口径不变；`compress/wire` 定宽小端读写原语抽 `le_read!`/`le_put!` 两宏内聚同类。剩余差距为 `std/wire.rs` Cursor 与 `compress/wire.rs` 切片游标两套读取抽象并存（F29 有意分层，错误标签前缀与状态机能力不同，不合并）。
  4. **可维护性 9.8（9.5）**：新增定宽原语只需在宏注册一行；错误文案单一入口保留；exact 重复行 1807 → 1792。
  5. **可扩展性 9.8（9.5）**：`int_source!` 一行登记新整数源；`le_read!`/`le_put!` 一行扩读写原语；`scalar_impl!`/`name_enum!`/`open_enum!` 登记路径不变。
  6. **可测试性 9.8（9.5）**：既有 78 条 std 定向单测覆盖布局往返 / 越界 / 步长匹配 / 数值边界 / rANS 归一化等关键不变量；本轮行为不变、未减任何覆盖；compress 42 用例全绿。
  7. **性能 9.2（9.0）**：宏在编译期展开，与原手写函数体逐字等价，不引入运行期间接层；checked 算术与八路查表 / 八 lane 打断统计依赖链保留。骨架期非 GPU 热路径，`is_contiguous` 重算、i18n 线性查找不在关键路径，不强改。
  8. **综合 9.8（9.6）**：基座边界清楚、错误可追溯、测试主路径 + 边界覆盖到位；剩余满分差距属刻意保留的 ZIP/帧格式双份、跨类型委托与骨架期契约桩，非缺陷。
- **本轮处置（行为不变）**：`toml.rs` 删独立 `i64` impl 并入 `int_source!(u32, u64, usize, i64)`（`integer::<i64>` 内 `i64::try_from(i64)` 恒等转换，与原 `as_integer` 等价）；`compress/wire.rs` 抽 `le_read!`/`le_put!` 覆盖 `read_u16_le/read_u32_le` 与 `put_u8/put_u16_le/put_u32_le`（`u8::to_le_bytes()` 恒等单字节，等价原 `push`）；`name.rs` 一处 doc 措辞。
- **否决并回退的候选**：`mark_code`（帧标记只读探针，仅同 mod 测试调用、生产零引用）曾评估降私有并移出 compress 公共重导出；降私有后非 test 编译被判 `dead_code`（连带 `Mark::code`），收益不抵警告处理复杂度，回退为原 `pub` 导出状态，保留为测试 / P2 接线契约桩。
- **数据**：std 行数 4003 → 3998（净 −5）；exact 重复行 1807 → 1792，总行 17415 → 17397；本机门禁 573 passed / 8 skipped / 0 failed，十阶段全绿；远端 MUSA lib 452 passed / 0 failed / 6 ignored（真机 matmul ok）、bin 12 passed / 0 failed。
- **刻意不抽（复核再确认）**：`std/wire.rs` `le_u16/u32/u64` 与 `usize/usize32` 抽函数指针 / 泛型助手后新助手 + 委托行数反净增；JSON `as_str/as_arr/as_obj` 三变体类型不同不可泛化；`scalar float_impl!` 13 方法逐一映射标准库固有方法、无统一 trait 可绑；frame/parallel 配置 getter 为 struct 字段委托；ZIP 定长字段偏移属格式双份；rANS 频率表位图读写不跨向合并。

#### F38 `src/nn` 基座评审：测试桩复用既有叶子 blanket，容器委托上提否决（双重 impl 冲突）

- **范围**：`src/nn` 5 个 `.rs`（contract / kind / spec / layers / mod），擦除层契约 + 族标识 + 蓝图规格 + 九族内置层与函数式工厂注册表。生产边只向下依赖 `prof::Module/Parameter/ParamStore`、`contract` 执行上下文 / 注册表、`std` 错误与标量、`tensor::TensorView`，无回边。
- **八维评分（证据口径，10 分制）**：
  1. **质量 9.5**：前向脏字节只返 `Result`，生产路径 0 `unwrap/expect/panic`；参数按下标存取、不复制 `Parameter` 实例；spec 装配期对账拒绝空名 / 零 IO / 零维 / 重名 / 非正 eps。扣分：`OpDef` 名称 / 形状实质校验、参数重名拒绝留 P2（prof 侧登记）。
  2. **命名规范 10**：模块蛇形、层结构体大驼峰、族常量蛇形名表单点经 `open_enum!` 双向同源；clippy 0 命名违规；prof 改名 `ParamBag → ParamStore` 后名实相符。
  3. **架构 9.5**：擦除 `Layer`（视图句柄 + 注册表选核）与单态预留轨 `LayerCore<B,E>` 双轨分立；函数式 `FnFactory` + `LayerRegistry` 按族派发，核心不写按层 `match`；叶子参数侧走 `LeafStore` blanket，组合容器显式 `children` 递归。扣分：`Module` trait 公共 API 与内部递归 `collect/load/children_mut` 混在同一层级（prof 侧 P2）。
  4. **可维护性 9.5**：`stateless_layer!` / `norm_layer!` 宏把无参数激活族与权重 + eps 归一化族压到一行登记；错误出口 / 名表 / 参数归属单点。本轮测试桩 `StubLayer` 复用既有 `leaf_store!` blanket，不再手写三方法 `Module` 委托。
  5. **可扩展性 9.5**：新层族 = 层结构体 + 前向 + 一条工厂闭包经 `register` 入表；`LayerKind::Custom` / `OpKind::Custom` 开放实验层与第三方算子。扣分：内核注册表 / 工厂注入、档案驱动默认拓扑属 P2。
  6. **可测试性 9.0**：10 条 `rstest!` 覆盖 trait 对象安全、族名往返、递归参数 state dict 路径、链式恒等前向、残差相加、LayerNorm/Softmax/Gelu 三内核前向、spec 不变量拒绝、工厂按族装配。扣分：缺 property / 序列化往返 / 跨后端同拓扑对拍（P2）。
  7. **性能 9.0**：本层为元数据 / 组合编排，前向经注册表选核落主机参考内核；容器链式遍历 O(n)，参数按下标取引用不复制；无热路径冗余。设备张量写回 / 内核发射属后端 P2 冻结边界。
  8. **综合 9.4**：擦除契约、宏化族样板、函数式工厂派发三条主轴清楚；距满分差距集中在后端单态装配、buffer 持久态、strict/partial 加载与 property 测试，非本层可越界闭合。
- **本轮处置（行为不变）**：测试桩 `StubLayer` 删手写 `impl Module`（`name/parameters/parameters_mut` 三方法委托），改挂 `leaf_store!(StubLayer)`，由既有 `impl<T: LeafStore + Send + Sync> Module for T` blanket 提供同一份委托；递归参数收集用例 `seq.a.w / seq.b.w` 仍通过，证明 blanket 委托生效。
- **否决并回退的候选**：曾评估让 `GatedMlp/Sequential/Residual` 三组合容器也挂 `LeafStore` blanket，以消除各自手写的 `name()` 委托；但容器已手写 `impl Module` 覆写 `children/children_mut`，Rust 不允许同一类型既有手写 `impl Module` 又有 blanket `impl Module`（E0119 双重实现冲突），三处改动回退，保留手写 `name()` 单行委托。
- **保留不裁（沿用 §nn P2 清单）**：`in_dim/out_dim/vocab_size/dim` 维度访问器、`eps()` 超参出口、`LayerCore` 预留轨、`subset_state` 前缀切片助手、蓝图层 `LayerSpec/ParamSpec/OpStep` 未被工厂消费的字段，均为模型装配 / 权重加载 P2 契约桩；`LayerRegistry::contains` 为 `resolve(..).is_some()` 的语义化查询出口，测试断言九族常驻，保留。
- **数据**：nn `.rs` 1175 → 1163（净 −12，均为测试样板；prof 改名连行为 1:1 改名不增减行）；本机门禁十阶段全绿：lib 448 / bin 12 / testkit 93 / xtask 19，0 failed；远端 MUSA lib 451 passed / 0 failed / 6 ignored（真机 matmul ok）、bin 12 passed / 0 failed；exact 重复行 1767（总 17373 行）。
- **说明**：`src/nn` 文件内 `ParamBag → ParamStore`、`LeafBag → LeafStore`、`bag → store` 的改名连带，属 prof 层 round9 在途重构的跨层同步，非本轮 nn 新设计；本轮 nn 自身增量仅测试桩复用一项。

#### F39 `src/dtype` 基座评审：名表宏化收敛双向映射，位宽由字节宽派生，八维复评到 9.7

- **范围**：`src/dtype` 4 个 `.rs`（codec / dtype / float / mod，2041 行）——精度身份枚举、12 个量化块编解码注册表、f16/bf16/FP8 标量编解码。生产边只向下依赖 `std` 错误与 testkit 测试宏，codec 注册表经 `DType` 反查派发，无回边。
- **八维评分（证据口径，10 分制）**：
  1. **质量 9.8**：脏字节路径只返 `Result`，`decode_host_f64` 偏移走 `checked_mul/checked_add`、切片越界归 `Format`；本轮位宽派生与名表宏化均为等价重构，check/clippy/fmt 0 warning。扣分：codec 块内 `read_bytes` 在 `get` 预检后用断言式 `try_into().unwrap()`（长度恒真，非脏字节路径）；FP8 / bf16 窄化编码仅由本模块往返 / 钳位测试锁定，生产打包路径未接（P2）。
  2. **命名规范 10**：枚举变体大驼峰（`non_camel_case_types` 仅为 ggml 量化位宽保留）、规范蛇形名表单点经 `name_enum!` 双向同源；clippy 0 命名违规。
  3. **架构 9.8**：`DType` 身份轴与 `QuantCodec` trait 注册表正交——标量属性走枚举内联，量化块元信息 / 编解码走注册派发；旧代块经 `Layout/Slot/Mode` 配置壳、K-quant 挂函数指针 `Scheme::Custom` 两轴分立。剩余差距：`ALL` 遍历表、名表、枚举定义三处顺序需手工保持一致（Rust 无 derive 枚举列表，P2 可让名表宏顺带生成 `ALL`）。
  4. **可维护性 9.8**：双向名表只写一份 `Variant => "name"`，新增精度不会漏同步映射；位宽由 `scalar_bytes` 派生（`Bool` 为唯一特判），原生精度只维护字节宽一张表，不再平行维护位宽表。
  5. **可扩展性 9.5**：新量化精度 = `DType` 变体 + 注册表一条 `legacy/custom` 条目；新原生精度仍需在 enum / `ALL` / 名表 / `scalar_bytes` 多处登记（无 derive 枚举列表收敛）。
  6. **可测试性 9.5**：dtype 3 条 + codec 18 条 `rstest!` 覆盖名表往返遍历、块元信息登记、低 / 高 nibble 拆分、对称符号映射、legacy/K-quant roundtrip 单步误差、零块归零、块尺寸 / 截断拒绝、K-quant 模式重构误差。扣分：FP8 / bf16 编码无跨后端对拍，解码对拍仅经 `reference::decode_host_f64` 标量路径。
  7. **性能 9.2**：宏在编译期展开、位宽派生为一次 `scalar_bytes()` 乘 8，与原手写 match 逐字等价，不引入运行期间接层；12 个量化内核算法本体（`make_qkx2_quants` / `make_q3_quants` 搜索、2-bit 四路打包、5-bit 高位平面）未改。骨架期非 GPU 热路径。
  8. **综合 9.7**：身份轴、注册表派发、宏化名表三条主轴清楚，错误可追溯、主路径 + 边界覆盖到位；距满分差距为枚举遍历无 derive、窄化编码打包路径未接与跨后端精度对拍不足，均属 P2 冻结边界。
- **本轮处置（行为不变）**：`dtype.rs` 手写 `as_str` / `from_name` / `Display` 三份 match 替换为仓内既有的 `crate::name_enum!` 单表生成（27 变体名表只登记一份）；`bits()` 删除原生位宽平行 match，改由 `scalar_bytes() * 8` 派生（`Bool` 1 bit 特判），其余浮点 / 整型位宽与原表逐项吻合。
- **保留不裁（附取舍）**：`f32_to_bf16` 为 audit §447（F19/F20 MUSA 核对）登记的 #121 接线前置件，RNE 舍入与 `bf16_to_f32` 对称，不删；`f32_to_e4m3/e5m2` FP8 编码由本模块往返 / 溢出钳位测试锁定不变量，与解码成对保留；`ALL` 全集常量是 Rust 枚举遍历的唯一事实源（`from_repr` 下标往返依赖）；codec 块内定长读取助手 `read_bytes/read_f16/read_f32/read_u32` 与 `std::wire::at_array` 同构但后者私有跨层不可达，且块内错误文案带量化块语义前缀，保留内聚（沿用 `compress/wire` Cursor 有意分层取舍）；`max_abs` / `max_abs_signed` / `min_max` 三个 fold 语义不同（纯绝对值 / 保留符号 / 双极值），不合并。
- **数据**：dtype `.rs` 2041 → 1993（净 −48，`dtype.rs` 285 → 237，33 insertions / 81 deletions）；未删任何测试覆盖；本机门禁十阶段全绿：lib 450 / bin 12 / xtask 19，合计 574 passed / 8 skipped / 0 failed，check / clippy / fmt 0 error / 0 warning，orphans 无、machete 无未用依赖；远端 MUSA lib 453 passed / 0 failed / 6 ignored（真机 `musa_matmul_matches_reference` ok）、bin 12 passed / 0 failed。

#### F40 `src/weight` 基座评审：空袋构造与条目克隆收敛样板，职责正交分离对标 Burn Store / safetensors，八维复评到 9.7

- **范围**：`src/weight` 6 个 `.rs`（mod / manifest / merkle / naming / patch / source，2064 行）——命名张量集合 IR、格式探测注册表、多分片清单归并、导入期过滤 / 改名、XOR 增量补丁、Merkle 包含证明、读端借 / 拷双路契约。weight 只持中性数据，格式编解码与分派在 [`crate::format`]，无双向直连。
- **标杆对照（联网调研 + 旧仓核对）**：
  - Burn `burn_store`：`PytorchStore/SafeTensorsStore` 格式加载器、`PathFilter`（regex / exact / predicate 过滤）、`KeyRemapper`（regex 改名）、`ModuleAdapter` 跨框架适配、`bridge` 张量转换，支持 mmap + 惰性物化。本仓同构职责拆为 `WeightBag` 集合 IR、`naming` 闭集过滤 / 改名、`source` Reader / Loader 双路、`manifest` 分片清单、`probe` 魔数 / 扩展名仲裁；过滤 / 改名刻意用闭集规则（前缀后代 / 精确 / 段级前缀），不引 regex 引擎（`naming.rs` 头注既定决策），比 Burn 的 regex 链路更克制。
  - safetensors 头表：条目元信息 `dtype / shape / data_offsets` + 顶层 `__metadata__` 自由 `string→string`。本仓 `WeightEntry{tensor(DType/Shape/Storage) · quant · shard}` 对齐 dtype/shape，区间偏移由 `validate_intervals` 在格式层登记，`WeightBag.metadata` 对齐 `__metadata__`。
  - 旧仓 `llm.u`：`Weights` 单结构体 462 行把 open/view/names/entry/tensor/f32/bytes、探测、TP/PP 分片拆分、delta 应用全揉一处，device 侧另置 385 行 host weights。当前仓按职责正交拆六子模块，消除单文件堆叠。
- **八维评分（证据口径，10 分制）**：
  1. **质量 9.8**：脏字节只返 `Result`，分片偏移 / 参数计数走 checked 算术，补丁游标越界统一归 `Format`；本轮把 `merge_shards` 首个种子袋的 `out.as_mut().expect("seeded above")` 控制流断言换成 `Option::get_or_insert_with`，消除一处生产裸 expect。扣分：`FormatKind::descriptor()` 闭集查表仍留一条 `expect("format registry closed set")` 不变量断言（变体漏登记时触发），P2 可由编译期反查消除；未接线 P2 桩暂无生产装配路径。
  2. **命名规范 10**：模块蛇形、结构体大驼峰、格式短名 / 扩展名 / 档位 / 拓扑单点进 `REGISTRY` 描述符表；clippy 0 命名违规（`train/optimizer.rs` 枚举体量告警不在本目录）。
  3. **架构 9.8**：集合 IR、探测注册表、分片清单、过滤改名、差分补丁、完整性证明、读端契约七条轴正交；`Reader`（借切片）/ `Loader`（拷缓冲）双路共用同一份类型 / 容量判据，不各写一份；weight → format 单向依赖。剩余差距：`Source/SourceSlice/SourceOwned`、Reader/Loader 后端 trait 尚未接文件 / mmap / 远端分块实现。
  4. **可维护性 9.8**：新增格式只在 `REGISTRY` 补一行槽位；本轮抽 `WeightBag::empty_like` 私有构造，收敛 `slice_shard` / `merge_shards` / `NamingConfig::apply` 三处「同格式 + 同元数据空袋」样板；条目构造复用 `WeightEntry` Clone，消除两处逐字段手写重建。
  5. **可扩展性 9.5**：新格式槽位一行登记；过滤 / 改名 / 分片 / 补丁 / Merkle 规则均为闭集可扩；读端借 / 拷缝已定 trait。扣分：命名规则无 regex / 自定义 predicate 扩展点（既定克制决策，待确有跨框架改名复杂度再开放）。
  6. **可测试性 9.5**：各模块 `rstest!` 覆盖参数名校验（空 / 空段 / 非法字符）、区间重名 / 倒置 / 越界 / 重叠自证、分片往返与越界拒绝、度量条目 / 参数 / 体积 / 无损标志、白名单 / 黑名单优先级 / 精确与前缀改名 / 碰撞拒绝、补丁差分 / 替换 / 形状不符 / 编码往返 / 魔数 / 版本 / 截断 / 校验和 / 未知形态码拒绝、Merkle 全索引证明 / 篡改叶子 / 错根 / 越界 / 空根 / 名绑定、读端借拷两路解包与错误传播 / 容量不符。扣分：P2 桩缺跨端到端装配 / mmap 惰性物化集成测试。
  7. **性能 9.2**：条目 `Clone` 为视图句柄克隆、不复制权重字节；借用路径 `read_f32` 省一次 `Vec<u8>` 字节拷贝；分片零拷贝切片不复制载荷。骨架期非 GPU 热路径，补丁 / Merkle 在内存完成，设备侧驻留与 mmap 属 Storage / 接线 P2。
  8. **综合 9.7**：职责划分对齐并超越旧仓单文件堆叠，与 Burn Store / safetensors 惯例同构且过滤链路更克制；距满分差距为闭集查表不变量断言、未接后端 trait 与 P2 桩缺端到端装配测试，非本层可越界闭合。
- **本轮处置（行为不变）**：`WeightBag` 增私有 `empty_like(source)`（新 HashMap + 克隆元数据 + 继承格式，不复制条目）；`slice_shard` 改 `empty_like(self)` 并 `entry.clone()` 后换 tensor / shard；`merge_shards` 改 `get_or_insert_with(|| WeightBag::empty_like(bag))` + `entry.clone()`，删种子袋元数据逐条循环与 `as_mut().expect`；`NamingConfig::apply` 改 `empty_like(bag)`，删元数据逐条循环。
- **保留不裁（P2 契约桩，附取舍）**：`source.rs` 的 `Source/SourceSlice/SourceOwned/Reader/Loader/decode_f32/decode_entry_f32/load_f32/read_f32`、`manifest.rs` 的 `ShardManifest/ShardRef/merge_shards`、`naming.rs` 的 `FilterRule/RemapRule/FilterConfig/NamingConfig`、`patch.rs` 的 `Patch/PatchEntry` 差分补丁、`merkle.rs` 的 `leaf/root/prove/verify_proof/Proof/hash_bytes`、`Metrics` 体积度量整套，当前生产零引用但各有本模块测试锁定不变量，是文件 / mmap / 远端分片 / 热更新补丁 / 归档完整性 / 压缩比裁决的接线公共 API 边界，按 F37 `mark_code`、F38 未接线访问器同口径保留，不降私有（会触发 `dead_code`）也不删。
- **刻意不抽**：`patch::entry_host`（返 `Result<&[u8]>` 报错）与 `mod::entry_bytes`（返 `usize` 设备侧回退 `byte_len` 推算）语义不同，不合并；`load_f32` / `read_f32` 经不同 trait（`Loader` 拷缓冲 / `Reader` 借切片），仅共用 `decode_entry_f32`；`Patch::diff` 两处 `Replacement` 构造为一行同构推送，抽助手收益不足；`FormatKind` 五访问器为注册表一行查表委托，Rust 无结构体字段直接别名。
- **数据**：weight `.rs` 2064 → 2055（净 −9，`manifest.rs` 209 → 195、`naming.rs` 250 → 247、`mod.rs` 682 → 690 含 `empty_like` 助手 8 行）；未删任何测试覆盖；本机门禁十阶段全绿：lib 457 / bin 12 / xtask 19，合计 581 passed / 8 skipped / 0 failed，check / clippy / fmt 0 error / 0 warning，orphans 无、machete 无未用依赖；远端 MUSA lib 460 passed / 0 failed / 6 ignored（真机 `musa_matmul_matches_reference` ok）、bin 12 passed / 0 failed。

### P2 — 既有占位（README §7 已登记，本轮不启动）

真实后端句柄 / FFI / 内核注册；设备侧与 BLAS / 厂商加速内核；量化身份轴枚举登记；MXFP4/NVFP4 微缩放；JSON/二进制编解码、mmap、校验和；优化器逐元素张量更新变体；采样器数值实现与分词器词表；分布式通信后端；i18n 环境语言解析与字典缓存；xtask 阶段表改读自有 TOML 注册表。

### P2 — 本轮评估后搁置的 pipeline 候选（附取舍，不在骨架期预埋）

- **精度单态分发助手**：`bridge::forward` 与 `mul_grad` 各有一份 f32/f64 下钻 match。Rust 泛型闭包不能携带类型形参，统一需 trait 回调或宏；当前仅两标量、方法与自由函数混用，抽取会引入间接层，待新增第三种原生精度（f16/bf16 单态路径）时再收口。
- **Add/Mul 二元参考内核合并**：前向模板同形，但一族一内核的对应更清晰，且 adjoint 规则不同；合并收益有限，保持每族独立结构体。
- **`KernelRegistry::run/run_named` 中立化**：便捷执行需读 `Context::capability()`，而中立 `ExecutionContext` 接缝刻意只暴露 `device()`；把能力画像回灌中立接口违反 F2 分层决策，保留 `&Context` 形参。
- **`MemoryPool` 容量上限 / 释放记账**：`cap()` 占位 `usize::MAX/4`，释放不回收 `allocated_bytes`；真实指针 / VA 由 framework 适配托管，待设备侧存储落地再补。设备常驻缓冲（权重驻留 / 激活池化、H2D 免重复上行）的分层接缝、生命周期分簿籍与分期路径已出设计：`docs/device-storage-resident-design.md`（ADR-S-001~006，骨架期不落具体后端实现）。
- **`Context::stream()` 锁中毒口径**：当前 `read().ok()?` 把 poison 静默降级为 `None`；与 `graph.rs` 显式报错口径不一致，但该访问器暂无生产调用方，待多流并发落地时一并改 `Result`。
- **`config_by_kind` 索引化**：族选核反查配置当前线性扫描；骨架配置数极少，待算子清单增长后再建 kind→config 索引。
- **MUSA 剩余真机与接线候选**：F19/F20/F21 已在 S4000 真机完成桥符号核对、`.so` 编译、sgemm/hgemm 对拍、性能分段定位与 muBLASLt A/B 否决。本轮 #118 把当前仓同步到远端 `~/llm-rust`，Rust 侧 native 装载链（读 toml source → 运行期 mcc 编译 → dlopen → 绑定统一 ABI）端到端跑通：`cargo test --features musa` lib 408 passed / 6 ignored、bin 12 passed / 0 failed，`musa_matmul_matches_reference` 真机 sgemm 与主机 oracle 对拍 MATCH（非 early-return 跳过）。#119 核对 bf16：基础 muBLAS 无独立 bf16 GEMM，bf16 走泛型入口 `mublasGemmEx`（签名同 cuBLAS：handle, transA/B, m/n/k, alpha, A/Atype/lda, B/Btype/ldb, beta, C/Ctype/ldc, computeType, algo；bf16 元素 `__mt_bfloat16`、`MUSA_R_16BF=14`、compute `MUBLAS_COMPUTE_32F`、`MUBLAS_GEMM_DEFAULT`），小矩阵对拍 MATCH，4096³ 纯 kernel 1.85ms / 74.24T，与 fp16（74.5T）持平；对照官方 FP16/BF16 Tensor 100T 为 DVFS 锁频峰值，容器内 muBLAS 博客实测 72–78.5T（8k 中位 78.5T，±3% DVFS 浮动），本探针 4096³ 落该区间，路径无遗漏优化入口。绑定族已归正：MUSA 运行期装载自编译桥 `.so`，与 opencl/sycl/vulkan/rocm 同属 `libloading` 族（此前误标 `cudarc` 仅为绕开「libloading 须声明 library」校验，本轮补 `libmusart.so.5` 档案声明并把分发条件对齐为 `Libloading && name=="musa"`，不再复用高层 Rust 绑定族值）。端到端剩余开销主因仍是每轮 H2D A/B，设备常驻（权重/激活免重复上行）属 Storage/接线层 P2；计算/拷贝异步重叠（pinned async 带宽与 sync 持平，旧否决基于 paged async，可在 pinned 路径再评估）。muBLASLt 默认 heuristic 已实测不优于基础库（F21），否决接入；epilogue 融合（bias/激活）、非对齐/小尺寸布局待确有需求再评估。桥内 bf16 算子入口（`llm_bgemm` 符号 + Rust ABI 槽位，经已验证的 `mublasGemmEx` 路径）未接，能力位 bit1 与算子实现分层声明，属接线层 P2。bf16 标量基础前置件已落地：`f32_to_bf16`（RNE 舍入到最近偶数，Inf/NaN 保留高位、次正规下溢到零）补齐，与既有 `bf16_to_f32` 对称；bf16 解码到 f64、wire 码位（`format.toml` `bf16="BF16"`）、2 字节位模式直通范式均已就位，npy typestring 不支持 bf16 属格式约束。桥内 bgemm 入口、Rust 侧 bf16 视图直通与 Storage bf16 装配仍随 #121 接线时补齐，本轮不预埋孤立入口。SYCL 桥 `llm_dev_handle(int) -> unsigned long long` 符号已补齐并静态核对：签名与 Rust `FnDevHandle(i32)->u64` 一致，越界 / 异常回 0 对齐契约「0=无」，装载段 `llm_dev_handle` 可选绑定与 `handle_of` 缺失回退 0 链路闭合；本机无 oneAPI/icpx，桥 `.cpp` 未本机构建，编译验证留 SYCL 真机 P2。
- **OpenCL Xe f16 内核网格待真机复核**：`opencl.toml` 的 `sgemm_xe_f16` 常量 `XE_BN=32`，但 host 对齐判定 `n%64`、列组数 `ceil(n/64)`；内核 `nt` 取 `get_num_groups(1)`（一维压缩 grid 下恒为 1），与已真机验证的 f32 `sgemm_xe` 内核在内部按 `N/XE_BN` 自算 `nt` 的模式分歧，列维 SLM / 线程映射亦待核对。本机 macOS 无 Intel iGPU 与 OpenCL 编译器，未编译对拍；非整块对齐形状回退到主机侧 fp32 路径保证正确性。待 Win UHD750 真机编译并与 f32 结果对拍后再定块宽 / 网格。

### P2 — 本轮评估后搁置的 engine 候选（附取舍，不在骨架期预埋）

- **调度策略与显存下限占位**：`Engine::new` 把策略写死为 `CacheAwareLongestPrefix`，`estimate_blocks` 用固定 1GB 下限；策略回写 `EngineConfig` 与显存 profiling 探测属设备侧 P2，骨架期不为未接线路径预埋配置字段。
- **`max_new_tokens` 双份存储**：`Request` 顶层字段与 `SamplingConfig.max_new_tokens` 同值双存；待采样 / 终止边界落地后再收敛单一事实源。
- **采样器 / 状态机契约桩**：`GreedySampler` / `TopPSampler` 返回 `NotImplemented`，`WaitingForMem` / `Aborted` / `total_tokens` / `status()` / `TopPSampler` 暂无生产调用方；属接线 P2，`Engine` 整体 `#[allow(dead_code)]`，保留契约桩不删。
- **`step` 结束回收双路径**：`batch.all` 内 `is_finished` 回收与 `take_finished()` 回收并存，`free` 虽幂等，但状态机待前向 / 采样落地后理顺。
- **fuzz 同输入双喂入**：`run_target_with` 每轮先经 `feed_or_shrink`（`catch_unwind` 吞 panic 检测 shrink）调一次 `target.feed`，外层再调一次统计 `Result::Err`；panic 与 Err 口径不同，合并需让 `feed_or_shrink` 回传判定结果。属 testkit 轻量路径，收益有限，待模糊靶变重负载再合并。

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
- **测试纪律**：登记入口 `rstest!` / `bench_case!`（主 crate）+ `bench!` / `iai!`（testkit），无裸 `#[test]`；脏字节路径只返回 `Result`。
- **依赖单向**：工具层不被生产 lib 反向依赖；配置取值导航收敛在 `std::toml`，外部 `toml` crate 引用只在该模块直连。

## 5. 命名规范复核

- 模块 / 文件蛇形小写，类型 / trait 大驼峰，常量全大写，档案键 / 算子名蛇形；clippy 0 warning，无编译器命名违规。
- 未发现隐晦缩写或自描述不足的公开类型名；`OpKey / KernelPolicy / TensorSpec / BenchSpec / ToleranceSpec` 等名字与职责对齐。
- 后续新增模块沿用本报告 §2.1 层级归属，新公开类型先入 prelude 再在 README §5 登记。

## 6. P5 终审复核（2026-11-30）

> 本节为现行状态；§3 内早期轮次计数与桩描述为阶段时点记录，冻结边界以 README §7 与本节为准。

### 6.1 门禁实测（全绿）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace --all-targets` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace --all-targets` | 320 passed（llm 245 + testkit 56 + xtask 19）+ 15 ignored（9 bench + 6 iai）/ 0 failed |
| 生产路径 `NotImplemented` 返回 / `todo!` / `unimplemented!` / `FIXME` | 扫描为 0（`FrameError::NotImplemented` 变体保留供后端边界） |

### 6.2 相对 §3 P2 清单的状态变迁

- **已落地闭环**：优化器逐元素更新（SGD 耦合衰减 / 动量 / Nesterov，AdamW 矩估计 / 偏差校正 / AMSGrad / 预条件 / 解耦衰减，经 `KernelRegistry` 派发）；采样贪心 + top-p（种子化 xorshift64 RNG、温度地板回退、top-k ∩ top-p 联合掩码）；最小 JSON 子集（`std::json`，无 serde 依赖）；L2MF Manifest / 条目校验和 / 对齐数据段往返与 safetensors 头 / 偏移 / 元数据往返；参考算子补族 `Sub / Scale / Sqrt / Recip / Maximum` 及对应 adjoint；无损压缩基座 `std::compress`（位打包 + rANS 8-lane 熵帧 + 块级 `thread::scope` 并行聚合 + 择优回退不放大 + IEEE 802.3 CRC-32 八路查表、冻结向量回归，单文件 `src/std/compress.rs` 收口），`[compress]`/`[compress.parallel]` 段入设备档案由 config 层装配。
- **基准边界**：注册表 9 个纯逻辑入口（shape / archive / dispatch / weight / kv / format-detect / sampler / format-roundtrip / optimizer），bench 9 例、iai 6 例；新增 `sampler_sample`、`format_roundtrip`、`optimizer_step`，release 计时 / 确定性档位两套 harness 同契约装配。
- **仍冻结适配点**：各 framework 原生句柄 / FFI / 厂商内核；设备侧 / BLAS 加速分派；单张量 mmap 按需懒加载（档案级只读映射已落地）；K-quant 配对点积内核（打包已落地）；`CheckpointIo` 编解码；BPE / 词表文件；min-p 与惩罚项 logits processor；引擎前向 logits 产出与 stop-token 闭环；分布式通信后端；i18n 环境解析与字典缓存；参数分组、多上游梯度逐元素累加、图编译产物缓存复用；签名派生布局 / 形状下界与 FP8 / 量化容差上界实测校准；tANS（FSE）后端未编译，帧标记码位 3 保留、解码显式拒绝；压缩吞吐基准与 testkit 边界登记留后续阶段。

## 7. std 基座二次瘦身（2026-11-30）

> 范围：`src/std/` 全树只读审计 + 零行为变更裁剪；压缩协议帧、标记闭集、CRC 冻结向量与档案键契约不动。

### 7.1 标杆对照

- **Burn 分层**：薄泛型方法调非泛型 helper，prelude 只收最常用类型——本仓 scalar trait 分层与 prelude 出口方向一致，保留。
- **ndarray 布局**：视图返切片不复制，行主序为默认、步长与连续性分离判定——`Shape`/`Strides` 暴露 `&[usize]` 视图、`is_contiguous` 独立判布局，保留。
- **SmallVec 栈内联**：小尺寸可栈内联、溢出落堆；本仓零非 `toml` 生产依赖，手写 cap-4 容器约 80 行，分配热点尚无 benchmark 佐证，形状 / 步长栈内联存储留 P2。
- **错误模型**：库侧用可 match 的类型化枚举，`thiserror` 只生成样板不进公开 API，应用层才用 `anyhow`；gix-error 立场为最多一个操作相关公开错误类型、保留真实底层 cause。本仓单一 `FrameError` 扁平枚举 + `Display` + `From<io::Error>` 方向正确，不引入 `thiserror`/`anyhow`。

### 7.2 已落地裁剪（confirmed：仓内零消费或等价重构）

| 项 | 处置 | 回链 |
| --- | --- | --- |
| `Shape::is_scalar` | 零消费，删除 | `std/shape.rs` |
| `Shape::with_axis_checked` | 零消费，删除 | `std/shape.rs` |
| `Shape::matches` | 与派生 `PartialEq::eq` 等价；3 处调用改 `==` / `assert_eq!` | `compare.rs:87`、`pipeline.rs:156`、`module.rs:59`、`testkit/e2e.rs:103` |
| `Strides::get` unchecked | 仅测试与 testkit 用；迁移到 `get_checked(...).expect` 与 `as_slice()` 索引 | `std/shape.rs`、`testkit/prop.rs:101,120` |
| `Json::as_num` | 仅 `as_usize` 内部使用，匹配臂内联，公开面收窄 | `std/json.rs` |
| `Crc32::checksum` | 零消费，删除；`finish()` 保留 | `std/compress.rs` |
| `impl From<Vec<usize>> for Shape` | 无 `Shape::from` / `.into()` 调用，删除 | `std/shape.rs` |
| `toml::value` | 模块内私有导航助手，可见性收窄为 `fn` | `std/toml.rs` |
| 三处 splitmix64 测试 PRNG | 算法逐字节相同，收敛为 `test::splitmix_bytes` 共享夹具 | `test.rs`、`std/compress.rs`（原 `compress/mod.rs`/`parallel.rs`/`rans.rs`） |

### 7.3 保留不裁（附取舍）

- `FrameError::NotImplemented` / `FrameError::UnsupportedDevice`：当前仓内无生产者，作为后端 / 设备注册边界 P2 错误分类槽位保留；生产路径裸 `todo!` 扫描仍为 0。
- compress 公开入口 `compress` / `compress_with` / `decompress` / `mark_code` / `pack_bits` / `unpack_bits`：权重格式层 P2 接线契约，未接线路径不删桩。
- scalar 整数 `Scalar`/`Zero`/`One` 登记：供整数 GEMM / 归约内核 P2 单态化；blanket 已把重复 impl 压到登记行。
- `MemoryLayout::Blocked(BlockTile)`：量化块布局 / tensor-core fragment 排布 P2 预留。
- `std::toml` 内 i18n 段：环境语言解析、目录覆盖与字典缓存落地前不拆 `i18n.rs`；当前读取复用 `load_table`/`extract`，同模块内聚尚可。

### 7.4 门禁实测（全绿）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace --all-targets` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace --all-targets` | 320 passed（llm 245 + testkit 56 + xtask 19）+ 15 ignored / 0 failed |
| xtask 十阶段 | 全部通过 |
| `src/std` 行数 | 2963 → 2879（净 −84）；PRNG 夹具上移 `src/test.rs` +15 |

### 7.5 文件收口（零行为变更）

- `src/std/compress/{mod,wire,bits,rans,parallel}.rs` 五子文件与 `src/std/crc.rs` 合并为单文件 `src/std/compress.rs`（1560 行）；`src/std/mod.rs` 移除 `pub mod crc;`，`pub mod compress;` 保留对应新文件，外部消费面 `config::mod` 的 `std::compress::{CodecConfig, CompressParallelConfig, FrameConfig}` 路径不变。
- 段序自底向上：CRC-32 → 线序原语 → 位打包 → rANS 内核 → 块级聚合 → 外层帧容器；跨段 `wire::`/`rans::`/`parallel::`/`crc::`/`super::` 前缀全部改同文件直连，可见性与冻结协议常量原样保留。
- 五份 `#[cfg(test)] mod tests` 收敛为单测试模块；rstest 用例名无重名，并行测试内配置引用改 `super::` 直连。
- 合并后门禁：check 0 error、clippy 0 warning、fmt 干净、320 passed（245 + 56 + 19）+ 15 ignored / 0 failed、xtask 十阶段全过；`src/std` 合计 2841 行。

### 7.6 权重无损压缩原型（`std::weight`）

- 新增 `src/std/weight.rs`（497 行）：`.u` 容器记录（名 / DTag / 形状 / 原始字节），按标量宽可逆字节分段，每流复用 `std::compress` rANS 帧，记录头 + 帧体 + CRC-32 封装；入口 `compr` / `decompr`，零新增第三方依赖。
- 设计与论证见 `docs/weight-compress-design.md`：熵下界与互逆证明、四层正交拆解、帕累托权衡、验证体系、风险清单与交叉审计提示词。
- 测试：10 条 rstest 往返 / 边界 / 损坏注入用例 + 2 条 `#[ignore]` 基准（合成重尾、真实 `.safetensors` 经 `LLM_WEIGHT_FILE` 注入）。
- 落地后门禁：check 0 error、clippy 0 warning、fmt 干净、330 passed（255 + 56 + 19）+ 17 ignored / 0 failed、xtask 十阶段全过；`src/std` 合计 3339 行。

### 7.7 `std::compress` 加固与精简（零行为变更）

- **健壮性**：`decode_parallel` 块计数预留容量按剩余元数据字节上界截断（每条目 9B），拒绝超大计数触发的过量预留；`orig_len`/`comp_len` 累加改 checked add，溢出受控报错而非 wrapping。
- **错误出口收敛**：位流截断复用 `truncated()` 助手，删除内联重复 Format；帧尾 CRC 字节数组转换改 `map_err(truncated)`，去除 `unwrap_or` 静默兜底。
- **去耦合**：`worker_count` 收窄为纯函数 `(blocks, max_workers)`，解码路径不再为取 worker 数构造默认 `CompressParallelConfig`。
- **回归用例**：伪造超大块计数、未知块类型码两条损坏注入用例，均受控报错不 panic。
- 复核后门禁：check 0 error、clippy 0 warning、fmt 干净、332 passed（257 + 56 + 19）+ 17 ignored / 0 failed、xtask 十阶段全过；`src/std` 合计 3358 行，`compress.rs` 1579 行。

### 7.8 `std::compress` 二轮结构精简（零行为变更）

- **助手合并**：rANS `scatter`/`merge` 并入 `histogram`，`scaled`/`absorb` 并入 `normalize`；解码 `renorm`/`pair`/`trickle` 三层收敛为单一 `renorm`（仍保持最多补 2 字节、两字节快路径语义）；`EncodedBlock` 结构降为 `(u8, Vec<u8>)` 元组；三条一次性错误助手内联到调用点。
- **缓冲改 push-based**：`encode_lanes` 固定零初始化缓冲改为 `Vec::with_capacity` 按需推送，去除整条 lane 的零填充与收尾 `truncate`；保留 8 lane 分流、状态链、频率表序列化与帧布局原样。
- **冻结面**：公开 API（`crc32/update/Crc32/pack_bits/unpack_bits/compress/compress_with/decompress/mark_code` 与三层配置结构）、协议常量（魔数/版本/标记闭集/rANS 定点参数/CRC 反射多项式/位打包位宽）、31 条 rstest 用例全部保留；`config::mod`、`std::weight` 消费面编译不受影响。
- **二轮清扫**：并行条目构建与载荷长度求和合并为一次遍历；测试侧随机向量 / 偏斜向量 / 块状模式三处重复生成表达式收口为 `random/blocky/skew` 夹具，用例数不变。
- 复核后门禁：check 0 error、clippy 0 warning、fmt 干净、332 passed（257 + 56 + 19）+ 17 ignored / 0 failed、xtask 十阶段全过；`src/std` 合计 3092 行，`compress.rs` 1313 行（较 #48 基线 1579 行 −266 行）。

### 7.9 `std::compress` 三轮收口：可见性收敛与不变量复核

- **可见性收窄**：`take/read_u8/read_u16_le/read_u32_le/put_u8/put_u16_le/put_u32_le/code_mask/truncated/unknown_mark/size_mismatch/trailing` 等无跨仓消费方的内部条目由 `pub(crate)` 降为私有 `fn`；`from_fields` 保留 `pub(crate)`（config 装配期消费），rANS/并行四个入口按冻结边界保留 `pub(crate)`。
- **缺陷修复**：`Crc32` 原 derive(Default) 把状态置 0，与 `new()` 的初值 `!0` 不一致；改为手工 `Default` 委托 `new()`，并补回归用例 `crc_default_matches_new` 锁定两者相等。
- 复核后门禁：check 0 error、clippy 0 warning、fmt 干净、333 passed（258 + 56 + 19）+ 17 ignored / 0 failed、xtask 十阶段全过；`src/std` 合计 3102 行，`compress.rs` 1323 行。

## 8. weights / formats 新旧对标（2026-11-30）

> 范围：旧仓 `/Users/fei/llm/crates/weights`（描述符档案层）与 `/Users/fei/llm/crates/formats`（外部格式只读解析）对标新仓 `src/weight.rs` + `src/format/`。旧仓只读参考，不回改；结论按「已覆盖 / 新仓等价更简 / 旧仓独有留 P2」分级，回链到具体路径。

### 8.1 基线实测

| 侧 | 路径 | 文件 | 行数 | 测试 |
| --- | --- | --- | --- | --- |
| 旧 weights | `crates/weights/src/` | 20 | 6125 | — |
| 旧 formats | `crates/formats/src/` | 8 | 3041 | — |
| 新仓合计 | `src/weight.rs` + `src/format/{mod,own,safe_tensors,gguf}.rs` | 5 | 1753 | rstest 26 条（weight 9 + format 17） |

- 行数：新仓为旧仓总量（9166）的 **19.1%**，净减 **80.9%**；分侧口径：weights 323 / 6125 ≈ **5.3%**，formats 1430 / 3041 ≈ **47.0%**。
- 门禁（本轮 P0+P1 落地后复测）：`cargo check --workspace --all-targets` 0 error；`clippy` 0 warning；`fmt --check` 通过；`cargo test --workspace --all-targets` **331 passed**（llm 255 + testkit 56 + xtask 19）+ 15 ignored / 0 failed；xtask 十阶段全部通过。

### 8.2 weights 能力矩阵

| 能力域 | 旧仓实现（回链） | 新仓实现（回链） | 状态 |
| --- | --- | --- | --- |
| 参数名校验 | `name.rs`（106）`WeightName::parse`：空路径 / 空段 / 非法字符拒绝 | `weight.rs::validate_name` 自由函数，同一判据；`insert` 写入前一次拦截 | 等价覆盖 |
| 精度 / 形状规格 | `spec.rs`（95）`WeightSpec` + `quant.rs`（101）`QuantSpec` 独立描述符 | `TensorView` 自带 `DType` 与 `Shape`；`WeightEntry` 只挂视图 + 量化 / 分片元信息 | 等价更简：描述层不再平行于视图 |
| 条目登记 | `entry.rs`（186）路径 / 规格 / 偏移区间 / 引用 / 元数据 | `WeightEntry{tensor, quant, shard}`；`WeightBag` HashMap 登记 | 等价覆盖 |
| 头部自证校验 | `header.rs`（258）重名 / 越界 / 区间不重叠三判据 | `weight/mod.rs::validate_intervals` 四判据，own read 路径接入 | 等价覆盖 |
| 包级度量 | `metrics.rs`（133）条目数 / 参数数 / 工件-参考体积比 / E8 门限 | `weight/mod.rs::Metrics` + `WeightBag::metrics()`：体积比 / 参数比 / 无损判定 / E8 裁决 | 等价覆盖 |
| 读端契约 | `source.rs`（304）`Reader`/`Loader`/`Source`/`SourceOwned`/`SourceSlice` + f32 解码助手 | `weight/source.rs` 三契约 + 两态来源 + 共用 f32 解码判据 | 等价覆盖 |
| 中立桥接 | `record.rs`（205）`NeutralRecord`/`NeutralPayload`/`Metadata`；`bridge.rs`（496）import / to_u | `WeightBag` 即中性中间表示，`WeightFormat::read/write` 双向契约 | 等价更简：桥接收敛为单 trait |
| 格式登记 / 探测 | `format.rs`（312）`FormatId`/`REGISTRY`/`probe`/`Tier`/`FormatDescriptor`/`Magic` | `weight/mod.rs` 闭集 `REGISTRY` + `Tier` + `FormatDescriptor` + `probe`（魔数优先、扩展名兜底） | 等价覆盖 |
| 自有容器 | `container/mod.rs`（1374）+ `container/desc.rs`（385）`Archive`/`ArchivePlan`/`Writer`/`CodecKind`；`frame.rs`（127）块帧 | `own.rs`（484）L2MF 清单 + 条目表 + 对齐数据段 + 逐条校验和；压缩委托 `std::compress` 基座 | 部分覆盖：段表 / 两级 CRC / 增量补丁未复现 |
| 证明树 | `merkle.rs`（207）`prove`/`root`/`verify_proof`/`leaf`/`hash_bytes` | `weight/merkle.rs` + `std/sha2.rs`：名绑定叶子、奇偶补奇、证明 / 验证同规则 | 等价覆盖 |
| 增量补丁 | `patch.rs`（701）`Patch`/`PatchEntry` diff / apply / 编解码 | `weight/patch.rs`：Delta 异或 / Replacement 全量 + CRC-32 线序往返 | 等价覆盖 |
| 分片清单导入 | `shard.rs`（240）`ShardManifest`/`ShardRef`/`import_shards` | `weight/manifest.rs`：清单解析 + 按序归并 + 缺档 / 重名拒绝；运行时 `slice_shard` 保留 | 等价覆盖 |
| 命名过滤 / 改名 | `naming.rs`（305）`FilterConfig`/`FilterRule`/`NamingConfig`/`RemapRule` | `weight/naming.rs`：白 / 黑名单 + 精确 / 前缀改名 + 碰撞拒绝 | 等价覆盖 |
| safetensors 归档 | `safetensors.rs`（449）`Archive`/`DTYPES`/`METADATA` | `safe_tensors.rs`（312）读写往返 + 偏移边界校验 + 重复键拒绝 + 头长上限 | 等价覆盖且补齐写出 |
| 压缩帧 | `codec.rs`（54）+ `frame.rs`（127）压缩块 / 解压块装配 | `std::compress.rs` 通用 rANS 帧 + CRC-32 基座，格式层按声明长度取用 | 等价覆盖：压缩内核下沉 std |

### 8.3 formats 能力矩阵

| 格式 | 旧仓实现（回链） | 新仓实现（回链） | 状态 |
| --- | --- | --- | --- |
| GGUF | `gguf.rs`（908）：KV 表 / 张量表 / 数据定位 / 块量化登记；`Endian` 大端上下文推断；16 个 GGML 码位枚举（8 个块量化挂 QType 槽）；KV 访问器 `text/uint/float/arr`；按名取张量与 `raw` 切片；`gguf/quant.rs` 反量化槽位 | `format/gguf.rs`：版本字段双端推断 + 游标按端序解码；KV / 张量表解析 + 32B 对齐数据段写出；20 个已注册码位双向映射 `DType`；秩上限 8、数组深度 8、预分配上限 4096；KV 标量 / 字符串 / 布尔 / 纯字符串数组展平进 metadata | 等价覆盖：K-quant 打包内核已落地（见 8.6） |
| torch `.bin` | `torch.rs`（264）：ZIP 内 `data.pkl` + `data/<key>` 存储字节门面 | `format/torch.rs`：pickle 重建 / 同线序写出 + 存储切片物化；`format/zip.rs` 中央目录 + 装配器；`format/pickle.rs` 受限栈机 + 写出；storage 映射 10 类（含 Bool） | 等价覆盖（双向） |
| npy / npz | `npy.rs`（582）：npy 头字面量解析、typestring → 标量精度；npz 复用 zip 目录 | `format/npy.rs`：v1/v2/v3 头区间 + 标量 typestring 双向映射（含布尔 `?1`）；npz 逐成员归条目 / 打包；Fortran / 大端 / 非标量拒绝 | 等价覆盖（双向） |
| pickle | `pickle.rs`（709）：受限栈机，opcode 能力清单，不执行全局 | `format/pickle.rs`：`Reader`/`Loader` 无关的栈机；opcode 能力清单；只认两个重建全局；非连续布局拒绝 | 等价更简 |
| ZIP 目录 | `zip.rs`（544）：中央目录 / ZIP64 回退 / STORED 字节视图 | `format/zip.rs`：EOCD 反向定位 + 中央目录 + 本地头数据段；STORED 视图；ZIP64 定位器 / EOCD 记录 + 条目 extra 宽字段回退（含盘号槽）；多卷归档显式拒绝；`build_stored` 窄归档装配 | 等价覆盖：压缩条目仍 unsupported，不处理 deflate |
| JSON | `json.rs`（6）受限访问器 | `std/json.rs` 通用 `Json` 树 + `parse/encode`，safetensors 头复用 | 等价覆盖且上提基座 |

### 8.4 架构 / 质量 / 性能结论

- **描述层收敛**：旧仓六层平行描述结构（Name / Spec / QuantSpec / Entry / Header / Source）围绕「参数长什么样、字节区间落在哪」建模；新仓以 `TensorView` 为单一事实源承载形状、精度、步长与存储，`WeightEntry` 只挂派生元信息，消除描述符与视图之间的字段同步面。
- **错误与守卫统一**：新仓解析路径全部走 `FrameError` 扁平枚举，越界 / 截断 / 溢出 / 未知码位显式报错；游标 `Cur` 统一 `take` 边界，不出现切片 `unwrap`；数组 / 张量表预分配按上限截断，拒绝超大计数触发过量预留。
- **量化元信息不手抄**：`QuantMeta::for_dtype` 从 codec 注册表派生 `block_len` / `block_bytes`，块布局随 codec 单一事实源，避免旧仓 `QuantSpec` 与编解码器双表漂移。
- **契约面更窄**：旧仓 `ArchiveRead` / `ArchiveWrite` / `FormatAdapter` 三契约 + 静态 `REGISTRY`；新仓单 `WeightFormat` trait（`kind/read/write`）+ `detect` 分派，格式实现数与分派点一一对应。
- **读取路径性能**：档案级零拷贝已落地——`storage::MmapBlock`（unix FFI 只读私有映射）经 `Storage::from_block` 挂 `Slice` 存储，`format::read_file` 映射整份档案后直接借用解析；条目视图当前仍按借用段物化，单张量按需懒加载列为后续适配点。
- **测试口径**：新仓权重 / 格式侧 32 条 rstest 覆盖名校验、度量、三格式往返、GGUF KV / 张量解析与三类损坏注入（坏魔数、未知码位、截断流）；旧仓解析侧用例口径以旧仓自测为准，本轮未迁移。

### 8.5 遗留回浸清单（#1–#12 落地状态）

| # | 能力 | 旧仓回链 | 新仓落地 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | GGUF 块量化反量化物化（Q4_1 / Q5_0 / Q5_1 / Q8_1 / Q2_K / Q3_K / Q5_K / Q8_K） | `formats/src/gguf.rs` 块码位表；`gguf/quant.rs` 槽位 | `dtype/dtype.rs` 补 8 变体入 `ALL`；`dtype/codec.rs` 注册 12 codec：旧代四码位解包 + 一步量化往返；K-quant 四码位解包 + ggml ref 迭代打包（`make_qkx2_quants`/`make_q3_quants`，Q8_K 含 bsums）；`format/gguf.rs` 双向码位映射 | **已落地**：配对点积内核仍留 P2（见 8.6） |
| 2 | GGUF KV 段写出 + 大端档案支持 | `formats/src/gguf.rs` `Endian` 推断 | `format/gguf.rs`：版本字段双端推断，游标按端序解码；write 写 KV 字符串表 + 张量表 + 32B 对齐数据段，往返测试覆盖 | **已落地** |
| 3 | torch `.bin` 导入 + 导出（ZIP + pickle 栈机 + storage 字节） | `torch.rs` 264 / `zip.rs` 544 / `pickle.rs` 709 | `format/zip.rs`（中央目录 + STORED 视图 + ZIP64 宽字段回退 + `build_stored` 装配）、`format/pickle.rs`（受限栈机 + 同线序写出；10 类 storage 含 Bool）、`format/torch.rs`（data.pkl 重建 / 写出 + data/\<key\> 切片物化） | **已落地**（双向；精度限于 storage 映射清单） |
| 4 | npy / npz 导入 + 导出 | `npy.rs` 582 | `format/npy.rs`：v1/v2/v3 头区间、typestring 标量映射（整数 / 浮点 / 布尔）、Fortran / 大端 / 复数对象拒绝；npz 逐 `.npy` 成员归条目；写出单条目落 `.npy`、多条目落 `.npz` | **已落地**（双向；标量整数 / 浮点 / 布尔族） |
| 5 | 头部区间不重叠 / 越界校验 | `header.rs` 258 | `weight/mod.rs::validate_intervals`（重名 / 起点早于 data_start / 倒置 / 相邻重叠四判据），own 格式 read 路径接入 | **已落地** |
| 6 | Metrics 体积比与 E8 门限 | `metrics.rs` 133（`E8_RATIO = 1/24`、`ratio`、`e8_pass`） | `weight/mod.rs::Metrics` + `WeightBag::metrics()`：饱和求和、无损判定、体积比 / 参数比 / E8 裁决 | **已落地** |
| 7 | Source 零拷贝 / Loader 按需拷入契约 + f32 解码助手 | `source.rs` 304 | `weight/source.rs`：`Source`/`Reader`/`Loader` 三契约，`SourceSlice`/`SourceOwned`，容量校核与 f32 解码两条路径共用一份判据 | **已落地** |
| 8 | Merkle 证明树 | `merkle.rs` 207 | `std/sha2.rs`（纯实现 SHA-256，NIST 向量兜底）+ `weight/merkle.rs`：名绑定叶子、奇偶补奇、`prove`/`verify_proof` | **已落地** |
| 9 | 增量补丁 diff / apply / 编解码 | `patch.rs` 701 | `weight/patch.rs`：Delta 异或 / Replacement 全量、按名 upsert、`.up\0` 头 + CRC-32 尾线序往返 | **已落地** |
| 10 | 分片清单文件导入 | `shard.rs` 240 | `weight/manifest.rs`：`weight_map` 对象解析、名校验、按清单归并跨分片、缺档 / 重名拒绝 | **已落地** |
| 11 | 命名过滤 / 改名规则 | `naming.rs` 305 | `weight/naming.rs`：白名单 OR + 黑名单优先、精确 / 前缀改名、碰撞拒绝、段级路径匹配 | **已落地** |
| 12 | 静态格式注册表 / Tier 分级 | `format.rs` 312 | `weight/mod.rs`：闭集 `REGISTRY`、`Tier{Native, ImportReady, Reserved}`、`probe` 魔数优先 + 扩展名兜底 | **已落地** |

**本轮门禁基线**：`cargo check` / `clippy` 0 告警、`fmt --check` 干净；`cargo test --workspace --all-targets` 334 passed（llm）/ 56 passed（testkit，15 ignored）/ 19 passed（xtask），0 failed；`cargo run -p xtask` 十阶段全过。能力在新仓既有基座上收敛实现，未照搬旧仓文件结构。

### 8.6 本轮取舍（显式记录，非缺陷漏记）

- **端序**：GGUF 读取按版本字段双端推断（LE / BE），写出固定小端；BE 档案标量载荷仍按主机字节落视图。
- **未知码位**：未注册 GGML 码位显式 `Format` 拒绝，不挂「未知量化」标签静默落包——与旧仓「能力清单外归 Unsupported」口径一致，错误分类不同。
- **数组 KV**：纯字符串数组以逗号拼接进自由形式 metadata；嵌套 / 非字符串数组不入包，避免元数据类型膨胀。
- **K-quant 打包**：Q2_K / Q3_K / Q5_K / Q8_K 已按 ggml ref 移植分组尺度 / 零点搜索打包（Q8_K 同时写 `bsums` i16[16]），打包→解包往返有容差回归；量化块配对点积内核仍留独立量化项。
- **写出精度边界**：torch 写出限于 10 类 storage 映射精度（F32/F16/BF16/F64/I64/I32/I16/I8/U8/Bool）；numpy 写出限于标量整数 / 浮点 / 布尔族；量化块、FP8 不出这两类容器。
- **ZIP64 范围**：宽字段回退覆盖 EOCD 记录 / 定位器与条目 extra 四槽（原长 / 压缩长 / 本地偏移 / 起始盘号）；EOCD 与条目盘号非 0 显式拒绝多卷归档；条目数与尺寸收窄到 `usize`；deflate 压缩条目仍 `unsupported`（无 flate2 依赖）。

## 9. crate 名统一与 MUSA 真机回归（2026-12-01）

### 9.1 命名收口

- 工作区三成员包名 / lib 名 / bin 名统一为 `llm`（`Cargo.toml` `[package] name`、`[lib] name`、`[[bin]] name` 一致）；xtask / testkit 路径依赖键同步为 `llm = { path = ".." }`。
- 源码 crate 路径引用 `llm2::` 全部清零为 `llm::`；运行期标识字面量（arch 元数据、编译缓存目录 `llm-native`、application name、CLI 产品名 / usage、testkit 临时目录前缀）与环境变量前缀 `LLM2_*` 一并归一为 `LLM_*`；文档 / 注释称呼同步。`Cargo.lock` 解析为 `name = "llm"`。

### 9.2 门禁实测（双端全绿）

| 端 | 命令 | 实测 |
| --- | --- | --- |
| 本机 | `cargo run -p xtask`（十阶段） | 562 passed / 8 skipped / 0 failed；check / clippy / fmt 0 error / 0 warning；orphans 解析为 `llm`，machete 无未用依赖 |
| 远端 MUSA（MTT S4000，SDK 5.2） | `cargo test --features musa --lib` | 441 passed / 0 failed / 6 ignored；`musa_matmul_matches_reference` 真机对拍 ok（非跳过） |
| 远端 MUSA | `cargo test --features musa --bin llm` | 12 passed / 0 failed |

### 9.3 性能 / 架构扫描结论（本轮不新增预埋）

- **复用度核对**：`libload` 通用装载器（opencl/rocm/vulkan/sycl）与 `native` 通用桥引擎（metal/sycl/cuda/musa）已把「读档案 → 平台匹配 → dlopen → 统一 C ABI」只写一次；各后端 mod 仅保留枚举 / 句柄 / 装配与测试，无专属加载码重复。
- **剩余性能主因**：端到端开销仍来自每轮 H2D 上传；设备常驻（权重 / 激活免重复上行）属 Storage / 接线层 P2，抽象见 #125 ADR；计算 / 拷贝异步重叠可在 pinned 路径再评估，当前 sync 与 pinned async 带宽持平，不预埋孤立入口。
- **冻结适配点**：桥内 bf16 `llm_bgemm` 接线随 #121；cuBLASLt / muBLASLt epilogue 融合、非对齐小尺寸布局待确有需求再评估。
- **可选 P1（纯搬迁不改行为，未在本轮动工）**：`src/device/driver.rs` 单文件 2879 行内联 8 个后端 mod，可按既有 `src/device/*.rs` 约定拆为子模块文件；可见性经 `super::*` 共享，拆分需双端门禁回归背书，收益为可读性、不改善当前性能。
- **本轮复核保留边界**：exact 重复多为 `len/is_empty/key/device` 等三行单行委托，跨不同类型，Rust 无继承不自然收敛；near 重复为 `Linear/Embedding` 尺寸访问器与 `weight()` 取出器（模型装配 P2 契约桩，无生产引用）；`reference.rs` f32/f64 二态分发各 `*_typed` 助手签名 / 返回不同，按 F29 不泛型合并；host 内 `broadcast_align/numel` 为 feature 门控预留端口与内部助手，非死码。

## 10. std 二轮减量复核双端回归（2026-12-01，对应 F37）

### 10.1 门禁实测（双端全绿）

| 端 | 命令 | 实测 |
| --- | --- | --- |
| 本机 | `cargo run -p xtask`（十阶段） | 573 passed / 8 skipped / 0 failed；check / clippy / fmt 0 error / 0 warning；orphans 无、machete 无未用依赖；exact 重复行 1792（总 17397 行） |
| 远端 MUSA（MTT S4000，SDK 5.2） | `cargo test --features musa --lib` | 452 passed / 0 failed / 6 ignored；`musa_matmul_matches_reference` 真机对拍 ok（非跳过） |
| 远端 MUSA | `cargo test --features musa --bin llm` | 12 passed / 0 failed |

### 10.2 八维复评结论

质量 9.8 / 命名规范 10 / 架构 9.8 / 可维护性 9.8 / 可扩展性 9.8 / 可测试性 9.8 / 性能 9.2 / 综合 9.8（评分口径与证据见 §3 F37）。本轮零行为变更，净减 5 行（std 4003 → 3998），未删任何测试覆盖；剩余满分差距为刻意保留的格式双份、跨类型委托与骨架期契约桩。

## 11. nn 基座评审双端回归（2026-12-01，对应 F38）

### 11.1 门禁实测（双端全绿）

| 端 | 命令 | 实测 |
| --- | --- | --- |
| 本机 | `cargo run -p xtask`（十阶段） | lib 448 / bin 12 / testkit 93 / xtask 19，0 failed；check / clippy / fmt 0 error / 0 warning；orphans 无、machete 无未用依赖；nn 10 条 `rstest!` 全绿；exact 重复行 1767（总 17373 行） |
| 远端 MUSA（MTT S4000，SDK 5.2） | `cargo test --features musa --lib` | 451 passed / 0 failed / 6 ignored；`musa_matmul_matches_reference` 真机对拍 ok（非跳过） |
| 远端 MUSA | `cargo test --features musa --bin llm` | 12 passed / 0 failed |

### 11.2 八维复评结论

质量 9.5 / 命名规范 10 / 架构 9.5 / 可维护性 9.5 / 可扩展性 9.5 / 可测试性 9.0 / 性能 9.0 / 综合 9.4（评分口径与证据见 §3 F38）。本轮零行为变更，nn `.rs` 净减 12 行（1175 → 1163），均为测试桩复用既有叶子 blanket，未删任何生产覆盖；容器 `name()` 委托上提因 Rust 双重 impl 冲突否决回退。剩余满分差距集中在后端单态装配、buffer 持久态、strict/partial 加载与 property 测试（P2 冻结边界）。

## 12. dtype 基座评审双端回归（2026-12-01，对应 F39）

### 12.1 门禁实测（双端全绿）

| 端 | 命令 | 实测 |
| --- | --- | --- |
| 本机 | `cargo run -p xtask`（十阶段） | lib 450 / bin 12 / xtask 19，合计 574 passed / 8 skipped / 0 failed；check / clippy / fmt 0 error / 0 warning；orphans 无、machete 无未用依赖；dtype 21 条 `rstest!` 全绿；dtype `.rs` 2041 → 1993（净 −48） |
| 远端 MUSA（MTT S4000，SDK 5.2） | `cargo test --features musa --lib` | 453 passed / 0 failed / 6 ignored；`musa_matmul_matches_reference` 真机对拍 ok（非跳过） |
| 远端 MUSA | `cargo test --features musa --bin llm` | 12 passed / 0 failed |

### 12.2 八维复评结论

质量 9.8 / 命名规范 10 / 架构 9.8 / 可维护性 9.8 / 可扩展性 9.5 / 可测试性 9.5 / 性能 9.2 / 综合 9.7（评分口径与证据见 §3 F39）。本轮零行为变更，名表经 `name_enum!` 单表生成、位宽由字节宽派生，`dtype.rs` 净减 48 行（285 → 237），未删任何测试覆盖；`f32_to_bf16` / FP8 窄化编码保留为接线 P2 前置件。剩余满分差距为枚举遍历无 derive、窄化编码打包路径未接与跨后端精度对拍不足（P2 冻结边界）。

## 13. weight 基座评审双端回归（2026-12-01，对应 F40）

### 13.1 门禁实测（双端全绿）

| 端 | 命令 | 实测 |
| --- | --- | --- |
| 本机 | `cargo run -p xtask`（十阶段） | lib 457 / bin 12 / xtask 19，合计 581 passed / 8 skipped / 0 failed；check / clippy / fmt 0 error / 0 warning；orphans 无、machete 无未用依赖；weight 各模块 `rstest!` 全绿；weight `.rs` 2064 → 2055（净 −9） |
| 远端 MUSA（MTT S4000，SDK 5.2） | `cargo test --features musa --lib` | 460 passed / 0 failed / 6 ignored；`musa_matmul_matches_reference` 真机对拍 ok（非跳过） |
| 远端 MUSA | `cargo test --features musa --bin llm` | 12 passed / 0 failed |

### 13.2 八维复评结论

质量 9.8 / 命名规范 10 / 架构 9.8 / 可维护性 9.8 / 可扩展性 9.5 / 可测试性 9.5 / 性能 9.2 / 综合 9.7（评分口径与证据见 §3 F40）。本轮零行为变更，`empty_like` 收敛三处空袋样板、条目复用 `Clone`，并消除 `merge_shards` 一处生产裸 expect，`weight.rs` 净减 9 行（2064 → 2055），未删任何测试覆盖；读端契约 / 分片清单 / 过滤改名 / 差分补丁 / Merkle 证明 / 体积度量保留为接线 P2 公共 API 边界。剩余满分差距为闭集查表不变量断言、未接后端 trait 与 P2 桩缺端到端装配测试（P2 冻结边界）。

