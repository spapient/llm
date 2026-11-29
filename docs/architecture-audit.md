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
| `cargo test --workspace --all-targets` | 222 passed（llm2 163 + testkit 52 + xtask 7）+ 10 ignored（6 bench + 4 iai）/ 0 failed |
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
```

### 2.2 已核对的生产边（无回边）

- `tensor` 生产依赖仅 `device/dtype/std/scalar/shape/storage`；`pipeline/prof/train` 引用均在 `cfg(test)` 桩后端内。
- `device::framework` 生产依赖仅 `device::registry/device/dtype/std`；`config` 引用在测试块内。
- `train → pipeline::context`、`train → pipeline::dispatch::KernelRegistry`：train 位于 pipeline 上层，向下依赖允许。
- `testkit → llm2`、`xtask → llm2 + testkit`：单向，主 crate 不反向依赖工具层。

## 3.  Findings 与处置

### P0 — 本轮已修复

#### F1 通信契约误挂训练子系统，造成下层 → 上层反向依赖

- **现象**：`Communicator` / `CommunicatorOf` / `ReduceOp` 原定义在 `src/train/comm.rs`；`pipeline::pipeline::DevicePipeline::forward` 为流水并行传入 `Option<&dyn Communicator>`，使 pipeline（下层）反向依赖 train（上层），形成 sibling 模块环。
- **判定**：集合通信是并行基础设施契约，服务数据 / 张量 / 流水三种并行，不专属训练；与 `autodiff / optimizer / checkpoint` 不是同一变化轴。
- **处置**：契约下沉为中立模块 `src/comm.rs`；`lib.rs` 声明并在 prelude 导出 `Communicator / CommunicatorOf / ReduceOp`；`train/mod.rs` 移除 comm 模块与再导出；`pipeline.rs`、`tensor.rs` 测试桩改指 `crate::comm`。README §1 分层表与 §5 模块清单同步。
- **验证**：pipeline 生产路径不再 `use crate::train`；门禁全绿；孤儿扫描 llm2 / testkit 均 No orphans。

### P1 — 候选改进（边界清晰，建议后续纯搬迁）

#### F2 `graph` 向上依赖 `pipeline` 的执行句柄契约

- **位置**：`src/graph.rs:10-11` 生产导入 `pipeline::context::Context`、`pipeline::dispatch::Kernel`；`Executable` 持 `Vec<Arc<dyn Kernel>>`，`VMExecutor` 持 `Context`。
- **问题**：图 IR 位于 pipeline 下层，却引用上层的上下文与内核句柄类型；按分层原则这些应是中立执行契约。
- **建议**：把 `Kernel` 句柄抽象与执行上下文接口抽到中立契约层（`prof` 或新增 `exec`），`graph` / `pipeline` 都依赖契约；`Context` 的具体装配（适配、流队列、缓存池）仍留 pipeline。骨架期执行接线本就属 P2，抽取可在接真实后端前完成，避免届时双向依赖固化。

#### F3 两套通信 trait 方法表重复，泛型参数未进签名

- **位置**：`src/comm.rs` `Communicator` 与 `CommunicatorOf<E: Numeric>` 各列同一组 7 个方法（all_reduce / all_gather / reduce_scatter / broadcast / send / recv / barrier）。
- **问题**：`CommunicatorOf` 的 `E: Numeric` 边界未出现在任何方法签名上（入参仍是 `TensorView`），两套签名靠人工保持同步；新增通信方法需改两处。
- **建议**：二选一——(a) 泛型 trait 携带 `E`-typed 缓冲（参数/返回用泛型视图），让边界单态化有实际收益；(b) 保留擦除 `Communicator`，由泛型适配器在装配桥做视图转换，删除重复的 `CommunicatorOf` 方法表。当前 README §4.1 双层表把 `CommunicatorOf` 列为泛型核心层，改动前先确认设计取向。

#### F4 大文件职责聚合偏厚（可选拆分，不改行为）

| 文件 | 行数 | 混合职责 | 建议子模块 |
| --- | --- | --- | --- |
| `src/pipeline/reference.rs` | 797 | `HostScalar` 编解码 + `Slice` 视图/索引 + 6 个 oracle 内核 + `ReferenceKernel/HostKernel` 适配桥 | `reference/host_scalar`（编解码+视图）、`reference/kernels`（oracle 数学）、`reference/bridge`（注册表装配） |
| `src/pipeline/dispatch.rs` | 769 | `Operator/Kernel/KernelRegistry` 契约 trait + `Dispatcher` 结构 + 候选解析/资格过滤/redispatch | `dispatch/contract.rs`（trait 与 `OpKey`）、`dispatch/registry.rs`（`Dispatcher` 装配与选核顺延） |

- 拆分准则：只搬代码、不合并语义；模块名沿现有蛇形约定；先补/保持现有 rstest 真值表不变。

### P2 — 既有占位（README §7 已登记，本轮不启动）

真实后端句柄 / FFI / 内核注册；设备侧与 BLAS / 厂商加速内核；量化身份轴枚举登记；MXFP4/NVFP4 微缩放；JSON/二进制编解码、mmap、校验和；优化器逐元素张量更新变体；采样器数值实现与分词器词表；分布式通信后端；i18n 环境语言解析与字典缓存；xtask 阶段表改读自有 TOML 注册表。

## 4. 正向结论（保持不变）

- **单一事实源**：封闭单元枚举的 `as_str` / `from_name` 由 `std::name::name_enum!` 同表生成，新增变体不会漏同步；算子/设备档案走键白名单与 schema 版本锚定。
- **泛型核心 + 擦除 facade 双层**：`KernelOp<B,E>` / `Forward<B,E>` / `CommunicatorOf<E>` / `ParameterOptimizer<E>` 在装配边界单态化；dyn 注册表侧用擦除 `TensorView`，vtable 不分派泛型方法，边界清晰。
- **配置化三层合并**：内置默认 → 档案覆盖 → 运行时覆写；资格判定收敛为 `KernelEligibility` 结构化谓词，选核先资格过滤、再策略档位、最后 autotune 代价；启动期对账拒绝漂移。
- **测试纪律**：唯一登记入口 `rstest!`（主 crate）+ `bench!` / `iai!`（testkit），无裸 `#[test]`；脏字节路径只返回 `Result`。
- **依赖单向**：工具层不被生产 lib 反向依赖；配置取值导航收敛在 `std::toml`，外部 `toml` crate 引用只在该模块直连。

## 5. 命名规范复核

- 模块 / 文件蛇形小写，类型 / trait 大驼峰，常量全大写，档案键 / 算子名蛇形；clippy 0 warning，无编译器命名违规。
- 未发现隐晦缩写或自描述不足的公开类型名；`OpKey / KernelPolicy / TensorSpec / BenchSpec / ToleranceSpec` 等名字与职责对齐。
- 后续新增模块沿用本报告 §2.1 层级归属，新公开类型先入 prelude 再在 README §5 登记。
