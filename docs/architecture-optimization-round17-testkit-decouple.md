# 测试工具解耦 round17：testkit ↔ llm 耦合分级与 TensorView 实现型耦合剥离（P0）

## 1. 背景与边界

- 目标：让 testkit 的测试能力高内聚、低耦合，沉淀后可供其它模块 / 后端 / 未来被测类型复用；重点点名 **TensorView** 链路。
- 依赖铁律（延续）：workspace 内 `xtask / testkit / agent` 单向依赖根包 `llm`，`llm/src` 不得反向引用成员；testkit 依赖仍仅 `llm`(path) + `toml`，本轮不引新测试 crate。
- 本轮红线：不改生产 `src/`；不改 reference 数值语义；不另写容差对账口径；不加 `#[allow]` 压告警；契约型签名（`Kernel / Dispatcher / Context / OpKind / compare`）不动。

## 2. 耦合分级（分析取证）

### 2.1 构建层：不存在反向引用

- `src/` 搜 `testkit` 仅 4 处注释提及（`src/test.rs`、`src/std/wire.rs`、`src/format/mod.rs`），无 `use testkit` / 路径依赖；
- `testkit/Cargo.toml` 依赖仅 `llm = { path = ".." }` + `toml`；依赖方向单向 `testkit → llm`。

### 2.2 契约型耦合（保留，不可剥离）

这些是被测 llm 公共 API 的签名形状，harness 只能照接，剥离等于重写被测接口：

- `Kernel::forward(&ctx, &[TensorView]) -> Vec<TensorView>`；
- `Dispatcher::select(..., &[TensorView])`、`adjoint.apply(&[TensorView], &[TensorView])`；
- 对账本体 `llm::reference::compare / allclose`，签名即 `&TensorView`，容差口径在 llm 侧；
- `thread.rs` 的 `assert_send_sync::<TensorView / Storage>()` 编译期钉死，保留。

### 2.3 实现型耦合（本轮 P0 剥离）

| 编号 | 问题 | 证据（改动前） | 性质 |
| --- | --- | --- | --- |
| C1 | 元素解码自绑 f32 4 字节小端，绕开公开精度访问器 | `unit.rs read_f32` 手工 `f32::from_le_bytes`；`verify.rs` BiasKernel 桩手工切 4B 解码 | 布局假设抄进测试侧 |
| C2 | 夹具构造样板散落多处，直知内部装配 | 5 处 `Storage::from_host_f32(...) + TensorView::contiguous(storage, Shape::new(...))` | 装配细节重复 |
| C3 | 通用纯数值原语与 llm 类型混在同文件 | `relative_error / sample_indices / 中心差分` 与视图接线代码未分层 | P1 处理 |
| C4 | 适配面未收敛，改一处装配要多文件同步 | 构造 / 读取分散在 unit / verify / cases / e2e / grad / roundtrip | P1 处理 |

> llm 已公开精度解码入口 `DType::decode_host_f64(bytes, index)`（`src/dtype/dtype.rs:136`），内部处理位宽 / 越界 / 小端；testkit 此前自行抄了一份 f32 布局假设。

## 3. P0 落地项（本轮）

### 3.1 读取走公开解码入口，删除手工小端解码

- `unit.rs::read_f32`：改为逐元素 `view.dtype().decode_host_f64(bytes, i)? as f32`；不再假设 f32 4 字节、不再做 `numel*4` 长度判断；越界 / 不支持精度由公开解码入口报错。签名 `Result<Vec<f32>>` 保持不变，`grad / roundtrip` 调用方零改动。
- `verify.rs` BiasKernel 桩：读侧改走 `decode_host_f64`；写侧改 `Storage::from_host_f32`，删除手编 `to_le_bytes` 字节缓冲。

### 3.2 构造样板收敛到 unit 单点

- `unit.rs` 拆出两个入口：
  - `f32_view_on(device, dims, elems) -> Result<TensorView>`：指定设备装配，持有唯一的 `from_host_f32 + contiguous` 装配细节；
  - `f32_view(dims, elems) -> TensorView`：CPU 档，委托上一入口并 `expect`。
- `cases.rs`、`e2e.rs`、`verify.rs` 的局部构造副本 / 手编字节装配全部改为调用上述入口；`Storage / Shape` 相关未用导入随之清理。
- 收敛结果：`Storage::from_host_f32` 与 `TensorView::contiguous` 构造在 testkit 内仅存于 `unit.rs`；`from_le_bytes / to_le_bytes` 手工编解码在 testkit 清零。

### 3.3 改动文件

| 文件 | 改动 |
| --- | --- |
| `testkit/src/unit.rs` | 读取走 `decode_host_f64`；新增 `f32_view_on`，`f32_view` 委托 |
| `testkit/src/cases.rs` | 采样夹具改 `f32_view`，删局部 `Storage` 装配 |
| `testkit/src/e2e.rs` | 两处指定设备装配改 `f32_view_on`，删 `Storage / Shape` 导入 |
| `testkit/src/verify.rs` | 删局部 `f32_view` 副本；桩读写走公开解码 / `from_host_f32`，输出装配改 `f32_view_on` |

## 4. 闸门证据（本轮末实测）

| 闸门 | 结果 | 取证命令 |
| --- | --- | --- |
| 全 workspace 单测 | 18 + 495 + 23 + **120** + 34 = 690 passed / 0 failed / 8 ignored（与 round16 基线持平） | `cargo test --workspace` |
| testkit 单测 | 120 passed / 0 failed / 2 ignored | `cargo test -p testkit` |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） | `cargo clippy --workspace --all-targets` |
| fmt | 干净，无 diff | `cargo fmt --all --check` |
| 构造单点 | `from_host_f32 / contiguous` 仅 `unit.rs`；手工小端编解码清零 | `grep -rn "from_le_bytes\|to_le_bytes\|from_host_f32\|contiguous(" testkit/src` |
| 依赖面 | 未变：`llm + toml`，零新测试 crate | `testkit/Cargo.toml` |
| 生产 `src/` | 本轮零改动 | `git diff --stat src` |

## 5. 剩余路线（P1 / P2，未开工）

### 5.1 P1：分层 + 端口抽象

- 新增 `probe.rs`：定义零 llm 依赖的只读端口 `TensorProbe { dims(); numel(); read_scalars() -> Result<Vec<f64>> }`；`LlmView<'a>(&'a TensorView)` 适配壳在同一文件内实现端口，把对 `TensorView / Storage / host_bytes` 的触达集中到一处适配层。
- 纯算法层（`relative_error`、`sample_indices`、中心差分、二项区间、快照 diff、存活裁决、分位 / bootstrap）留在零 llm 引用层；接线代码退到适配层。
- gradcheck / 对拍的「分量对账」段泛型到 `TensorProbe`；契约 forward 段仍签 `TensorView`。

### 5.2 P2：复用边界收口

- 梳理纯层对外导出边界，形成可供 xtask / agent / 未来后端 harness 复用的独立测试原语面。
- 评估端口是否下沉为 llm 公共测试 trait；受单向依赖铁律约束，若下沉只能放 llm 公共测试面，不得让 llm 反向依赖 testkit。

## 6. 复评（10 分制，本轮解耦增量）

| 维度 | 分 | 依据 |
| --- | --- | --- |
| 架构契合 | 9.0 → 9.2 | 构造 / 读取适配收敛到 unit 单点，llm 布局假设不再散落测试侧；端口分层待 P1 |
| 低耦合 | 8.0 → 8.6 | 元素读取改走公开 dtype 解码，测试侧不再复制字节序 / 位宽假设；契约型耦合按边界保留 |
| 精简度 | 8.5 → 8.7 | 删局部夹具副本与手编缓冲，装配入口两个；未增新依赖 |
| 可复用性 | 7.5 → 8.0 | 读取 / 构造口径单点化，换夹具类型时改动面收窄；纯算法泛型化待 P1 |
| 可回归性 | 8.0 | 690 基线持平，clippy / fmt 干净，行为零变化 |
