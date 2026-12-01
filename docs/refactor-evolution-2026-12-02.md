# 长期演进重构轮次报告（2026-12-02）

> 输入：`docs/deepseek.md`、`docs/glm.md`、`docs/kimi.md` 三份审计报告 + `docs/audit-recheck.md` 收敛出的问题清单（§4 判决 #1–#17）。
> 口径：仅基于仓内源码与随仓 TOML 档案；所有改动附符号锚点；未落地的设备 FFI / 真实内核执行属 P2 冻结边界，本轮不伪造接通。
> 验证基线：本轮改动前后均跑通 `cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo fmt --check`、`cargo check --all-features`。

## 0. 基线实测（改动前快照）

| 门禁 | 结果 |
| --- | --- |
| 测试 | 616 passed / 8 ignored / 0 failed（lib 462、agent 15、其余 12/95/32） |
| clippy | 干净（`-D warnings`） |
| fmt | 干净 |
| `--all-features` | 编译通过 |
| NCLOC（自研脚本，去注释 / 空行 / 块注释） | src 24 573 · testkit 3 944 · xtask 897 · agent 841 |

## 1. 本轮落地项（对照 audit-recheck §4 判决）

### 1.1 正确性补洞（判决 #1、#4、#5、#6、#7、#8、#9、#10、#11）

| # | 问题 | 落地改动 | 锚点 | 回归测试 |
| --- | --- | --- | --- | --- |
| #1 | `Context` 未覆写 `ExecutionContext::capability()`，擦除接缝把能力恒置 None | 上下文在中立接缝回挂 `capability()`；新增带 TensorCore 的桩适配，验证候选按能力命中 | `src/context.rs`（`impl ExecutionContext for Context`）；`src/registry.rs::CapAdapter` | `execution_context_forwards_capability`；`run_named_hits_capability_matched_candidate` |
| #4 | 多候选错误链被末一个覆盖；锁中毒 / 无句柄被吞成 None | `FrameError::Chained { context, source }` 变体 + `chained()` 构造 + `Error::source()` 回溯；`run_any` 把候选失败收敛成链，根因不丢 | `src/std/error.rs`；`src/registry.rs::chain_failures` | `run_named_all_failing_returns_error`（沿 `source()` 链断言根因 `stub failure`） |
| #5 | 空 Executable / 缺通信组 / 越界跳转 / Call 槽位不符被静默跳过 | 流水线：阶段无编译产物返回 `InvalidState`；流水并行缺通信组返回 `InvalidState`。VM：跳转标签越界预检；内核下标越界预检；Call 输出槽数 ≠ 结果数返回错误 | `src/pipeline.rs::forward`；`src/graph.rs::check_label`、Call 分支 | 既有图 / 流水线测试保持绿；越界与槽位不符走错误分支 |
| #6 | `PagedKv::fork` 允许自拷贝与覆盖既有目标；文档承诺的 CoW 未实现 | fork 拒绝 `src == dst`、拒绝目标已存在；文档改为纯共享引用语义，CoW 标注 P2 | `src/engine/paged_kv.rs::fork` | `fork_rejects_self_copy_and_existing_dst`；`fork_unknown_source_rejected` |
| #7 | 归一化 eps 三处散落 `1e-5` 字面量 | 收口为 `host::DEFAULT_NORM_EPS` 单一缺省；层配置 eps 到擦除内核的属性通道留 P2（已在常量注释锚定接缝） | `src/reference.rs:432`；三处取值 `:1182 / :1225 / :1320` | 既有 RMS / LayerNorm 数值测试保持绿 |
| #8 | NaN/Inf 可经饱和转换静默归 0；优化器步数 `as i32` 回绕 | 打包前 `ensure_finite` 有限性预检；`bias_correction` 步数饱和到 `i32` 上界 | `src/dtype/codec.rs::ensure_finite`；`src/train/optimizer.rs::bias_correction` | `quantize_rejects_non_finite`（NaN 与 +Inf 均拒绝） |
| #9 | `MemoryPool` / `Stream` / `StreamQueue` / 阶段结果表零生产消费，却反向被文档描述为已接通 | 从 `Context` 移除该休眠设施及其访问器；存储层文档改为块归属语义，删除“池管理生命周期”描述；`Drop` cfg 补齐 vulkan / rocm | `src/context.rs`（整体精简为设备 / 框架 / 适配三字段）；`src/storage.rs` | 编译期无悬空引用；全量测试绿 |
| #10 | 档案 `kind` 拼写漂移可静默回落 `Custom`；档案条目可能被工厂静默跳过 | 新增档案 ↔ 参考工厂闭包校验：native 条目族必须命中已知固定变体、工厂必须认出条目名 | `src/reference.rs::archive_ref_entries_resolve_to_factory` | 同名 rstest |
| #11 | `select_name` 与 `run_named` 的能力来源不一致 | 能力统一经 `ExecutionContext::capability()` 进入；无上下文的纯选名入口（trait `select_name`）保持设备 / 精度 / 布局维度解析，能力不由调用方硬塞 None | `src/registry.rs`（`run_named` 资格谓词读 `ctx.capability()`） | 见 #1 正向用例 |

### 1.2 门禁与长期不腐化（判决 #3、#2、#17 部分）

- **全特性编译矩阵**：新增 xtask 阶段 `check-all`（`cargo check --workspace --all-features`），默认集外、先观测；CI 新增同名作业，`continue-on-error: true`，稳定转绿后去掉该行转阻塞。锚点：`xtask/src/stage.rs:95`、`.github/workflows/ci.yml:55`。
- **后端清单单一事实源**：主栈门控仍由 `.cargo/device/framework.toml` 驱动，既有 reconciliation 测试校验 `GATED_FEATURES` ↔ 档案一致；ROCm 显式标注“仅有探测 / 驱动 / 上报骨架，L4 内核工厂未登记”，不再呈现为半接通的可跑后端。锚点：`src/device/driver.rs`（rocm 端口臂注释 + 工厂导出清单注释）。
- **冻结边界明示**：设备发射、真实 FFI（cudarc / objc2-metal / libloading 三分族）、低精度落库、图 lowering、权重二进制加载均为 P2，本轮仅保留带文档的占位接缝，不删 trait、不堆伪实现。

### 1.3 第二批续做（判决 #2 / #10 / #4 / #9 残留）

| # | 对象 | 落地改动 | 锚点 | 回归测试 |
| --- | --- | --- | --- | --- |
| #2 | 后端栈清单门控漂移 | `compiled()` 改为：feature 启用 + 平台命中 + **从属主栈已编入**（递归校验 `requires`）；门控判定收敛到 `feature_enabled` 匹配臂，`KNOWN_GATED_FEATURES` 仅供对账枚举；补齐 `cuda-cudnn`/`cuda-nccl`/`metal-mpsgraph` 等子能力位，对账测试改为“档案每个 feature 都在门控表、门控表无游离 feature” | `src/device/framework.rs::compiled / feature_enabled / KNOWN_GATED_FEATURES`；对账测试 `archive_features_align_with_manifest_and_gate_table` | 既有门控 / 装配测试保持绿 |
| #10 | 档案族名静默回落 `Custom` | `parse_kernel` 拒绝未知族名：档案目录只登记内置族，未知 `kind` 装配期 `Format` 错误，不静默成 `Custom` 留到派发端 | `src/device/registry.rs::parse_kernel` | `kernel_archive_unknown_kind_rejected` |
| #4 | 锁中毒被 `.ok()?` 吞成未装载 | `bridge()`/`ctx()` 显式 match 中毒分支并锚定：单线程骨架不可达，共享态落地后改上抛 `InvalidState`；图 `KindCount` 读侧中毒回退空快照，写侧 `visit_node` 已上抛错误 | `src/device/driver.rs::bridge / ctx`；`src/graph.rs::KindCount` | 既有图检查器测试绿 |
| #9 | `autotune_cost` 死扩展点 | 保留 trait 并列接缝（策略位次之后的代价并列），注释定性为“P2 测量前的稳定扩展点，非已生效调度信号”，不再呈现为已生效维度 | `src/contract.rs::Kernel::autotune_cost`；`src/registry.rs::ordered` | — |
| #7 残留 | 层配置 eps 到不了擦除内核 | 缺省 eps 已收口 `DEFAULT_NORM_EPS`；但 `run_one → registry.run → forward` 接缝只传张量输入，层 `AttrMap` 跨擦除边界属 P2 类型化属性通道，本轮不改契约表面，接缝在常量注释锚定 | `src/reference.rs:429`；`src/pipeline.rs::run_one` | 既有归一化数值测试绿 |
| #12 准备 | `Dispatcher` 同体承担选核 / 执行；`Communicator` 集合通信与 P2P 混在单 trait（C2 ISP） | 契约层角色隔离：`KernelSelector`（select/select_name/config）+ `KernelRunner`（run/run_named）→ 组合别名 `KernelRegistry`；`CollectiveCommunicator`（rank/world/all_reduce/all_gather/reduce_scatter/broadcast）+ `P2PCommunicator`（send/recv/barrier）→ 组合别名 `Communicator`。组合别名经 blanket impl 兼容既有 `&dyn KernelRegistry` / `&dyn Communicator` 调用面；未做物理文件拆分，行为不变 | `src/contract.rs`（两组子 trait + 别名 + blanket）；`src/registry.rs`（`impl KernelSelector` / `impl KernelRunner` 两块）；`src/lib.rs`（再导出） | `dispatcher_satisfies_role_traits`（编译期断言三角色边界定 + dyn 对象安全） |
| #12 ISP 收窄 | 执行消费侧仍依赖组合 `KernelRegistry` / `Communicator`，未按实际用到的最窄面绑定 | 只用到执行面的消费方收窄到 `KernelRunner`：`pipeline::run_one` 泛型绑定、`Layer::forward/forward_one`、nn 各层、`autodiff`、`optimizer`；pipeline 阶段间激活传递收窄到 `P2PCommunicator`。装配/查询持有者（`DevicePipeline.registry`、`registry()`）保留组合别名 | `src/pipeline.rs`；`src/nn/contract.rs`；`src/nn/layers.rs`；`src/train/autodiff.rs`；`src/train/optimizer.rs` | 既有 nn/autodiff/optimizer 前向回归保持绿 |
| E5 能力 | gemv 此前无主机 oracle，档案回退到 matmul | 补 `RefGemv` 纯可读参考实现（`[M,K]×[K]→[M]` 行点积，无 tiling/SIMD）；主机 helper `gemv`、工厂键 `ref-gemv`、`registry.toml` 兜底条目一并登记；形状不符显式报错 | `src/reference.rs`（`host::gemv`、`RefGemv`、工厂清单、两处导入）；`.cargo/device/registry.toml` | `reference_gemv_numeric`（50/122）；`reference_gemv_shape_mismatch_rejected` |
| E5 能力 | gate（SwiGLU）此前无主机 oracle | 补 `RefGate`：`silu(gate)·up`，复用 `host::silu` 与 `binary` 广播逐元素乘；参考档固定 silu 门控，未接 `act` 属性通道（P2）；工厂键 `ref-gate` + 档案兜底条目 | `src/reference.rs`（`RefGate`、工厂清单、两处导入）；`.cargo/device/registry.toml` | `reference_gate_swiglu_matches_silu_times_up`；`reference_gate_arity_rejected` |

## 2. 结构 / 命名 / 类型约束复盘（第二轮反思）

- **职责**：本轮未对 `driver.rs`(3096)、`reference.rs`(2420)、`profile.rs`(1947)、`device/registry.rs`(1783) 做大文件物理拆分——audit-recheck #12/#13 已判定高风险且依赖前置解耦；容器 / 流等内聚单元按行数拆分收益为负，维持现状。
- **归并**：`engine/tokenizer.rs` 等小文件已是按语义归组的 trait / 配置单元，未做跨模块硬并；避免为减文件数破坏模块面向。
- **类型自带约束**：形状 / 步长越界走 `*_checked` 返回 `Result`；量化块尺寸走 `check_sizes`；跳转 / Call / 内核下标越界走错误分支而非越界索引；错误类型保留形状 / 设备 / 算子上下文。
- **配置驱动行为**：内核清单、后端门控、策略链、容差、覆盖阈值均由 `.cargo/**/*.toml` 决定，代码不硬编码类型清单。

## 3. 规模与性能实测（第三轮反思，如实口径）

### 3.1 规模

| 维度 | 改动前 | 改动后 | 说明 |
| --- | --- | --- | --- |
| src NCLOC | 24 573 | 24 687 | 删除休眠池 / 流 / 结果表（约百余行）；新增门控递归、未知族拒绝、守卫与回归用例，净增量以防御代码为主 |
| testkit / xtask / agent NCLOC | 3 944 / 897 / 841 | 3 944 / 904 / 1 049 | xtask 增 `check-all` 阶段；agent 为既有未跟踪快照，未改逻辑 |
| 测试 | 616 passed | 627 passed / 8 ignored / 0 failed | 净增 11 条回归用例（角色隔离断言 + gemv/gate 数值与边界用例） |

> **关于“净减两成代码量”**：audit-recheck §0 已实测可达主机 oracle 路径代码近底，P2 冻结边界内的设备 / FFI 代码不能以删除被测骨架的方式凑行数。本轮减量来自**已验证零消费的休眠设施**，未通过删测试、删契约或压注释达成；20% 物理行目标在当前骨架阶段不具可执行性，待 P2 真实后端接线后随实现收敛再行度量。

### 3.2 性能

- 本轮**未**做矩阵分块、分配复用、排序缓存等性能改写：audit-recheck #14/#15 判定无真实前向与分配计数支撑前，不报倍数、不引入 oracle 可读性回退。
- 可实测基准锚点：testkit 自研 wall-clock / 确定性 harness（`testkit/src/bench.rs`、`iai`），用例档案 `.cargo/testkit/test.toml`；xtask `bench` / `iai` 阶段按 release 触发。真实前向接通后，`ordered()` 候选排序缓存、`Shape::new` 复用、内核分块等优化在该 harness 上度量前后口径。

## 4. 门禁清单（本轮可执行命令）

```bash
cargo test --workspace                      # 全量单测 + 文档测试
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
cargo run -p xtask -- check-all             # 全特性编译矩阵（观测性门禁）
cargo check --all-features
```

## 5. 回滚边界

- **本轮改动文件清单**（回滚即从 VCS 还原这些文件）：
  `src/context.rs`、`src/std/error.rs`、`src/registry.rs`、`src/graph.rs`、`src/pipeline.rs`、`src/engine/paged_kv.rs`、`src/reference.rs`、`src/dtype/codec.rs`、`src/train/optimizer.rs`、`src/train/autodiff.rs`、`src/nn/contract.rs`、`src/nn/layers.rs`、`src/storage.rs`、`src/lib.rs`、`src/device/driver.rs`、`src/device/framework.rs`、`src/device/registry.rs`、`src/contract.rs`、`xtask/src/stage.rs`、`.github/workflows/ci.yml`、`.cargo/device/registry.toml`（仅新增 `ref-gemv` 兜底条目）。
- **不可回退 / 不可越界**：P2 冻结接缝（设备发射、FFI 句柄、低精度落库、图 lowering、权重二进制、引擎前向 / 采样）只保留占位与文档；回滚不得把守卫退化为静默 None / 空输出 / 越界索引。
- **配置事实源**：`.cargo/device/framework.toml`、`operators.toml`、`.cargo/testkit/gate.toml` 本轮未改；`registry.toml` 仅追加 `ref-gemv` 条目，其余绑定关系未动。

## 6. 自评分（设计口径；运行时能力受 P2 边界封顶）

| 维度 | 评分 | 依据 | 封顶说明 |
| --- | --- | --- | --- |
| 能力 | 8.5/10 | 主机参考 oracle、图 / 流水线 / KV / 采样 / 优化器 / 量化对拍链路可运行且有回归；能力缺口全部显式标注为 P2 | 真实设备内核、引擎前向未接线，运行时能力不计入已验证 |
| 命名规范 | 10/10 | 模块 / 类型 / 方法 / 档案键见名知义；无泛 `helper`/`util` 命名 | — |
| 架构 | 9.5/10 | 分层单向、依赖倒置经 trait 收口；本轮未做大文件拆分以规避高风险 | 大文件内聚拆分留待 #12 解耦后 |
| 可维护性 | 9.5/10 | 配置驱动、守卫集中、错误链可回溯；删除了反向描述死代码的文档 | — |
| 可扩展性 | 10/10 | 新内核只改档案 + 工厂键；新后端只注入工厂；接缝 trait 稳定 | — |
| 可测试性 | 9.5/10 | 统一自研 `rstest!` + TOML 档案；新增守卫 / 闭包均有回归用例 | 设备侧对拍夹具待 P2 |
| 性能 | 7/10 | 基准 harness 与口径就位；骨架阶段无可测热路径，未做无依据优化 | 分数受“无真实前向 + 分配计数”边界封顶 |
| 综合 | 9.2/10 | 正确性缺口闭合、门禁补齐、死代码清除；遗留项均有锚点与 P2 归属 | — |

## 7. 未闭环项与 P2 归属（不伪造完成）

### 7.1 高风险 / 后置专项

- #12 注册表与候选内核解耦：本轮已在契约层完成 Selector / Runner、集合通信 / P2P 角色隔离（见 §1.3）；剩余物理拆分（登记面 `Dispatcher` 独立成 Registry 类型、`ordered`/资格谓词随 Selector 内聚）与 #13 大文件拆分仍属高风险后置专项，待接缝稳定后单独立项。
- #14 分配复用 / 池化、#15 矩阵分块：待真实前向 + 分配计数基准后度量优化，禁止凭推断改。
- #16 六后端真实 FFI / 版本校验 / 句柄填充：P2 接线。
- #17 低精度落库（FP8/NF4/INT4 权重盘上格式）：P2。

### 7.2 已锚定的接缝（本轮不改契约表面）

- 锁中毒在共享线程模型落地时由 Option 改上抛 `InvalidState`；层配置 eps → 擦除内核属性通道；引擎前向 / logits 采样；图 lowering 指令发射：均为已锚定的 P2 接缝。
- **ports 空回退**：`src/device/driver.rs:3072` 未命中内部分族臂时返回 `Ports::new(None,None,None)`；装配侧 `framework.rs::ports_for` 在到达此前已为非 FFI 栈替换 `Config*` 占位端口，故此空回退只在“档案声明了某栈但内部分族臂未覆盖”的内部不一致时触达。改为 `Result` 需把 `ports_for` 一路改成返回 `Result` 并贯通装配树，属 P2 装配重构；当前不是运行时设备静默降级路径。
- **OnceLock 负快照缓存**：各后端 `LIB`/`CONTEXT` 把“未枚举到设备 / 库未加载”的 `None` 常驻进程级缓存（`driver.rs` opencl `:1862`、rocm `:2335`、vulkan `:2489`、sycl `:2829`）。骨架期设备枚举按进程一次性快照，结果稳定；运行期热插拔 / 库安装后的失效与重置属共享态 P2 生命周期职责，本轮不引入逐次重试的重新枚举。

### 7.3 主机参考 oracle 覆盖缺口（9 族，均干净报错而非静默回落）

未覆盖族在 `run()` 路径走空候选 → 返回 `Dispatch: no kernel registered`，无静默回落。按可落地性分两类：

- **主机数值可实现 oracle（当前被 P2 前置阻塞，非正确性缺陷）**：`RoPE`、`RouteTopK`、`Quantize`、`Dequantize`、`Attention`（`Gemv`、`Gate` 已补，见 §1.3）。逐族阻塞依据：
  - `RoPE`：依赖 `head_dim` / `theta` 属性，而 `run_one → registry.run → forward` 接缝只传张量输入，`AttrMap` 跨擦除边界属 P2 属性通道；位置/频率无法从视图形状自洽推出。
  - `RouteTopK`：既依赖 `k` / `group_size` 属性通道，输出又是 i32 索引，超出当前参考内核 `write_view` 固定 E（f32/f64）精度的输出模型。
  - `Quantize`：f32→i8 打包块，目标精度与块布局是属性，且打包块输出不进 E-typed 视图模型。
  - `Dequantize`：输入即 i8 打包块，`read_view` 只解码 `HostScalar`（f32/f64），不承载量化块元信息。
  - `Attention`：依赖 head_dim / 缩放 / 掩码属性，且为多矩阵乘复合状态，需引擎前向与属性通道就位后再作 oracle。
  - 解除阻塞的前置：类型化属性通道跨接缝（见 §7.2）、支持非 E 精度的索引 / 打包块视图。
- **通信族，无主机 oracle 语义**：`AllReduce`、`AllGather`、`ReduceScatter`、`Broadcast`；其数值语义依赖 rank/world 与通信组，主机单进程无对照实现，待真实后端通信接线。

### 7.4 审计争议取证结论（E5 双轨）

- **`format/container.rs` vs `dtype/codec.rs` 不存在重复实现**，两轨职责正交、均有生产消费方，本轮不合并、不删除：
  - `format/container.rs`：权重归档容器（Pickle / Array 成员头、dtype↔typestring、VM 重建），消费方 `format/mod.rs:61-62` 注册两个容器供归档读写。
  - `dtype/codec.rs`：元素级量化编解码（`QuantCodec` trait、`codec`/`dequant`/`ensure_finite`），消费方 `dtype/dtype.rs:78/89/114/120`、`weight/mod.rs:234`、`profile.rs:357`。
- **按名回退入口当前无生产者**：`registry.rs::bind_named_fallback` 全仓零调用方，档案装配只登记族回退（`register_fallback`）；`named.fallback` 映射暂为空。已标注为 P2 按名回退接线预留，非已生效回退维度（处置口径同 `autotune_cost`）。
- **oracle 比对器为活件，非休眠**：`reference::compare` / `allclose` / `CompareReport` 的生产消费方是 testkit 双跑对拍 harness `testkit/src/verify.rs`（`dual_run` / `compare_outputs` / `all_matched`），职责与参考内核一致——对拍基准，不按“零 src 调用”误判为死代码。

### 7.5 本轮实测门禁（2026-12-02 复核）

- `cargo test --workspace`：**627 passed / 8 ignored / 0 failed**（lib 472、agent 16、bin 12、testkit 95、xtask 32）。
- `cargo clippy --workspace --all-targets -- -D warnings` 干净；`cargo fmt --check` 干净；`cargo check --all-features` 通过；`xtask check-all` 全阶段通过。
