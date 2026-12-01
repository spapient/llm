# A1 真实句柄与生命周期接线设计（phase2 前置 · 未动代码）

状态：设计定稿前的接缝拆解稿，**不改生产行为**；每条现状结论回链源码锚点，验收口径对齐台账 A1 三条 accept。配套：`phase23-open-tasks-baseline.md` §3.1、`phase2-unblock-checklist.md` §3.1、`device-l3-ports-design.md`。

## 0. 基线（本轮实测）

| 项 | 取值 | 取证 |
| --- | --- | --- |
| NCLOC / 文件 | 24982 / 82 | `agent measure`（只 walk 根包 `src/*.rs`，testkit 不计） |
| 测试 | 633 passed / 8 skipped / 0 failed | `cargo nextest run --workspace` |
| 门禁 | fmt 干净；default clippy 0 warning / error | `cargo fmt --all --check`；`cargo clippy --workspace --all-targets` |
| 已闭环子步 | A2（`bcb02d0`）：e2e 回路参考档回退升级为 oracle 容差对账 | `testkit/src/e2e.rs` `run_reference_fallback` |

红线沿用台账：不加依赖；测试只用自研 rstest；不改 `reference.rs` 数值语义与既有断言；逐批独立 ship 可回滚；禁 `#[allow]` 压告警。

## 1. 三条 accept 现状核定（证据锚点）

| accept | 现状（confirmed） | 缺口 | 锚点 |
| --- | --- | --- | --- |
| #1 真实句柄 + 开闭析构完整 | driver 层 VendorDriver 已能取非零句柄：`VendorDriver::handle` 经 `Ctx.bridge.handle_of(0)` 得 registryID；测试 `metal_driver_real_handle` 断言 `handle.raw != 0` | ① 生产适配接缝 `FrameworkAdapter::native_handle` 未委托 driver 端口，仍走 `placeholder_handle` 返回 `NativeHandle::NULL`；② `Context` 不持上下文 / 队列句柄；③ `NativeDriver` trait 只有 `open/handle/supports`，无 `close` / 显式释放；④ `Ctx` 进程级缓存 `Arc` 共享，无显式释放路径 | `framework.rs:135-146`（Adapter）、`:219-239`（ConfigDriver）、`:391-393`（Reference）、`:489-491`（Bundle）、`:514-519`（placeholder）；`context.rs:13-17`；`driver.rs:84-93`、`:170-207`、`:717-742` |
| #2 链路 Context→Dispatcher→Kernel→TensorView 贯通并 e2e 对拍 | 参考栈装配链已贯通：`Context::from_profile` → `assemble_dispatcher` → `dispatcher.run(Silu)` → `TensorView`；A2 已把装配链输出与 `reference_dispatcher` oracle 经 `compare_outputs/all_matched` 容差对账 | 真机链路：内核在擦除 `ExecutionContext` 下拿不到真实句柄通道；设备侧结果回拷主机进 `TensorView` 的路径未落地 | `registry.rs:327-346`；`contract.rs:27-35、97-111`；`e2e.rs:71-110`；`verify.rs:22-62` |
| #3 占位清零：placeholder/NULL/Foreign opaque:0 退出生产路径 | `placeholder_handle`、`NativeHandle::NULL`、`StorageKind::Foreign{opaque:0}` 仍在生产路径 | 真机栈命中后，归属内不得再返回 NULL / opaque:0；仅骨架 ConfigDriver、CPU、未编译栈可保留零值 | `framework.rs:129-131、514-519`；`storage.rs:131、198-207` |

## 2. 现状句柄数据流（装配 → 上下文 → 内核）

```
device.toml / driver.toml / firmware.toml
   │  FrameworkRegistry::from_archives
   ▼
ports_for(driver, firmware, ownership) ──命中 binding──▶ driver::ports(...) → VendorDriver<VendorCtx>
   │                                    └─未命中────────▶ ConfigProbe/ConfigDriver/ConfigFirmware（骨架）
   ▼
Ports { probe, driver, report } ──with_ports──▶ BundlePlatform { ownership, ports }
   │  registry.register(Arc<dyn Platform>)
   ▼
Context { device, framework, adapter: Option<Arc<dyn FrameworkAdapter>> }
   │  adapter.native_handle(device)  ← 当前：placeholder_handle，未走 ports.driver()
   ▼
Kernel::forward(ctx: &dyn ExecutionContext, inputs: &[TensorView])
                                    └─ 中立契约仅暴露 device()/capability()，不含句柄
```

关键事实：

- `BundlePlatform` 已持有 `ports.driver: Option<Arc<dyn NativeDriver>>`（`framework.rs:419-423、498-505`），但 `native_handle`（`:489-491`）未读取它，是 accept#1 最直接的上提接缝。
- `ReferencePlatform`（CPU 参考）驱动为 `CpuDriver`，其 `handle` 恒返回 `NULL`（`driver.rs:108-111`）；CPU 无原生库，该零值属合法参考语义，不属 accept#3 待清占位。
- 擦除 `ExecutionContext`（`contract.rs:27-35`）只暴露 `device()`/`capability()`；`context.rs:3-4` 注释明令命令流 / 显存池 / 阶段结果表不进中立接缝。句柄通道不应在 `ExecutionContext` 上堆字段。

## 3. 设计决策（ADR）

### ADR-A1-001 适配器句柄委托 driver 端口，不新造句柄解析

- **现状**：`BundlePlatform::native_handle` 直调 `placeholder_handle(device, ownership.is_some())`（`framework.rs:489-491`）；`ConfigDriver::handle` 同样走 placeholder（`:236-238`）。
- **决策**：`BundlePlatform::native_handle` 先取 `self.ports.driver()`；端口存在则委托 `driver.handle(device)`；端口缺失或骨架实现仍回原 placeholder 口径。归属外设备由 driver `supports/handle` 回 `UnsupportedDevice`，不静默发零句柄。
- **等价不变量（回归基线，禁止破坏）**：
  - `framework.rs:794`：cuda 对 amd GPU / CPU `native_handle` 仍 `is_err()`；
  - `framework.rs:796`：default 编译下 cuda 对 nvidia 返回 `NativeHandle::NULL`（此时端口为骨架 `ConfigDriver`，其 `handle` 仍返回 NULL）。
- **边界**：委托只改句柄来源，不改归属判定（仍以 `ownership` 快照为准）；不在 adapter 层写按栈 if 分支。
- **备选**：adapter 自持句柄缓存——否决，句柄生命周期归属 driver/桥层，adapter 只做转发，避免双份缓存。

### ADR-A1-002 句柄不下沉中立 ctx；真实句柄在装配期由内核结构缓存

- **决策**：`ExecutionContext` 维持 `device()/capability()` 两方法，不扩 adapter/handle/queue 访问口。真实后端内核在工厂构造（装配期）经 driver 取句柄并缓存进自身结构；运行时 `forward` 直接用缓存句柄，沿用 `Ctx` 进程级 `Arc` 共享口径（`driver.rs:724-742`）。
- **理由**：擦除契约只吃 `TensorView`（`contract.rs:7-8、93-111`）；句柄是后端私有资源，跨边界只经 `TensorView` 进出，与 `BackendTensorLike`（`tensor.rs:154-160`）分层一致。
- **后果**：不存在"每跳经 ctx 取句柄"的路径；内核结构生命周期与句柄缓存对齐（见 ADR-A1-003）。

### ADR-A1-003 生命周期：补 close 端口，进程缓存与 Drop 分责

- **现状**：`NativeDriver` 无 `close`；`Ctx` 经 `OnceLock<Mutex<HashMap<&str, Option<Arc<Ctx>>>>>` 进程级缓存（`driver.rs:725-741`），随进程退出析构，无显式释放；`Storage` 已有跨栈 `Drop` 做 host 页锁定注销联动（`storage.rs:143-154`）。
- **决策**：
  1. `NativeDriver` 增补 `close(&self, device: &DeviceId) -> Result<()>`：显式关闭/释放该设备上下文与队列；`open` 幂等，`close` 亦幂等（重复关闭回 `Ok(())`）。未落地栈默认空实现或保留端口 `None`，不阻塞装配。
  2. 桥 `Library`/上下文句柄与 `NativeDriver` 实现同生命周期；进程级缓存保留只读共享，显式 close 只递减引用、最后一份释放时调桥释放符号；缺释放符号的桥回退进程退出析构，并在固件/能力报告可观测面标注。
  3. `Storage` Drop 继续只做 host 注册注销；设备侧 `Foreign` 块的释放由 driver/桥回收，不在 Storage Drop 内解引用 opaque。
- **线程安全与早释护栏**：driver 句柄状态用内部 `Mutex<Option<...>>` 收口；close 后再 `handle` 回 `UnsupportedDevice`/`InvalidState`，不返回悬垂句柄；`Send/Sync` 沿用 `Ctx` 既有 unsafe 实现并标注 SAFETY 边界。
- **备选**：`NativeDriver: Drop`——否决，trait 对象 `dyn NativeDriver` 的 Drop 不能表达按设备显式关闭，且进程缓存与单设备生命周期混在一起。

### ADR-A1-004 Foreign 不透明句柄登记真实设备指针；回拷主机成 Owned

- **现状**：设备侧 `Storage::alloc` 置 `Foreign { opaque: 0 }`，仅登记占用（`storage.rs:198-207`）；`host_bytes()` 对 Foreign 返回 `None`（`:313-323`）。
- **决策**：
  1. 设备分配经 adapter/driver 登记真实 opaque（设备指针 / USM 偏移 / 队列关联引用），`opaque: 0` 不再出现在真机栈归属内路径；opaque 仅作不透明位存储，主机侧不解引用。
  2. 设备结果回拷主机：driver/桥提供下行拷贝，产出 `StorageKind::Owned` 装配进 `TensorView` 交参考/对拍链路；Foreign 视图不直接喂 `compare_outputs`。
  3. `Foreign` 增加可观测字段（设备、字节长度、dtype 沿用现有 Storage 元数据），调试输出不打印裸指针数值以外的可解引用信息。
- **边界**：不改 `from_host*` 主机构造族的零拷贝语义；设备侧分配接口签名在 driver 端口内扩展，不污染中立 Storage 构造面。

### ADR-A1-005 占位退出条件与保留白名单

- **退出生产路径**（真机栈归属内）：`NativeHandle::NULL`、`opaque: 0`、`placeholder_handle` 零值分支。
- **保留白名单**（合法零值，不计占位违约）：
  - CPU 参考 `CpuDriver::handle` 返回 NULL；
  - 骨架 `ConfigDriver`（未编译 / 无 driver 档案命中的栈）；
  - 测试桩 `generic_stub`（`tensor.rs:272-349`）。
- **判定口径**：一条栈是否"真机命中"以 `VendorDriver.ctx.is_some()` + `supports` 为准（`driver.rs:186-188`）；ctx 缺失时维持骨架降级，不伪造非零 raw（旧仓 SYCL 回退仍挂标签同类教训）。

### ADR-A1-006 首栈映射：本机 macOS Metal（MPS 桥先行）

- **现状证据**：本机 `--features metal-mps` 下 8 项 Metal 测试通过：probe 枚举 apple 设备、driver 真实 registryID 非零、firmware Healthy、MPS matmul/hgemm/softmax 对拍 reference 一致；缺口为自写 `.metal/.air` 注册、常驻命令队列、顶层 `framework-metal` Backend trait（清单 §1.1）。
- **映射**：accept#1 首条贯通走本机 Metal；`VendorDriver<Ctx>` 的 `handle` 已是 registryID 非零源，ADR-A1-001 委托上提后即可在 adapter 层取到；队列/上下文句柄按 ADR-A1-002 缓存在 Metal 内核结构；Foreign 登记 MPS 缓冲引用；回拷主机走 MPS→host 读回。
- **远端备选**：region41 V100 CUDA（必须链 12.6 运行库，13.0 cuBLAS 在 sm70 `cublasCreate` status=8）；仓 `/root/llm` 为非 git 快照，动工前须同步当前仓。Win 机库不齐，仅对照。

## 4. 子批次切分建议（可回滚，定稿前为预案）

台账 A1 为一次性 ship 条目（三条 accept 缺一不可，id 不可重复记账）。落码前二选一：

| 方案 | 批次 | 内容 | 门禁 | 说明 |
| --- | --- | --- | --- | --- |
| 甲：先收口接缝，再真机闭环 | X1（独立 wire 批次，touches `framework.rs`） | ADR-A1-001 适配器委托 driver 端口；补等价测试；不引入真实 FFI，default 骨架口径不变 | fmt/clippy/test | 纯转发收口，风险低，可独立回滚；X2 随 A1 整体闭环 |
| 乙：全部积累在 A1 批次内 | A1（一次性） | ADR-A1-001…006 随真机 Metal 闭环一起 ship | fmt/clippy/test + 真机对拍 | 批次改动面大，回滚粒度粗；与现有台账结构一致 |

倾向：**方案甲**——X1 把"句柄来源委托"这一无行为变化的收口先行落地并锁定等价断言，X2 再做 risk5 真机句柄/Foreign/析构。X1 若独立成批，须另立台账条目，touches 精确到改动文件，不能挂 A1（attribute 按路径精确归属）。

## 5. 不变量与回归口径（验收自检）

| 维度 | 基线 | 落码后必须保持 |
| --- | --- | --- |
| 归属外句柄 | `framework.rs:794` is_err | 仍 `UnsupportedDevice`，不发零句柄 |
| 骨架归属内句柄 | `framework.rs:796` == NULL | default 编译 ConfigDriver 路径仍 NULL |
| 参考栈对拍 | A2 e2e oracle 容差对账通过 | 装配链数值与 reference 一致，不改 reference 语义 |
| 测试计数 | 633 passed / 8 skipped | 新增测试只增不减；既有断言不改写 |
| NCLOC | 24982 | wire 收口批持平或净减；真机批增量须在 audit `max_diff_lines=300 / max_files=3` 内 |
| 编译矩阵 | 11 独立 feature + all-features `--no-run` 0 error | 逐 feature 不引入编译断裂 |

## 6. 风险与护栏

| 风险 | 等级 | 护栏 |
| --- | --- | --- |
| 句柄悬空 / 早释（close 后复用） | 高 | 状态 `Mutex<Option<>>` 收口；close 后 handle 回错误；句柄不跨 driver 生命周期逃逸 |
| 跨线程共享句柄 | 高 | 沿用 unsafe Send/Sync 并标注 SAFETY；内核缓存句柄为只读 `Arc` 共享 |
| FFI 边界解引用 opaque | 高 | 主机侧不解引用 Foreign opaque；回拷经 driver/桥拷贝接口；裸指针不进 TensorView |
| 进程缓存泄漏 / 桥释放符号缺失 | 中 | close 递减引用；缺释放符号回退进程析构并在可观测面标注，不静默泄漏 |
| 骨架口径被真机委托带偏 | 中 | ADR-A1-005 白名单；default 编译断言 :794/:796 锁定 |
| 为预留轨预埋休眠适配层 | 中 | 不写无生产调用的适配器；A3 装配桥仍阻塞，不在本批顺手建桥 |

## 7. 待真机验证清单（动工前复测，环境记忆须回现场确认）

- [ ] 本机 Metal：`--features metal-mps` 跑通 driver 真实句柄、MPS 内核回读；复核既有 `newComputePipelineState failed` 降级日志是否影响常驻队列路径。
- [ ] 句柄上提后：adapter `native_handle` 在 Metal ctx 在位时返回非 NULL；ctx 缺失时回骨架口径。
- [ ] Foreign 登记：设备侧 alloc 非 opaque:0；回拷主机 `Owned` 视图与 oracle 容差对账一致。
- [ ] 析构：显式 close 幂等；close 后再取句柄回错误；进程退出无桥句柄泄漏告警。
- [ ] （备选）region41：同步当前仓到 `/root/llm`；确认 `/usr/local/cuda`→12.6；`cublasCreate` 句柄非空（status 0）。

## 8. 不做项（本批红线）

- 不新增第三方依赖；不动 Cargo feature 清单。
- 不在 `ExecutionContext` / `Context` 堆命令流、显存池、队列句柄等 P2 预留字段（`context.rs:3-4` 约束）。
- 不写 A3 单态↔擦除装配桥；不落地 `LayerCore` 预留轨。
- 不改 `reference.rs` 数值常量、不改既有测试断言语义；不用 `#[allow]` 压告警。
- 不把未编译 / 缺库栈误标为已验证（沿用旧仓 SYCL 回退挂标签教训）。
