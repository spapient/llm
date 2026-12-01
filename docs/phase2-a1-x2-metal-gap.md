# A1 X2 真机 Metal 接口缺口盘点（只读 · 未动代码）

状态：设计稿 `phase2-a1-handle-lifecycle-design.md` 的前置取证，逐条回链仓内源码与桥档案；目标是把 risk5 真机闭环拆成可回滚子切片，先看清哪些接口在位、哪些缺桥符号。首栈：本机 macOS Metal（MPS）。

## 1. 桥装载机制（已核定）

- 桥不是预置动态库：`driver.rs::native::load`（`src/device/driver.rs:616-657`）从 `.cargo/device/<name>.toml` 的 `source` 字段读内嵌 C/ObjC++ 源码，`compile()`（`:551-614`）按源码哈希现场编译到 temp 缓存，再 `libloading` 装载，符号按统一 C ABI `dlsym`，可选符号缺失按 `None` 降级。
- 进程级缓存：`bridge(name)`（`:663` 起）与 `ctx(name)`（`:724-742`）经 `OnceLock<Mutex<HashMap>>` 缓存 `Arc<Bridge>/Arc<Ctx>>`，无显式释放路径。
- 全栈导出符号全集（`.cargo/device/*.toml` 实测去重）：`llm_dev_count`、`llm_dev_name`、`llm_dev_handle`、`llm_cap_flags`、`llm_sgemm`、`llm_hgemm`、`llm_softmax`、`llm_host_unregister`。**无 alloc / free / upload / download / destroy / queue / device 导出符号**。

## 2. 在位能力（confirmed，可回链）

| 能力 | 现状 | 锚点 |
| --- | --- | --- |
| 设备枚举 | `llm_dev_count` / `llm_dev_name` 列本机 GPU；`VendorProbe` 装配 | `metal.toml:46-61`；`driver.rs:1141-1143、154-159` |
| 设备句柄位 | `llm_dev_handle` 返回 registryID；`VendorDriver::handle` 取非零 `NativeHandle.raw` | `metal.toml:63-69`；`driver.rs:198-206`；测试 `metal_driver_real_handle` `:1458-1470` |
| 能力实测 | `llm_cap_flags` → fp16/bf16；`VendorFirmware::measure_capability` | `metal.toml:71-82`；`driver.rs:218-223、751-754` |
| MPS 预置内核 | `llm_sgemm` / `llm_hgemm` / `llm_softmax`；`waitUntilCompleted` 同步；桥内 static 缓冲 / MPSMatrix / 内核按 shape 复用，互斥锁串行 | `metal.toml:84-196` |
| L4 工厂装配 | `native_l4!` 标签映射 + `vendor::factory` 产出 `VendorKernel`；生产 `assemble_dispatcher` 可选 Vendor 策略内核 | `driver.rs:1165-1185、1090`；测试 `metal_mps_production_assembly_wires_gpu_and_cpu` `:1399-1413` |
| 输入回读 / 输出回写 | 输入 `read_view` / f32 行主序零拷贝借用；输出 `from_host_f32` / `write_view` 成 host Owned 视图 | `driver.rs:1020-1056、1058-1072` |
| 参考对拍 | matmul / hgemm / softmax 输出与 `host::*` oracle 容差一致（10 项 metal-mps 测试本轮复测全过） | `driver.rs:1332、1365、1395` |

## 3. 缺口矩阵（按 A1 三条 accept 归类）

### accept#1 真实句柄 + 开闭析构完整

| 编号 | 缺口 | 现状证据 | 待补 |
| --- | --- | --- | --- |
| G1 | 设备 / 队列对象句柄未导出 | 桥内 `shared_device()` / `shared_queue()` 是 static magic 只读复用，无 `extern "C"` 出口（`metal.toml:37-44`）；Rust 侧 `handle(ctx)` 只取 registryID（`driver.rs:746-748`），拿不到 `id<MTLDevice>` / `id<MTLCommandQueue>` 引用 | 桥补设备 / 队列句柄导出符号；`Ctx`/`VendorDriver` 持有队列引用而非仅句柄位 |
| G2 | 无 close / destroy 路径 | 桥无 `llm_destroy`/释放符号；`NativeDriver` 仅 `supports/open/handle`（`driver.rs:84-93`）；`Ctx` 进程缓存随进程退出析构（`:724-742`） | `NativeDriver` 补 `close`；桥补释放符号；进程缓存最后一份引用释放时回调 |
| G3 | 桥内 static 资源无常驻计数 / 早释护栏 | MTLBuffer / MPSMatrix / 内核 static 按 shape 常驻（`metal.toml:95-110、136-140、173-176`）；无引用计数、无 close 后复用防护 | 状态 `Mutex<Option<>>` 收口；close 后再取句柄回错误，不返回悬垂引用 |

### accept#2 链路 Context→Dispatcher→Kernel→TensorView 设备张量贯通对拍

| 编号 | 缺口 | 现状证据 | 待补 |
| --- | --- | --- | --- |
| G4 | 无设备缓冲分配 / 释放符号 | 全栈无 `llm_alloc` / `llm_free`；`Storage::alloc` 设备侧置 `Foreign{opaque:0}`，仅登记占用（`storage.rs:198-207`） | 桥分配 `MTLBuffer`（Shared/Managed 存储模式）；返回不透明引用 |
| G5 | 无显式主机↔设备上下行符号 | 无 `llm_upload` / `llm_download`；当前内核在桥内 `pmemcpy` 进 static 缓冲、算完回拷 host（`metal.toml:112-119、153-160、187-193`） | 桥提供上下行拷贝原语；Rust 侧按张量生命周期驱动 |
| G6 | 无设备常驻张量通路 | `VendorKernel` 输入输出都是 host Owned 视图（`driver.rs:1054、1072`）；`Foreign` 未承接真实 `MTLBuffer` | 设备张量入走 `Foreign` 登记，结果 `download` 回 host 成 `Owned` 进 `TensorView` |
| G7 | e2e 生产链 gpu 设备张量对拍未跑通 | 现有 gpu 对拍在 `driver.rs` 测试块自建 dispatcher（`:1288-1310`）；`testkit/src/e2e.rs` 回路只跑 CPU 参考档（A2 闭合） | 生产 `assemble_dispatcher` + `Context` 链下 gpu 设备张量与 oracle 容差对账 |

### accept#3 占位清零

| 编号 | 缺口 | 现状证据 | 待补 |
| --- | --- | --- | --- |
| G8 | `Foreign{opaque:0}` 仍在设备 alloc 路径 | `storage.rs:131、201`；依赖 G4 落地后才能登记真实 buffer 引用 | 真机栈归属内不再产生 `opaque:0`；CPU / 骨架 ConfigDriver / 测试桩保留白名单（设计稿 ADR-A1-005） |
| G9 | 无异步依赖 | 当前全同步 `waitUntilCompleted`（`metal.toml:117、158、191`）；无 command buffer 事件 / 完成回调 | X2 先保持同步语义；异步队列 / 事件依赖列入后续 L5，不阻塞本批 |

## 4. 同构栈对照

- G1–G8 对 CUDA / OpenCL / SYCL / MUSA / Vulkan / ROCm 同构：符号全集一致，均缺 alloc/free/upload/download/destroy。Metal 首栈跑通后，其余栈按同一契约分族回填。
- ROCm 仅 HIP 探测 / 端口档案，无 L4 工厂（清单 §2）；Vulkan 无 SDK；Win 机库不齐——均不作首条闭环。

## 5. X2 子切片建议（每片独立可回滚，顺序依赖）

| 切片 | 内容 | 依赖 | 风险 |
| --- | --- | --- | --- |
| S1 桥契约扩展 + close 端口 | `Bridge` 增可选 close/alloc/free/upload/download 函数指针类型（缺失降级 `None`）；`NativeDriver` 补 `close`（未落地栈默认空实现） | 无 | 中：trait 契约扩展，须对齐所有实现；避免先扩无人调用的空契约——建议与 S2 同批 |
| S2 Metal 桥补释放与句柄导出 | `llm_destroy` + 设备 / 队列句柄导出；`Ctx`/`VendorDriver` 持队列引用；close 幂等 + 早释护栏 | S1 | 高：FFI 对象生命周期、Arc 共享与悬垂防护 |
| S3 设备缓冲与上下行 | `llm_alloc`/`llm_free`/`llm_upload`/`llm_download`；`StorageKind::Foreign` 登记真实 buffer 引用；回拷主机成 `Owned` | S2 | 高：缓冲别名 / 泄漏 / 设备与主机字节对齐 |
| S4 设备张量内核链路 + e2e 对拍 | `VendorKernel` 走 `Foreign` 入、download 出；e2e 回路补 gpu 设备张量 oracle 容差对账 | S3 | 中：数值一致性回归 |
| S5 占位清零回归 | 断言 Metal ctx 在位路径不再命中 `NULL` / `opaque:0`；白名单路径保留既有断言 | S4 | 低：回归口径锁定 |

> 切片与台账关系：A1 为一次性 blocking 条目（accept 三条缺一不可，id 不可重复记账）。S1–S5 是落码内部分片；是否再拆独立 wire 批次，定稿时按设计稿 §4 方案甲/乙裁决。

## 6. 不在本批范围（红线）

- 自写 `.metal` / `.air` shader 编译注册（MetalToolchain 链路缺口，清单 §1.1）；本批只接 MPS 预置内核。
- A3 单态↔擦除装配桥、E1 eps 下沉、D1 池化、D4 热路径去重（各自阻塞前提未解除）。
- 不改 `reference.rs` 数值语义与既有测试断言；不加第三方依赖；不用 `#[allow]` 压告警。
- 不把缺库 / 缺符号栈误标为已验证；可选符号缺失一律 `None` 降级，不伪造非零句柄。
