# S1–S3 FFI 接口对齐定稿（A1 X2 · 设计层 · 未动代码）

状态：`phase2-a1-handle-lifecycle-design.md` 与 `phase2-a1-x2-metal-gap.md` 的字段级落地前置。本稿锁定 Rust 契约与 Metal 桥 `.mm` 导出签名、所有权与错误码口径；§6 裁决项已定稿，落码口径唯一。首栈本机 Metal（MPS，native 自编译族）。

## 1. 基线与范围

- 基线：NCLOC 24988/82，633 passed / 8 skipped / 0 failed；A4 已打通 adapter→driver 委托接缝。
- 范围：S1（桥契约扩展 + `close` 端口）、S2（设备/队列句柄与释放）、S3（设备缓冲与上下行）。不含 S4 内核张量改造、S5 占位清零回归，不含自写 shader、A3/E1/D1/D4。

## 2. 装载族符号惯例核定（决定新符号走哪条配置面）

仓内桥分两类装载，符号名来源不同（`src/device/driver.rs`）：

| 装载族 | 后端 | 符号名来源 | 锚点 |
| --- | --- | --- | --- |
| native 自编译桥 | metal / cuda / musa / sycl | `load()` 硬编码统一 `llm_*` 字节串，可选符号缺失降级 `None`；**不走** `driver_symbols` | `driver.rs:616-657、634-644` |
| libloading 族 | opencl / rocm / vulkan | 档案 `probe_symbols` / `driver_symbols` 按键取厂商原生符号名 | `driver.rs:1907-1917、2360-2365、2525-2538` |

**定稿**：Metal 属 native 自编译族，S2/S3 新增符号固定沿用 `llm_*` 统一 ABI 名，不扩档案 symbol map；`DriverEntry.driver_symbols`（`registry.rs:730`）留待 libloading 族回填时使用。

## 3. Rust 契约扩展定稿

### 3.1 `Bridge` 新增可选函数指针（`driver.rs:434-473`）

现有：`count / name / handle / cap_flags / sgemm / hgemm / softmax / host_unregister`。新增全部 `Option<...>`，`load()` 内 `lib.get(...).ok().map(|s| *s)` 降级，缺符号不阻塞装配：

| 字段 | C ABI 类型 | 语义 | 失败返回 |
| --- | --- | --- | --- |
| `destroy: Option<FnDestroy>` | `unsafe extern "C" fn() -> i32` | 释放桥内常驻静态缓存；device/queue 留进程退出析构；幂等 | rc!=0 |
| `alloc: Option<FnAlloc>` | `unsafe extern "C" fn(usize, i32) -> i64` | 按字节数 + dtype 分配设备缓冲；返回桥内登记表索引 | `-1` 表示失败 |
| `free: Option<FnFree>` | `unsafe extern "C" fn(i64) -> i32` | 释放 `alloc` 返回的登记表索引 | rc!=0 |
| `upload: Option<FnUpload>` | `unsafe extern "C" fn(i64, *const u8, usize) -> i32` | host → device 拷贝（dst 索引, host 指针, 字节数） | rc!=0 |
| `download: Option<FnDownload>` | `unsafe extern "C" fn(i64, *mut u8, usize) -> i32` | device → host 拷贝（src 索引, host 输出指针, 字节数） | rc!=0 |
| `queue: Option<FnQueue>` | `unsafe extern "C" fn() -> u64` | 取常驻命令队列句柄位（区别于设备 registryID） | `0` 表示无队列 |

类型别名命名沿用 `Fn*` 惯例；设备缓冲索引走 `i64`（非负为有效登记项，`-1` 失败），跨边界后转 `usize` 存入 `NativeHandle.raw` / `Foreign.opaque`（64 位平台，与现有 `raw: usize` 口径一致，不裸指针逃逸）；队列句柄位仍为 `u64`。

> 实现状态（2026-12-04）：`destroy/alloc/free/upload/download` 五槽已在 `Bridge` 解析并由 `DevBuf`/`native::destroy` 消费；`queue`（`FnQueue`/`llm_queue`）为首版预留契约，实现侧未预埋无消费槽，待常驻队列复用批再接。

### 3.2 `NativeDriver` 补 `close`（`driver.rs:84-93`）

```rust
/// 显式关闭 / 释放设备上下文与队列；重复关闭幂等回 Ok。未落地栈默认空实现。
fn close(&self, _device: &DeviceId) -> Result<()> { Ok(()) }
```

- `ConfigDriver` / `CpuDriver` 沿用默认空实现；`VendorDriver` 经注入的 `destroy: Option<fn(&C)->i32>` 回调（裁决 6.5，不直接读泛型 `ctx.bridge`），符号缺失回 `Ok(())`（进程退出析构兜底）。
- `open` 幂等口径不变；`close` 后再 `handle` 回 `UnsupportedDevice`/`InvalidState`，不返回悬垂句柄（G3 早释护栏）。

### 3.3 `Ctx` / `VendorDriver` 引用边界（`driver.rs:170-207、717-742`）

- `Ctx { bridge: Arc<Bridge> }` 结构不变；设备/队列对象由桥内部 static 持有，Rust 侧只缓存句柄位，不持有跨边界 `id<MTLDevice>` / `id<MTLCommandQueue>` 裸引用。
- 进程级 `OnceLock<Mutex<HashMap>>` 缓存保留只读共享；显式 `close` 递减引用，最后一份释放时调 `destroy`。
- `VendorKernel`（`driver.rs:831-837`）仍持 `Arc<Ctx>`；设备张量改造在 S4，本批不改其前向签名。

### 3.4 `StorageKind::Foreign`（`storage.rs:131、198-207`）

- 保留 `Foreign { opaque: usize }` 不透明位；不新增裸指针 / 对象引用字段。
- 外层 `dtype / device / byte_len / align` 元数据已在位（`:170-176`），不重复进 kind。
- 设备侧 `Storage::alloc` 在 S3 接入 `bridge.alloc` 前，维持 `opaque: 0` 占位；接入后登记真实缓冲位，`host_bytes()` 仍返回 `None`（`:313-323`）。

### 3.5 错误码口径（沿用现状，不新造错误类型）

- 桥 rc!=0 → `FrameError::InvalidState(format!("native <op> rc={rc}"))`（同 `sgemm/hgemm/softmax` `:911-913、944-946、961-963`）。
- `alloc` 返回 `-1` → `InvalidState("device alloc failed")`；设备不归属 → `UnsupportedDevice`；dtype 不支持 → `UnsupportedDtype`。
- 可选桥符号缺失 → 对应端口降级 `None` / `Err(InvalidState("native: <sym> absent"))`，不 panic、不伪造非零句柄。

## 4. Metal `.mm` 导出签名约定（`metal.toml` 内嵌 `source`）

桥内现有 `shared_device()` / `shared_queue()` static（`metal.toml:37-44`）保持只读复用；新增导出对齐 §3.1：

| 符号 | C/ObjC++ 签名要点 | 实现口径 |
| --- | --- | --- |
| `llm_destroy` | `extern "C" int llm_destroy()` | 仅复位静态缓存对象；device/queue 保留至进程退出析构；幂等返回 0 |
| `llm_alloc` | `extern "C" long long llm_alloc(size_t bytes, int dtype)` | `[shared_device() newBufferWithLength:options:MTLResourceStorageModeShared]`；登记到桥内表，返回表索引；失败返 -1 |
| `llm_free` | `extern "C" int llm_free(long long index)` | 查表释放 MTLBuffer；未知索引返 -1 |
| `llm_upload` | `extern "C" int llm_upload(long long dst, const void *host, size_t bytes)` | `memcpy(dst_buffer.contents, host, bytes)`；走 `pmemcpy` 并行口径 |
| `llm_download` | `extern "C" int llm_download(long long src, void *host, size_t bytes)` | `memcpy(host, src_buffer.contents, bytes)` |
| `llm_queue` | `extern "C" unsigned long long llm_queue()` | 返回 `shared_queue()` 句柄位；无 device 返 0 |

- 内存模式：Shared（`MTLResourceStorageModeShared`）对齐当前 sgemm/hgemm/softmax 缓冲选项（`metal.toml:100-102、141-143、178-179`），主机可直接 contents 访问。
- 线程安全：沿用桥内 `std::mutex` 串行化静态缓冲与 MPS 对象（`:90-91、131-132、168-169`）；alloc/free 同锁保护登记表。

## 5. 所有权与生命周期对齐

| 资源 | 所有者 | 释放路径 | 护栏 |
| --- | --- | --- | --- |
| 桥 `Library` | `Bridge._lib`，`Arc<Bridge>` 共享 | 最后一份 `Arc` 释放随 `Library` 析构 | 进程级缓存只增不删（现状）；`destroy` 仅释放静态设备对象 |
| 设备缓冲 | 桥内登记表；Rust `Foreign.opaque` 持索引 | 首版随内核调用结束经 `free` 显式回收；**Drop 暂不挂 free**（避免悬挂/重复 free），后续常驻复用批再接 | alloc/free 配对；重复 free 幂等返回；Rust 侧不解引用 opaque |
| device / queue | 桥内 static magic | 进程退出析构；`destroy` 可选复位 | Rust 不持裸 ObjC 引用；句柄位不复用后校验 |
| `VendorKernel` 缓存 | `Arc<Ctx>`（装配期注入） | 内核释放随 `Arc<Ctx>` 递减 | 句柄在装配期缓存，运行时不从擦除 ctx 取（ADR-A1-002） |

## 6. 定稿裁决项（落码口径唯一，不再浮动）

| # | 事项 | 定稿 | 否决项 / 理由 |
| --- | --- | --- | --- |
| 6.1 | `alloc` 返回位 | **桥内登记表索引（`i64`，非负有效，`-1` 失败）**；悬挂/重复 free 可查表校验 | 否决 `gpuAddress`：依赖 Shared 地址稳定与跨 ARR 边界语义，悬挂地址难校验 |
| 6.2 | `llm_destroy` 首版释放范围 | **仅复位静态缓存对象；device/queue 留进程退出析构** | 否决全量释放：magic static 销毁顺序与 ObjC 释放时序风险高 |
| 6.3 | S3 改造深度与记账 | **实现顺序分 S3a（alloc/free + Foreign 登记）→ S3b（upload/download）→ S4（内核进出），三段同属一个 A1 真机台账批次连续落地，不单独 ship 预埋无消费方槽** | 否决先出符号骨架：重蹈 S2 dead_code 预埋；否决一次性堆砌：改动面集中、回滚难 |
| 6.4 | 新符号缺失时端口行为 | **缺符号 → 对应能力 `None` 降级，回退参考档，不标已接通** | 否决硬失败：与现有可选符号降级口径不一致 |
| 6.5 | destroy 转发挂载层 | **仿 `handle` 加 `destroy: Option<fn(&C)->i32>` 注入字段**，经 vendor_ports/宏由各栈注入；不假设泛型 `C: bridge` | 否决给 `C` 加 bridge 访问 trait：要改各栈上下文结构，面更大 |

## 7. 落码顺序（对齐 §6.3：三段同属 A1 真机批，不单独预埋）

1. **S1（已 ship A5 `692d422`）**：`NativeDriver::close` 默认幂等空实现契约端口；Config/Cpu/Vendor 继承默认。**未扩 Bridge 字段**——无消费方的可选槽会触 dead_code，留到对应消费方同批落地。
2. **S2（已 ship A6 `c442668`，并入 S3a）**：`VendorDriver<C>` 的 `ctx: Arc<C>` 是各栈上下文泛型，不保证含 `bridge` 字段；destroy 转发贯通 端口工厂 `vendor_ports` → `native_l3!` 宏 → 各栈 `ports` 注入链（仿 `handle` 加 `destroy: Option<fn(&C)->i32>`，裁决 6.5）。native 族注入 `native::destroy` 经 `Ctx.bridge.destroy`，libloading 族 `None` 降级；`close` 覆写回调，rc!=0 回 `InvalidState`。桥端 `llm_destroy` 符号仍待 S3a 登记表同批补。
3. **S3a**：`llm_alloc`/`llm_free` + 登记表；`Storage::alloc` 设备侧接 alloc，Foreign 登记真实索引；同期落地 destroy 函数指针注入与 `VendorDriver::close` 覆写。
4. **S3b**：`llm_upload`/`llm_download`；为 S4 设备张量链路备好上下行原语。
5. **S4**：VendorKernel 走 Foreign 入、download 出；e2e 回路补 gpu 设备张量 oracle 容差对账（testkit 独立条目）。

## 8. 不触碰面（本批红线）

- 不改 `reference.rs` 数值语义、既有测试断言；不加第三方依赖；不用 `#[allow]` 压告警。
- 不扩 `ExecutionContext` 中立契约（不堆句柄/队列/池字段）；不写 A3 装配桥。
- native 自编译族新符号固定 `llm_*`，不为此改动 libloading 族档案解析。
- 缺库 / 缺符号一律降级 `None`，不伪造非零句柄、不把回退路径标为真机已验证。
