# A1 · S3a+S4 合并真机实施稿（Metal 首栈）

> 状态：动工前设计，**未写生产码**。本文把设备缓冲（S3a）、上下行原语（S3b）、内核张量进出与 e2e 对拍（S4）按一次真机批的依赖顺序拆清，避免单独预埋无消费方的桥槽踩 dead_code 红线。
> 落地注记（2026-12-04，本机 Metal 模板）：缓冲原语已上提为 vendor 内 `DevBuf` 类型化句柄——`alloc`（缺符号/上下行不齐降级 `None`）、`upload`/`download`（长度对校 + rc 转 `InvalidState`）、`release`/`release_all`（幂等置 `-1` 防重复 free，首版仍不挂 `Drop`）。`sgemm_idx` 三缓冲索引链路与 `buffer_roundtrip` 单缓冲回环均经此编排，`--features metal-mps` driver 26 passed / 0 failed，lib 1044 passed / 7 ignored / 0 failed。**仍未落地**：跨算子设备常驻中间结果复用（D1/D4）；`Storage::Device` 仍占位 `buffer_id:0`；远端 cuda/musa/opencl/sycl/vulkan/rocm 缓冲族未回填；queue 槽无消费方不落地。
> 前置：`phase2-a1-s3a-device-buffer-plan.md`（注入链/端口归属）、`phase2-a1-s1s3-ffi-contract.md`（FFI 契约）。
> 基线：NCLOC 24993 / 82，633 passed / 8 skipped / 0 failed。

## 1. 现状内核数据流（已逐锚点核定）

`VendorKernel::forward`（`driver.rs:979`）当前是 **主机 → 桥 → 主机**：

1. 输入：`f32_slice`/`f16_slice`（`:848-888`）从 `host_bytes()` 取主机连续切片；不可借用时 `read_view` 物化主机向量（`:1043`）。
2. 桥：`sgemm/hgemm`（`:890,:923`）收主机裸指针 `a.as_ptr()/b.as_ptr()/out.as_mut_ptr()`，桥内临时在设备算，结果写回主机 `Vec`。
3. 输出：`Vec<f32>/<u16>` 经 `from_host_f32/from_host_u16` 包成 host `Owned` 视图（`:1021,:1059`）。

设备常驻 `Foreign` 句柄**全程没进桥**；`Storage::alloc` 设备分支是 `Foreign{opaque:0}` 占位（`storage.rs:198-207`）。

## 2. 目标闭环（首版口径）

首版真机对拍走 **upload → 设备计算 → download 回主机**，设备缓冲在单次内核调用内分配与回收；**跨算子设备常驻中间结果复用属 D1/D4，不在本批**。

- 输入视图仍是 host `Owned`（oracle `read_view` 显式拒绝 Foreign，`reference.rs:252-254`）；候选内核内部 upload 到设备 `Foreign`。
- 输出：设备算完 download 回 host `Owned` 视图，供 `compare_outputs` 经 `host_bytes` 容差对账。
- 中间 Foreign 索引在桥内登记表管理；Rust 侧只存 `opaque: usize`，不持裸 ObjC 引用。

## 3. 合并批次内的子切片（依赖序）

### 3.1 S3a 内存原语 + destroy 注入链（先有消费方再落槽）

1. 桥 `.mm` 登记表：`llm_alloc(bytes, dtype_tag) -> i64` 返回登记表索引；`llm_free(index)`；`llm_destroy()` 首版仅复位静态 device/queue/表（契约 6.2）。
2. Rust `Bridge` 补 `alloc/free/destroy` 可选函数指针槽；`VendorDriver` 仿 `handle` 补注入字段（`destroy: Option<fn(&C)->i32>`、`alloc: Option<fn(&C,usize,u32)->i64>`），经 `vendor_ports` → `native_l3!` 宏 / 4 独立 ports 对齐注入（落点见 S3a 清单 §2）。
3. `VendorDriver::close` 覆写调 `destroy`；缺槽走 trait 默认空实现。
4. **消费方校验**：本批每个新槽都被 3.2/3.3 的内核路径调用；libloading 族本批 `None` 降级。

### 3.2 S3b 上下行原语

1. 桥：`llm_upload(index, host_ptr, bytes) -> i32`；`llm_download(index, host_ptr, bytes) -> i32`。
2. Rust `Bridge` 补 `upload/download` 可选槽；native 族经 `Ctx.bridge` 调。
3. 设备视图登记 `Foreign{opaque: index}`；`host_bytes()` 对 Foreign 仍返回 `None`（`storage.rs:313`），回拷只走 download 原语构造 host `Owned`。

### 3.3 S4 内核张量进出

1. `VendorKernel` 输入分支：host 视图 → `upload` 得 Foreign 索引；已是 Foreign 的视图直传索引（首版链路内不会出现 Foreign 输入，留直传分支备用但不预埋死码）。
2. 桥计算符号从收主机裸指针改为收设备索引（`sgemm/hgemm/softmax` 入参）；输出 `alloc` Foreign 索引。
3. 输出分支：`download` 回主机 `Vec` → `from_host_*` 包 host 视图（对账可读）。
4. `Storage::alloc` 设备分支由占位 `opaque:0` 改为登记真实索引（accept#3 占位清零的一部分）；CPU/骨架/测试桩 NULL 白名单保留。

### 3.4 S5 占位清零回归

- Metal ctx 在位路径不再命中 NULL / `opaque:0` 的既有回归断言；新增设备 Foreign 登记、索引越界、重复 free（若挂 Drop）护栏测试。
- CPU/ConfigDriver/测试桩占位退出白名单（ADR-A1-005）不动。

## 4. e2e gpu 对拍（独立 testkit 批次，不归属台账 A1）

- `testkit` 现有 `run_reference_fallback`（`e2e.rs:100`）跑 CPU Silu 自洽；新增 Metal 设备回路：构造 Metal 适配 ctx，候选取 `VendorKernel`（Matmul/Softmax），oracle 仍 CPU 参考档，host 输入共享，候选输出 download 后 `compare_outputs/all_matched` 容差对账。
- 约束：testkit 改动不能归 A1（`touches` 不含），须独立登记批次；不改 `reference.rs` 数值语义与既有断言。
- 门禁：`cargo test --features metal-mps --lib device::driver`（现场编译桥，源码哈希缓存 temp/llm-native）；`nextest --workspace` 全量；default clippy 0 warning/error。

## 5. 关键接缝与约束

| 项 | 现状 | 本批口径 |
| --- | --- | --- |
| oracle 读张量 | `read_view` 拒 Foreign | 候选输出必须 download 回 host 才能对账 |
| 设备分配取桥 | `Storage::alloc` 静态无桥句柄 | 内核经 `Arc<Ctx>.bridge` 分配（清单 §3 定稿 A） |
| libloading 族 | Ctx 只持设备快照 | 本批槽 `None` 降级，不接库符号 |
| 跨算子常驻 | 无设备中间结果复用 | 本批单次调用内分配回收；复用归 D1/D4 |
| 句柄所有权 | Rust 只存 `opaque:usize` | 不引入裸指针/ObjC 引用；索引复用后校验 |

## 6. 定稿口径

| # | 项 | 定稿 | 备注 |
| --- | --- | --- | --- |
| 6.1 | 批次是否合并 | **S3a+S3b+S4 一次 A1 真机批**，槽随内核同批落地 | 分批会先踩 dead_code 预埋 |
| 6.2 | 桥计算符号入参 | 设备索引替代主机裸指针 | 首版索引 + 长度对校验，不直接信主机指针 |
| 6.3 | 输出 Foreign 是否挂 Drop free | 首版不挂，回收随内核调用结束显式 free | 悬挂/重复 free 风险（清单 6.4） |
| 6.4 | 首版覆盖算子 | Matmul f32 先行；hgemm/softmax 随后 | 与桥已观测通的 matmul/hgemm/softmax 对齐 |
| 6.5 | testkit gpu 回路与生产批顺序 | 生产内核通路先通，再补 testkit 对拍 | testkit 独立批次记账 |

## 7. 动工前回读锚点

- `driver.rs`：Bridge 类型/字段 `434-460`、`load` 符号解析 `616-644`、`Ctx` `717-721`、`VendorDriver` `176-213`、`vendor_ports` `274-297`、`native_l3!` `1129-1164`、VendorKernel `837-1072`。
- `storage.rs`：`StorageKind` `121-132`、`alloc` `180-208`、`host_bytes` `313-323`。
- `framework.rs`：`Ports`/`Platform::driver` `148-199`。
- `.cargo/device/metal.toml`：内嵌 ObjC++ static `37-44`、sgemm/hgemm/softmax `84-196`、build `205-221`。
- testkit：`verify.rs:22-64`、`e2e.rs:100-135`。

## 8. 台账归属与批次切分核定（agent CLI 源码取证）

**机器强制门禁**（`agent/src/main.rs`）：

- `ship` 要求工作树 `.rs` 改动非空（`:423-430`）；每个改动文件须**精确命中**本任务 `touches`（`:288 path == file`），无主 orphan、命中他任务 foreign 均拒绝（`:431-447`）。
- `run_gates` 过 xtask 阶段表（`:460`）；`reduction_checked` 仅 `removes_code()` 类查净减，wire/perf 放行（`:504-507`）。
- `ship` 只 `git add` `.rs`（`:423-426`）；`.toml` 桥档案、docs 不被带入，须独立 chore commit。

**不强制**：`budget.max_diff_lines=300 / max_files=3` 仅档案预算字段与 audit 摘要（`main.rs:101-107`、`spec.rs:175` 校验 >0）；`health()` 与 ship 均不按单任务实际 diff 行数/文件数拦截。该上限仍是仓规自律口径，单条目改动自评收敛。

**归属现状与缺口**：

- A1 原 `touches = framework.rs / storage.rs / context.rs`，**不含 driver.rs**；真机生产批主改动在 `driver.rs`（注入链 + VendorKernel 进出）。开放条目无人持 driver.rs（B3/B4/A5 已 ship；A3 持 tensor/contract/operator/layer）。**已把 `src/device/driver.rs` 补入 A1 touches**（台账登记，非生产码）。
- `storage.rs` 由 A1 与开放条目 D1 双归属：ship A1 时 owners 含 A1，不判 foreign，可过。
- 同文件不可拆：driver.rs 内注入链与内核进出必须同条目 ship（拆成两条会相互 foreign）。
- testkit `e2e.rs` 已归已记账的 A2；gpu 对拍须另立 phase2 wire 条目，`touches` 指向 `testkit/src/e2e.rs`（或 `verify.rs`）。

**切分定稿**：

1. 生产批归 A1：driver.rs + storage.rs 同条目；framework/context 按方案 A 不新增 registry→storage 反向链路，保留在 touches 上界即可。
2. `.cargo/device/metal.toml` 桥档案：独立 chore commit，不进 ship 的 `.rs` add。
3. testkit gpu 对拍：新台账条目，生产通路通后补。
4. 单条目 driver.rs 改动按自律预算 ≤300 行自评；超限优先内聚收敛，不拆同文件归属。
