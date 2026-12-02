# `device/driver.rs` 深度分析：架构 / 复用 / 配置化 / 性能 / 精简（2026-12-03）

> 范围：`src/device/driver.rs`（3 480 行）与 `.cargo/device/*.toml` 驱动档案。
> 方法：按模块区域测绘规模与耦合，剥离 `#[cfg(test)]` 清点生产硬编码字面量，对照
> `DriverEntry` 现有 schema 与 native 桥 C ABI 契约，判决哪些事实可上提配置、哪些必须留代码。
> 验证基线：`cargo test --workspace` 538/23/128/36/18 0 failed；`clippy --all-targets` 0 warning；
> `fmt` 干净；`check --features opencl` 与 `check --all-features` 均 0 error。

## 1. 现状测绘：单文件内聚的 15 个区域

| 区域 | 行段 | 行数 | 职责 | 耦合 / 门控 |
| --- | --- | --- | --- | --- |
| 头部导入 | 1–75 | 75 | 六栈 cfg 门控 `use` 别名 | 纯导入 |
| 核心契约 | 76–133 | 58 | `CopyDirection`、`NativeDriver` trait、`CpuDriver` | 无后端依赖 |
| 通用 L3 套件 | 152–337 | 203 | `VendorProbe / VendorDriver / VendorFirmware<C>` + `vendor_ports` 工厂 | 七栈 cfg 共用泛型 |
| `libload` | 349–409 | 61 | 平台匹配、厂商归名、档案缓存、`dlopen` 装载器 | opencl/rocm/vulkan/sycl 共用 |
| `host_unregister` | 432–454 | 23 | 持久页锁定注销分派 | 七栈 cfg，rocm 空桩 |
| `native` 桥引擎 | 464–1385 | 922 | C ABI 符号表、`Bridge`、编译缓存、源码→桥动态库、`vendor` 通用工厂 | metal/cuda/musa/sycl/opencl/vulkan |
| `metal` | 1388–1753 | 366 | MPS 薄壳 + mps 子模块 + 测试 | apple + metal-mps |
| `cuda` | 1757–1924 | 168 | cuBLAS 薄壳 + 测试 | cuda |
| `musa` | 1929–2111 | 183 | muBLAS 薄壳 + 测试 | musa |
| `opencl` | 2120–2601 | 482 | OpenCL C ABI 枚举 / 内核 + 测试 | opencl |
| `rocm` | 2609–2707 | 99 | HIP 枚举骨架 + 端口 | rocm |
| `vulkan` | 2716–3080 | 365 | Vulkan 实例 / 物理设备枚举 + 测试 | vulkan |
| `sycl` | 3087–3283 | 197 | oneMKL 桥薄壳 + 测试 | sycl |
| 分派 + 工厂导出 | 3286–3357 | 72 | `ports` 按 binding 分族、`pub use *_factory` | 七栈 cfg |
| 测试 | 3360–3479 | 120 | CPU 驱动边界 + 各栈真机用例 | cfg(test) |

结构判断：文件是「通用引擎 + 七个后端薄壳 + 分派」三层堆在同一文件；后端薄壳经两个宏
（`native_l3!` / `native_l4!`）高度收敛，libloading 族（opencl/rocm/vulkan）仍有各自重复的
上下文缓存 / 枚举 / 端口样板。

## 2. 依赖与复用图

```text
driver (mod.rs 外层)
 ├─ NativeDriver / CpuDriver / CopyDirection          （核心契约，零后端依赖）
 ├─ VendorProbe<C> / VendorDriver<C> / VendorFirmware<C> / vendor_ports   （L3 泛型套件）
 ├─ c_str（本轮新增：定长 C 字符串解码，七栈共用）
 ├─ libload ── platform_matches / vendor_name / archive / entry / library
 ├─ native ── Bridge / Fn* 符号表 / BuildCfg / compile / load / vendor{ctx,enumerate,factory}
 ├─ metal ── native_l3! + native_l4!(mps)
 ├─ cuda  ── native_l3! + native_l4!(cublas)
 ├─ musa  ── native_l3! + native_l4!(musa)
 ├─ sycl  ── native_l4!(sycl) + 自管 SyclCtx/ports
 ├─ opencl ── libload + native L4 契约
 ├─ rocm  ── libload 枚举骨架（无 L4 工厂）
 ├─ vulkan ── libload + native L4 契约
 └─ ports() 分派到各栈 `ports`；pub use 各 `*_factory`
```

- 后端薄壳只注入差异点（上下文构造、枚举、句柄、能力实测、版本串），L3 装配由 `vendor_ports`
  一次完成——这与 Burn「后端装饰器叠层、通用套件只写一次」的思路一致<RichMediaReference>["https://burn.dev/books/burn/advanced/backend-extension/"]</RichMediaReference>。
- 跨层回引仅出现在 feature 门控装配臂内：`driver` 各子模块 `use crate::reference::host`、
  `crate::registry::Dispatcher`（测试与工厂装配），非生产热路径依赖。

## 3. 配置化判决：什么进 TOML，什么留代码

### 3.1 已由档案驱动（`DriverEntry` schema，`registry.rs:722-733`）

| 事实 | 档案字段 | 锚点 |
| --- | --- | --- |
| 栈名 / 绑定族 | `name`、`binding` | `parse_driver` `registry.rs:858-860` |
| 动态库路径（厂商 / 平台分支） | `library[]` | `LibraryPath` `registry.rs:715-719` |
| 探测 / 驱动原语名 | `probe`、`driver` | `registry.rs:862,864` |
| 符号名映射 | `probe_symbols`、`driver_symbols` | `registry.rs:863,865` |
| 句柄类别 / 线程模型 | `handle`、`sync` | `registry.rs:866-867` |
| 桥内嵌源码 / 编译参数 | `source`、`[build.<platform>] compiler/env/flags/libs/output` | `native::build_cfg` `driver.rs:609` |
| 每内核厂商符号标签 | registry.toml 的 `mps/cublas/musa/sycl/opencl/vulkan` 字段 | `KernelEntry` |

### 3.2 可上提配置（当前仍硬编码在薄壳 / 宏实参）

| 事实 | 当前硬编码位置 | 建议档案字段 | 说明 |
| --- | --- | --- | --- |
| 规范厂商标签 | `native_l3! vendor=`：`apple`/`nvidia`/`mthreads`（`driver.rs:1407,1783,1955`）；rocm `Vendor::new("amd")`（`:2683`） | `[driver] vendor` | 用于 ownership 匹配与 `DeviceId` 厂商轴；条目已在档案侧，薄壳不必再写死 |
| 固件版本串 | `native_l3! version=`：`Metal`/`CUDA`/`MUSA`；rocm `"ROCm"`（`:2716`）；sycl `"SYCL"`（`:3152`） | `[driver] version` | 进 `FirmwareReport::info` 的 `driver_version`，属装配期元数据 |
| 内核键前缀 | `native_l4! prefix=`：`metal-`/`cuda-`/`musa-`/`sycl-`（`:1423,1787,1959,3103`） | `[driver] kernel_prefix` | 工厂把档案算子名拼成 `<prefix><op>` 键；前缀是部署事实，可配置 |

上提方式（P1）：`DriverEntry` 增三个 `Option<String>` 可选字段，`parse_driver` 解析并加入
`DRIVER_ENTRY_KEYS`；`ports(driver, …)` 已持有 `&DriverEntry`，版本 / 前缀从条目读取，宏实参作
回退默认。向后兼容：缺字段时维持现状字面量行为。

### 3.3 必须留在代码（配置化反会破坏类型安全 / ABI 稳定）

| 事实 | 锚点 | 留代码理由 |
| --- | --- | --- |
| OpenCL / HIP / Vulkan ABI 常量 | `CL_DEVICE_NAME 0x102B`（`:2150`）、`HIP_SUCCESS`（`:2632`）、`VK_STRUCTURE_TYPE_*`（`:2741`） | 开放标准 ABI 数值，随头文件固定；放配置等于把编译期契约降级成运行期查表 |
| C ABI 函数指针类型 / 签名 | `native` 桥 `FnDevCount` … `FnDownload` 类型段 | 跨语言边界类型契约，需编译期单态化 |
| 桥导出符号名 `llm_dev_count` 等 | `native::load` `:713` | 统一 C ABI 版本契约，符号名是接口本身 |
| registry 结构体字段访问器 | `e.$field.clone()`（`native_l4!` `:1387`） | Rust 无运行期反射；字段选择闭包必须在代码侧，字段名可配置但访问器不能 |
| Rust 符号标识（工厂名 / 缓存静态 / map 名） | `factory=`/`cache=`/`map=` 宏实参 | 链接期符号，不能来自字符串 |
| PCI 厂商号 → 厂商名表 | `vulkan::vendor_of` `:2806` | 硬件事实表，规格稳定；可后续挪独立数据档案，但不属驱动装配配置 |
| FNV-1a 常量 / 缓存目录 | `fnv1a` `:621`、`llm-native` `:632` | 算法常量与进程缓存约定，代码内聚 |

## 4. 分维发现

### 4.1 架构

- **正向**：L3 套件泛型复用、宏收敛薄壳、档案单一事实源、feature L1/L2 门控、C ABI 版本契约齐备。
- **债 1（P1-A1）**：3 480 行单文件聚合 7 个后端 + 2 个通用引擎；建议拆为目录
  `src/device/driver/`：`mod.rs`（核心契约 + L3 套件 + 分派 + 工厂导出）、`libload.rs`、
  `native.rs`、`metal.rs`、`cuda.rs`、`musa.rs`、`opencl.rs`、`rocm.rs`、`vulkan.rs`、`sycl.rs`。
  模块层级不变，`super::native::*` / `super::libload::*` 路径与可见性保持；宏定义上移 `mod.rs`。
- **债 2（P1-A2）**：装配臂跨层回引 reference/registry 未在分层文档标注；应区分「生产依赖」与「cfg 装配桥」。

### 4.2 复用

- **已收敛**：native 族薄壳由 `native_l3!` / `native_l4!` 生成；libload 装载器四端共用。
- **债 3（P1-R1）**：libloading 三壳重复 `OnceLock<Option<Arc<Ctx>>>` 上下文缓存 + `context()` getter
  + `Send/Sync` 空实现（opencl/rocm/vulkan 各一份，`CONTEXT`/`context`/`Send`/`Sync` 计数见 §5）。
  可抽 `cached_context!` 宏或泛型 `SharedCtx<C>` 容器，构造闭包由各壳注入。
- **本轮已落地**：定长 C 字符串解码三处重复块收敛为 `c_str`（见 §6）。

### 4.3 质量

- 生产 panic 点极少且为不变量守卫；档案 `reject_unknown` + `validate` 装配期拦截拼写漂移。
- **债 4（P1-Q1）**：rocm 库表含 `amd` / `hygon` 双厂商，但 `list_devices` 统一打 `"amd"`
  （`driver.rs:2683`），海光设备厂商轴标注不准；随 `vendor` 上提配置一并修正。
- **债 5**：`host_unregister` 外层 cfg 含 rocm、内层排除（`:432-453`），注释已说明空桩；可把外层
  cfg 收窄到实际接桥六栈，减少门控心智负担。

### 4.4 性能

- 编译产物按源码 FNV-1a 哈希缓存（`:615-623`），重复构建不重编；探测结果进程级 `OnceLock` 缓存。
- **债 6（P2-P1）**：枚举路径每次构造 `Vec<DetectedDevice>` / 名称 `Vec<String>`，骨架期可接受；
  真机接通后应评估复用缓冲与避免重复 `Arc` 克隆。
- 无内核融合 / plan 缓存属引擎层边界，不在 driver 内。

### 4.5 精简

- 重复样板集中在 libloading 三壳（§4.3 债 3）与超重文件拆分（§4.1 债 1）。
- 本轮 `c_str` 收敛净减重复 NUL 截断 + 字节映射样板。

## 5. 重复样板计数（剥离测试后）

| 样板 | 出现次数 | 位置 |
| --- | --- | --- |
| `OnceLock<Option<Arc<Ctx>>>` 上下文 | 4 | native/sycl/opencl/rocm/vulkan 各自壳 |
| `unsafe impl Send` / `Sync` | 6 | 各上下文类型 |
| `pub(crate) fn ports` | 6 | 七栈（rocm 等）端口工厂 |
| `fn enumerate` | 6 | 各栈枚举 |
| 定长 `[i8;256]` C 串解码 | 3（本轮前） | native `:543`、rocm `:2653`、vulkan `:2864` |

## 6. 本轮落地（已验证）

- 新增外层共享 `c_str(buf: &[i8]) -> String`（七栈 cfg 门控），统一定长 C 串 NUL 截断 +
  UTF-8 lossy 解码。
- 三处内联解码块改为调用 `c_str`：native `Bridge::device_name`、rocm 枚举、vulkan 物理设备名。
- 回归：`test` 538/23/128/36/18 0 failed；`clippy` 0 warning；`fmt` 干净；
  `opencl` 与 `all-features` check 0 error。

## 7. 改进台账

### P0

- 默认构建无开放 P0；本轮改动双编译 / 全测试绿。

### P1（本机可落地，按风险排序）

| 编号 | 维度 | 事项 | 锚点 | 风险 |
| --- | --- | --- | --- | --- |
| P1-A1 | 架构 / 精简 | ~~`driver.rs` 拆为 `driver/` 目录，每后端一文件，宏上移 `mod.rs`~~ **已落地**，见 §9 | §9 文件表 | 已验证：default/all-features/clippy/全测试绿 |
| P1-A2 | 架构 | 文档显式标注装配桥跨层回引边 | `driver.rs:838,1426,1788` | 低：仅文档 |
| P1-C1 | 配置化 | `DriverEntry` 增 `vendor/version/kernel_prefix` 可选字段并解析；`ports` 从条目读取，宏实参回退 | `registry.rs:722-733,856-879`；`driver.rs:1322-1385` | 中：schema 向后兼容，补解析 / 默认值测试 |
| P1-R1 | 复用 | 抽 `cached_context!` 或 `SharedCtx<C>` 收敛 libloading 三壳上下文样板 | `driver.rs:2165,2630,2785` | 中：三壳构造形态略有差异，需泛型化构造闭包 |
| P1-Q1 | 质量 | rocm 海光厂商轴按库分支打标，不统一 `amd` | `driver.rs:2683`；`rocm.toml:9-10` | 低-中 |
| P1-Q2 | 质量 | 收窄 `host_unregister` 外层 cfg，去掉 rocm 空桩占位 | `driver.rs:432-453` | 低 |

### P2（设备 / 工具链边界）

| 编号 | 事项 | 阻塞条件 |
| --- | --- | --- |
| P2-P1 | 枚举 / 名称缓冲复用，减少探测期分配 | 真机接通后按基准定位 |
| P2-E1 | 各栈真实 FFI 上下文 / 命令队列 / 设备内存落地 | 真机桥句柄与内存原语接线 |
| P2-16 | 六后端数值一致性对拍 | 多栈真机环境 |

## 8. 自检结论

- 配置边界清晰：库名 / 符号 / 原语 / 句柄类别 / 编译参数已在档案；厂商标签 / 版本串 / 键前缀是下一批
  可上提项；ABI 常量、符号类型、字段访问器必须留代码。
- 最大架构债是单文件聚合（P1-A1，已落地 §9），最大复用债是 libloading 三壳上下文样板（P1-R1）。
- 本轮仅落地零行为变更的解码样板收敛，未触动设备门控装配；后续切片均以 `--all-features` 编译 +
  全量测试为回归闸门。

## 9. 目录拆分落地（二轮，2026-12-03）

### 9.1 行数基线与「600/800 行」可行性裁决

对 `driver.rs` 3 480 行做 brace 感知测绘（剥离 `#[cfg(test)]` 块）：

| 口径 | 行数 | 占比 |
| --- | --- | --- |
| 测试代码（8 个 `mod tests`） | 1 317 | 37.8% |
| 生产代码（含空行 / 注释） | 2 163 | 62.2% |
| 其中纯代码 NCLOC | 1 752 | — |
| 空行 / 注释 | 454 | — |

**结论：聚合口径压到 600–800 行不可行。** 不可削减的硬地板 ≈1 752 行纯代码，由三部分构成：
native 桥 ABI 类型 / `Bridge` 结构 / 编译装载链（`native.rs`）、三栈 OpenCL/HIP/Vulkan `repr(C)`
结构与枚举 ABI、VendorKernel 前向算子分派（f32/f16 GEMM、softmax、零拷贝切片、缓冲回环）。
再删只会丢测试覆盖、ABI 契约或算子正确性。用户感知的「3 千行单文件」主要来自测试占比 +
七后端堆在一文件；正确的解法是**按职责拆目录**，让主装配文件回到 600–800 行区间，而非删生产代码。

### 9.2 落地文件表（`src/device/driver/`）

| 文件 | 行数 | 职责 | 对应原区域 |
| --- | --- | --- | --- |
| `mod.rs` | 676 | 模块文档、导入、`CopyDirection`/`NativeDriver`/`CpuDriver`、`c_str`、通用 L3 套件、两个薄壳宏、`host_unregister`、端口分派、工厂再导出、外层测试 | 头部 + 核心 + L3 + 宏 + 分派 + 测试 |
| `native.rs` | 848 | 桥 ABI 符号表、`Bridge`、编译 / 装载 / 缓存、`Ctx`、`vendor` 厂商内核工厂 | native 引擎 |
| `libload.rs` | 64 | 平台匹配 / 厂商归名 / 档案缓存 / `dlopen` 装载器 | libload |
| `metal.rs` | 363 | MPS 薄壳 + mps 子模块 + 测试 | metal |
| `cuda.rs` | 167 | cuBLAS 薄壳 + 测试 | cuda |
| `musa.rs` | 181 | muBLAS 薄壳 + 测试 | musa |
| `opencl.rs` | 473 | OpenCL ABI 枚举 + L4 桥 + 测试 | opencl |
| `rocm.rs` | 101 | HIP 枚举骨架 + 端口 | rocm |
| `vulkan.rs` | 352 | Vulkan 实例 / 物理设备枚举 + L4 桥 + 测试 | vulkan |
| `sycl.rs` | 198 | oneMKL 桥薄壳 + 测试 | sycl |

- 模块路径不变：外部仍走 `crate::device::driver::{CpuDriver, NativeDriver, ports, host_unregister,
  *_factory}`，`device/mod.rs` 与 `framework.rs` 无需改动。
- 宏 `native_l3!` / `native_l4!` 留在 `mod.rs`，子文件经后代作用域可见；`super::native` /
  `super::libload` 解析为同级兄弟模块，路径不变。
- 纯代码净变化：driver 目录 2 930 → 2 873（−57，空行折叠 + 框架导入合并）；生产逻辑零删改。

### 9.3 回归门禁

- `cargo check`（默认）、`cargo check --all-features`、七单 feature（opencl/rocm/vulkan/sycl/cuda/musa/metal）
  均 0 error / 0 warning。
- `cargo clippy --workspace --all-targets --all-features` 0 warning；`cargo fmt --check` 干净。
- `cargo test --workspace`：538 / 23 / 128 / 36 / 18 passed，0 failed（与拆分前基线一致）。

### 9.4 仍未落地的 P1（下一批切片）

- **P1-R1**：libloading 三壳（opencl/rocm/vulkan）的 `OnceLock` 上下文缓存 + `Send/Sync` +
  fallback `measure` + `ports` 骨架抽 `cached_context!` / `SharedCtx<C>`，构造闭包由各壳注入。
- **P1-C1**：`DriverEntry` 增 `vendor/version/kernel_prefix` 可选字段；`version` 先行（`ports` 已持
  `&DriverEntry`），`kernel_prefix` 受工厂无 entry 签名阻塞需另案。**本轮已落地 `version`**：
  档案 `[driver].version` 为事实源，七栈 TOML 各自声明；`VendorFirmware.version` 由 `&'static str`
  改为 `String`，`ports` 读 `driver.version`、缺失回退代码内字面量。`vendor` / `kernel_prefix`
  仍受探测回调（`fn(&C)` 无 entry 捕获）与工厂静态签名阻塞，留待下一轮装配期闭包改造。
- **P1-Q1**：rocm 海光厂商轴按库分支打标；**P1-Q2**：收窄 `host_unregister` 门控。

### 9.5 配置化切片：固件版本串上提档案（2026-12-03）

方向纠偏：减代码不是拆文件，而是把「功能职责相同、仅参数不同」的差异上提 TOML，一份通用装配
代码复用七栈。本轮先收敛最干净的一条轴——固件上报版本串：

- **schema**：`DriverEntry` 新增 `version: Option<String>`，`parse_driver` 经 `extract::<String>`
  解析，键白名单 `DRIVER_ENTRY_KEYS` 同步加 `version`；缺省 `None`，旧档案向后兼容。
- **通用装配**：`VendorFirmware.version` / `vendor_ports` 形参由 `&'static str` 改 `String`；
  `native_l3!` 宏与 opencl/rocm/vulkan/sycl 四壳 `ports` 统一读 `driver.version`，字面量仅作回退。
- **档案**：七份 `<name>.toml` `[driver]` 各补 `version`（Metal / CUDA / MUSA / OpenCL / ROCm /
  Vulkan / SYCL），代码侧不再把版本串作为事实源。
- **测试**：registry 档案装载断言七栈 `version` 与档案值一一对应；壳固件夹具 `version` 改
  `.to_string()`。
- **门禁**：默认 / `--all-features` / 七单 feature `cargo check` 0 error；clippy 0 warning；
  fmt 干净；`cargo test --workspace` 538 / 23 / 128 / 36 / 18，`--all-features` lib 577 passed，
  0 failed。

**仍留代码侧的差异轴（下一轮）**：`vendor` 标签经 `enumerate: fn(&C)` 回调在探测期归厂商，
`kernel_prefix` 烤进无 entry 的静态工厂 `KernelFactoryFn`；两者都需要把 entry 配置在装配期
闭包/上下文中捕获，属同一处签名改造，不在本轮硬上。ABI 常量、C ABI 符号类型、`e.$field`
访问器、Rust 链接期符号、PCI 厂商表、FNV 常量仍必须留代码（见 §3 判决矩阵）。
