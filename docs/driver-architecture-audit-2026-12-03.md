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

## 10. 业界 Rust 体系横向对比（2026-12-03 二轮调研）

口径：只比对「设备/后端抽象、注册与探测、配置驱动」三条与本层直接相关的轴；不比较算子覆盖、
训练能力、模型库。样本 8 个，覆盖训练框架、推理运行时、纯张量库、插件 EP 与图形计算栈。

### 10.1 样本与机制

| # | 样本 | 后端/设备抽象 | 注册与探测 | 配置角色 |
| --- | --- | --- | --- | --- |
| 1 | **Burn 0.22** | `Backend` trait 契约留 Rust；`BackendTypes` 供原始类型；同一份 `CubeBackend<Runtime>` 参数化跑 CUDA/ROCm/Metal/Vulkan/WebGPU/CPU，`Device` 运行期选运行时；Autodiff/Fusion/Router/Remote 为装饰器组合 | Cargo feature 编译进后端；运行期 `Device::cuda(0)` 等构造；固定后端目录 `catalog.rs`，不支持运行期外挂新后端 | `burn.toml`/`DeviceConfig` 调默认 dtype 等内部参数，不重编译；autotune 按实测选内核 |
| 2 | **Candle（HF）** | `Device` 枚举 `Cpu/Cuda/Metal/Wasm` 运行期分派；CUDA 经 `cudarc` 安全包；自研内核在 `candle-kernels`，`build.rs` 编译 CUDA C++ 嵌入二进制 | Cargo feature `cuda/metal`；`Device::cuda_if_available(0)` 探测可用性 | 计算能力靠 `CUDA_COMPUTE_CAP` 环境变量/编译期；无运行期后端注册表 |
| 3 | **tch-rs** | LibTorch C++ 的薄 FFI 绑定；后端能力完全继承 C++ 库 | 链接期绑定；不做运行期探测抽象 | 无可配置后端事实；运行期依赖数百 MB LibTorch so |
| 4 | **ORT Execution Provider** | EP 插件 C ABI：`GetCapability()` 认领节点/子图，未认领回退 CPU；`RegisterExecutionProviderLibrary` 按名装载独立 so | Provider Registry + 优先级列表 `[CUDA, CPU]`，按序认领；插件 EP 经函数指针表 `OrtApi` 接入，无需 fork 运行时 | EP 名、优先级、选项走会话配置；插件库路径按名登记 |
| 5 | **wgpu / any-gpu** | 一份 WGSL 着色器跨 Metal/Vulkan/DX12/WebGPU；`GpuDevice` 直接包 wgpu，adapter 枚举后按偏好挑选 | 运行期 instance 枚举 adapter；无 feature 后端开关 | 后端由平台 API 自动选；无 per-backend 事实档案 |
| 6 | **dfdx** | `Cpu`/`Cuda` 两设备类型各自实现分配与算子 trait；设备即分配器+执行器 | feature 开关；`Default` 构造 | 无后端事实配置 |
| 7 | **tenferro** | 显式后端参数，构造一次复用缓冲池；CPU/CUDA/WebGPU 分 crate；不静默跨设备拷贝 | 多 crate + feature；扩展算子/AD 规则外置 | 后端/依赖/设备显式声明，不隐式搬迁数据 |
| 8 | **hephaestus** | `ComputeDevice`/`ComputeDeviceAcquisition`/`ComputeDeviceCapabilities` 中立接缝；CUDA 与 wgpu 实现同一 trait；未开 feature 编译为 stub，`try_default` 报不可用而非伪造设备 | trait 接缝 + acquisition 能力查询 | 后端可用性由 feature 编译期决定，stub 显式降级 |

### 10.2 优点采纳 / 缺点规避（对照本仓）

**采纳**
- **Burn：契约留 Rust、引擎泛型参数化、运行期 Device 分派、装饰器组合。** 本仓 `DeviceProbe`/
  `NativeDriver`/`VendorProbe`/`VendorDriver`/`VendorFirmware` 已是同一思路；下一步把 opencl/
  rocm/vulkan/sycl 四壳重复的 `Ctx + OnceLock::context() + list_devices + handle/measure 回退 +
  ports 装配` 抽成一个泛型/宏共用层（对齐 `CubeBackend` 单类型多运行时），而不是每壳抄一遍。
- **Burn：feature 编译进后端、运行期选设备。** 本仓七栈 `#[cfg(feature=…)]` 门控 + `ports_for`
  按栈名装配，保持现状。
- **ORT：按名注册、优先级认领、能力探测、未认领回退。** 本仓 `driver.toml` 即 EP 注册表：
  `probe`/`driver` 原语 + 符号表 + `handle` 类别 + 探测可用性；设备缺失 `context()→None` 降级，
  不伪接通，与 ORT「未认领回退」同构。插件按名 dlopen（libloading）对应 ORT 按名装载 EP so。
- **hephaestus：中立 acquisition/capability 接缝；未编译进来的后端显式 stub 报不可用。** 本仓
  `host_unregister` rocm 空桩、栈未接通端口留 `None` 已是该口径，保留。
- **tenferro：显式设备转移，不静默拷贝；构造一次复用池。** 本仓 H2D/D2H 只能走桥 `upload/
  download` 槽，不隐式搬迁，保持。

**规避**
- **规避 tch-rs：重运行时依赖、后端能力锁死在 C++ 库。** 本仓不引 LibTorch；热算子仍走厂商
  预置 BLAS 桥（cuBLAS/MPS/muBLAS），主机侧只做上下行与命令编码。
- **规避 wgpu/any-gpu：朴素三重循环着色器相对厂商 BLAS 慢 4–50×。** 不为「跨 API 一份着色器」
  牺牲热路径；通用计算只做枚举/探测/装配，matmul 等热算子保留厂商库。
- **规避 Candle：各后端内核路径并行手写、无共享计算 IR。** 本仓 native 引擎一份 FFI 契约 +
  统一 Op/VendorKernel 分派，七栈复用，不按栈各写一套装载/枚举/句柄骨架。
- **规避 Burn 固定目录：代码内写死后端清单、不可运行期外挂。** 本仓后端事实（库路径/符号/厂商/
  前缀）上提 `driver.toml`，新增栈 = 一份档案 + 一行工厂委托，不写死在 Rust 匹配里。

### 10.3 更新后的「配置 vs 代码」判决矩阵

| 事实 | 归属 | 依据 |
| --- | --- | --- |
| 绑定族、库路径/平台分支/厂商分支、探测/驱动原语、符号表、句柄类别、同步性、版本串、固定厂商标签、L4 算子前缀 | **TOML（配置）** | 部署期可变、与厂商相关的事实；Burn DeviceConfig / ORT EP 选项同属配置层 |
| 厂商 ID→标签表、设备名关键词归名表 | **优先 TOML（下一批 P1-Q）** | 查表事实，非控制流；入档案后 Rust 只留一次查表规则 |
| 桥编译调用、dlopen、符号绑定、Bridge/Ctx 生命周期、unsafe 边界 | **Rust（引擎）** | 内存安全与 ABI 边界，配置化会破坏类型安全 |
| Op 分派、VendorKernel FFI 包装、Operator/Kernel impl、内核工厂 | **Rust（引擎）** | 执行契约，对齐 Burn `Backend` trait / hephaestus `ComputeDevice` |
| ABI 常量（`CL_DEVICE_TYPE_*`/`VK_STRUCTURE_TYPE_*`/`HIP_SUCCESS`）、`repr(C)` 结构/枚举序列、链接期符号、FNV 常量 | **Rust（代码）** | C 规范定义，随头文件演进，不进配置 |
| 四壳重复的 Ctx/OnceLock/list/handle/measure/ports 骨架 | **Rust 共用层（宏/泛型）** | 职责相同仅参数不同，属复用而非配置；对齐 `CubeBackend` 单类型多运行时 |

### 10.4 现实行数下限复核（对照 §9.1）

调研后维持原判：单文件不拆引擎时，硬地板 = native 桥引擎 ~384 + native 内核工厂 ~486 +
顶层契约骨架 ~350 + libload 装载器 ~75 ≈ **1295 生产行**；四壳骨架抽共用层后净省 ~115，
现实生产下限 **~1600–1750 行**（含各栈必须留的 FFI 胶水 ~318）。800 行只有两条路：把 native
引擎移到独立文件（此前已否决开新文件），或砍功能/降级契约。配置化能消掉的是宏实参字面量与
查表事实，**消不掉引擎生命周期与 FFI 胶水**。

### 10.5 来源

- Burn 后端架构：https://burn.dev/books/contributor/project-architecture/backend.html
- Burn CubeCL 多运行时后端：https://crates.io/crates/burn-cubecl/0.17.1
- Burn feature/Device 清单：https://burn.dev/docs/burn/
- Candle 后端与 cudarc 结构：https://www.aiwiki.ai/wiki/candle_hf
- Candle 文档（Device/feature）：https://huggingface.github.io/candle/print.html
- ORT Execution Providers 与 EP 认领/回退：https://onnxruntime.ai/docs/execution-providers/
- any-gpu（wgpu 跨 API 与性能差距实测）：https://crates.io/crates/any-gpu
- dfdx 设备即分配器/执行器：https://docs.rs/dfdx/latest/dfdx/
- tenferro 显式后端/不静默拷贝：https://crates.io/crates/tenferro-runtime/0.8.0
- hephaestus 中立 ComputeDevice 接缝与 stub 降级：https://docs.rs/hephaestus-cuda/0.32.0/hephaestus_cuda/
- ORT 插件 EP 按名装载/函数指针 ABI：https://crates.io/crates/onnxruntime-ep-mlx/0.29.5

### 10.6 本轮落地：`vendor` / `kernel_prefix` 回读档案（P1-C1 收口）

绕过「探测回调 `fn(&C)` 与静态工厂 `KernelFactoryFn` 无法捕获 entry」的卡点：在驱动层根加一份
进程级档案缓存 `driver_entry(name)`，探测期/工厂期按栈名回读 `DriverEntry`，不再靠闭包捕获。

- **共用访问器**：顶层 `DRIVER_ARCHIVE: OnceLock<Option<DriverArchive>>` + `driver_archive()` +
  `driver_entry(name)`；`libload::entry` 改为委托，删除其本地重复的 `ARCHIVE` 静态缓存（一处装载、
  七栈复用，对齐 Burn 单运行时档案 / ORT Provider Registry）。
- **L3 厂商标签**：`native_l3!` 宏去掉 `vendor = …` 字面量实参；`vendor_name` 回读
  `driver_entry(backend).vendor`，缺失回退 `"unknown"`。metal/cuda/musa 三栈调用点同步删实参。
- **L4 算子前缀**：`native_l4!` 宏去掉 `prefix = …` 字面量实参；工厂内回读
  `driver_entry(backend).kernel_prefix`，未登记回退空串（不剥前缀）。metal/cuda/musa/opencl/
  vulkan/sycl 六栈调用点同步删实参。
- **未上提（下一批 P1-Q）**：rocm 列表仍硬编码 `Vendor::new("amd")`（需把命中的库分支厂商带入
  `RocmCtx`）；vulkan `vendor_of` 的 vendorID→标签表、libload 设备名关键词归名表仍在 Rust。这两处
  属查表事实，下一批进档案 `vendor_ids` / 归名关键词表；ABI 常量、`repr(C)` 结构、链接期符号、
  `target_vendor` 编译期平台判定仍留代码。
- **门禁**：default / `--all-features` / 七单 feature `cargo check` 0 error；clippy
  `--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
  538 / 23 / 128 / 36 / 18 passed、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。
- **行数**：`driver.rs` 3532 行（含新增共用访问器；事实字面量已移出代码，净行数未降）。配置化消掉
  的是参数字面量；下一步真正的减行来自四壳骨架抽共用层（P1-R1，预计净省 ~115 生产行），见 §10.4。

### 10.7 P1-R1 骨架复用 + P1-Q 厂商事实上提（2026-12-03）

**P1-R1 四壳装配骨架共用**：新增顶层泛型 `libloading_ports<C>`，把 opencl/rocm/vulkan/sycl
四壳重复的「取上下文 → 版本回读档案 → `vendor_ports` 装配」收敛为一处；各壳 `ports` 只剩一行
差异点注入（fallback 版本串 + context/枚举/句柄/实测 fn）。对齐 Burn `CubeBackend` 单类型多运行时：
装配流程一份，后端差异经形参注入。Ctx 字段、init 闭包、枚举/句柄/实测仍留各壳（内容不同，不强行
泛型化）。

**P1-Q 厂商事实上提档案**：
- `DriverEntry` 增 `vendor_ids: Vec<(u32, String)>`；`parse_vendor_ids` 解析
  `vendor_ids = [{ id, vendor }]`，白名单同步。
- Vulkan `vendor_of` 的 vendorID→标签 match 表删除，改为回读档案 `vendor_ids` 直取，未命中
  `unknown`；表入 `driver.toml`（4318 nvidia / 32902 intel / 4098 amd / 5045·5046 arm /
  4203 apple，十进制）。
- ROCm `Vendor::new("amd")` 硬编码删除，回读档案 `vendor`（`driver.toml` rocm 条补
  `vendor = "amd"`），缺失回退 `amd`。
- **保留在 Rust**：libload 设备名关键词归名表（intel/nvidia/amd/apple/arm）是跨栈共享规则，非逐栈
  事实，三处重复进档案反而制造漂移，留共用函数；ABI 常量、`repr(C)` 结构、链接期符号不变。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核（如实）**：`driver.rs` 3546 行。本轮 ports 装配去重省下的行，被共用泛型函数、档案查表
闭包与 schema 解析抵消，净行数基本持平。四壳 `Ctx + OnceLock::context()` 样板未抽（泛型 holder
收益小、会新增一个通用类型）；真正的生产行硬地板仍是 §10.4 测算的 ~1600–1750，800 行目标受
「不拆 native 引擎文件」约束不可达。

### 10.8 P1-R2 厂商档测试夹具跨壳共用（单文件内减行）

**动机**：维持单文件、不拆 native 引擎约束下，生产行硬地板已在 §10.4 界定；本轮可压的安全
余量集中在六壳测试夹具——cuda/musa/sycl/opencl/vulkan/metal 各自重复「造设备 → 单条内核档案 →
装调度器 → f32 视图 → 前向取数 → 容差断言」同一套 setup。调研对齐 Rust 社区通行做法
（`#[cfg(test)]` 共享 helper / TestContext，setup 只写一次、断言留在测试体；helper 不进 release
二进制）。

**落地**：顶层新增 `#[cfg(test)] mod vendor_test`，抽取六件共用件：
- `gpu(label)`：`DeviceId::gpu(Vendor::new(label), 0)`；
- `archive(backend, name, dtypes, fill)`：单条 Matmul 厂商内核档案，`fill` 闭包勾选对应后端预置
  槽位（mps/cublas/musa/sycl/opencl/vulkan），其余默认 `None`；
- `dispatcher(archive, device, factory)`：`from_profile` + `register_kernels` 装配；
- `view(device, dims, elems)`：`gpu_f32_view`；
- `run(dispatcher, device, kind, inputs)`：`select → forward → read_view` 取 f32；
- `close(actual, expected, tol, label)`：容差断言（metal 1e-4，其余 1e-3）。

六壳接入后，壳侧只保留差异：厂商标签、档案槽位勾选闭包、工厂函数、容差。**保留本地**：metal
多入口档案（matmul f32+f16 / softmax f32 两条）、opencl `kernel.strategy() == Vendor` 断言。

**生产段复核（不减）**：`Bridge` 各字段与 `FnAlloc/FnFree/FnUpload/FnDownload` 等函数指针类型是
真实 C ABI 契约面；现存 `#[allow(dead_code)]` 均为「单栈编译时其余 feature 未引用」的子集字段，
非死代码，删除会破坏对应栈编译。生产行硬地板维持 §10.4 ~1600–1750，单文件约束下 800 行仍不可达。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` 3546 → 3497（净 -49）；ncloc 26845 → 26783，files=92。本轮减行全部
来自测试夹具去重；helper 为 `cfg(test)`，不占用 release 产物体积。

### 10.9 P1-R3 libloading 四壳生产样板去重 + 配置边界复核（多视角）

**系统级性能视角**：driver/ports 是进程冷启动路径，真实热路径是 `VendorKernel::forward` 调厂商
BLAS（cuBLAS/MPS/muBLAS/oneMKL），本层不在算子热循环内。四壳上下文经 `OnceLock::get_or_init`
全进程只 dlopen + 枚举一次，无重复扫描。本轮引入的宏在编译期展开、泛型 `passthrough_measure<C>`
单态化为静态分派，**零运行期开销**，且共用一份逻辑利于 I-cache；热算子与 FFI 调用序列零改动，
性能不降级。

**架构审计视角（重复点 → 收口）**：opencl/rocm/vulkan/sycl 四壳原本各写一套
①`Ctx` 的 `unsafe Send/Sync` 凭据 ②`static CONTEXT: OnceLock` + `context()` 取值 ③`ports`
包装（固件占位 + 调 `libloading_ports`）④原样回退 `measure`。收口为：
- `dl_ctx!` 宏：一次展开 Send/Sync + OnceLock + context()，壳侧只保留 ABI 特定的 `load()` 与一行调用；
- `dl_ports!` 宏：一行生成 ports 包装；
- `libloading_ports` 删除 `fallback_version` 形参，版本缺失回退 `driver.name`（七栈 toml 均显式
  配 version，行为不变），同时消掉四个 fallback 字符串字面量；
- 顶层泛型 `passthrough_measure<C>` 合并三处相同回退（sycl 走 bridge 实测，保留本地 measure）。

调研依据：`OnceLock` 是 std 推荐的 FFI 一次性初始化原语；社区反模式清单明确「能用 fn 就别用宏」，
故回退测量用泛型函数、仅结构性样板（static/impl/取值）用宏。

**信息论 / 配置视角（为什么不往 driver.toml 塞性能旋钮）**：配置应只承载被代码真实读取、可改变
行为的事实，否则引入无信息量的死字段（熵不减少、漂移面增大）。逐项核验：
- 精度/加速单元能力位已由 device 档案 `Capability: From<&DeviceEntry>`（dtypes/accelerator）配置
  派生，driver 层三壳的 `measure` 本就是原样回退，无新增事实可上提；
- ABI 常量（`CL_DEVICE_TYPE_GPU`、`VK_STRUCTURE_TYPE_*`、256 缓冲、repr(C) 布局、链接符号名）是
  C 头契约，进 TOML 反而制造双头真相；符号名/库名/厂商表/前缀/版本已在档案；
- 真正的内核调优（OpenCL tile 128×64、SPIR-V 等）属各栈桥源码 `<name>.toml [build]`，不是
  driver.toml 的装载事实域。
把这些做成 driver.toml 字段，要么无人读取（死配置），要么需要一个运行期数据驱动 FFI 编组解释器
（更多代码、动态分派更慢、削弱类型安全）——双向负收益，故不动，维持「事实+原语选择」单一职责。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` 3497 → 3470（本轮净 -27；自上批 3546 累计 -76）；ncloc 26783 → 26749，
files=92。减行全部来自生产样板去重，热路径与 ABI 契约保持不变。

### 10.10 P1-R4 native 引擎内嵌 `mod vendor` 泛型去重（单文件，零行为/ABI 变化）

最大生产段 native 引擎内，存在两组**仅元素类型不同、控制流逐行同构**的重复实现，按「能用泛型 fn
就不用宏」的既定原则收口（静态单态化，无 trait object、无运行期分派）：

- **主机切片**：`f32_slice`（`f32`/宽度 4/`DType::F32`）与 `f16_slice`（`u16`/宽度 2/`DType::F16`）
  合并为 `host_slice<T>(view, dtype)`。元素宽度不再硬编码，改由 `std::mem::size_of::<T>()` 派生
  （f32=4、u16=2，与原值恒等）；dtype/`RowMajor`/`is_contiguous` 守卫、`checked_*` 字节越界校验、
  `from_raw_parts` 的 SAFETY 口径完全保留。两个具名函数降为一行薄包装，`forward` 与测试调用点零改动。
- **GEMM 桥调用**：`sgemm` 与 `hgemm` 的空张量早退、零初始化输出、六参 C ABI 调用、`rc!=0` 报错
  逐行同构，合并为 `unsafe fn gemm<T: Clone + Default>(f, a, b, m, k, n, what)`。`vec![T::default();
  m*n]` 等价原 `vec![0f32]`/`vec![0u16]`（两者 `Default` 即零值），错误串由 `what`（"sgemm"/"hgemm"）
  注入。具名算子只保留「取桥符号 + 缺符号 `absent` 错误 + 一行 `unsafe` 调用」。

**架构/性能视角**：FFI 函数指针类型 `FnSgemm`/`FnHgemm` 在编译期单态化为对应 `*const T/*mut T`
签名，与原具体类型静态匹配，无虚表、无装箱、无额外间接层；热路径 `VendorKernel::forward`、厂商
BLAS 调用、`sgemm_idx` 设备索引链路与 `buffer_roundtrip` 一字未动。`Default` 约束在编译期解析，
代码生成与原手写零初始化等价。

**信息论/配置视角**：元素宽度是 Rust 类型系统已知的内存契约（`size_of`），并非跨进程装载事实，
故不上提 `driver.toml`；上提反而制造与类型定义重复的双头真相。schema 维持不变，不新增死字段。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` 3470 → 3459（raw 净 -11；自 3546 累计 -87）；ncloc 26749 → 26689
（代码行实减 60，raw 差值较小是因同时补入了泛型 SAFETY 文档），files=92。

### 10.11 P1-R5 `sgemm_idx` 设备缓冲回收单点化（单文件，零行为变化）

`sgemm_idx` 的四个出口（alloc 失败 / upload 失败 / 计算 `rc!=0` / download 之后）原本各内联一份
`for` 循环 `free`，且仅首路径带 `if i >= 0` 守卫、后三路径裸 `free`——逻辑等价但措辞分叉，是典型的
回收口径漂移与漏改风险点。收口为函数内一个 `release` 闭包：统一 `for idxs` + `if i >= 0` 守卫 +
`unsafe free`，捕获 `Copy` 的 `FnFree` 句柄与 `[i64; 3]` 句柄数组，只做不可变借用，每个出口恰好调用一次。

**等价性论证（架构/安全视角）**：alloc 失败路径需跳过负句柄；一旦越过首个 `ai/bi/ci < 0` 守卫，
三个句柄必均非负，故后三路径原裸 `free` 与统一的带守卫 `free` 结果逐路径相同；成功路径仍在
`download` 后回收一次，无 double-free、无泄漏。闭包在编译期内联，无新增间接层，upload/download/
计算的调用顺序与错误码标签保持不变。

**取舍说明**：本切片 raw 仅 -1 行，核心收益不是减行而是**单一回收职责 + 消除三份会漂移的重复**，
符合「同一资源不变量只在一处表达」的 Rust 资源管理惯例；未引入 guard 结构体等更重抽象，避免为
单点回收付出样板膨胀。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` 3459 → 3458（raw -1；自 3546 累计 -88）；ncloc 26689 → 26686（-3），
files=92。

### 10.12 P1-R6 HandleKind 接通可行性审计（裁决拒绝）+ 占位句柄共用

#### 10.12.1 只读测绘：标签 ≠ 取值来源

逐栈核对 `driver.toml` 的 `handle` 标签与 driver.rs 实际 `handle()` 实现：

| 栈 | toml `handle` | 实际取值来源 |
|---|---|---|
| metal | queue | `bridge.handle_of(0) as usize`（桥句柄） |
| cuda | opaque | `bridge.handle_of(0)`（桥句柄） |
| musa | opaque | `bridge.handle_of(0)`（桥句柄） |
| opencl | queue | `devices.first()` → `*d as usize`（系统 ICD 设备指针） |
| rocm | opaque | 设备非空 → 占位 `1`，空 → `0` |
| vulkan | queue | 设备非空 → 占位 `1`，空 → `0` |
| sycl | opaque | `bridge.handle_of(0)`，`0 → 1`（桥句柄） |

`HandleKind` 目前仅在 `registry.rs` 解析（`enum_opt`）与两条断言测试中出现；driver 分派路径
**不读取**该字段。

#### 10.12.2 三视角裁决：不接通配置分派

- **信息论视角**：同一标签承载多种来源——`queue` 对应桥句柄 / ICD 指针 / 占位 1 三种实现；
  `opaque` 对应桥句柄 / 占位 1 两种。标签与实现是**多对多**，配置无法据标签选出正确取数方式，
  字段本身不携带能改变分派决策的信息量。
- **架构审计视角**：真实句柄的来源由 ctx 运行期状态决定（设备列表非空、桥符号是否存在、ICD 句柄
  是否可取）。若按 `HandleKind` 写运行期 `match` 分派，相同标签仍需各栈自己的 ctx 取数器，分支数量
  不减；反而引入「档案标签」与「代码实现」第二真相源。现有不一致已是漂移实证：vulkan 标 `queue`
  但实为占位 1，opencl 标 `queue` 但实为设备指针。
- **性能视角**：`handle()` 属设备探测/注册冷路径，非前向热路径；接通配置分派也无热路径收益。

**结论**：保留 `HandleKind` 作为描述性元数据，**不**让其参与运行期分派；不删字段（档案完整性与
将来真实句柄贯通时的文档价值），但当前不做「伪接通」。

#### 10.12.3 唯一安全去重：占位句柄共用

rocm 与 vulkan 的「设备非空 → 稳定非零占位 1，否则 0」逐字同构，抽为顶层
`placeholder_handle(count: usize)`，两壳各一行调用。opencl 的 ICD 指针、sycl 的桥句柄 `0→1`
属各自 ABI 来源，保留本地实现。

**诚实标注**：本切片是规则单点化复用，不是删除切片——ncloc 持平 26686（记账器对未变化不重复记
measure 行），raw 3458 → 3460（+2），多出的部分是 helper 的 `#[cfg]` 属性与文档注释。后续切片
应优先落在真实代码删除点，而非为复用而复用。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

### 10.13 P1-R7 version 事实单一来源化（配置驱动去重）

`native_l3!` 宏此前仍携带 `version = $version:literal` 形参，`ports()` 在档案版本缺失时回退到代码内
品牌字面量（metal=`Metal`、cuda=`CUDA`、musa=`MUSA`），与 `driver.toml` 三条 `version` 双写，
构成可漂移的第二事实副本；而 libloading 族在 R3 已统一为「版本缺失回退 `driver.name`」。

本切片删去宏的 `version` 形参，回退口径对齐 `libloading_ports`：
`driver.version` 缺失 → `driver.name`；三壳调用点去掉重复版本字面量。七栈 toml 均显式配置 version，
运行期取值不变，移除的只是不可达的字面量副本。

**保留边界复核（哪些仍必须留在 Rust，不能上提 toml）**：

- `#[cfg(feature = "...")]` 编译期门控列表：feature 在编译时由 Cargo 决定，toml 是运行期档案，
  机制上无法承载，必须保留；
- native 桥 `llm_dev_count` 等 `llm_*` 符号：自编译桥的 C ABI 契约，不是后端装配事实；
- `vendor_name` 子串归名表（intel/nvidia/amd/arm/apple 关键词）：若上提 toml，需在 archive 新增
  顶层解析管线与查找结构，registry 净增代码而 driver.rs 仅省数行，跨文件负收益；它是跨栈共享的
  闭源分类规则，维持 Rust 侧实现。

**门禁**：default / `--all-features` / 七单 feature `check` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` raw 3460 → 3460（版本串在原调用行内去除，无行增减）；ncloc 持平 26686。
本切片收益是消除第二份可漂移的版本事实副本（单一真相源），不是行数删除。

### 10.14 P1-R8 死代码 / 未引用字段专项审计（只读裁决：生产代码零删除）

对 `driver.rs` 全部 `pub(crate)/pub` 定义与 18 处 `#[allow(dead_code)]` 逐项跨仓核对引用，
把「看似未用」的项分成三类，避免误删 ABI 槽位与预留契约。

#### 10.14.1 分类清单与证据

| 类别 | 项 | 裁决依据 |
| --- | --- | --- |
| feature 子集编译缺口槽位 | Bridge 全部 `Fn*` 指针槽（count/name/handle/cap_flags/sgemm/sgemm_idx/hgemm/softmax/host_unregister/destroy/alloc/free/upload/download）、`CAP_FP16/BF16`、`device_name/handle_of/caps_of/measure`、native `enumerate/ctx/handle/measure/destroy` | `--all-features` 下均有读者；单 feature 构建对应壳未编译才被 `allow(dead_code)` 抑制，非死代码 |
| ADR-S-004 / P2-3 预留契约面 | `CopyDirection` 枚举、`NativeDriver.alloc_buffer/free_buffer` 骨架默认实现、`VendorDriver.destroy` 可选槽、Bridge L5 `alloc/free/upload/download` 缓冲原语 | 文档明确登记为计划接通批次的预留签名；现在删除，接通批次须回补 |
| 存活装配件 | `VendorProbe/VendorDriver/VendorFirmware`、`vendor_ports`、`kernel_map`、`factory`、`Op`、`driver_entry/driver_archive/c_str/host_unregister/ports/CpuDriver` | 生产装配或外部模块引用：`host_unregister←storage.rs:161`，`ports←framework.rs:348`，`CpuDriver←framework.rs:375` |

**结论**：经编译器（clippy 0 warning，未屏蔽的未用导入/变量已为零）+ 人工跨仓引用核对双重确认，
**可删除的生产死代码为 0**。`allow(dead_code)` 标记对应的是 feature 子集编译缺口与预留契约，
不是冗余实现。

#### 10.14.2 附带文档勘误（不计入 ncloc）

`src/device/README.md` 三处仍描述重构前的 `driver/` 多文件目录（`676(主)+9 子文件`、
`driver/mod.rs`），已订正为单文件 `driver.rs`（3460 行）；文件路径锚点同步更新。

#### 10.14.3 减行空间复核

配置可上提的装配事实（库路径 / probe·driver 符号 / vendor / kernel_prefix / vendor_ids /
version / handle·sync）已基本进 toml；代码内同构（切片、GEMM、回收、占位句柄）已收束。
剩余 `allow(dead_code)` 项要么是编译期门控、要么是 ABI 契约、要么是预留契约面。**单文件、不拆
native 引擎的约束下，安全减行已到硬地板**；继续降行数只能依赖将来接通批次落地预留槽位后，
回填实际实现而非删骨架，或改判「允许拆 native 引擎到独立文件」。

**门禁**：`check --workspace --all-features` 0 error；clippy
`--workspace --all-targets --all-features` 0 warning；`fmt --check` 干净；`cargo test --workspace`
538 / 23 / 128 / 36 / 18、6 ignored、0 failed；`--all-features` lib 577 passed、0 failed。

**行数复核**：`driver.rs` 3460 持平，ncloc 26686 持平；本轮为只读审计 + 文档勘误，无生产代码增减。
