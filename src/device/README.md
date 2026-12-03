# 设备层（`src/device`）架构与扩展设计文档

> 范围：`src/device/` 全部源码 + 随仓档案 `.cargo/device/device.toml`。
> 口径：标注【事实】的结论可在锚点代码中直接读到；标注【提案】的内容是面向后续落地的设计建议，不属于当前已实现行为；证据不足处标注「源码未明确体现」。
> 锚点格式：`【文件相对路径:起始行-结束行】`，行号以当前仓快照为准。

---

## 0. 现状定位与设计立场

### 0.1 当前阶段【事实】

仓内自述为「单 crate 大模型推理 / 训练框架骨架」【`Cargo.toml:6`】。`src/device` 当前落地的是**设备身份、归属目录、适配端口与注册表**这套契约；原生句柄、运行时能力探测、真实后端缓冲与内核均为 P2 占位【`src/device/framework.rs:89-92,166-169,207-220`】。

### 0.2 设计立场（本提案遵循的不变量）

1. **设备层只回答「在哪、能走哪条栈、具备什么画像」，不持有计算内核**；内核归属 `registry` 注册表【`src/device/mod.rs`】。
2. **行为轴封闭、事实轴开放**：参与 `match` 分支与资格判定的轴用枚举；厂商、型号、栈名等事实标签开放到档案。
3. **扩展走「trait 实现 + 注册表登记」，不改既有核心**；装配边界做类型擦除，单态核心不进 vtable。
4. **目录静态画像与运行时实测能力分层存储**，互不覆盖。

---

## 1. 现状盘点（事实）

### 1.1 文件与状态

| 文件 | 行数 | 状态 | 锚点 |
| --- | --- | --- | --- |
| `mod.rs` | 22 | 模块声明 + 公共再导出 | `src/device/mod.rs:1-22` |
| `device.rs` | 220 | 身份值对象 + `require_cpu` 守卫（含测试） | `src/device/device.rs:1-220` |
| `framework.rs` | 619 | 适配 trait、`Platform`、两种内置平台、能力画像、平台注册表 + 门控/绑定对账测试 | `src/device/framework.rs:1-619`；决策记录见 `docs/device-framework-architecture.md` |
| `registry.rs` | 512 | 档案条目结构、解析、校验、派生反查、栈优先级序、键白名单分组，已落地（含测试） | `src/device/registry.rs:1-512` |
| `hardware.rs` | 58 | 探测端口 `DeviceProbe` + CPU 参考实现 `CpuProbe`（含测试） | `src/device/hardware.rs:1-58` |
| `driver.rs` | 3460 | 驱动端口 `NativeDriver` + CPU 参考实现 `CpuDriver`；native 桥引擎、libload 装载器、七后端薄壳与测试全部内联单文件（不拆子文件） | `src/device/driver.rs` |
| `firmware.rs` | 96 | 上报端口 `FirmwareReport` + CPU 参考实现 `CpuFirmware` + `Health/FirmwareInfo`（含测试） | `src/device/firmware.rs:1-96` |

【事实】三模块已落地端口契约与主机 CPU 参考实现；真实 OS 枚举、FFI 上下文与实测能力仍属 P2 占位（见 §1.4、§11）。

### 1.2 已落地抽象清单

| 抽象 | 种类 | 锚点 | 职责 |
| --- | --- | --- | --- |
| `DeviceKind` | 封闭枚举 | `src/device/device.rs:11-23` | 大类：`Cpu/Gpu/Npu/Apu/Accelerator`，承载 `is_cpu()` 等行为判定 |
| `IsaPreference` | 封闭枚举 | `src/device/device.rs:37-45` | 指令集 / 原生路径偏好：`Auto/Neon/Avx2/Avx512/Sse/Vendor` |
| `Vendor` | 开放字符串值对象 | `src/device/device.rs:56-72` | 厂商分类标签；`open_label!` 生成 `as_str/Display`，小写归一，空值/大类名拒绝 |
| `DeviceId` | 值对象（可作缓存键） | `src/device/device.rs:79-84` | `kind + vendor + index`；序号区分物理实例 |
| `Framework` | 开放字符串值对象 | `src/device/framework.rs:20-43` | 原生栈标识；`open_label!` 生成 `as_str/Display`，`native` 为主机参考路径 |
| `Capability` | 能力画像结构 | `src/device/framework.rs:60-66` | 能力位掩码（`CapabilityFlag::mask` 合成）+ 共享内存、线程数 |
| `CapabilityFlag` | 封闭枚举 | `src/device/framework.rs:71-82` | 资格谓词可判定的硬件能力标志 |
| `NativeHandle` | 占位句柄 | `src/device/framework.rs:89-92` | 当前为 `usize` 零值占位 |
| `FrameworkAdapter` | 适配 trait | `src/device/framework.rs` | 栈归属、句柄、能力查询四方法 |
| `ReferencePlatform` | CPU 参考平台（私有） | `src/device/framework.rs` | 常驻；`supports = is_cpu`，捆绑主机探测 / 驱动 / 固件三端口，不受档案门控影响 |
| `BundlePlatform` | 档案驱动平台（私有） | `src/device/framework.rs` | 只认声明本栈的设备；归属快照 `kind → vendor → Capability`，三端口待对应栈落地（trait 默认 `None`） |
| `FrameworkRegistry` | 平台注册表 | `src/device/framework.rs` | 启动时装入平台，运行时按设备解析适配 / 端口；归属查询走装配期快照 |
| `Platform` | 平台 trait | `src/device/framework.rs` | 以 `FrameworkAdapter` 为超 trait，追加可选探测 / 驱动 / 上报，单次登记收口 |
| `DeviceConfig` | 活动绑定 | `src/device/registry.rs:23-35` | 运行时实例 + 选用栈 |
| `DeviceEntry` | 目录条目 | `src/device/registry.rs:42-72` | 身份轴 + 软件轴 + 画像轴字段 |
| `framework_order` | 条目派生方法 | `src/device/registry.rs:81-87` | 最优栈居首、其余保序的登记优先级，供注册表回退选择排序 |
| `DeviceArchive` | 档案聚合 | `src/device/registry.rs:100-234` | 活动绑定 + 设备登记表，含解析/校验/合并 |

### 1.3 已落地的架构决策【事实】

- **三轴正交**：身份轴（`kind/vendor/model`）、软件轴（`frameworks/optimal_framework`）、画像轴（`arch/dtypes/isas/容量/算力/accelerator`）互不存冗余字段；反向关系全部派生【`src/device/registry.rs:1-12,154-182`】。
- **闭开二分**：`DeviceKind/IsaPreference/CapabilityFlag` 封闭并由 `name_enum!` 同源生成 `as_str/from_name/Display`【`src/device/device.rs:25,47`】；`Vendor/Framework` 开放字符串，由 `open_label!` 同源生成 `as_str/Display`，解析归一复用 `parse_open_label`【`src/std/name.rs`】【`src/device/device.rs:56`】【`src/device/framework.rs:20`】。
- **目录层 / 运行时层分离**：`DeviceEntry` 存静态目录画像；`Capability` 留给适配器运行时上报【`src/device/registry.rs:37-40`】【`src/device/framework.rs:171,207-220`】。
- **依赖倒置**：上游 `Context` 只持 `Option<Arc<dyn FrameworkAdapter>>`，不依赖具体厂商【`src/context.rs`】；中立接缝 `ExecutionContext` 只暴露 `device()`【`src/api/mod.rs`】。
- **编译门控与档案归属正交**：`compiled()` 回查栈档案的 feature 名与平台约束，编译期 `cfg!` 判定收敛在 `feature_enabled()` 一处；档案列哪些栈是归属事实，是否随产物链接是构建事实【`src/device/framework.rs:226-248,272-307`】。
- **最优栈闭环**：`optimal_framework` 不仅参与校验，还经 `framework_order()` 排到同设备栈清单最前（stable，其余保序）；注册表回退选择即按此优先级，无需为厂商写代码分支【`src/device/registry.rs:81-87`】【`src/device/framework.rs:254-290`】。
- **装配期校验闭环**：键白名单、身份去重、最优值回表对账、未知精度/大类拒绝【`src/device/registry.rs:108,185-225,256-280`】。

### 1.4 当前缺口（占位证据）

| 缺口 | 证据 |
| --- | --- |
| 原生句柄未落地，恒返回零值 | `src/device/framework.rs:179-182` |
| 能力为档案静态派生，无运行时实测 | `src/device/framework.rs:171,207-220` |
| 无厂商原生适配，仅内置 `ReferencePlatform` / `BundlePlatform` | `src/device/framework.rs` |
| 档案未登记 feature 的栈不挂门控，装配时不注册 | `src/device/framework.rs:226-248,272-307` |
| 目录匹配只到 `kind+vendor`，型号段未在运行时接通 | `src/device/registry.rs:140-149` |
| CPU 平台三端口已捆绑入注册表；加速器平台仅归属适配，probe/driver/report 待对应栈补齐；OS 枚举与 FFI 仍属 P2 | `src/device/framework.rs:190-218,346-360` |
| 设备下层 `Backend` 关联类型无具体实现 | `src/tensor.rs:175-183`；测试桩见 `src/tensor.rs:260-264` |

---

## 2. 设计目标（可度量）

| 编号 | 目标 | 度量口径 |
| --- | --- | --- |
| G1 | **新型号 / 新厂商纯配置接入**：已有硬件栈范围内，追加档案条目即可被识别、归属、选核 | 不改 Rust 源码；新条目通过既有 `validate` 不变量 |
| G2 | **新硬件栈最小代码面**：接入一条全新栈时，代码集中在一个适配/后端实现 + 一组内核登记，核心抽象零修改 | 既有 trait、注册表、档案解析代码不变更 |
| G3 | **长期防腐**：设备数增长不导致核心出现厂商 `match`、重复画像字段、散落硬编码表 | 新增设备不修改 `device.rs`/`registry.rs`/`framework.rs` 核心文件 |
| G4 | **性能**：装配边界外保持零成本；视图零拷贝、资源池化、编译期单态；vtable 只出现在装配边界 | 泛型核心不进 vtable（沿用现有 `KernelOp/Forward` 约定） |
| G5 | **质量**：装配期失败、降级回退可复算、错误显式、对拍可验 | 档案校验 + oracle 回退 + `FrameError` 通道 + 分层测试 |
| G6 | **代码量收敛**：通用探测/装载/簿籍机制在核心实现一次，各栈只填差异部分 | 单栈适配代码行数随栈线性，不随算子数/卡数平方膨胀 |

---

## 3. 目标态总体架构【提案】

### 3.1 分层与职责边界

```text
L1 身份层      device.rs        DeviceId / DeviceKind / Vendor / IsaPreference / require_cpu
L2 目录层      registry.rs      DeviceEntry 档案条目 / 解析 / 校验 / 派生反查（现状保留）
L3 探测层      hardware.rs      DeviceProbe 端口 + CpuProbe 参考实现；OS 枚举回填属 P2
L4 驱动资源层  driver.rs        NativeDriver 端口 + CpuDriver 参考实现；FFI 上下文/队列属 P2
L5 固件实测层  firmware.rs      FirmwareReport 端口 + CpuFirmware 参考实现；版本/实测属 P2
L6 平台装配层  framework.rs     Platform 捆绑（适配+探测+驱动+上报）+ FrameworkRegistry
L7 后端张量层  tensor.rs Backend  跨层：缓冲/后端张量关联类型，单态内核经装配桥降为 TensorView
```

依赖方向（自上而下，下层不反向引用上层）：

```text
registry.rs ──► device.rs
hardware.rs ──► device.rs
driver.rs   ──► framework.rs, device.rs
firmware.rs ──► framework.rs, device.rs
framework.rs──► registry.rs, device.rs, hardware/driver/firmware 三端口
Context ──────► framework.rs（Arc<dyn FrameworkAdapter>）
dispatch ──────► device.rs（OpKey.device 携带 DeviceId）
```

### 3.2 运行时数据流（目标态）

```text
device.toml 档案条目
   │  from_table + validate（装配期静态校验）
   ▼
hardware::probe() 枚举本机设备 → 型号回填 → 匹配 DeviceEntry
   │  （探测结果作为 overlay 覆盖目录估算值）
   ▼
FrameworkRegistry 按 compiled() 门控装入 Platform 捆绑（adapter + 可选 probe/driver/report）；条目内栈按 framework_order() 以最优栈优先序登记
   │  resolve(device, declared_framework)：声明栈优先，回退按档案最优栈优先序
   ▼
Context 绑定平台暴露的 FrameworkAdapter；Capability 由 firmware 实测校正
   ▼
OpKey{ kind, device: DeviceId, dtype, layout } 进入 dispatch 选核
   ▼
单态后端内核 ──装配桥──► Arc<dyn Kernel> 注册表（现状 HostKernel 范式）
```

---

## 4. 核心抽象设计【提案】

### 4.1 保留现状的抽象

`DeviceId`、`DeviceKind`、`Vendor`、`Framework`、`Capability`、`CapabilityFlag`、`FrameworkAdapter`、`DeviceEntry/DeviceArchive` 维持现有定义；新设计只在其外侧补充探测、驱动、实测三段端口，不重写既有字段。

### 4.2 设备后端端口：与 `Backend` 对齐的关联类型体系

现状张量后端抽象：

```rust
pub trait Backend: 'static + Send + Sync {
    type Buffer: Send + Sync;
    type Tensor<E: Scalar>: BackendTensorLike<E>;
    fn device_id(&self) -> DeviceId;
}
```
【`src/tensor.rs:175-183`】

【提案】设备层补一个资源生命周期端口，与 `Backend` 成对出现；`Backend` 管张量/缓冲，设备端口管设备句柄、流与分配：

```rust
/// 设备资源后端：一条原生栈实现一份实例；句柄/队列/分配在此收口。
pub trait DeviceBackend: 'static + Send + Sync {
    /// 该后端绑定的运行时实例标识。
    fn device_id(&self) -> DeviceId;

    /// 运行时实测能力（覆盖档案静态画像）；探测不到时回退目录值。
    fn capability(&self) -> Capability;

    /// 分配一块设备缓冲；对齐/容量由调用方给出，返回后端缓冲句柄。
    fn allocate(&self, bytes: usize, align: usize) -> Result<Self::Buffer>;

    /// 一条命令流；复用 pipeline 层既有 Stream 端口签名。
    fn stream(&self) -> Result<Arc<dyn Stream>>;
}
```

设计约束：

- **关联类型而非泛型入参**：`Buffer` 由实现侧定型，避免在端口层泄漏具体指针类型；跨后端边界仍经 `TensorView` 擦出（沿用 `BackendTensorLike` 出口约定【`src/tensor.rs:160-166`】）。
- **对象安全边界**：`DeviceBackend` 自身可进 `Arc<dyn ...>`（方法无泛型入参、不返回泛型）；单态算子核心仍走 `KernelOp<B, E>`，不进 vtable【`src/prof/operator.rs:222-227`】。
- **上界克制**：只要求 `'static + Send + Sync`；精度/能力约束由资格谓词在选核侧施加，不塞进设备后端上界。

### 4.3 `FrameworkAdapter` 的扩展点（现状四方法 + 生命周期）

现状方法【`src/device/framework.rs:94-104`】：`framework / supports / native_handle / capability`。

【提案】后续按需补充，不破坏既有契约：

```rust
pub trait FrameworkAdapter: Send + Sync {
    // —— 现状保留 ——
    fn framework(&self) -> &Framework;
    fn supports(&self, device: &DeviceId) -> bool;
    fn native_handle(&self, device: &DeviceId) -> Result<NativeHandle>;
    fn capability(&self, device: &DeviceId) -> Capability;

    // —— 提案：生命周期与健康，由 firmware/driver 段填充 ——
    fn driver(&self) -> Option<&dyn DeviceBackend> { None }
    fn health(&self) -> Result<Health> { Ok(Health::Healthy) }
}
```

`Health` 为新增小值对象（`Healthy / Degraded { reason } / Offline`），错误仍走 `FrameError` 通道。默认实现保证既有平台实现不加方法也能编译。

### 4.4 三个空模块的职责与接口【提案】

> 以下划分依据模块命名、`framework.rs:3` 注释（句柄创建/能力查询/底层调用入口）与 `registry.rs:11-12` 注释（真实句柄、运行时能力、内核注册属后续阶段）；源码未明确体现三者最终接口形态。

#### 4.4.1 `hardware.rs` —— 探测层

职责：枚举本机可见设备、识别型号、区分多卡序号，把运行时实例回填到目录画像。

```rust
/// 探测到的一台物理设备；型号用于目录精匹配，序号是实例地址。【已落地：`src/device/hardware.rs`】
pub struct DetectedDevice {
    pub id: DeviceId,
    pub model: Option<String>,
}

pub trait DeviceProbe: Send + Sync {
    /// 枚举本机可见设备；不可用栈返回空列表，不报错中断装配。
    fn probe(&self) -> Result<Vec<DetectedDevice>>;
}
```

衔接点：
- 匹配优先走 `DeviceArchive::device(kind, vendor, model)` 三参精匹配【`src/device/registry.rs:147-149`】；未识别型号回退 `find()` 的 `kind+vendor` 宽匹配【`src/device/registry.rs:140-142`】。
- 探测结果只做 overlay：目录估算容量被实测值覆盖，画像轴字段结构不变。

#### 4.4.2 `driver.rs` —— 驱动 / 库资源层

职责：原生库加载、句柄生命周期。命令流 / 流队列属 P2 接线边界，骨架期未落地（`src/context.rs:3-4` 注释：不在上下文预埋休眠设施）；设备端口不回引 pipeline（保持单向分层）；流工厂待 `DeviceBackend`（§4.2）落地时再挂接。

```rust
/// 一条原生栈的驱动实例；持有库句柄 / 上下文生命周期。【已落地：`src/device/driver.rs`】
pub trait NativeDriver: Send + Sync {
    /// 是否管理给定设备。
    fn supports(&self, device: &DeviceId) -> bool;
    /// 装载/懒初始化原生上下文；重复打开幂等，失败返回明确的 `FrameError`。
    fn open(&self, device: &DeviceId) -> Result<()>;
    /// 句柄出口；未开放或不支持时返回设备错误。
    fn handle(&self, device: &DeviceId) -> Result<NativeHandle>;
}
```

衔接点：
- 内存分配 / 池簿籍属 P2 预留：骨架期未在上下文预埋池槽（`src/context.rs:3-4`）；真实指针 / VA 由后端驱动托管，尺寸类簿籍待后端落地后接入。
- 句柄所有权与 `Send/Sync` 约定随驱动实现显式论证（见 6.4）。

#### 4.4.3 `firmware.rs` —— 固件 / 实测层

职责：驱动与固件版本、健康状态、运行时能力实测，校正静态画像。

```rust
/// 驱动 / 固件版本快照；读不到的条目留 None。【已落地：`src/device/firmware.rs`】
pub struct FirmwareInfo {
    pub driver_version: Option<String>,
    pub firmware_version: Option<String>,
}

pub trait FirmwareReport: Send + Sync {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo>;
    fn health(&self, device: &DeviceId) -> Result<Health>;
    /// 实测能力：线程数、共享内存、可用显存；测不到的条目回退档案画像 `fallback`。
    fn measure_capability(&self, device: &DeviceId, fallback: &Capability) -> Capability;
}
```

衔接点：`Capability` 结构已预留 `shared_mem_bytes/max_threads` 字段，当前由 `Capability::from(&DeviceEntry)` 填充精度标志；实测层只覆盖可测得字段，不新增画像轴。

### 4.5 平台捆绑装配（已落地）

`FrameworkRegistry::from_archives(&DeviceArchive, &FrameworkArchive, &DriverArchive, &FirmwareArchive)` 以 [`Platform`] 为装配单元：一条栈 = 一个 `Platform`（自身实现 `FrameworkAdapter`），探测 / 驱动 / 上报三端口收敛为 `Ports` 聚合（未落地为 `None`）。两种内置平台按不变量分型：`ReferencePlatform` 常驻 CPU 参考路径并捆绑全套参考实现；`BundlePlatform` 按 `compiled()` 门控登记，归属与能力在装配期收敛为 `kind → vendor → 画像` 快照（`HashMap` 按键直取，不回扫档案）。每栈的 L3 端口由 `driver.toml` / `firmware.toml` 配置驱动生成（`ports_for` 按栈名取驱动 / 固件条目装配；未登记驱动的栈端口留空）。

```text
from_archives(&device, &frameworks, &drivers, &firmwares)
  ├─ 注册 ReferencePlatform：native 适配 + Ports{CpuProbe, CpuDriver, CpuFirmware}，supports = is_cpu
  ├─ BundlePlatform::all() 一趟扫描按栈分桶 → 按 compiled() 门控登记（桶序 = 最优栈优先序）
  │    └─ ports_for(driver, firmware, ownership)：配置驱动生成三端口（骨架期占位，P2 按 binding 填 FFI）
  └─ 探测结果 overlay 进上下文、实测能力校正 Capability —— P2 接通
```

新增栈只实现一个 `Platform` 并调一次 `register`，不改注册表遍历与解析逻辑；适配 / 端口查询均经 `platform_for(device, Option<&Framework>)` 收口，`resolve` = 声明栈命中 → 回退 `select`。骨架期端口占位语义与 `placeholder_handle` 一致：探测不枚举（空列表）、驱动归属内占位句柄 / 归属外 `UnsupportedDevice`、固件版本留空 / 健康常驻 / 能力回退档案，不伪接通；真实 FFI（cudarc / objc2-metal / libloading 三分族）属 P2，届时只改 `ports_for` 内部原语，不改装配。

---

## 5. 配置驱动设计

### 5.1 档案三轴（现状复用，不新增轴）

| 轴 | 字段 | 锚点 | 配置可否决定 |
| --- | --- | --- | --- |
| 身份 | `kind / vendor / model` | `registry.rs:44-48` | 可 |
| 软件 | `frameworks / optimal_framework` | `registry.rs:49-52` | 可；最优栈决定登记与回退优先级序 |
| 画像 | `arch / memory_mb / compute_units / compute_tops / dtypes / isas / optimal_dtype / optimal_isa / accelerator` | `registry.rs:54-71` | 可（目录估算；实测由固件层校正） |

### 5.2 新设备档案模板【提案，字段名沿用现状】

```toml
[[devices]]
kind = "gpu"                 # 封闭枚举：cpu/gpu/npu/apu/accelerator
vendor = "futurechip"        # 开放标签，小写归一；勿写 "cpu"
model  = "FC-1000"           # 目录 SKU，英文
frameworks = ["future_rt"]   # 开放栈名；是否可执行由 feature 门控把关
optimal_framework = "future_rt"   # 多栈时显式指定；单栈可省略（自动兜底）
arch = "fc-v2"
memory_mb = 24576
compute_units = 64
accelerator = "tensor_core"
dtypes = ["f32", "f16", "bf16", "i8"]
isas = ["vendor"]
optimal_dtype = "f16"
optimal_isa = "vendor"
```

兜底规则已落地：清单仅一项时省略最优值自动取该项；空清单返回 `None`【`src/device/registry.rs:321-323`】。

### 5.3 决策归属：纯配置 vs 必须写代码

| 决策 | 纯档案可改 | 依据 / 缺口 |
| --- | --- | --- |
| 识别新厂商标签 | 是 | `Vendor` 开放字符串【`device.rs:64-72`】 |
| 登记新型号及其画像 | 是 | 条目级追加，`validate` 自动对账【`registry.rs:178-219`】 |
| 登记设备支持的栈清单与最优栈 | 是 | `frameworks/optimal_framework`；最优栈经 `framework_order()` 置顶回退序【`registry.rs:49-52,81-87`】 |
| 登记精度/ISA/容量/算力/加速单元 | 是 | 画像轴字段【`registry.rs:54-71`】 |
| 切换活动设备与栈 | 是 | `[active]` 段【`registry.rs:111-123`】 |
| 让一条新栈真正可执行 | 否 | 需档案 feature 条目 + 门控表分支 + 驱动/后端实现 + 内核登记；`compiled()` 未命中则不注册【`framework.rs:226-248`】 |
| 真实句柄 / 队列 / 设备内存 | 否 | `native_handle` 当前零值占位【`framework.rs:179-182`】 |
| 运行时能力实测 | 否 | 待 firmware 探测落地【`framework.rs:171,207-220`】 |
| 新算子族行为轴 | 否 | `DeviceKind` 为封闭枚举；超出五类的新大类需改代码并补名表 |

### 5.4 校验不变量（现状复用）

新增条目必须通过既有校验，不在设备层另写一套：

- 键白名单 14 项（条目）+ 根段 / `[active]` 两段命名清单，拼写漂移装配期报错【`registry.rs:256-280`】；
- 白名单职责边界：只拒绝多余键；必填性与类型解析由 `parse_device` 的 typed 抽取承担（`required_str` / `enum_list` / `enum_opt`），不在白名单层重复表达；当前不上通用 schema 引擎或反射式字段派生——稳定 Rust 无字段反射，schema 驱动会把编译期类型锚定退化为运行时擦除，骨架阶段成本不抵收益。
- `(kind, vendor, model)` 唯一【`registry.rs:193-198`】；
- `optimal_framework / optimal_dtype / optimal_isa` 必须落在支持清单内【`registry.rs:208-223,326-340`】；
- 档案 meta 段走 schema 版本核对【`src/meta.rs`】。

【提案】每新增一类设备档案，配套一条负向用例（越界最优值、未知键、重复条目），沿用仓内 `rstest!` 登记方式【`src/device/registry.rs:354-512`】。

### 5.5 配置层级与不可变边界

【提案】沿用现有合并方向：`Default → 档案 overlay → 探测 overlay`，装配期一次性 `resolve` 后进入上下文；运行期配置不可变，热更新不进入本层。现状 `ProfileConfig::merge` 与档案 `merge_by_key` 已提供按键整条覆盖的合并范式【`src/device/registry.rs`】【`src/profile.rs`】。

### 5.6 跨档案引用完整性契约（已落地）

六档案各管一层事实，`ProfileConfig::resolve` 在逐档案 `validate` 之后再做跨档案对账 `reconcile`，对标 JSON Schema 的 `$ref` 解析 + 外键约束 + `additionalProperties:false`：

| 档案 | 层 | 职责 |
| --- | --- | --- |
| `device.toml` | 身份/归属/画像 | 设备目录与静态画像；`frameworks` 为开放标签 |
| `framework.toml` | L1/L2 | 编译门控 + 绑定依赖 + 链接模式 + 接通阶段 |
| `driver.toml` | L3 | 探测/驱动原语 + 库名/符号 + 句柄类别 |
| `firmware.toml` | L3 | 版本/健康/能力实测映射 |
| `operators.toml` | L4 | 算子签名 + 策略偏好链 + 回退链 |
| `registry.toml` | L4 | 内核实现 ↔ 算子族/后端/策略绑定 |

强引用约束（`reconcile`，违例装配期报错）：

- 内核 `kind` 必须落在 `operators.toml` 已登记算子族内（`OpKind::from_name` 对未知名字回退 `Custom`，故必须显式对账，拼写漂移不被静默吞掉）；
- 内核 `backend` 必须是 `native` 或 `framework.toml` 已登记栈；
- 内核 `dtypes` 必须落在算子精度集合内（空集合随输入精度不限）；`strategy` 必须落在算子偏好链内（空链等价 `[reference]`）；
- `driver.toml` / `firmware.toml` 条目 `name` 必须是已登记栈；
- 驱动符号绑定族 ↔ 链接模式一致：`cudarc` / `libloading` ↔ `dynamic-loading`，`objc2-metal` ↔ `system-framework`。

开放标签例外：`device.toml` 的 `frameworks` 声明设备能力，可指向尚未登记的栈（如 `odnn/zdnn/coreml/cann/musa` 等真实后端家族，待后续接入），不参与强引用约束；是否可执行仍由 `compiled()` 门控把关。

档案内结构不变量（`validate`）：名非空唯一；`arch_flags` 同段 `min` 唯一（重复 min 让“最高命中”语义歧义）；库平台分表键必须是已知 `TargetPlatform`（`linx` 等拼写漂移解析期暴露）；libloading 族必须给库名；兜底内核每族至多一个；meta 段 schema 版本核对。

能力代际映射事实准确性（`firmware.toml`，依据 NVIDIA Compute Capability 官方表）：CUDA `sm70→fp16+tensor_core`、`sm75→int8`、`sm80→bf16`、`sm89→fp8`；ROCm gfx 分 CDNA/RDNA 两支非线性序、OpenCL 半精度可选（`CL_DEVICE_HALF_FP_CONFIG`），二者不做错误的线性/无条件兜底，`arch_flags` 留空待运行期实测；Metal fp16 全家族（Apple1+）、bf16 自 Apple9（M3）门控。静态画像（`device.toml`）与运行期实测（`firmware.toml`）两层不混，对标 Vulkan ICD “驱动声明的 API 版本不代表本机硬件能力，须运行期查询” 的设计立场。

L4 内核装配（配置驱动，已落地）：`register_kernels(dispatcher, &KernelArchive, device, &FrameworkArchive, factory)` 按 `registry.toml` 逐条登记——`backend` 门控（native 常驻，其余经 `compiled()` 判本机 feature）、注入工厂按 `name` 实例化、`fallback` 决定族兜底 / 精确键双轨、`dtypes` 精确键逐档登记。工厂以函数契约 `KernelFactoryFn` 注入（参考档 `reference_factory` 由宏按 (键, 类型) 清单展开 match，是一次性代码原语），装配循环与具体后端解耦：新增后端只注入其工厂、新增内核只改档案 + 工厂键，遍历 / 门控 / 双轨逻辑不动。`register_reference` 读随仓档案配置驱动登记（不再硬编码 14 类型清单）；`assemble_dispatcher` 用 `profile.kernels` + `profile.frameworks` 装配。工厂未提供的内核名骨架期跳过，不伪接通。

Metal 后端（P2 已落地，配置读 Lib 动态接通；无 metal 专属代码文件、无手写着色器）：通用厂商库执行器 `src/device/driver.rs` 按 `Objc2Metal` 绑定族接通 Apple GPU，接通方式完全由配置声明——**配置读 Lib**：`driver.toml` metal 条目 `library` 字段声明 MPS 框架动态库路径（macOS 分支），执行器经 `libloading` 运行期 `dlopen` 装载（`metal-mps` feature 拉 `libloading`，非编译期链接）；**配置读类名**：`registry.toml` 的 `mps` 字段声明每算子调用的厂商预置内核类名（matmul→`MPSMatrixMultiplication`、softmax→`MPSMatrixSoftMax`），执行器经 Objective-C 运行期 `AnyClass::get` 按名查类 + `msg_send` 调用 Apple 已编译优化的内核。主机侧纯 Rust FFI 只做 Shared `MTLBuffer` 上下行 + 命令编码，内核本体是 Apple 二进制，数值与主机 oracle 在 f32 容差内一致。L3：`MetalProbe` 经 `MTLCopyAllDevices` 枚举真实 GPU、`MetalDriver` 句柄取 `registryID`（非零）、`MetalFirmware` 报 Metal / 健康 / 实测 fp16（Apple9 起 bf16）。`registry.toml` 登记 2 条 `backend="metal-mps"` 精确键（matmul=vendor、softmax=vectorized）；`assemble_dispatcher` 双趟——native 参考挂 active 设备、MPS 精确键挂 `gpu:apple:0`，cpu 走参考、gpu 命中厂商内核；未被 MPS 覆盖的算子回退 native 参考（同样零着色器）。`framework.toml` metal / metal-mps 状态均 `preview`，依赖 feature 与 `Cargo.toml` 对账。其余栈接通状态见文末验证矩阵：rocm 仍骨架 P2，vulkan / sycl / musa 已真机对拍（单算子 f32 matmul）。

CUDA 后端（P2 已落地，配置驱动厂商库内核；无 cuda 专属代码文件、无手写 CUDA C++/PTX）：`driver.rs` 增 `cuda` 模块（与 metal 模块并列，按 `Cudarc` 绑定族分派，通用执行器多后端化而非新增后端文件）。L3 经 `cudarc` 真实 FFI——`CudaProbe` 调 `cuDeviceGetCount`/`cuDeviceGetName` 枚举 NVIDIA GPU、`CudaDriver` 句柄取设备序号（非零）、`CudaFirmware` 报 CUDA/健康/实测 fp16。L4 **配置读函数名**：`registry.toml` 的 `cublas` 字段声明 cuBLAS 预置内核函数名（matmul→`cublasSgemm`），执行器经 `cudarc::cublas` 调 NVIDIA 已编译优化的 GPU 内核，行主序 C=A·B 经列主序转置等价式（a=B、b=A、m/n 互换）落地，数值与主机 oracle 在 f32 容差内一致。`registry.toml` 登记 1 条 `backend="cuda"` 精确键（`KernelEntry` 增 `cublas` 字段）；`assemble_dispatcher` 增趟挂 `gpu:nvidia:0`，cpu 走参考。`cudarc` feature `cuda-13000` 适配 CUDA 13（运行库经 `fallback-dynamic-loading` 运行期 dlopen，构建机无需 CUDA SDK；win 须 CUDA `bin\x64` 在 PATH）。win RTX A3000 真机 6 测试全绿。

OpenCL 后端（P2 L3+L4 已落地，配置读 Lib + opencl.toml 内嵌 native 桥；无 opencl 专属 .rs 装载文件）：L3 沿用 libloading 直读 `opencl.toml` `[driver]` 声明的系统 ICD（windows `OpenCL.dll` / linux `libOpenCL.so.1` / macOS OpenCL.framework），按 `probe_symbols`/`driver_symbols` 声明的符号名完成 GPU 枚举、队列句柄、固件健康与 fp16 实测。L4 复用 metal/cuda/musa/sycl 同一 `native` 引擎：`opencl.toml` `source` 内嵌 OpenCL C API 桥 + OpenCL C 内核，`[build.windows/linux/macos]` 声明编译配方，运行期按 sha1 缓存编译为动态库再 dlsym 统一契约（`llm_dev_count`/`llm_dev_name`/`llm_dev_handle`/`llm_cap_flags`/`llm_sgemm`/`llm_hgemm`/`llm_sgemm_idx`，缓冲族 `llm_alloc`/`llm_free`/`llm_upload`/`llm_download`/`llm_destroy`；登记表按索引持有独立 `cl_mem`，上下行经阻塞 `clEnqueueWriteBuffer`/`ReadBuffer`）；桥内再动态解析 OpenCL 符号，因此**编译只需 C++ 编译器，不需要 OpenCL SDK / 头文件 / OpenCL.lib**。`registry.toml` 登记 1 条 `backend="opencl"` 精确键（`KernelEntry` 增 `opencl` 字段 = `sgemmXe`），`native_l4!` 宏展开 `opencl_factory`，`assemble_dispatcher` 挂 `gpu:intel:0`（与 sycl 同为 vendor 档、注册序靠后，故 oneAPI 缺失导致 sycl 桥不可用时自动由 opencl 兜底）。内核选型沿用 llm.u 在 UHD750 上约 20 组形状的实测结论：Intel 大矩阵 `sgemm_xe`（BM=128/BN=64、每线程 8×8、BK=16、SG8、1D N-fastest swizzle），小矩阵 16×16 baseline，其他厂商 `sgemm_block`；context/queue/program/kernel 进程级单例，A/B/C 设备缓冲按容量复用。**win UHD750 实测**（release，`bench_opencl`，avg / min-of-N）：64³ 87.9µs/64.0µs（8.2 GF/s）、256³ 178.0/174.3µs（192.5 GF/s）、512³ 925.1/856.2µs（313.5 GF/s）、1024³ 5.4/5.32ms（403.4 GF/s）、2048³ 37.4/36.98ms（464.6 GF/s）、4096³ 276.9/272.2ms（504.8 GF/s）；同机 native CPU 参考仅约 20 GF/s（`bench_cpu`：256³ 1.7ms、1024³ 106.1ms），即 L4 接通带来 **20–25× 加速**，与 oneMKL SYCL 桥（4096³ 528 GF/s）同量级达 95%，256³/512³ 反超（192.5 vs 156、313.5 vs 230）。排除项（真机对拍 / 实测证据）：`CL_MEM_USE_HOST_PTR` 不保证 kernel 写回对主机指针可见（须 map 才有一致性保证），该零拷贝捷径在对拍中读出全零，且相对设备缓冲 + DMA 无可观收益，已剔除；非阻塞 H2D/D2H 提交在 Intel 驱动上引入额外调度开销，保留阻塞拷贝 + 单次 `clFinish`。Mac 侧 `opencl_matmul_matches_reference` 同时覆盖 Apple GPU 的 `sgemm_block` 与 baseline 路径。

验证矩阵（业界顶尖基线）：Mac `cargo test --lib` 默认 403 通过；`--features metal` 含 3 例 Metal 真机探测 / 驱动 / 固件；`--features metal-mps` 另含 5 例配置读 Lib 装载 + MPS 厂商内核数值对拍 + 配置事实源 + 生产装配双设备路由。**win 真机**（192.168.0.65，RTX A3000 12GB + Intel UHD Graphics 750，CUDA 13.3，经 SSH 远程）`cargo test --features cuda,opencl --lib` **410 通过 0 失败**——含 6 例 CUDA cuBLAS 真机接通（探测 / 驱动 / 固件 / matmul 对拍 / 生产装配 / 配置事实源）+ 4 例 Intel OpenCL 核显接通（配置读 Lib / 探测含 Intel / 驱动句柄 / 固件）；骨架语义测试改用仍占位的 rocm 族。`cargo clippy --features cuda,opencl --lib -- -D warnings` 代码零告警；`cargo fmt --check` 过；`cargo test -p testkit` 参考对拍 harness 经配置驱动 `register_reference` 复用。仅 rocm 仍骨架占位（`backends-all` 全编译）。

**三栈真机对拍补验（2026-12-02，单算子 f32 matmul 口径，桥按需编译缓存）**：
- **MUSA**（sha1 容器，MTT S4000 48GB，驱动 5.2.0-server，mcc 5.2.0 / libmublas 1.13.0 / libmusart 5.2.0）：`cargo test --features musa --lib` **488 passed / 6 ignored / 0 failed**；driver 段 11 passed，含 5 例 musa 真机（探测枚举 / 句柄 / 固件 / matmul muBLAS 对拍 / 生产装配）+ 配置事实源；桥 `libmusa_bridge.so`（mcc `-x musa`，链 mublas/musart）缓存于 `$TMPDIR/llm-native/musa/`；hgemm 桥符号在位。
- **SYCL**（Win，Intel UHD Graphics 750，oneAPI 2026.0 icx-cl 2026.0.0，mkl_sycl_blas_dll / mkl_sycl_dll / mkl_core_dll / mkl_tbb_thread_dll 在位）：`cargo test --features sycl --lib device::driver` **8 passed / 0 failed**，含 3 例 sycl 真机（配置事实源 / oneMKL row-major gemm 对拍 / 生产装配）；桥 `sycl_bridge.dll`（icx-cl `/fsycl`）缓存于 `%TEMP%\llm-native\sycl\`；设备探针经 OpenCL 后端枚举到 2 枚 UHD750，**无 level-zero 设备**。
- **Vulkan**（Win，SDK 1.4.363.1，物理设备 UHD750 + RTX A3000）：`cargo test --features vulkan --lib device::driver` **8 passed / 0 failed**，含 3 例 vulkan 真机（配置事实源 / compute shader GEMM 对拍 4 组形状 / 生产装配）；桥 `vulkan_bridge.dll`（cl `/LD`，链 vulkan-1.lib，内嵌 SPIR-V）缓存于 `%TEMP%\llm-native\vulkan\`；桥设备表仅选到 UHD750（A3000 未入可用 compute 设备）。
- **OpenCL**（Win，Intel UHD Graphics 750 NEO，`OpenCL.dll` 运行期 dlsym ICD）：`cargo test --features opencl --lib device::driver` **10 passed / 0 failed**，含缓冲族回环（alloc→upload→download→free，f32 16 元素一致）与索引链路 GEMM（3×4×2 sin/cos，download 对账 `host::matmul`）；桥 `opencl_bridge.dll`（cl `/LD`，无 OpenCL.lib）缓存于 `%TEMP%\llm-native\opencl\0125ab4068907a80\`，导出表核实设备族 4 + 算子 `sgemm/hgemm/sgemm_idx` + 缓冲族 5 共 12 符号；选核 / 绑参 / 提交复用 `select_kernel`/`set_gemm_args`/`launch_gemm` 同一辅助。
- **Win 合并回归** `--features cuda,opencl,sycl,vulkan --lib device::driver`：**25 passed / 0 failed**（cuda 6 + opencl 7 + sycl 3 + vulkan 3 + 中立桩 6），既有栈未破。
- **受限口径**：缓冲族 `alloc/free/upload/download/destroy` 与 `sgemm_idx` 已回填 cuda / musa / sycl / vulkan / opencl；opencl 无 softmax（标准 OpenCL 生态无厂商 DNN C ABI，红线不手写 kernel）走 reference 兜底；无后端 `Backend::Tensor` 对象，GPU 仍走擦除 `dyn Kernel` 轨；rocm 仍骨架占位——L3 HIP 枚举（`hipGetDeviceCount`/`hipDeviceGetName`）真实走 libloading，L4 rocBLAS 桥接口契约（hipMalloc/hipFree/hipMemcpy + `rocblasSgemm` 列主序对换）以档案预留于 `rocm.toml`，无 AMD 设备 / ROCm 工具链前不回填算子符号、不预埋未验证 kernel。

**跨后端一致性矩阵（P2-16 harness，`testkit/src/cross.rs`）**：共享 f32 matmul 形状清单在 `verify.toml [cross.shapes]`（2×3×2 / 16³ / 64³）；runner 遍历 `backend_factories()` 各已编译栈，命中厂商精确键才与主机参考档 oracle 双跑对账，桥缺失 / 回退 cpu 参考档记 `Skipped` 不计失配；`CrossReport` 按「栈 × 形状」记录 matched / skipped / failed 与 max_abs / max_rel，`summary()` 一行式供日志定位。f16 hgemm 对拍仍由各栈驱动单测按精度容差覆盖。

矩阵实测（f32 matmul，max_abs / max_rel，容差内 matched）：

| 栈 / 设备 | 2×3×2 | 16³ | 64³ |
| --- | --- | --- | --- |
| cpu-reference（基线） | 0 / 0 | 0 / 0 | 0 / 0 |
| Metal `gpu:apple:0`（MBP M5 Pro） | 1.118e-8 / 4.360e-7 | 1.192e-7 / 5.222e-5 | 1.103e-6 / 6.930e-4 |
| CUDA `gpu:nvidia:0`（Win A3000） | 0 / 0 | 1.192e-7 / 7.288e-6 | 1.222e-6 / 1.360e-4 |
| OpenCL `gpu:intel:0`（Win UHD750） | 1.118e-8 / 4.360e-7 | 1.192e-7 / 5.222e-5 | 1.222e-6 / 1.360e-4 |
| SYCL `gpu:intel:0`（Win UHD750，oneAPI setvars） | 1.118e-8 / 4.360e-7 | 1.192e-7 / 5.222e-5 | 1.222e-6 / 1.360e-4 |
| Vulkan `gpu:intel:0`（Win UHD750） | 1.118e-8 / 4.360e-7 | 1.192e-7 / 5.222e-5 | 1.222e-6 / 1.360e-4 |

- 本机 MBP：`cargo test -p testkit --features llm/metal-mps cross::`；Win 四栈：`cargo test --offline -p testkit --features llm/<cuda|opencl|sycl|vulkan> cross::`（SYCL 须先注入 `setvars.bat`）。四栈各 `matched=6 skipped=0`，driver 段既有对拍同轮复核 cuda 12 / opencl 13 / sycl 9 / vulkan 9 passed、0 failed。
- 口径：Intel 三栈（OpenCL/SYCL/Vulkan）小形状偏差逐位相同，系该尺寸下误差被主机侧输入物化与 f32 求和顺序主导，设备内核差异未显到 3 位有效数字；三栈厂商精确键命中已由各自 driver 探测 / 固件 / 装配单测独立验证。
- 待回填：region41 V100 CUDA、sha1 S4000 MUSA 容器当前离线（SSH refused）；ROCm 仍骨架占位无 L4 工厂。Win 采集树为 12/02 快照（storage/tensor 旧版），仅定向同步矩阵三件套，当前仓整树同步留待容器恢复后统一复测。

---

## 6. 泛型与零成本抽象

### 6.1 静态 / 动态分派分工（现状依据）

- **静态单态核心**：`KernelOp<B: Backend, E: Scalar>`、`Forward<B, E>` 在装配边界恢复后端/精度类型【`src/prof/operator.rs:227`】【`src/prof/module.rs:81`】。
- **动态擦除边界**：`HostKernel<H>` 泛型构造期单态化，`dyn Kernel` vtable 只见擦除签名【`src/reference.rs`】。
- 【提案】设备层遵循同一分工：`DeviceBackend` 的关联类型在实现侧单态化；跨适配边界只传 `DeviceId` 与 `TensorView`，不传后端张量类型。

### 6.2 泛型约束粒度

- 设备/适配端口上界：`'static + Send + Sync`（与 `Backend` 一致【`src/tensor.rs:175`】）。
- 精度能力约束（fp16/bf16/int8/...）由 `CapabilityFlag` 资格谓词在选核侧施加，不进设备 trait 上界【`src/device/framework.rs:71-82`】。
- 注册键要求 `Eq + Hash + Clone`（沿用 `CandidateTable` 键约束范式【`src/registry.rs`】）。

### 6.3 类型安全保障

- 编译期秩/精度包装：`TypedTensor<const R, E>` 构造时校验秩与 dtype【`src/tensor.rs:191-212`】；后端标记包装 `BackendTensor<B>` 阻止跨后端误用【`src/tensor.rs:231-251`】。
- 设备标识 `DeviceId` 实现 `PartialEq + Eq + Hash`，可直接作注册表/缓存键【`src/device/device.rs:100-105`】。

### 6.4 生命周期与 unsafe 边界【提案】

- 现状全仓 `unsafe` 仅集中在 mmap 块（`Send/Sync` 手工实现、`mmap/from_raw_parts/munmap` 五处）【`src/storage.rs:47,50,69,102,112`】。
- 【提案】设备驱动句柄落地时：
  - 裸指针封装在驱动实现内部，跨边界只交 `NativeHandle` 或 `Arc` 所有权；
  - 若句柄不满足默认 `Send/Sync`，按现状 mmap 块的方式手工 `unsafe impl` 并在注释中写明跨线程只读/独占访问语义；
  - 句柄释放挂 `Drop`，释放路径忽略返回值时必须记日志或回 `Result`，不静默吞错。

---

## 7. 性能设计

| 机制 | 现状依据 | 后续要点 |
| --- | --- | --- |
| 视图零拷贝 | `TensorView` 共享 `Arc<Storage>`，视图不复制字节【`src/tensor.rs:17`】 | 设备缓冲跨边界也经视图出口，不做序列化拷贝 |
| 资源池化 | 【P2 预留】尺寸类空闲槽池簿籍，骨架期未在 `Context` 预埋（`src/context.rs:3-4`） | 驱动分配对接同一簿籍；真实 VA 由驱动托管 |
| 命令流轮转 | 【P2 预留】多流轮转队列，骨架期未落地（`src/context.rs:3-4`） | 驱动 `make_stream` 产出的流接入该队列 |
| 适配解析缓存 | 归属快照按 `kind + vendor` 命中，查询不回扫设备档案【`src/device/framework.rs`】 | 活动设备适配在 `Context` 内缓存一次 |
| 选核索引 | 现状 `config_by_kind` 为线性 `values().find`【`src/registry.rs`】 | 【提案】族→配置名、设备→条目建 `HashMap`，查询 O(1) |
| 代价模型 | `autotune_cost` 默认 0，策略位次排序【`src/api/mod.rs`】 | 【提案】固件/基准实测代价回填，多栈并存时按代价选核 |
| 编译期优化 | release `opt-level=3` + thin LTO【`Cargo.toml:19-21`】 | 单态核心保持可内联；擦除边界不污染热点路径 |

> 【事实】骨架期无真实设备内核，以上为预留机制；真实性能数字须待后端落地后以基准复核，当前不得据骨架路径下性能结论。

---

## 8. 质量设计

1. **统一错误通道**：跨层返回 `Result<T, FrameError>`，禁止 `unwrap` 穿透边界【`src/std/error.rs:1-7`】；设备探测/装载失败回带原因，不静默降级到错误栈。
2. **资格谓词**：候选内核按精度/能力标志/布局过滤，未命中可回带不命中原因【`src/strategy.rs`】【`src/registry.rs`】。
3. **oracle 对拍**：主机参考内核作为策略链末位回退，同输入可复算，后端落地后可逐族对拍定位数值偏差【`src/reference.rs`】。
4. **档案强校验**：装配期拒绝拼写漂移、重复身份、越界最优值（见 5.4）。
5. **测试分层**：主仓 `rstest!` 登记单测；`testkit` 按 unit/prop/fuzz/e2e/bench/iai/cov 分层，单向依赖主仓公共 API【`testkit/src/lib.rs:1-37`】。设备新增栈应补：档案解析用例、归属判定用例、对拍 oracle 用例。
6. **版本锚点**：档案 `schema_version` 核对，拒绝未来/过期档案【`src/meta.rs`】。

---

## 9. 防腐设计（长期不腐化的约束）

### 9.1 开闭落地规则

- 新增设备 / 栈：实现一个 [`Platform`] 捆绑并调一次 `register`，**不修改** `device.rs` 枚举、`registry.rs` 解析、`framework.rs` 端口定义。
- 新增能力标志：先判断是否参与行为判定；是则只在 `CapabilityFlag` 封闭枚举追加变体与名表（位掩码 `mask()` 与资格谓词 `Capability::supports` 自动生效，不再同步 `Capability` 字段与 match 臂），否则作为开放画像标签进档案。

### 9.2 禁止腐化的反模式

| 反模式 | 禁止理由 | 正确做法 |
| --- | --- | --- |
| 在设备层写厂商 `match` / 硬编码厂商表 | 每加一家改核心，违反 OCP | 归属由档案 `frameworks` 清单派生【`registry.rs:154-182`】 |
| 在适配实现里重复存容量/精度画像 | 双写漂移 | 画像只在 `DeviceEntry`，能力只在 `Capability`【`registry.rs:37-40`】 |
| 把厂商名加进封闭枚举 | 开放事实轴封闭化，扩展必改代码 | `Vendor/Framework` 开放字符串 |
| 设备层持有计算内核 | 层级越界 | 内核归 dispatch 注册表 |
| 散落在各处的栈名 `if` 判断 | 门控口径分裂 | 统一走 `compiled()` 一处映射【`framework.rs:225-233`】 |
| 端口层返回泛型后端张量到 vtable | 对象安全破裂、类型泄漏 | 装配桥降为 `TensorView`（HostKernel 范式） |

### 9.3 轴正交的长期收益

身份、软件、画像三轴独立演进：新型号只动身份+画像，新栈只动软件轴，新能力只动画像轴；任一轴扩展不牵动另外两轴的解析与校验代码。

---

## 10. 接入场景与最小代码面

### 10.1 场景 A：已有硬件栈范围内的新型号 / 新厂商

**动作：仅追加档案条目**（G1 目标）。
- 不改 Rust；条目通过 `validate` 后即可被识别、归属、选核。
- 前提：该栈的 feature 已编译、驱动/后端实现已存在。

### 10.2 场景 B：已有内核栈适配新厂商设备

**动作：档案条目 + 归属核对**。
- 在条目 `frameworks` 列出该栈；通用 `BundlePlatform` 按档案归属快照判定 `supports`。
- 若栈驱动支持多厂商，无需新代码；仅当驱动按厂商分叉时补一个适配实现。

### 10.3 场景 C：全新硬件栈

**最小代码清单（G2 目标）**，代码集中在新增文件，核心抽象零修改：

| # | 代码面 | 落点 | 说明 |
| --- | --- | --- | --- |
| 1 | feature 门控条目 | `framework.toml` 登记 + `Cargo.toml` feature + `feature_enabled()` 分支 | 未命中门控与平台约束的栈装配时不注册【`framework.rs:226-248`】 |
| 2 | `Platform` 实现 | 新栈独立子模块 | 实现 `FrameworkAdapter` 四方法 + 可选 `Probe/Driver/Report`，向注册表登记一次 |
| 3 | `DeviceBackend`/`Backend` 实现 | 设备层 + `tensor.rs` 后端侧 | 关联 `Buffer/Tensor<E>`，单态后端张量 |
| 4 | 装配桥 + 内核登记 | 仿 `HostKernel` 范式 | 单态内核 → `Arc<dyn Kernel>` 注册进 `Dispatcher` |
| 5 | 档案条目 | `device.toml` | 身份/软件/画像三轴 |
| 6 | 测试 | 主仓单测 + testkit 对拍 | 归属、资格、oracle 对拍 |

### 10.4 代码量对照

- 通用机制（解析、校验、注册表、桥接、簿籍、对拍）核心实现一次；
- 单栈差异 = 驱动实现 + 该栈内核集合；新增算子只追加内核登记项，不重复装配框架代码。

---

## 11. 演进路线与风险

### 11.1 分级路线

**P0（改动小、收益大）**
- ~~三模块 trait 占位与文档注释~~ 已落地：`DeviceProbe/NativeDriver/FirmwareReport` 端口 + CPU 参考实现，`Platform` 捆绑收口；
- 设备/配置反查索引化（族→配置名、设备→条目 `HashMap`）；
- 未编译栈给出显式「未随本产物链接」错误，而非静默回退空适配。

**P1（模块级闭环）**
- 落地一个 CPU `NativeBackend`：关联 `Buffer/Tensor<E>` + 若干 `KernelOp`，经装配桥注册，跑通单态→dyn 闭环；
- `hardware::probe` 接通型号回填与探测 overlay；
- `firmware` 实测能力校正 `Capability`。

**P2（架构级演进）**
- 多栈 FFI：句柄生命周期、线程约束、跨平台库探测与回退；
- 多卡拓扑与设备间通信组；
- 实测代价模型回填 `autotune_cost`，支撑多栈 autotune 选核；
- tile DSL 产物对接内核注册。

### 11.2 风险与回退

| 风险 | 缓解 |
| --- | --- |
| 后端关联类型约束一次定不稳，后续设备栈返工 | P1 先用 CPU 后端把关联类型边界走通，再扩设备栈 |
| 探测结果与档案画像冲突 | 探测只做 overlay，字段结构不变；冲突以实测为准并记日志 |
| FFI 句柄生命周期/线程约束出错 | 句柄封装在驱动内部，`Send/Sync` 显式论证，释放挂 `Drop` |
| 新栈未编译导致档案条目不可用 | 装配期按 `compiled()` 过滤并回带未注册原因；CPU oracle 兜底常驻 |

---

## 附录 A：现状锚点索引

| 主题 | 锚点 |
| --- | --- |
| 模块声明与再导出 | `src/device/mod.rs:1-22` |
| 设备大类 / ISA / 厂商 / 实例标识 / CPU 守卫 | `src/device/device.rs:9-176` |
| 栈标识 / 能力画像 / 能力标志 / 占位句柄 | `src/device/framework.rs:20-105` |
| 适配 trait / Platform 捆绑 / 平台注册表 | `src/device/framework.rs:107-357` |
| 探测 / 驱动 / 上报端口与 CPU 参考实现 | `src/device/hardware.rs`；`src/device/driver.rs`；`src/device/firmware.rs` |
| 档案条目 / 解析 / 校验 / 派生反查 / 合并 / 栈优先级序 | `src/device/registry.rs:23-340` |
| 档案键白名单（根段 / active / 条目三轴分组） | `src/device/registry.rs:256-280` |
| 后端抽象（张量侧） | `src/tensor.rs:160-183,191-251` |
| 单态内核 / 模块前向契约 | `src/prof/operator.rs:222-227`；`src/prof/module.rs:77-87` |
| 装配桥范式（参考内核） | `src/reference.rs` |
| 上下文适配持有 | `src/context.rs` |
| 中立执行接缝 | `src/api/mod.rs` |
| 编译门控 feature | `Cargo.toml:30-48`；`src/device/framework.rs:226-248` |
| 档案 schema 校验 | `src/meta.rs` |

## 附录 B：接口落地状态

| 模块 | 端口 / 类型 | 状态 |
| --- | --- | --- |
| `hardware.rs` | `DeviceProbe`、`DetectedDevice`、`CpuProbe` | 已落地端口 + CPU 参考实现；OS 设备枚举属 P2 |
| `driver.rs` | `NativeDriver`、`CpuDriver` | 已落地端口 + CPU 参考实现；FFI 上下文 / 队列属 P2 |
| `firmware.rs` | `FirmwareReport`、`FirmwareInfo`、`Health`、`CpuFirmware` | 已落地端口 + CPU 参考实现；版本读取 / 能力实测属 P2 |
| `framework.rs` | `Platform`（`FrameworkAdapter` 超 trait + 可选 probe/driver/report）、`ReferencePlatform` / `BundlePlatform` | 已落地；加速器平台三端口待对应栈补齐 |
| 设备后端 | `DeviceBackend`（与 `Backend` 成对） | 提案，未实现 |
