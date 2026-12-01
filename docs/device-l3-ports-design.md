# L3 端口层接入设计（probe / driver / report）

状态：设计定稿，未动代码。锚点：`src/device/framework.rs` 的 `Platform` 契约，`src/device/{hardware,driver,firmware}.rs` 的端口 trait 与 CPU 参考实现。

## 1. 现状与目标

现状：契约与 CPU 参考已落地——`DeviceProbe`（探测枚举）、`NativeDriver`（打开/句柄）、`FirmwareReport`（版本/健康/实测画像）；`ReferencePlatform` 捆绑三端口，`BundlePlatform` 为空 impl（三端口恒 `None`）。

目标：让每一条原生栈都能以统一方式挂上自己的三端口，且端口访问不产生不必要的堆分配；探测（P1）先落地，驱动与固件（P2）按栈补齐。

## 2. 设计决策（ADR）

### ADR-L3-001 端口访问改借用，消除 Arc 克隆

- 现状：`Platform::probe/driver/report(&self) -> Option<Arc<dyn T>>`，每次取端口做一次 `Arc` 强引用计数。
- 决策：改为 `Option<&dyn T>`；生命周期由 `FrameworkRegistry` 持有的 `Arc<dyn Platform>` 保证，调用方不得私自延长。
- 后果：查询零分配；`FrameworkRegistry::port` 的 `and_then(clone)` 变为直接 `and_then(borrow)`。破坏性变更仅在 crate 内部（当前无外部调用方）。
- 备选：维持 `Arc`（简单但每次查询计数）；`OnceCell` 缓存端口（过度设计，端口本就由平台持有）。

### ADR-L3-002 端口聚合为 `Ports`，平台装配统一挂载

- 决策：新增私有 `Ports { probe, driver, report }`（三者均可缺省），提供一个统一的 `Platform` 端口访问 impl；`ReferencePlatform` 与 `BundlePlatform` 只持有 `Ports`，不再各自手写三方法样板。
- 后果：一个访问入口；后续新增端口只改 `Ports`。与"平台按不变量分型"（ADR-001）不冲突——分型的是归属判定，端口是正交的可选装配件。
- 备选：每平台各写一遍三方法（样板重复）；`BundlePlatform` 加三个 `Option<Arc>` 字段（与分型初衷相悖）。

### ADR-L3-003 探测与驱动/固件分层落地

- 探测（P1）：`probe()` 枚举本机设备 → `DetectedDevice { id, model }`；型号命中则按 `kind+vendor+model` 精匹配，未命中回退 `kind+vendor` 宽匹配。探测失败回 `Result`，缺库不 panic。
- 驱动（P2）：`open()` 幂等打开上下文 / 命令队列，`handle()` 返回 `NativeHandle`（`raw` 存 `*mut c_void` 或句柄位，跨边界不裸指针逃逸）。
- 固件（P2）：`info()` 读驱动/固件版本，`health()` 健康状态，`measure_capability()` 以档案画像为 fallback、只覆盖可实测字段（`flags` 的 bf16/tensor_core、`shared_mem_bytes`、`max_threads`）。

### ADR-L3-004 句柄生命周期按后端分族

- 直绑族（metal）：系统 framework，无 dlopen；`NativeHandle.raw` 指向 `MTLDevice` / 命令队列封装。
- dynamic-loading 族（cuda/rocm/opencl/vulkan/sycl）：`libloading::Library` 持有在 `NativeDriver` 实现内部；`NativeHandle.raw` 指向库内解析出的上下文/队列。`Library` 必须与句柄同生命周期，泄漏/悬垂由实现内部 `Mutex<Option<...>>` 收口。
- 统一失败语义：缺库 / 缺符号 / 设备不受支持 → `UnsupportedDevice`，不 panic（沿用 `placeholder_handle` 的语义，P2 时替换实现）。

## 3. 组件结构

```mermaid
graph TD
    FR["framework.rs<br/>Platform + Ports + FrameworkRegistry"]
    FR --> DP["hardware.rs<br/>DeviceProbe"]
    FR --> ND["driver.rs<br/>NativeDriver"]
    FR --> FW["firmware.rs<br/>FirmwareReport"]

    subgraph CPU["CPU 参考（已落地）"]
      CP["CpuProbe"] --> DP
      CD["CpuDriver"] --> ND
      CF["CpuFirmware"] --> FW
    end

    subgraph METAL["metal.rs（P1 先行，本机可验证）"]
      MP["MetalProbe<br/>MTLCopyAllDevices"] --> DP
      MD["MetalDriver<br/>MTLDevice/MTLCommandQueue"] --> ND
      MF["MetalFirmware<br/>版本 + 实测画像"] --> FW
    end

    subgraph DL["dynamic 族（共用 loader.rs）"]
      CU["cuda.rs / cudarc"] --> ND
      RO["rocm.rs"] --> ND
      CL["opencl.rs"] --> ND
      SY["sycl.rs"] --> ND
      VK["vulkan.rs"] --> ND
    end
```

## 4. 分栈实现矩阵

| 栈 | 探测入口 | 驱动句柄 | 固件要点 | 平台约束 | 本机可验证 |
| --- | --- | --- | --- | --- | --- |
| metal | `MTLCopyAllDevices` / `MTLCreateSystemDefaultDevice` | `MTLDevice` + `MTLCommandQueue` | `name`/`registryID`、统一内存 → 共享内存语义 | apple | ✅ |
| cuda | cudarc `CudaDevice` 枚举 | `CudaContext`/`CudaStream` | `cudaDriverGetVersion`、`sm` 代际回填 arch | linux/windows | ❌ |
| rocm | `hipGetDeviceCount`（amd/海光分支） | HIP 上下文/流 | `hipDriverGetVersion`、`gcnArchName` | linux | ❌ |
| opencl | `clGetDeviceIDs` | `cl_context`/`cl_command_queue` | `CL_DRIVER_VERSION`、设备类型/本地内存 | linux/windows/android/macos | ⚠️ |
| vulkan | `vkEnumeratePhysicalDevices` | `VkDevice`/compute queue | 驱动版本、`maxComputeSharedMemorySize` | linux/windows/android | ⚠️（MoltenVK） |
| sycl | DPC++ 运行时设备枚举 | `sycl::queue` | 运行时版本、`max_work_group_size` | linux/windows | ❌ |

## 5. 依赖与模块布局

- Cargo 依赖已在 L2 接线：cudarc、libloading、objc2 族 + block2 + MPS/MPSGraph。L3 只写 `use`，不再改 Cargo。
- 建议模块布局：`src/device/loader.rs`（dynamic 族共用：`Library` 装载、符号解析、错误映射）+ `src/device/metal.rs` + `src/device/{cuda,rocm,opencl,vulkan,sycl}.rs`，每个导出 `fn platform() -> Arc<dyn Platform>`（或直接实现 `Platform`），`mod.rs` 按 feature 门控声明子模块（`#[cfg(feature = "...")]`）。
- `Ports` 与借用式端口访问落在 `framework.rs`，不新增模块边界外的类型。

## 6. 工作量与顺序

1. **共性改造（S）**：`Ports` 聚合 + 借用式端口访问 + 统一 `Platform` 端口 impl；`BundlePlatform` 挂空 `Ports`，行为不变。
2. **metal 探测（M，P1）**：`MetalProbe` 枚举 + 型号回填 + `DetectedDevice` 精匹配；本机即可验证。
3. **metal 驱动 + 固件（M，P2）**：`MTLDevice` 句柄、版本/健康、实测画像合并；打通第一条"探测→句柄→画像"全链路。
4. **cuda（L）**：需 linux/windows 环境，cudarc 封装成熟，验证 metal 沉淀的骨架可移植性。
5. **rocm / opencl（M）**：复用 `loader.rs`，主要工作在库名与符号表。
6. **vulkan / sycl（L）**：计算队列/内存模型适配最大，放最后。

## 7. 风险与验证

风险：缺库/缺符号误判为 panic；型号匹配失败静默落 CPU；句柄裸指针悬垂；平台约束与真实可用性不一致（vulkan/sycl 的 macos 已识别）；版本/子 feature 漂移（L2 对账已覆盖）。

验证策略：
- 无硬件 CI：门控 + 装配 + 端口访问契约测试（现有模式），`loader.rs` 缺库路径单测（临时 `DYLD/LD_LIBRARY_PATH` 注入假库）。
- 真机 `testkit`：每栈 smoke = `probe` 非空 → 型号精匹配 → `measure_capability` 覆盖档案值 → `handle` 非 `NULL` → 一条参考内核 vs 原生内核对拍。

## 8. 建议的后续动作

按 §6 顺序先做第 1 项（共性改造，改动小、行为不变），再做第 2 项 metal 探测真实现。两者都不会引入"看似接通实则空转"的伪后端。
