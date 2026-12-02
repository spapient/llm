// ── 原生桥通用引擎：配置内嵌源码 → 运行期编译 → dlopen → 统一 C ABI 契约 ──────
//
// Metal(MPS) / SYCL(oneMKL) 这类「厂商库没有 C ABI」的后端，把厂商调用写进各自
// `<name>.toml` 的 `source`（ObjC++ / C++），运行期按 `[build.<platform>]` 用 clang /
// icpx 编译出桥动态库，dlopen 后走**统一 C ABI 契约**。引擎只写一次，后端零专属加载码。
//
// 统一契约（每个桥按需导出，L3 必需 count/name，其余可选）：
//   int                  llm_dev_count();
//   int                  llm_dev_name(int idx, char* out, int cap);
//   unsigned long long   llm_dev_handle(int idx);            // 可选，0=无
//   int                  llm_cap_flags(int idx);             // 可选，bit0=fp16 bit1=bf16
//   int                  llm_sgemm(int m,int n,int k,        // 可选，C=A·B 行主序
//                                  const float* a,const float* b,float* c);
//   int                  llm_hgemm(int m,int n,int k,        // 可选，fp16（binary16 位模式）
//                                  const uint16_t* a,const uint16_t* b,uint16_t* c);
//   int                  llm_softmax(int rows,int d,         // 可选，行 softmax
//                                    const float* x,float* y);
//   int                  llm_host_unregister(void* p,size_t n); // 可选，持久 pin 释放联动

use super::*;
use crate::alloc::cache::LazyCache;
use crate::std::toml::{extract, extract_array, parse, Table};
use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::process::Command;

pub(crate) type FnDevCount = unsafe extern "C" fn() -> i32;
pub(crate) type FnDevName = unsafe extern "C" fn(i32, *mut c_char, i32) -> i32;
pub(crate) type FnDevHandle = unsafe extern "C" fn(i32) -> u64;
pub(crate) type FnCapFlags = unsafe extern "C" fn(i32) -> i32;
pub(crate) type FnSgemm =
    unsafe extern "C" fn(i32, i32, i32, *const f32, *const f32, *mut f32) -> i32;
/// 设备索引 GEMM：a/b/c 为登记表索引（i64），行主序 C=A·B；数据已在 Shared 缓冲内。
pub(crate) type FnSgemmIdx = unsafe extern "C" fn(i32, i32, i32, i64, i64, i64) -> i32;
/// fp16 GEMM：指针为 IEEE754 binary16 位模式（2 字节/元素）。
pub(crate) type FnHgemm =
    unsafe extern "C" fn(i32, i32, i32, *const u16, *const u16, *mut u16) -> i32;
pub(crate) type FnSoftmax = unsafe extern "C" fn(i32, i32, *const f32, *mut f32) -> i32;
/// host 释放联动：注销桥内持久页锁定注册表中被 [ptr, ptr+len) 包含的注册项。
pub(crate) type FnHostUnregister = unsafe extern "C" fn(*mut c_void, usize) -> i32;
/// 常驻静态缓存复位：device/queue 留进程退出析构；幂等，rc!=0 记错误。
pub(crate) type FnDestroy = unsafe extern "C" fn() -> i32;
/// 设备缓冲分配：按字节数 + dtype 标签分配 Shared 缓冲，返回桥内登记表索引；`-1` 失败。
pub(crate) type FnAlloc = unsafe extern "C" fn(usize, i32) -> i64;
/// 释放登记表索引；未知索引幂等返 `-1`，其余 rc!=0 记错误。
pub(crate) type FnFree = unsafe extern "C" fn(i64) -> i32;
/// host → device：dst 索引、host 指针、字节数。
pub(crate) type FnUpload = unsafe extern "C" fn(i64, *const u8, usize) -> i32;
/// device → host：src 索引、host 输出指针、字节数。
pub(crate) type FnDownload = unsafe extern "C" fn(i64, *mut u8, usize) -> i32;

/// 能力位（与 `llm_cap_flags` 对应）。
/// opencl 仅用 L4 契约，L3 能力实测走 libloading 族，故这些项可能未引用。
#[allow(dead_code)]
pub(crate) const CAP_FP16: i32 = 1;
#[allow(dead_code)]
pub(crate) const CAP_BF16: i32 = 2;

pub(crate) struct Bridge {
    _lib: libloading::Library,
    pub count: FnDevCount,
    #[allow(dead_code)]
    pub name: FnDevName,
    #[allow(dead_code)]
    pub handle: Option<FnDevHandle>,
    #[allow(dead_code)]
    pub cap_flags: Option<FnCapFlags>,
    #[allow(dead_code)] // L4 契约入口：metal/cuda 等算子工厂使用，sycl 仅用 L3
    pub sgemm: Option<FnSgemm>,
    #[allow(dead_code)] // 设备索引 GEMM：仅 Metal 索引链路装配时读取，其余栈 None 降级
    pub sgemm_idx: Option<FnSgemmIdx>,
    #[allow(dead_code)]
    pub hgemm: Option<FnHgemm>,
    #[allow(dead_code)]
    pub softmax: Option<FnSoftmax>,
    pub host_unregister: Option<FnHostUnregister>,
    #[allow(dead_code)]
    // 仅 native 族经 native::destroy 注入读取；libloading 族单栈编译时未引用
    pub destroy: Option<FnDestroy>,
    #[allow(dead_code)]
    // L5 设备缓冲原语：VendorKernel 上下行回环读取；libloading 族本批 None 降级
    pub alloc: Option<FnAlloc>,
    #[allow(dead_code)]
    pub free: Option<FnFree>,
    #[allow(dead_code)]
    pub upload: Option<FnUpload>,
    #[allow(dead_code)]
    pub download: Option<FnDownload>,
}
// SAFETY: 进程内 dlopen 句柄 + 函数指针，只读共享安全。
unsafe impl Send for Bridge {}
unsafe impl Sync for Bridge {}

#[allow(dead_code)] // L3 枚举/句柄/能力实测仅 metal/cuda/sycl 使用，opencl 只用 L4 契约
impl Bridge {
    /// 设备名（两段式：固定缓冲，失败给空串）。
    pub fn device_name(&self, idx: i32) -> String {
        let mut buf = [0i8; 256];
        // SAFETY: 桥符号为 C ABI，缓冲长度固定 256。
        if unsafe { (self.name)(idx, buf.as_mut_ptr(), buf.len() as i32) } != 0 {
            return String::new();
        }
        c_str(&buf)
    }

    pub fn handle_of(&self, idx: i32) -> u64 {
        // SAFETY: 可选桥符号，缺失回退 0。
        self.handle.map(|h| unsafe { h(idx) }).unwrap_or(0)
    }

    pub fn caps_of(&self, idx: i32) -> i32 {
        // SAFETY: 可选桥符号，缺失回退 0（能力回退档案）。
        self.cap_flags.map(|f| unsafe { f(idx) }).unwrap_or(0)
    }

    /// 能力实测：`cap_flags` → fp16/bf16，余量回退档案；metal/cuda/musa/sycl 共用。
    pub fn measure(&self, fallback: &Capability) -> Capability {
        use crate::device::framework::CapabilityFlag;
        let mut cap = *fallback;
        let flags = self.caps_of(0);
        if flags & CAP_FP16 != 0 {
            cap = cap.with(CapabilityFlag::Fp16);
        }
        if flags & CAP_BF16 != 0 {
            cap = cap.with(CapabilityFlag::Bf16);
        }
        cap
    }
}

struct BuildCfg {
    compiler: String,
    env: String,
    flags: Vec<String>,
    libs: Vec<String>,
    output: String,
}

fn spec_path(name: &str) -> PathBuf {
    crate::meta::archive_paths()
        .driver
        .parent()
        .expect("driver archive has parent dir")
        .join(format!("{name}.toml"))
}

fn build_cfg(table: &Table, platform: &str) -> Option<BuildCfg> {
    let builds = extract::<&Table>(table, "build")?;
    let b = extract::<&Table>(builds, platform)?;
    Some(BuildCfg {
        compiler: extract(b, "compiler")?,
        env: extract::<String>(b, "env").unwrap_or_default(),
        flags: extract_array::<String>(b, "flags"),
        libs: extract_array::<String>(b, "libs"),
        output: extract(b, "output")?,
    })
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn compile(name: &str, source: &str, cfg: &BuildCfg) -> Option<PathBuf> {
    let cache = std::env::temp_dir()
        .join("llm-native")
        .join(name)
        .join(format!("{:016x}", fnv1a(source.as_bytes())));
    let artifact = cache.join(&cfg.output);
    if artifact.is_file() {
        return Some(artifact);
    }
    std::fs::create_dir_all(&cache).ok()?;
    let ext = if cfg!(target_vendor = "apple") {
        "mm"
    } else {
        "cpp"
    };
    let src_name = format!("bridge.{ext}");
    std::fs::write(cache.join(&src_name), source).ok()?;

    let windows = cfg!(target_os = "windows");
    let mut tokens: Vec<String> = vec![cfg.compiler.clone()];
    tokens.extend(cfg.flags.iter().cloned());
    // 源文件用相对文件名（下方 current_dir 已切到 cache）：Windows 上把带引号的绝对源
    // 路径交给 nvcc/cl 会被二次拼接成「目录+绝对路径」而编译失败；产物仍用绝对路径。
    tokens.push(src_name);
    // 输出参数按编译器驱动风格区分：MSVC 驱动（cl / clang-cl / icx-cl）用 /Fe，
    // GNU/CUDA 驱动（nvcc / mcc / clang++ / g++）用 -o。/Fe 交给 nvcc 会被误当输入文件。
    let msvc_style = {
        let c = cfg.compiler.to_lowercase();
        c == "cl" || c.ends_with("-cl") || c.contains("clang-cl")
    };
    // 输出同样用相对文件名（current_dir=cache）：Windows 上绝对路径经 nvcc 传给 linker
    // 时引号会被转义成反斜杠（LNK1104）。artifact 仍按绝对路径返回与存在性检查。
    if windows && msvc_style {
        tokens.push(format!("/Fe:{}", cfg.output));
    } else {
        tokens.push("-o".to_string());
        tokens.push(cfg.output.clone());
    }
    for l in &cfg.libs {
        tokens.push(if windows { l.clone() } else { format!("-l{l}") });
    }
    let cmdline = tokens.join(" ");
    let full = if cfg.env.is_empty() {
        cmdline
    } else {
        format!("{} && {}", cfg.env, cmdline)
    };
    let mut cmd = if windows {
        // env 链（如 `call "D:\...\vcvars64.bat" && call "...setvars.bat"`）含引号时，
        // 直接作为 cmd /C 参数会被 cmd 的引号剥离规则改写（`\Microsoft was unexpected`）。
        // 改为把整条 env+编译命令写入临时脚本再执行，引号原样保留。
        let script = cache.join("run.cmd");
        std::fs::write(&script, format!("@echo off\r\n{full}\r\n")).ok()?;
        let mut c = Command::new("cmd");
        c.arg("/C").arg("run.cmd");
        c
    } else {
        let mut c = Command::new("bash");
        c.arg("-c").arg(&full);
        c
    };
    let status = cmd.current_dir(&cache).status().ok()?;
    (status.success() && artifact.is_file()).then_some(artifact)
}

fn load(name: &str) -> Option<Bridge> {
    let text = std::fs::read_to_string(spec_path(name)).ok()?;
    let table: Table = parse(&text).ok()?;
    let source: String = extract(&table, "source")?;
    let platform = if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        return None;
    };
    let cfg = build_cfg(&table, platform)?;
    let artifact = compile(name, &source, &cfg)?;
    // SAFETY: 自编译的桥动态库，符号为统一 C ABI 契约；可选符号缺失按 None 降级。
    unsafe {
        let lib = libloading::Library::new(&artifact).ok()?;
        let count: FnDevCount = *lib.get(b"llm_dev_count\0").ok()?;
        let name_fn: FnDevName = *lib.get(b"llm_dev_name\0").ok()?;
        let handle = lib.get::<FnDevHandle>(b"llm_dev_handle\0").ok().map(|s| *s);
        let cap_flags = lib.get::<FnCapFlags>(b"llm_cap_flags\0").ok().map(|s| *s);
        let sgemm = lib.get::<FnSgemm>(b"llm_sgemm\0").ok().map(|s| *s);
        let sgemm_idx = lib.get::<FnSgemmIdx>(b"llm_sgemm_idx\0").ok().map(|s| *s);
        let hgemm = lib.get::<FnHgemm>(b"llm_hgemm\0").ok().map(|s| *s);
        let softmax = lib.get::<FnSoftmax>(b"llm_softmax\0").ok().map(|s| *s);
        let host_unregister = lib
            .get::<FnHostUnregister>(b"llm_host_unregister\0")
            .ok()
            .map(|s| *s);
        let destroy = lib.get::<FnDestroy>(b"llm_destroy\0").ok().map(|s| *s);
        let alloc = lib.get::<FnAlloc>(b"llm_alloc\0").ok().map(|s| *s);
        let free = lib.get::<FnFree>(b"llm_free\0").ok().map(|s| *s);
        let upload = lib.get::<FnUpload>(b"llm_upload\0").ok().map(|s| *s);
        let download = lib.get::<FnDownload>(b"llm_download\0").ok().map(|s| *s);
        Some(Bridge {
            _lib: lib,
            count,
            name: name_fn,
            handle,
            cap_flags,
            sgemm,
            sgemm_idx,
            hgemm,
            softmax,
            host_unregister,
            destroy,
            alloc,
            free,
            upload,
            download,
        })
    }
}

/// 桥进程级缓存：首次触发编译，后续进程命中磁盘缓存。
static BRIDGES: LazyCache<String, Option<Arc<Bridge>>> = LazyCache::new();

/// 按后端名取桥。
pub(crate) fn bridge(name: &str) -> Option<Arc<Bridge>> {
    // 锁中毒降级口径统一在 [`LazyCache`]；单线程骨架不可达，共享态落地后在该处改上抛。
    BRIDGES
        .get_or_insert_with(&name.to_string(), |_| load(name).map(Arc::new))
        .flatten()
}

/// host 内存释放联动（Storage Drop）：把释放区间通知所有已加载 native 桥，
/// 桥内持久页锁定注册表按区间包含注销；未加载的桥不可能持有注册，未导出符号为 no-op。
pub(crate) fn host_unregister(ptr: *mut u8, len: usize) {
    let loaded: Vec<Arc<Bridge>> = BRIDGES.values_cloned().into_iter().flatten().collect();
    for b in loaded {
        if let Some(f) = b.host_unregister {
            // SAFETY: C ABI；调用发生于 Storage 字段释放前，区间仍有效。
            unsafe { f(ptr as *mut c_void, len) };
        }
    }
}

/// 通用设备枚举：`llm_dev_count` + `llm_dev_name`，vendor 由调用方给定。
#[allow(dead_code)] // opencl 仅 L4 使用桥；L3 枚举属 metal/cuda/sycl
pub(crate) fn enumerate(b: &Bridge, vendor: fn(&str) -> &'static str) -> Vec<DetectedDevice> {
    // SAFETY: 桥符号为 C ABI。
    let n = unsafe { (b.count)() };
    if n <= 0 {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let name = b.device_name(i);
            DetectedDevice {
                id: DeviceId::gpu(crate::device::Vendor::new(vendor(&name)), i as u32),
                model: Some(name),
            }
        })
        .collect()
}

// ── 通用 L3 适配：native 桥五端（metal / cuda / musa / sycl / opencl）共享上下文；
//    句柄 / 能力实测为 metal / cuda / musa 子集 ────────────────────────────────

/// 通用 native 后端上下文：持桥句柄，五端共享。
pub(crate) struct Ctx {
    pub bridge: Arc<Bridge>,
}
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

/// 进程级后端上下文（按名缓存）：桥装载成功且有设备才接通，否则 `None` 降级。
pub(crate) fn ctx(name: &'static str) -> Option<Arc<Ctx>> {
    static CTXS: LazyCache<&'static str, Option<Arc<Ctx>>> = LazyCache::new();
    // 同 bridge：中毒降级口径统一在 [`LazyCache`]；共享态落地后在该处改上抛。
    CTXS.get_or_insert_with(&name, |_| {
        let bridge = bridge(name)?;
        // SAFETY: 桥符号为 C ABI；无设备则不接通。
        if unsafe { (bridge.count)() } <= 0 {
            return None;
        }
        Some(Arc::new(Ctx { bridge }))
    })
    .flatten()
}

/// 句柄取设备 0 的稳定非零句柄（Metal registryID / CUDA 序号+1）。
#[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
pub(crate) fn handle(ctx: &Ctx) -> usize {
    ctx.bridge.handle_of(0) as usize
}

/// 能力实测：`llm_cap_flags` → fp16/bf16，余量回退档案。
#[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
pub(crate) fn measure(ctx: &Ctx, fallback: &Capability) -> Capability {
    ctx.bridge.measure(fallback)
}

/// 桥静态缓存复位回调；缺符号返回 0（幂等降级，进程退出析构兜底）。
#[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
pub(crate) fn destroy(ctx: &Ctx) -> i32 {
    // SAFETY: 可选桥符号，缺失回退 0。
    ctx.bridge.destroy.map(|d| unsafe { d() }).unwrap_or(0)
}

// ── 通用 L4 厂商预置内核：配置标签 → 统一契约（sgemm/hgemm/softmax），五端共享 ──

#[cfg(any(
    feature = "metal-mps",
    feature = "cuda",
    feature = "musa",
    feature = "sycl",
    feature = "opencl",
    feature = "vulkan"
))]
pub(crate) mod vendor {
    use super::{ctx, Ctx};
    use crate::api::{ExecutionContext, Kernel, OpKey, Operator};
    use crate::device::registry::KernelEntry;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::prof::operator::{OpDef, OpKind};
    use crate::reference::host::{read_view, write_view};
    use crate::shape::MemoryLayout;
    use crate::std::error::{FrameError, Result};
    use crate::strategy::KernelStrategy;
    use crate::tensor::TensorView;
    use std::borrow::Cow;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// 厂商内核档位：配置标签（MPS 类名 / cuBLAS 函数名）→ 统一契约操作。
    #[derive(Clone, Copy)]
    pub(crate) enum Op {
        MatMul,
        SoftMax,
    }

    impl Op {
        fn from_label(label: &str) -> Option<Self> {
            match label {
                // muBLAS 兼容 cuBLAS 命名（cublasSgemm），亦接受独立 mublasSgemm 别名；
                // mklSgemm 为 oneMKL SYCL GEMM 预置内核（Intel GPU）；
                // sgemmXe 为 opencl.toml 内嵌桥的 OpenCL C GEMM（Intel 核显走
                // sgemm_xe 实测最优形状，小矩阵 / 其他厂商由桥内降级）。
                // vkSgemm 为 vulkan.toml 内嵌桥的 compute shader GEMM（离线 SPIR-V）。
                "MPSMatrixMultiplication"
                | "cublasSgemm"
                | "mublasSgemm"
                | "mklSgemm"
                | "sgemmXe"
                | "vkSgemm" => Some(Self::MatMul),
                "MPSMatrixSoftMax" => Some(Self::SoftMax),
                _ => None,
            }
        }
    }

    /// 配置事实源：registry.toml → 算子名 → (厂商标签, 策略)。`select` 取本端标签字段。
    pub(crate) fn kernel_map(
        select: fn(&KernelEntry) -> Option<String>,
    ) -> HashMap<String, (String, KernelStrategy)> {
        let archive = crate::device::registry::shipped_kernel_archive();
        archive
            .kernels
            .iter()
            .filter_map(|e| {
                select(e).map(|label| (e.kind.as_str().to_string(), (label, e.strategy)))
            })
            .collect()
    }

    /// 厂商预置内核：持 native 上下文 + 操作档位；前向经统一 C ABI。
    pub(crate) struct VendorKernel {
        def: OpDef,
        key: OpKey,
        ctx: Arc<Ctx>,
        op: Op,
        strategy: KernelStrategy,
    }

    impl VendorKernel {
        /// 行主序连续 f32 主机视图 → 零拷贝 `&[f32]` + 形状；不可借用时返回 `None`，
        /// 调用方回退到 `read_view` 的通用解码路径（逐元素坐标展开 + 物化）。
        fn f32_slice(view: &crate::tensor::TensorView) -> Option<(&[f32], Vec<usize>)> {
            if view.dtype() != DType::F32
                || view.layout() != crate::shape::MemoryLayout::RowMajor
                || !view.is_contiguous()
            {
                return None;
            }
            let bytes = view.storage().host_bytes()?;
            let off = view.elem_offset().checked_mul(4)?;
            let numel = view.numel_checked().ok()?;
            let end = off.checked_add(numel.checked_mul(4)?)?;
            if end > bytes.len() {
                return None;
            }
            // SAFETY: f32 主机存储 4 字节无 padding；偏移按元素对齐；范围已按字节校验。
            let ptr = unsafe { bytes.as_ptr().add(off) } as *const f32;
            let slice = unsafe { std::slice::from_raw_parts(ptr, numel) };
            Some((slice, view.shape().dims().to_vec()))
        }

        /// 行主序连续 f16 主机视图 → 零拷贝 `&[u16]`（binary16 位模式）+ 形状；
        /// 不可借用时返回 `None`（f16 目前无通用解码回退，调用方报错）。
        fn f16_slice(view: &crate::tensor::TensorView) -> Option<(&[u16], Vec<usize>)> {
            if view.dtype() != DType::F16
                || view.layout() != crate::shape::MemoryLayout::RowMajor
                || !view.is_contiguous()
            {
                return None;
            }
            let bytes = view.storage().host_bytes()?;
            let off = view.elem_offset().checked_mul(2)?;
            let numel = view.numel_checked().ok()?;
            let end = off.checked_add(numel.checked_mul(2)?)?;
            if end > bytes.len() {
                return None;
            }
            // SAFETY: f16 主机存储 2 字节无 padding；偏移按元素对齐；范围已按字节校验。
            let ptr = unsafe { bytes.as_ptr().add(off) } as *const u16;
            let slice = unsafe { std::slice::from_raw_parts(ptr, numel) };
            Some((slice, view.shape().dims().to_vec()))
        }

        fn sgemm(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
            if m * n == 0 {
                return Ok(Vec::new());
            }
            let f = self
                .ctx
                .bridge
                .sgemm
                .ok_or_else(|| FrameError::InvalidState("native: llm_sgemm absent".into()))?;
            let mut out = vec![0f32; m * n];
            // SAFETY: 桥 C ABI，行主序 C=A·B；缓冲长度 m·k / k·n / m·n 一致。
            let rc = unsafe {
                f(
                    m as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(FrameError::InvalidState(format!("native sgemm rc={rc}")));
            }
            Ok(out)
        }

        /// 设备索引 GEMM：输入 host 向量 upload 到登记表缓冲，桥按索引计算，结果 download 回 host。
        /// 缺任一缓冲 / 计算符号返回 `Ok(None)`，由调用方回退主机指针 `sgemm`；分配失败 / rc!=0 回 `InvalidState`。
        fn sgemm_idx(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Option<Vec<f32>>> {
            let bridge = &self.ctx.bridge;
            let (Some(f), Some(alloc), Some(upload), Some(download), Some(free)) = (
                bridge.sgemm_idx,
                bridge.alloc,
                bridge.upload,
                bridge.download,
                bridge.free,
            ) else {
                return Ok(None);
            };
            if m * n == 0 {
                return Ok(Some(Vec::new()));
            }
            let ab = m * k * 4;
            let bb = k * n * 4;
            let cb = m * n * 4;
            // SAFETY: C ABI；字节数按 f32 精度派生，dtype 标签首版保留 0。
            let ai = unsafe { alloc(ab, 0) };
            let bi = unsafe { alloc(bb, 0) };
            let ci = unsafe { alloc(cb, 0) };
            let idxs = [ai, bi, ci];
            if ai < 0 || bi < 0 || ci < 0 {
                for i in idxs {
                    if i >= 0 {
                        let _ = unsafe { free(i) };
                    }
                }
                return Err(FrameError::InvalidState("device alloc failed".into()));
            }
            let rc1 = unsafe { upload(ai, a.as_ptr() as *const u8, ab) };
            let rc2 = unsafe { upload(bi, b.as_ptr() as *const u8, bb) };
            if rc1 != 0 || rc2 != 0 {
                for i in idxs {
                    let _ = unsafe { free(i) };
                }
                return Err(FrameError::InvalidState(format!(
                    "native idx upload rc={rc1}/{rc2}"
                )));
            }
            let rc = unsafe { f(m as i32, n as i32, k as i32, ai, bi, ci) };
            if rc != 0 {
                for i in idxs {
                    let _ = unsafe { free(i) };
                }
                return Err(FrameError::InvalidState(format!(
                    "native sgemm_idx rc={rc}"
                )));
            }
            let mut out = vec![0f32; m * n];
            let rc3 = unsafe { download(ci, out.as_mut_ptr() as *mut u8, cb) };
            for i in idxs {
                let _ = unsafe { free(i) };
            }
            if rc3 != 0 {
                return Err(FrameError::InvalidState(format!(
                    "native idx download rc={rc3}"
                )));
            }
            Ok(Some(out))
        }

        fn hgemm(&self, a: &[u16], b: &[u16], m: usize, k: usize, n: usize) -> Result<Vec<u16>> {
            if m * n == 0 {
                return Ok(Vec::new());
            }
            let f = self
                .ctx
                .bridge
                .hgemm
                .ok_or_else(|| FrameError::InvalidState("native: llm_hgemm absent".into()))?;
            let mut out = vec![0u16; m * n];
            // SAFETY: 桥 C ABI，行主序 C=A·B（binary16 位模式）；缓冲长度 m·k / k·n / m·n 一致。
            let rc = unsafe {
                f(
                    m as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(FrameError::InvalidState(format!("native hgemm rc={rc}")));
            }
            Ok(out)
        }

        fn softmax(&self, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>> {
            if rows == 0 {
                return Ok(Vec::new());
            }
            let f = self
                .ctx
                .bridge
                .softmax
                .ok_or_else(|| FrameError::InvalidState("native: llm_softmax absent".into()))?;
            let mut out = vec![0f32; x.len()];
            // SAFETY: 桥 C ABI，行 softmax；输入 / 输出长度 rows·d 一致。
            let rc = unsafe { f(rows as i32, d as i32, x.as_ptr(), out.as_mut_ptr()) };
            if rc != 0 {
                return Err(FrameError::InvalidState(format!("native softmax rc={rc}")));
            }
            Ok(out)
        }

        /// 设备缓冲上下行回环（首版过渡）：alloc → upload(host) → download(host) → free。
        /// 计算仍走主机指针契约，设备缓冲原语借此贯通；缺 `alloc` 符号降级直通主机向量，
        /// 既有对拍路径不变（契约 6.4）。首版随调用结束显式 free，Drop 不挂回收（6.3/6.4）。
        fn buffer_roundtrip(&self, elems: Vec<f32>) -> Result<Vec<f32>> {
            let Some(alloc) = self.ctx.bridge.alloc else {
                return Ok(elems);
            };
            let bytes = elems.len() * 4;
            // SAFETY: C ABI；bytes 为 f32 元素数 ×4，dtype 标签首版保留 0。
            let idx = unsafe { alloc(bytes, 0) };
            if idx < 0 {
                return Err(FrameError::InvalidState("device alloc failed".into()));
            }
            let free = self.ctx.bridge.free;
            let mut result = vec![0f32; elems.len()];
            match (self.ctx.bridge.upload, self.ctx.bridge.download) {
                (Some(upload), Some(download)) => {
                    // SAFETY: 两个 f32 向量等长；字节区间各自有效，索引经桥登记表校验。
                    let rc1 = unsafe { upload(idx, elems.as_ptr() as *const u8, bytes) };
                    let rc2 = unsafe { download(idx, result.as_mut_ptr() as *mut u8, bytes) };
                    if rc1 != 0 || rc2 != 0 {
                        if let Some(f) = free {
                            let _ = unsafe { f(idx) };
                        }
                        return Err(FrameError::InvalidState(format!(
                            "native buffer xfer rc={rc1}/{rc2}"
                        )));
                    }
                }
                // 上下行符号不齐：回退直通主机向量，不标设备缓冲已接通。
                _ => result = elems,
            }
            if let Some(f) = free {
                let _ = unsafe { f(idx) };
            }
            Ok(result)
        }
    }

    impl Operator for VendorKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            let dev = ctx.device();
            let dt = inputs.first().map(TensorView::dtype).unwrap_or(DType::F32);
            if dt != DType::F32 && dt != DType::F16 {
                return Err(FrameError::UnsupportedDtype(dt.as_str()));
            }
            match self.op {
                Op::MatMul => {
                    let [a, b] = inputs else {
                        return Err(FrameError::InvalidState(format!(
                            "native matmul: expected 2 inputs, got {}",
                            inputs.len()
                        )));
                    };
                    // fp16：零拷贝 u16 位模式直通桥 llm_hgemm（厂商 fp16 内核，无中间 cast）。
                    if dt == DType::F16 {
                        let (sa, da) = Self::f16_slice(a).ok_or_else(|| {
                            FrameError::InvalidState(
                                "native f16 matmul: 输入须为行主序连续主机视图".into(),
                            )
                        })?;
                        let (sb, db) = Self::f16_slice(b).ok_or_else(|| {
                            FrameError::InvalidState(
                                "native f16 matmul: 输入须为行主序连续主机视图".into(),
                            )
                        })?;
                        if da.len() != 2 || db.len() != 2 {
                            return Err(FrameError::shape_mismatch(&[2, 2], &[da.len(), db.len()]));
                        }
                        let (m, k) = (da[0], da[1]);
                        let (k2, n) = (db[0], db[1]);
                        if k != k2 {
                            return Err(FrameError::shape_mismatch(&[k, n], &[k2, n]));
                        }
                        let out = self.hgemm(sa, sb, m, k, n)?;
                        return Ok(vec![crate::tensor::TensorView::contiguous(
                            crate::storage::Storage::from_host_u16(out, dev),
                            crate::shape::Shape::new(&[m, n]),
                        )?]);
                    }
                    // f32：行主序连续输入零拷贝借用；不可借用时 read_view 物化。
                    let (m, k, n, a_elems, b_elems): (
                        usize,
                        usize,
                        usize,
                        Cow<'_, [f32]>,
                        Cow<'_, [f32]>,
                    ) = if let (Some((sa, da)), Some((sb, db))) =
                        (Self::f32_slice(a), Self::f32_slice(b))
                    {
                        if da.len() != 2 || db.len() != 2 {
                            return Err(FrameError::shape_mismatch(&[2, 2], &[da.len(), db.len()]));
                        }
                        let (ma, ka) = (da[0], da[1]);
                        let (kb, nb) = (db[0], db[1]);
                        if ka != kb {
                            return Err(FrameError::shape_mismatch(&[ka, nb], &[kb, nb]));
                        }
                        // 连续行主序输入零拷贝借用，避免每跳冗余物化。
                        (ma, ka, nb, Cow::Borrowed(sa), Cow::Borrowed(sb))
                    } else {
                        let av = read_view::<f32>(a)?;
                        let bv = read_view::<f32>(b)?;
                        if av.dims.len() != 2 || bv.dims.len() != 2 {
                            return Err(FrameError::shape_mismatch(
                                &[2, 2],
                                &[av.dims.len(), bv.dims.len()],
                            ));
                        }
                        let (ma, ka) = (av.dims[0], av.dims[1]);
                        let (kb, nb) = (bv.dims[0], bv.dims[1]);
                        if ka != kb {
                            return Err(FrameError::shape_mismatch(&[ka, nb], &[kb, nb]));
                        }
                        (ma, ka, nb, Cow::Owned(av.elems), Cow::Owned(bv.elems))
                    };
                    // 优先设备索引链路（upload→索引计算→download）；缺符号回退主机指针 sgemm，
                    // 回退路径再过一次缓冲上下行回环贯通原语。
                    let out = match self.sgemm_idx(a_elems.as_ref(), b_elems.as_ref(), m, k, n)? {
                        Some(v) => v,
                        None => self.buffer_roundtrip(self.sgemm(
                            a_elems.as_ref(),
                            b_elems.as_ref(),
                            m,
                            k,
                            n,
                        )?)?,
                    };
                    // 输出零拷贝入存储：f32 向量重解释为字节，免 encode_run 全量拷贝。
                    Ok(vec![crate::tensor::TensorView::contiguous(
                        crate::storage::Storage::from_host_f32(out, dev),
                        crate::shape::Shape::new(&[m, n]),
                    )?])
                }
                Op::SoftMax => {
                    let [x] = inputs else {
                        return Err(FrameError::InvalidState(format!(
                            "native softmax: expected 1 input, got {}",
                            inputs.len()
                        )));
                    };
                    // 连续行主序输入零拷贝借用；非连续 / 列主序回退 read_view 物化。
                    let (dims, elems): (Vec<usize>, Cow<'_, [f32]>) = match Self::f32_slice(x) {
                        Some((slice, shape)) => (shape, Cow::Borrowed(slice)),
                        None => {
                            let a = read_view::<f32>(x)?;
                            (a.dims, Cow::Owned(a.elems))
                        }
                    };
                    let d = *dims
                        .last()
                        .ok_or_else(|| FrameError::shape_mismatch(&[1], &[]))?;
                    let rows = elems.len() / d;
                    let out = self.softmax(elems.as_ref(), rows, d)?;
                    Ok(vec![write_view(&dims, &out, dev)?])
                }
            }
        }
    }

    impl Kernel for VendorKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }

        fn strategy(&self) -> KernelStrategy {
            self.strategy
        }
    }

    /// 通用厂商内核工厂：`prefix` 剥算子名，`map` 查标签，`backend` 取上下文。
    /// 无设备 / 非 f32 / 未配置 / 标签不支持返回 `None`（回退参考，不伪接通）。
    pub(crate) fn factory(
        backend: &'static str,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        prefix: &str,
        map: &HashMap<String, (String, KernelStrategy)>,
    ) -> Option<Arc<dyn Kernel>> {
        if dtype != DType::F32 && dtype != DType::F16 {
            return None;
        }
        let op_name = name.strip_prefix(prefix)?.replace('-', "_");
        let (label, strategy) = map.get(&op_name)?;
        let op = Op::from_label(label)?;
        let ctx = ctx(backend)?;
        let kind = OpKind::from_name(&op_name);
        Some(Arc::new(VendorKernel {
            def: OpDef::new(kind.clone(), name),
            key: OpKey {
                kind,
                device,
                dtype,
                layout,
            },
            ctx,
            op,
            strategy: *strategy,
        }))
    }
}
