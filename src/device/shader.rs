//! 厂商内核 shader / ISA 语言与产物形态抽象。
//!
//! 既有七栈内核实现按挂载路径分三类（事实口径，见各栈档案头部注释）：
//! - **厂商 BLAS 库**：`cuda`(cuBLAS)、`musa`(muBLAS)、`sycl`(oneMKL)、`metal`/`metal-mps`
//!   (MPS 预编译框架)；框架不自编 shader，只经统一 C ABI 调库。
//! - **运行时源码 JIT**：`opencl`（内嵌 OpenCL C 程序由运行时编译）；`rocm` 预留 HIP C++ 槽位。
//! - **离线二进制内嵌**：`vulkan`（GLSL 离线编成 SPIR-V 字节数组，运行期装载）。
//!
//! 本层只做静态描述与栈→形态对账：不持有设备句柄、不触发编译、不产生内核数值。未来各栈
//! 自写自定义内核（CUDA C / MUSA C / SYCL C++ / Metal Shading Language）时，复用同一语言轴，
//! 把产物形态从 BLAS 切到对应 JIT / 离线二进制即可，装配链路不动。

/// 内核源语言 / 指令集形态。封闭轴：名表只在此处登记一份。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum KernelLanguage {
    /// 主机参考计算，无厂商 shader。
    #[default]
    Native,
    /// 厂商 BLAS / 预编译框架调用，无自有内核源码。
    BlasLibrary,
    /// OpenCL C 程序（运行时 JIT 编译进上下文）。
    OpenClC,
    /// GLSL → SPIR-V（Vulkan compute shader，离线编译字节内嵌）。
    GlslSpirV,
    /// CUDA C / NVRTC（槽位：当前既有实现走 cuBLAS，无自有 kernel）。
    CudaC,
    /// MUSA C（槽位：当前既有实现走 muBLAS）。
    MusaC,
    /// SYCL C++（槽位：当前既有实现走 oneMKL）。
    SyclCpp,
    /// Metal Shading Language（槽位：当前既有实现走 MPS 框架）。
    MetalShader,
    /// HIP C++（ROCm 占位槽位）。
    HipC,
}

crate::name_enum!(KernelLanguage {
    Native => "native",
    BlasLibrary => "blas_library",
    OpenClC => "opencl_c",
    GlslSpirV => "glsl_spirv",
    CudaC => "cuda_c",
    MusaC => "musa_c",
    SyclCpp => "sycl_cpp",
    MetalShader => "metal_shader",
    HipC => "hip_c",
});

/// 内核产物 / 编译形态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ArtifactKind {
    /// 主机参考计算，无产物。
    #[default]
    Native,
    /// 链接 / 动态加载厂商 BLAS 或预编译框架，不产出自有内核。
    Blas,
    /// 运行时源码 JIT（NVRTC / OpenCL 程序编译 / mcc / SYCL / HIP / Metal 源编译）。
    SourceJit,
    /// 离线编译二进制内嵌（SPIR-V 字节数组 / cubin / ptx / metallib）。
    OfflineBinary,
}

crate::name_enum!(ArtifactKind {
    Native => "native",
    Blas => "blas",
    SourceJit => "source_jit",
    OfflineBinary => "offline_binary",
});

impl KernelLanguage {
    /// 按栈名取既有实现的内核语言形态；未知 / 未登记栈返回 `None`，由档案校验拦截漂移。
    ///
    /// `metal-mps` / `metal-mpsgraph` 归 Metal 族；既有 Metal 实现走 MPS 预编译框架，故归 BLAS。
    pub fn for_stack(stack: &str) -> Option<Self> {
        Some(match stack.trim() {
            "native" => Self::Native,
            "cuda" => Self::BlasLibrary,
            "musa" => Self::BlasLibrary,
            "sycl" => Self::BlasLibrary,
            "metal" | "metal-mps" | "metal-mpsgraph" => Self::BlasLibrary,
            "opencl" => Self::OpenClC,
            "vulkan" => Self::GlslSpirV,
            "rocm" => Self::HipC,
            _ => return None,
        })
    }
}

impl ArtifactKind {
    /// 由语言形态派生默认产物形态；语言轴后续接自定义内核时，产物口径随此派生。
    pub fn for_language(language: KernelLanguage) -> Self {
        match language {
            KernelLanguage::Native => Self::Native,
            KernelLanguage::BlasLibrary => Self::Blas,
            KernelLanguage::GlslSpirV => Self::OfflineBinary,
            _ => Self::SourceJit,
        }
    }
}

/// 一条厂商内核的静态描述：所属栈、语言、产物形态、入口符号与工作组配置。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    /// 栈名（framework.toml `name` 口径）。
    pub stack: Box<str>,
    pub language: KernelLanguage,
    pub artifact: ArtifactKind,
    /// 桥入口符号（统一 C ABI 名，如 `llm_sgemm`）；BLAS 槽位记库调用锚点。
    pub entry: Box<str>,
    /// 工作组 / 线程块三维配置；BLAS / 标量族为 `None`。
    pub work_group: Option<[u32; 3]>,
}

impl KernelSpec {
    /// 按栈名装配静态描述；产物形态由语言派生。未知栈返回 `None`。
    pub fn for_stack(stack: &str, entry: &str) -> Option<Self> {
        let language = KernelLanguage::for_stack(stack)?;
        Some(Self {
            stack: stack.into(),
            language,
            artifact: ArtifactKind::for_language(language),
            entry: entry.into(),
            work_group: None,
        })
    }

    /// 附加工作组 / 线程块三维配置（builder 链式）。
    pub fn with_work_group(mut self, work_group: [u32; 3]) -> Self {
        self.work_group = Some(work_group);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(language_maps_known_stacks_to_existing_implementation, [] {
        let cases = [
            ("native", KernelLanguage::Native),
            ("cuda", KernelLanguage::BlasLibrary),
            ("musa", KernelLanguage::BlasLibrary),
            ("sycl", KernelLanguage::BlasLibrary),
            ("metal", KernelLanguage::BlasLibrary),
            ("metal-mps", KernelLanguage::BlasLibrary),
            ("opencl", KernelLanguage::OpenClC),
            ("vulkan", KernelLanguage::GlslSpirV),
            ("rocm", KernelLanguage::HipC),
        ];
        for (stack, want) in cases {
            assert_eq!(KernelLanguage::for_stack(stack), Some(want), "stack {stack}");
        }
    });

    crate::rstest!(language_rejects_unknown_stack, [] {
        assert!(KernelLanguage::for_stack("tpu-vendor").is_none());
        assert!(KernelLanguage::for_stack("").is_none());
    });

    crate::rstest!(artifact_follows_language, [] {
        assert_eq!(
            ArtifactKind::for_language(KernelLanguage::GlslSpirV),
            ArtifactKind::OfflineBinary
        );
        assert_eq!(
            ArtifactKind::for_language(KernelLanguage::BlasLibrary),
            ArtifactKind::Blas
        );
        assert_eq!(
            ArtifactKind::for_language(KernelLanguage::OpenClC),
            ArtifactKind::SourceJit
        );
        assert_eq!(
            ArtifactKind::for_language(KernelLanguage::Native),
            ArtifactKind::Native
        );
    });

    crate::rstest!(language_name_roundtrip, [] {
        for lang in [
            KernelLanguage::Native,
            KernelLanguage::BlasLibrary,
            KernelLanguage::OpenClC,
            KernelLanguage::GlslSpirV,
            KernelLanguage::CudaC,
            KernelLanguage::MusaC,
            KernelLanguage::SyclCpp,
            KernelLanguage::MetalShader,
            KernelLanguage::HipC,
        ] {
            assert_eq!(KernelLanguage::from_name(lang.as_str()), Some(lang));
        }
    });

    crate::rstest!(kernel_spec_assembles_stack_language_artifact_and_entry, [] {
        let spec = KernelSpec::for_stack("vulkan", "llm_sgemm")
            .expect("vulkan known")
            .with_work_group([16, 16, 1]);
        assert_eq!(spec.language, KernelLanguage::GlslSpirV);
        assert_eq!(spec.artifact, ArtifactKind::OfflineBinary);
        assert_eq!(spec.entry.as_ref(), "llm_sgemm");
        assert_eq!(spec.work_group, Some([16, 16, 1]));
        assert!(KernelSpec::for_stack("nope", "llm_x").is_none());
    });
}
