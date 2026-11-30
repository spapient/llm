//! 配置化 v2：设备、精度、并行、量化、引擎预算与算子清单。
//!
//! 设计立场（对照参考内核层档案的不足做了强化）：
//!
//! - **全部 typed 结构化**：算子签名、内核策略、容差、基准档都是具体 struct，不是松散
//!   的键值表；编译期字段齐备，启动期 [`Config::validate`] 校验不变量。
//! - **三层合并**：内置默认值 → 档案覆盖 → 运行时覆写，[`ProfileConfig::merge`] 按层
//!   解析；算子条目按名合并，不整表冲掉。
//! - **策略可执行**：[`operator::KernelPolicy`] 把参考档案里预留的 `strategy / tile /
//!   threads / isa` 落成真实字段，dispatch 选核时按偏好链择优；回退是有向链，启动期
//!   做存在性与环路校验。
//! - **签名画像与纯判定**：[`operator::TensorSpec`] 登记输入输出的秩 / 维度 / 精度 / 布局；
//!   config 层只存画像与不依赖运行时视图的纯判定，视图 ↔ 签名的对账编排归内核装配 / 选核边界。
//!
//! 编解码：设备档案走标准 TOML（公共装载原语见 [`crate::std::toml`]），装配层只写
//! “表 → typed 结构”；算子 TOML 档案装载器见 [`loader`]；权重 Manifest 走
//! [`crate::std::json`] 最小子集，配置层 JSON 大对象反序列化仍为适配点。

pub mod loader;
pub mod meta;
pub mod operator;
pub mod profile;

pub use operator::{
    BenchSpec, KernelPolicy, KernelStrategy, OperatorConfig, OperatorSetConfig, TensorSpec,
    ToleranceSpec,
};
pub use profile::{
    EngineConfig, ParallelConfig, ParallelDim, PrecisionConfig, QuantConfig, QuantScheme,
};

use crate::device::framework::FrameworkRegistry;
use crate::device::{DeviceArchive, DeviceConfig, FrameworkAdapter};
use crate::std::compress::{CodecConfig, CompressParallelConfig, FrameConfig};
use crate::std::error::{FrameError, Result};
use crate::std::toml::{extract, load_table, reject_unknown, Table};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// 配置校验契约：所有配置在构建上下文前过一遍。
pub trait Config: Sized {
    fn validate(&self) -> Result<()>;
}

/// 内置约定相对路径（清单缺键兜底）；与随仓档案布局一致。
const DEFAULT_DEVICE: &str = ".cargo/device/device.toml";
const DEFAULT_OPERATORS: &str = ".cargo/device/operators.toml";

/// 仓根目录：主 crate 清单目录即仓根；外部成员经本层入口取绝对路径，不各自回溯 manifest。
fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// 档案布局锚点：设备 / 算子档案绝对路径。相对路径由清单 `[package.metadata.paths]` 声明。
#[derive(Clone, Debug)]
pub struct ArchivePaths {
    /// 设备档案绝对路径。
    pub device: PathBuf,
    /// 算子档案绝对路径。
    pub operators: PathBuf,
}

impl ArchivePaths {
    /// 从清单表装配；`package.metadata.paths` 段缺失或键非字符串时回退约定相对路径。
    fn from_table(table: &Table) -> Self {
        let paths = extract::<&Table>(table, "package")
            .and_then(|pkg| extract::<&Table>(pkg, "metadata"))
            .and_then(|meta| extract::<&Table>(meta, "paths"));
        let device = paths
            .and_then(|paths| extract::<&str>(paths, "device_archive"))
            .unwrap_or(DEFAULT_DEVICE);
        let operators = paths
            .and_then(|paths| extract::<&str>(paths, "operators_archive"))
            .unwrap_or(DEFAULT_OPERATORS);
        let root = workspace_root();
        Self {
            device: root.join(device),
            operators: root.join(operators),
        }
    }

    /// 读清单装配；清单缺失时按空表处理，回退约定路径。
    fn load() -> Self {
        let manifest = workspace_root().join("Cargo.toml");
        let table = load_table(manifest.to_str().unwrap_or_default()).unwrap_or_default();
        Self::from_table(&table)
    }
}

/// 解析档案 `[compress]` 段：帧尾校验和开关与块级并行边界；缺段回退默认配置。
///
/// 段与字段可选；边界越界（块大小 / 阈值为 0、worker 超硬顶）由
/// [`CompressParallelConfig::from_fields`] 在装配期拒绝。
fn parse_compress(table: &Table) -> Result<CodecConfig> {
    let Some(entry) = extract::<&Table>(table, "compress") else {
        return Ok(CodecConfig::default());
    };
    reject_unknown(entry, &["checksum", "parallel"], "compress")?;
    let checksum = extract::<bool>(entry, "checksum").unwrap_or(true);

    let parallel = match extract::<&Table>(entry, "parallel") {
        Some(parallel_table) => {
            reject_unknown(
                parallel_table,
                &["enabled", "block_size", "min_parallel", "max_workers"],
                "compress.parallel",
            )?;
            let default = CompressParallelConfig::default();
            let enabled = extract::<bool>(parallel_table, "enabled").unwrap_or(true);
            let block_size =
                extract::<usize>(parallel_table, "block_size").unwrap_or(default.block_size());
            let min_parallel =
                extract::<usize>(parallel_table, "min_parallel").unwrap_or(default.min_parallel());
            let max_workers =
                extract::<usize>(parallel_table, "max_workers").unwrap_or(default.max_workers());
            CompressParallelConfig::from_fields(enabled, block_size, min_parallel, max_workers)?
        }
        None => CompressParallelConfig::default(),
    };

    Ok(CodecConfig::new(FrameConfig::new(checksum), parallel))
}

static PATHS: OnceLock<ArchivePaths> = OnceLock::new();

/// 取只读缓存的档案布局锚点；首次调用时装配。
pub fn archive_paths() -> &'static ArchivePaths {
    PATHS.get_or_init(ArchivePaths::load)
}

/// 顶层运行画像：各子配置 + 算子清单。`resolve` 在装配上下文前统一过校验。
///
/// 设备默认值由装配层按探测结果覆写；此处给主机 CPU 占位（见 [`DeviceConfig::default`]）。
#[derive(Clone, Debug, Default)]
pub struct ProfileConfig {
    pub device: DeviceConfig,
    pub precision: PrecisionConfig,
    pub parallel: ParallelConfig,
    pub quant: QuantConfig,
    pub engine: EngineConfig,
    pub operators: OperatorSetConfig,
    pub archive: DeviceArchive,
    pub compress: CodecConfig,
}

impl ProfileConfig {
    /// 三层合并：`base`（默认 / 档案）被 `overlay`（运行时覆写）覆盖；算子按名合并。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            device: overlay.device.clone(),
            precision: overlay.precision,
            parallel: overlay.parallel,
            quant: overlay.quant,
            engine: overlay.engine,
            operators: OperatorSetConfig::merge(&base.operators, &overlay.operators),
            archive: DeviceArchive::merge(&base.archive, &overlay.archive),
            compress: overlay.compress,
        }
    }

    /// 校验全部子配置与算子清单；子配置内部不变量 + 跨配置一致性（量化方案 ↔ 存储精度）。
    pub fn resolve(self) -> Result<Self> {
        self.precision.validate()?;
        self.parallel.validate()?;
        self.quant.validate()?;
        self.engine.validate()?;
        if !self.quant.storage_matches(self.precision.storage) {
            return Err(FrameError::InvalidState(format!(
                "quant scheme {:?} incompatible with storage dtype {}",
                self.quant.scheme,
                self.precision.storage.as_str()
            )));
        }
        self.operators.validate()?;
        self.archive.validate()?;
        Ok(self)
    }

    /// 从档案布局锚点装配：读设备表 + 算子画像档案 → 叠到默认 profile → 统一校验。
    /// 两档案路径由 [`ArchivePaths`] 显式声明（`Cargo.toml` 的 `[package.metadata.paths]`），不再按同目录推导；
    /// 算子档案缺失时退空清单（档案可选）。
    pub fn load_device_file(paths: &ArchivePaths) -> Result<Self> {
        let device_path = paths
            .device
            .to_str()
            .ok_or_else(|| FrameError::Format("device archive path is not utf-8".into()))?;
        let table = crate::std::toml::load_table(device_path)?;
        let archive = DeviceArchive::from_table(&table)?;
        let operators_path = paths
            .operators
            .to_str()
            .ok_or_else(|| FrameError::Format("operators archive path is not utf-8".into()))?;
        let operators = loader::load_operators_file(operators_path)?;
        let overlay = Self {
            device: archive.active.clone(),
            precision: PrecisionConfig::default(),
            parallel: ParallelConfig::default(),
            quant: QuantConfig::default(),
            engine: EngineConfig::default(),
            operators,
            archive,
            compress: parse_compress(&table)?,
        };
        Self::merge(&Self::default(), &overlay).resolve()
    }

    /// 取项目配置锚定的随仓档案装配；测试、夹具与装配入口共用同一路径事实源。
    pub fn load_shipped() -> Result<Self> {
        Self::load_device_file(archive_paths())
    }

    /// 由设备档案装配框架注册表：加速器栈仅注册本机已编译对应 feature 的栈。
    pub fn registry(&self) -> FrameworkRegistry {
        FrameworkRegistry::from_archive(&Arc::new(self.archive.clone()))
    }

    /// 解析活动设备适配：遵循档案 `[active]` 段声明的设备与框架；声明栈未注册时回退设备兜底适配。
    pub fn active_adapter(&self) -> Option<Arc<dyn FrameworkAdapter>> {
        self.registry()
            .resolve(&self.device.device, self.device.framework.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::framework::Framework;
    use crate::device::IsaPreference;
    use crate::dtype::DType;
    use crate::prof::operator::OpKind;
    use crate::std::shape::MemoryLayout;
    use crate::std::toml::parse;

    crate::rstest!(profile_defaults_valid, [] {
        let profile = ProfileConfig::default();
        profile.resolve().expect("default profile must validate");
    });

    crate::rstest!(quant_storage_mismatch_rejected, [] {
        let profile = ProfileConfig {
            quant: QuantConfig {
                scheme: QuantScheme::Int8PerTensor,
                ..Default::default()
            },
            precision: PrecisionConfig {
                storage: DType::F32,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(profile.resolve().is_err());
    });

    crate::rstest!(operator_fallback_chain, [] {
        let set = OperatorSetConfig {
            ops: vec![
                OperatorConfig {
                    name: "moe_route_v2".into(),
                    dtypes: vec![DType::F32],
                    fallback: vec!["route_topk".into()],
                    enabled: true,
                    ..Default::default()
                },
                OperatorConfig {
                    name: "route_topk".into(),
                    kind: Some(OpKind::RouteTopK),
                    enabled: true,
                    ..Default::default()
                },
            ],
        };
        set.validate().expect("fallback chain resolves");
    });

    crate::rstest!(operator_fallback_unknown_rejected, [] {
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "ghost".into(),
                fallback: vec!["no_such_op".into()],
                enabled: true,
                ..Default::default()
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(shipped_device_archive_loads, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device.toml loads and validates");
        let models: Vec<&str> = profile.archive.devices.iter().map(|d| d.model.as_str()).collect();
        assert!(models.contains(&"Intel Core / Xeon"));
        assert!(models.contains(&"AMD Ryzen / EPYC"));
        assert!(models.contains(&"Arm Cortex / Neoverse"));
        assert!(models.contains(&"Apple M5 Pro CPU"));
        assert!(models.contains(&"Apple Neural Engine"));
        assert!(models.contains(&"RTX A3000M"));
        assert!(models.contains(&"Ascend 910B"));
        assert!(models.contains(&"Dimensity 9300 APU"));
        assert!(models.contains(&"Hygon DCU3"));
        assert_eq!(profile.archive.devices.len(), 22);
        // 单栈 / 单一项省略最优字段时，由清单唯一项兜底。
        let t600 = profile.archive.devices.iter().find(|d| d.model == "T600").unwrap();
        assert_eq!(t600.optimal_framework, Some("cuda".to_string()));
        assert_eq!(t600.optimal_isa, Some(IsaPreference::Vendor));
        // 加速器只登记单元名；精度 / 核数复用设备层字段。
        let a3000m = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "RTX A3000M")
            .unwrap();
        assert_eq!(a3000m.accelerator, Some("tensor_core".to_string()));
        let ane = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "Apple Neural Engine")
            .unwrap();
        assert_eq!(ane.accelerator, Some("ane".to_string()));
        // 档案装配到注册表：活动设备（cpu / native）解析到 CPU 参考路径适配。
        let adapter = profile.active_adapter().expect("active device resolves an adapter");
        assert_eq!(adapter.framework(), Framework::native());
    });

    crate::rstest!(shipped_operator_loader_loads, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device + operator archives load and validate");
        assert_eq!(profile.operators.ops.len(), 25);

        let matmul = profile.operators.get("matmul").expect("matmul present");
        assert!(matmul.enabled);
        assert_eq!(
            matmul.policy.strategy,
            vec![KernelStrategy::Reference, KernelStrategy::Blas, KernelStrategy::Vendor]
        );
        assert_eq!(matmul.bench.len(), 1);

        // 回退链目标在档案内声明；存在性与环路由 resolve 的算子校验把关。
        let gemv = profile.operators.get("gemv").expect("gemv present");
        assert_eq!(gemv.fallback, vec!["matmul"]);
        let attention = profile.operators.get("attention").expect("attention present");
        assert_eq!(attention.fallback, vec!["matmul"]);

        // 内核属性随档案下沉；基准档只挂在矩阵族代表形状上。
        let rms = profile.operators.get("rms_norm").expect("rms_norm present");
        assert_eq!(rms.attrs.f32("eps"), Some(1e-5));
        assert_eq!(gemv.bench.len(), 1);
        assert_eq!(attention.bench.len(), 1);

        // 随仓 TOML 档案可独立解析：条目数与基准档数量和装配结果一致。
        let ops_path = archive_paths().operators.clone();
        let text = std::fs::read_to_string(ops_path).expect("ops file reads");
        let set = loader::parse_operators(&text).expect("shipped archive parses");
        assert_eq!(set.ops.len(), profile.operators.ops.len());
        for original in &profile.operators.ops {
            let restored = set.get(&original.name).expect("name present in archive");
            assert_eq!(restored.bench.len(), original.bench.len());
        }
    });

    crate::rstest!(dtype_preference_filter, [] {
        let op = OperatorConfig {
            name: "qmatmul".into(),
            dtypes: vec![DType::F32, DType::I32],
            enabled: true,
            ..Default::default()
        };
        assert!(op
            .eligibility()
            .matches(DType::F32, MemoryLayout::RowMajor, &[], None));
        assert!(!op
            .eligibility()
            .matches(DType::F16, MemoryLayout::RowMajor, &[], None));
    });

    crate::rstest!(shipped_config_resolves_under_workspace_root, [] {
        let paths = archive_paths();
        assert!(paths.device.starts_with(workspace_root()));
        assert!(paths.operators.starts_with(workspace_root()));
        assert!(paths.device.ends_with("device.toml"));
        assert!(paths.operators.ends_with("operators.toml"));
    });

    crate::rstest!(empty_table_falls_back_to_default_paths, [] {
        let paths = ArchivePaths::from_table(&Table::new());
        assert_eq!(paths.device, workspace_root().join(DEFAULT_DEVICE));
        assert_eq!(paths.operators, workspace_root().join(DEFAULT_OPERATORS));
    });

    crate::rstest!(compress_empty_table_falls_back_to_default, [] {
        let table: Table = parse("").expect("empty table valid");
        let cfg = parse_compress(&table).expect("default compress config parses");
        assert_eq!(cfg, CodecConfig::default());
    });

    crate::rstest!(compress_section_fields_override_defaults, [] {
        let table: Table = parse(
            "[compress]\nchecksum = false\n[compress.parallel]\nenabled = false\nblock_size = 2048\nmin_parallel = 8192\nmax_workers = 3\n",
        )
        .expect("toml valid");
        let cfg = parse_compress(&table).expect("override parses");
        assert!(!cfg.frame().checksum());
        let parallel = cfg.parallel();
        assert!(!parallel.enabled());
        assert_eq!(parallel.block_size(), 2048);
        assert_eq!(parallel.min_parallel(), 8192);
        assert_eq!(parallel.max_workers(), 3);
    });

    crate::rstest!(compress_rejects_unknown_section_key, [] {
        let table: Table = parse("[compress]\nbogus = 1").expect("toml valid");
        assert!(parse_compress(&table).is_err());
    });

    crate::rstest!(compress_rejects_invalid_parallel_boundary, [] {
        let table: Table = parse("[compress.parallel]\nblock_size = 0").expect("toml valid");
        assert!(parse_compress(&table).is_err());
    });

    crate::rstest!(shipped_compress_archive_loads_defaults, [] {
        let profile = ProfileConfig::load_shipped().expect("shipped profile loads");
        assert!(profile.compress.frame().checksum());
        let parallel = profile.compress.parallel();
        assert!(parallel.enabled());
        assert_eq!(parallel.block_size(), 64 * 1024);
        assert_eq!(parallel.min_parallel(), 256 * 1024);
        assert_eq!(parallel.max_workers(), 0);
    });

    crate::rstest!(metadata_paths_section_overrides_defaults, [] {
        let table: Table = parse(
            "[package.metadata.paths]\ndevice_archive = \"data/custom-device.toml\"\noperators_archive = \"data/custom-ops.toml\"\n",
        )
        .expect("toml parses");
        let paths = ArchivePaths::from_table(&table);
        assert_eq!(paths.device, workspace_root().join("data/custom-device.toml"));
        assert_eq!(paths.operators, workspace_root().join("data/custom-ops.toml"));
    });

    crate::rstest!(absolute_path_is_preserved, [] {
        let table: Table =
            parse("[package.metadata.paths]\ndevice_archive = \"/var/lib/device.toml\"\n")
                .expect("toml parses");
        let paths = ArchivePaths::from_table(&table);
        assert_eq!(paths.device, PathBuf::from("/var/lib/device.toml"));
        assert_eq!(paths.operators, workspace_root().join(DEFAULT_OPERATORS));
    });
}
