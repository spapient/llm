//! 配置化 v2：设备、精度、并行、量化、引擎预算与算子清单。
//!
//! 设计立场（对照参考内核层档案的不足做了强化）：
//!
//! - **全部 typed 结构化**：算子签名、内核策略、容差、基准档都是具体 struct，不是松散
//!   的键值表；编译期字段齐备，启动期 [`Config::validate`] 校验不变量。
//! - **三层合并**：内置默认值 → 档案覆盖 → 运行时覆写，[`ProfileConfig::merge`] 按层
//!   解析；算子条目按名合并，不整表冲掉。
//! - **策略可执行**：[`policy::KernelPolicy`] 把参考档案里预留的 `strategy / tile /
//!   threads / isa` 落成真实字段，dispatch 选核时按偏好链择优；回退是有向链，启动期
//!   做存在性与环路校验。
//! - **签名可对账**：[`operator::TensorSpec`] 登记输入输出的秩 / 维度 / 精度 / 布局，
//!   供图校验与跨后端对拍比对；档案与内核签名漂移在启动期暴露。
//!
//! 编解码：设备档案走标准 TOML（公共装载原语见 [`crate::std::toml`]），装配层只写
//! “表 → typed 结构”；算子 TOML 档案装配器见 [`archive`]；JSON codec 仍为适配点。

pub mod archive;
pub mod engine;
pub mod meta;
pub mod operator;
pub mod parallel;
pub mod policy;
pub mod precision;
pub mod quant;

pub use engine::EngineConfig;
pub use operator::{BenchSpec, OperatorConfig, OperatorSetConfig, TensorSpec, ToleranceSpec};
pub use parallel::{ParallelConfig, ParallelDim};
pub use policy::{KernelPolicy, KernelStrategy};
pub use precision::PrecisionConfig;
pub use quant::{QuantConfig, QuantScheme};

use crate::device::framework::FrameworkRegistry;
use crate::device::{DeviceArchive, DeviceConfig, FrameworkAdapter};
use crate::std::error::{FrameError, Result};
use std::sync::Arc;

/// 配置校验契约：所有配置在构建上下文前过一遍。
pub trait Config: Sized {
    fn validate(&self) -> Result<()>;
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

    /// 从设备档案文件装配：读 TOML 设备表 + 同目录算子画像档案 → 叠到默认 profile → 统一校验。
    /// 设备档案路径由装配层给定（骨架默认指向 `.cargo/device/device.toml`）；算子档案取同目录
    /// 的 `operators.toml`，缺失时退空清单（档案可选）。
    pub fn load_device_file(path: &str) -> Result<Self> {
        let table = crate::std::toml::load_table(path)?;
        let archive = DeviceArchive::from_table(&table)?;
        let ops_path = match path.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/operators.toml"),
            None => "operators.toml".to_string(),
        };
        let operators = archive::load_operators_file(&ops_path)?;
        let overlay = Self {
            device: archive.active.clone(),
            precision: PrecisionConfig::default(),
            parallel: ParallelConfig::default(),
            quant: QuantConfig::default(),
            engine: EngineConfig::default(),
            operators,
            archive,
        };
        Self::merge(&Self::default(), &overlay).resolve()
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
    use crate::prof::operator::{AttrMap, OpKind};
    use crate::std::shape::MemoryLayout;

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
                    kind: None,
                    dtypes: vec![DType::F32],
                    requires: Vec::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    attrs: AttrMap::default(),
                    policy: KernelPolicy::default(),
                    device: None,
                    dtype: None,
                    layout: None,
                    fallback: vec!["route_topk".into()],
                    enabled: true,
                    tolerance: None,
                    bench: Vec::new(),
                },
                OperatorConfig {
                    name: "route_topk".into(),
                    kind: Some(OpKind::RouteTopK),
                    dtypes: Vec::new(),
                    requires: Vec::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    attrs: AttrMap::default(),
                    policy: KernelPolicy::default(),
                    device: None,
                    dtype: None,
                    layout: None,
                    fallback: Vec::new(),
                    enabled: true,
                    tolerance: None,
                    bench: Vec::new(),
                },
            ],
        };
        set.validate().expect("fallback chain resolves");
    });

    crate::rstest!(operator_fallback_unknown_rejected, [] {
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "ghost".into(),
                kind: None,
                dtypes: Vec::new(),
                requires: Vec::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                attrs: AttrMap::default(),
                policy: KernelPolicy::default(),
                device: None,
                dtype: None,
                layout: None,
                fallback: vec!["no_such_op".into()],
                enabled: true,
                tolerance: None,
                bench: Vec::new(),
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(shipped_device_archive_loads, [] {
        let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
        let profile = ProfileConfig::load_device_file(&path)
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

    crate::rstest!(shipped_operator_archive_loads, [] {
        let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
        let profile = ProfileConfig::load_device_file(&path)
            .expect("shipped device + operator archives load and validate");
        assert_eq!(profile.operators.ops.len(), 21);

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
        let ops_path = format!(
            "{}/.cargo/device/operators.toml",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(&ops_path).expect("ops file reads");
        let set = archive::parse_operators(&text).expect("shipped archive parses");
        assert_eq!(set.ops.len(), profile.operators.ops.len());
        for original in &profile.operators.ops {
            let restored = set.get(&original.name).expect("name present in archive");
            assert_eq!(restored.bench.len(), original.bench.len());
        }
    });

    crate::rstest!(dtype_preference_filter, [] {
        let op = OperatorConfig {
            name: "qmatmul".into(),
            kind: None,
            dtypes: vec![DType::F32, DType::I32],
            requires: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            attrs: AttrMap::default(),
            policy: KernelPolicy::default(),
            device: None,
            dtype: None,
            layout: None,
            fallback: Vec::new(),
            enabled: true,
            tolerance: None,
            bench: Vec::new(),
        };
        assert!(op
            .eligibility()
            .matches(DType::F32, MemoryLayout::RowMajor, &[], None));
        assert!(!op
            .eligibility()
            .matches(DType::F16, MemoryLayout::RowMajor, &[], None));
    });
}
