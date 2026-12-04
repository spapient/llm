//! 登记表：设备表与栈表两张目录档案，身份轴 / 软件轴 / 画像轴正交。
//!
//! - 身份轴：[`DeviceEntry::kind`]（大类）+ [`DeviceEntry::vendor`]（厂商分类标签）+
//!   [`DeviceEntry::model`]（型号 SKU）。序号只属于运行时实例 [`crate::identity::DeviceId`]：
//!   同一型号画像可被多个物理实例（多 CPU / 多 GPU / 多 NPU）按序号共享，目录不按卡复制条目。
//! - 软件轴：[`DeviceEntry::frameworks`] 支持栈清单 + [`DeviceEntry::optimal_framework`]
//!   最优栈；栈名开放登记（代码不维护封闭枚举），是否随编译启用由 feature 门控把关。
//! - 画像轴：架构代号、精度 / 指令集集合与偏好、容量、算力。
//! - 栈表 [`FrameworkArchive`] 与设备表正交：登记每条栈的编译门控、平台约束、绑定依赖、
//!   从属关系与接通阶段；设备表只引用栈名，不重复登记绑定元数据。
//!
//! 厂商只是设备上的分类标签，不建独立厂商表；厂商→设备、框架→设备等反向关系全部派生，
//! 不在条目里重复存字段。登记表只承载装配期元数据；真实句柄、运行时能力画像与内核注册
//! 属后续阶段。

use crate::capability::CapabilityFlag;
use crate::dtype::DType;
use crate::identity::{DeviceId, DeviceKind, Framework, IsaPreference};
use crate::prof::operator::OpKind;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, extract_array, table_array, Table, Value};
use crate::strategy::KernelStrategy;
use std::collections::{HashMap, HashSet};

/// 活动设备绑定：运行时实例 + 选用框架栈。档案 `[active]` 段装配，属于设备目录侧概念。
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    pub device: DeviceId,
    pub framework: Framework,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            device: DeviceId::cpu(),
            framework: Framework::native(),
        }
    }
}

/// 设备登记条目：身份 + 软件栈 + 型号目录画像。
///
/// 运行时实测能力（fp16/bf16 标志、tensor core、线程与共享内存）由适配器上报到
/// [`crate::capability::Capability`]；本表只承载目录静态画像与选核偏好，两层不混层。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DeviceEntry {
    /// 硬件大类。
    pub kind: DeviceKind,
    /// 厂商分类标签（开放字符串，小写归一；空串 / 大类名在解析层拒绝）。
    pub vendor: String,
    /// 型号 / SKU（英文目录名）。
    pub model: String,
    /// 支持的框架栈名清单（开放栈名；可执行性由 `compiled()` 门控把关）。
    pub frameworks: Vec<String>,
    /// 最优框架；必须落在 [`Self::frameworks`] 内。省略且清单仅一项时由该项兜底。
    pub optimal_framework: Option<String>,
    /// 架构代号（如 `sm86` / `gfx942` / `armv9.2` / `metal4`），区分同厂商代际。
    pub arch: Option<String>,
    /// 板载显存 / 内存容量（MiB）；目录估算值，运行时以探测为准。
    pub memory_mb: Option<u64>,
    /// SM / EU / AI 核数量（目录估算）。
    pub compute_units: Option<u32>,
    /// 峰值 AI 算力：NPU 按 INT8 TOPS、GPU 按 Tensor TFLOPS（目录估算）。
    pub compute_tops: Option<u32>,
    /// 该型号支持的精度集合（计算 / 存储精度）。
    pub dtypes: Vec<DType>,
    /// 该型号支持的指令集 / SIMD 路径。
    pub isas: Vec<IsaPreference>,
    /// 最优计算精度；必须落在 [`Self::dtypes`] 内。省略且清单仅一项时由该项兜底。
    pub optimal_dtype: Option<DType>,
    /// 最优指令集；必须落在 [`Self::isas`] 内。省略且清单仅一项时由该项兜底。
    pub optimal_isa: Option<IsaPreference>,
    /// 片上 AI 加速单元名（可选，如 `tensor_core` / `ane` / `matrix_core` / `xmx`）。
    /// 精度集合、最优精度、核数、代际全部复用设备层字段，不在此重复登记。
    pub accelerator: Option<String>,
}

impl DeviceEntry {
    /// 身份键：大类 + 厂商 + 型号；序号是运行时实例地址，不进目录键。
    pub fn key(&self) -> (DeviceKind, String, String) {
        (self.kind, self.vendor.clone(), self.model.clone())
    }

    /// 栈登记优先级：最优栈居首，其余保持清单原序；供注册表回退选择排序，无需厂商代码分支。
    pub fn framework_order(&self) -> Vec<&str> {
        let Some(optimal) = self.optimal_framework.as_deref() else {
            return self.frameworks.iter().map(String::as_str).collect();
        };
        let mut ordered: Vec<&str> = self.frameworks.iter().map(String::as_str).collect();
        ordered.sort_by_key(|framework| *framework != optimal);
        ordered
    }

    /// 是否声明可走某框架栈（开放栈名精匹配）。
    pub fn has_framework(&self, framework: &str) -> bool {
        self.frameworks.iter().any(|name| name == framework)
    }
}

/// 设备档案：激活设备绑定 + 设备登记表。
#[derive(Clone, Debug, Default)]
pub struct DeviceArchive {
    pub active: DeviceConfig,
    pub devices: Vec<DeviceEntry>,
}

impl DeviceArchive {
    /// 从 TOML 表装配：`[active]` 绑定当前设备，`[[devices]]` 为设备登记表；
    /// 装配后过 [`Self::validate`] 不变量对账。
    pub fn from_table(table: &Table) -> Result<Self> {
        toml::reject_unknown(table, ARCHIVE_KEYS, "archive")?;
        crate::meta::validate_meta(extract::<&Table>(table, "meta"), "device archive")?;
        let active = match extract(table, "active") {
            Some(active) => {
                toml::reject_unknown(active, ACTIVE_KEYS, "active")?;
                let device = extract(active, "device")
                    .and_then(DeviceId::parse)
                    .ok_or_else(|| FrameError::Format("active.device: unknown device".into()))?;
                let framework = extract(active, "framework")
                    .and_then(Framework::from_name)
                    .unwrap_or(Framework::native());
                DeviceConfig { device, framework }
            }
            None => DeviceConfig::default(),
        };

        let devices = table_array(table, "devices")
            .iter()
            .map(|entry| {
                toml::reject_unknown(entry, DEVICE_KEYS, "device")?;
                parse_device(entry)
            })
            .collect::<Result<Vec<_>>>()?;

        let archive = Self { active, devices };
        archive.validate()?;
        Ok(archive)
    }

    /// 按运行时身份（大类 + 厂商）取目录画像；`DeviceId` 不带型号，型号由探测回填后
    /// 再按 [`Self::device`] 精匹配。序号只区分实例，不参与目录对账。
    pub fn find(&self, id: &DeviceId) -> Option<&DeviceEntry> {
        self.devices
            .iter()
            .find(|d| d.kind == id.kind && d.vendor == id.vendor.as_str())
    }

    /// 按目录身份键（大类 + 厂商 + 型号）查条目。
    pub fn device(&self, kind: DeviceKind, vendor: &str, model: &str) -> Option<&DeviceEntry> {
        self.devices
            .iter()
            .find(|d| d.kind == kind && d.vendor == vendor && d.model == model)
    }

    /// 某厂商标签名下的设备条目（按设备归属派生）。
    pub fn devices_for_vendor(&self, vendor: &str) -> Vec<&DeviceEntry> {
        self.devices.iter().filter(|d| d.vendor == vendor).collect()
    }

    /// 用到某框架栈的设备条目（派生反查）。
    pub fn devices_for_framework(&self, framework: &str) -> Vec<&DeviceEntry> {
        self.devices
            .iter()
            .filter(|d| d.has_framework(framework))
            .collect()
    }

    /// 某厂商可用的框架栈（由名下设备的支持清单并集派生，去重）。
    pub fn frameworks_for_vendor(&self, vendor: &str) -> Vec<&str> {
        unique_refs(
            self.devices_for_vendor(vendor)
                .iter()
                .flat_map(|d| d.frameworks.iter().map(String::as_str)),
        )
    }

    /// 用到某框架栈的厂商标签（派生反查，去重）。
    pub fn vendors_for_framework(&self, framework: &str) -> Vec<&str> {
        unique_refs(
            self.devices_for_framework(framework)
                .iter()
                .map(|d| d.vendor.as_str()),
        )
    }

    /// 身份键唯一；框架名非空（开放登记，不维护封闭枚举）；最优框架 / 精度 / 指令集必须落在各自支持清单内。
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for entry in &self.devices {
            if entry.vendor.trim().is_empty() || entry.model.trim().is_empty() {
                return Err(FrameError::InvalidState(
                    "device vendor and model must not be empty".into(),
                ));
            }
            if !seen.insert((entry.kind, entry.vendor.clone(), entry.model.clone())) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate device: {} {} {}",
                    entry.kind, entry.vendor, entry.model
                )));
            }
            for framework in &entry.frameworks {
                if framework.trim().is_empty() {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {}: framework name must not be empty",
                        entry.vendor, entry.model
                    )));
                }
            }
            let owner = format!("{} {}", entry.vendor, entry.model);
            ensure_optimal_in_list(
                &entry.frameworks,
                entry.optimal_framework.as_ref(),
                "framework",
                &owner,
            )?;
            ensure_optimal_in_list(&entry.dtypes, entry.optimal_dtype.as_ref(), "dtype", &owner)?;
            if let Some(accel) = &entry.accelerator {
                if accel.trim().is_empty() {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {} accelerator name must not be empty",
                        entry.vendor, entry.model
                    )));
                }
            }
            ensure_optimal_in_list(&entry.isas, entry.optimal_isa.as_ref(), "isa", &owner)?;
        }
        Ok(())
    }

    /// 按身份键合并 overlay：同键条目整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            active: overlay.active.clone(),
            devices: merge_by_key(&base.devices, &overlay.devices, DeviceEntry::key),
        }
    }
}

fn merge_by_key<T: Clone, K: PartialEq>(
    base: &[T],
    overlay: &[T],
    key: impl Fn(&T) -> K,
) -> Vec<T> {
    let mut merged = base.to_vec();
    for next in overlay {
        match merged
            .iter_mut()
            .find(|existing| key(existing) == key(next))
        {
            Some(existing) => *existing = next.clone(),
            None => merged.push(next.clone()),
        }
    }
    merged
}

// ── 栈登记表：编译门控 / 绑定元数据，与设备表正交 ──────────────────────────

/// 接通阶段：参考路径常驻；原生栈按稳定度分层。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameworkStatus {
    /// 主机参考回退路径，无第三方库。
    Reference,
    /// 已接通并验证。
    Stable,
    /// 部分接通，能力受限。
    Preview,
    /// 仅登记门控与绑定声明，实体未接通。
    #[default]
    Placeholder,
}

crate::name_enum!(FrameworkStatus {
    Reference => "reference",
    Stable => "stable",
    Preview => "preview",
    Placeholder => "placeholder",
});

/// 链接 / 装载模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinkMode {
    /// 无原生依赖（参考路径）。
    #[default]
    None,
    /// 运行期 dlopen 符号：构建机无需装 SDK，缺库运行期回带 `UnsupportedDevice`。
    DynamicLoading,
    /// 编译期动态链接驱动库（构建机须装对应库）。
    DynamicLinking,
    /// 静态链接原生库。
    StaticLinking,
    /// 绑定系统 framework（如 Apple Metal / CoreML / Accelerate）。
    SystemFramework,
}

crate::name_enum!(LinkMode {
    None => "none",
    DynamicLoading => "dynamic-loading",
    DynamicLinking => "dynamic-linking",
    StaticLinking => "static-linking",
    SystemFramework => "system-framework",
});

/// 目标平台约束；条目清单为空表示跨平台。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetPlatform {
    Linux,
    Windows,
    Macos,
    Android,
    /// Apple 生态族（macOS / iOS / tvOS / visionOS）。
    Apple,
}

crate::name_enum!(TargetPlatform {
    Linux => "linux",
    Windows => "windows",
    Macos => "macos",
    Android => "android",
    Apple => "apple",
});

impl TargetPlatform {
    /// 当前编译 target 是否落在该平台约束内；`Apple` 族覆盖 macOS / iOS / tvOS / visionOS。
    pub fn matches_current(&self) -> bool {
        match self {
            Self::Linux => cfg!(target_os = "linux"),
            Self::Windows => cfg!(target_os = "windows"),
            Self::Macos => cfg!(target_os = "macos"),
            Self::Android => cfg!(target_os = "android"),
            Self::Apple => cfg!(target_vendor = "apple"),
        }
    }
}

/// 绑定依赖声明：Rust 绑定 crate 及其按需开启的子 feature。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FrameworkDep {
    /// 绑定 crate 名（可选包名别名见 Cargo target 段）。
    pub crate_name: String,
    /// crate 版本约束；与 Cargo 清单 `[dependencies]` 同键对账，档案为单一事实源。
    pub version: String,
    /// 按需开启的子 feature；空清单不额外取子 feature。
    pub features: Vec<String>,
}

/// 栈登记条目：编译门控 + 平台约束 + 绑定依赖 + 从属关系 + 接通阶段。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FrameworkEntry {
    /// 开放栈名；与设备档案 `frameworks` 清单对应。
    pub name: String,
    /// 编译期 Cargo feature 名；`None` 表示参考路径，无 feature 门控。
    pub feature: Option<String>,
    /// 接通阶段。
    pub status: FrameworkStatus,
    /// 目标平台约束；空清单跨平台。
    pub platform: Vec<TargetPlatform>,
    /// 链接 / 装载模式。
    pub link: LinkMode,
    /// 从属主栈名清单（子能力位先有主栈）；必须落在本档案已登记条目内。
    pub requires: Vec<String>,
    /// 绑定依赖声明。
    pub deps: Vec<FrameworkDep>,
}

impl FrameworkEntry {
    /// 开放栈名回查 [`Framework`]；未归一失败时兜底参考路径。
    pub fn framework(&self) -> Framework {
        Framework::from_name(&self.name).unwrap_or_else(Framework::native)
    }

    /// 是否跨平台（平台清单为空）。
    pub fn cross_platform(&self) -> bool {
        self.platform.is_empty()
    }

    /// 当前编译 target 是否满足平台约束；空清单跨平台，任一命中即通过。
    pub fn platform_matches_current(&self) -> bool {
        self.cross_platform() || self.platform.iter().any(TargetPlatform::matches_current)
    }
}

/// 栈档案：一条栈一条登记条目。
#[derive(Clone, Debug, Default)]
pub struct FrameworkArchive {
    pub frameworks: Vec<FrameworkEntry>,
}

impl FrameworkArchive {
    /// 从 TOML 表装配；装配后过 [`Self::validate`] 不变量对账。
    pub fn from_table(table: &Table) -> Result<Self> {
        toml::reject_unknown(table, FRAMEWORK_ARCHIVE_KEYS, "framework archive")?;
        crate::meta::validate_meta(extract::<&Table>(table, "meta"), "framework archive")?;
        let frameworks = table_array(table, "frameworks")
            .iter()
            .map(|entry| parse_framework(entry))
            .collect::<Result<Vec<_>>>()?;
        let archive = Self { frameworks };
        archive.validate()?;
        Ok(archive)
    }

    /// 按栈名取条目。
    pub fn get(&self, name: &str) -> Option<&FrameworkEntry> {
        self.frameworks.iter().find(|entry| entry.name == name)
    }

    /// 栈名 → 编译期 feature 名；参考路径或未登记返回 `None`。
    pub fn feature_of(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(|entry| entry.feature.as_deref())
    }

    /// 栈名从属主栈清单；未登记返回空切片。
    pub fn requires(&self, name: &str) -> &[String] {
        self.get(name)
            .map(|entry| entry.requires.as_slice())
            .unwrap_or(&[])
    }

    /// 按名合并 overlay：同名单条整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            frameworks: merge_by_key(&base.frameworks, &overlay.frameworks, |entry| {
                entry.name.clone()
            }),
        }
    }

    /// 不变量对账：名非空唯一；feature 名非空；参考路径不带 feature；依赖 crate 非空；
    /// 从属指向已登记条目且从属关系无环。
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        let mut names = HashSet::new();
        for entry in &self.frameworks {
            if entry.name.trim().is_empty() {
                return Err(FrameError::InvalidState(
                    "framework name must not be empty".into(),
                ));
            }
            if !seen.insert(entry.name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate framework: {}",
                    entry.name
                )));
            }
            names.insert(entry.name.as_str());
            if let Some(feature) = &entry.feature {
                if feature.trim().is_empty() {
                    return Err(FrameError::InvalidState(format!(
                        "framework {} feature name must not be blank",
                        entry.name
                    )));
                }
            }
            if entry.status == FrameworkStatus::Reference && entry.feature.is_some() {
                return Err(FrameError::InvalidState(format!(
                    "reference framework {} must not carry a feature gate",
                    entry.name
                )));
            }
            for dep in &entry.deps {
                if dep.crate_name.trim().is_empty() || dep.version.trim().is_empty() {
                    return Err(FrameError::InvalidState(format!(
                        "framework {} dependency crate and version must not be empty",
                        entry.name
                    )));
                }
            }
        }
        for entry in &self.frameworks {
            for requirement in &entry.requires {
                if !names.contains(requirement.as_str()) {
                    return Err(FrameError::InvalidState(format!(
                        "framework {} requires unknown framework {requirement}",
                        entry.name
                    )));
                }
            }
        }
        require_acyclic(&self.frameworks)?;
        Ok(())
    }
}

fn parse_framework(table: &Table) -> Result<FrameworkEntry> {
    toml::reject_unknown(table, FRAMEWORK_ENTRY_KEYS, "framework")?;
    let name = toml::required_str(table, "name", "framework")?;
    let feature = extract::<String>(table, "feature").filter(|feature| !feature.trim().is_empty());
    let status =
        toml::enum_opt(table, "status", &name, FrameworkStatus::from_name)?.unwrap_or_default();
    let platform = toml::enum_list(
        table,
        "platform",
        &name,
        "platform",
        TargetPlatform::from_name,
    )?;
    let link = toml::enum_opt(table, "link", &name, LinkMode::from_name)?.unwrap_or_default();
    let requires = extract_array::<String>(table, "requires");
    let deps = table_array(table, "deps")
        .iter()
        .map(|entry| parse_framework_dep(entry))
        .collect::<Result<Vec<_>>>()?;
    Ok(FrameworkEntry {
        name,
        feature,
        status,
        platform,
        link,
        requires,
        deps,
    })
}

fn parse_framework_dep(table: &Table) -> Result<FrameworkDep> {
    toml::reject_unknown(table, FRAMEWORK_DEP_KEYS, "framework dep")?;
    let crate_name = toml::required_str(table, "crate", "framework dep")?;
    let version = toml::required_str(table, "version", "framework dep")?;
    let features = extract_array::<String>(table, "features");
    Ok(FrameworkDep {
        crate_name,
        version,
        features,
    })
}

/// 从属关系 DFS 环路检测：子能力 → 主栈不应回环。
fn require_acyclic(entries: &[FrameworkEntry]) -> Result<()> {
    let graph: HashMap<&str, &[String]> = entries
        .iter()
        .map(|entry| (entry.name.as_str(), entry.requires.as_slice()))
        .collect();
    let mut state: HashMap<&str, u8> = HashMap::new();
    for start in entries.iter().map(|entry| entry.name.as_str()) {
        visit_requirement(start, &graph, &mut state)?;
    }
    Ok(())
}

fn visit_requirement<'a>(
    node: &'a str,
    graph: &HashMap<&'a str, &'a [String]>,
    state: &mut HashMap<&'a str, u8>,
) -> Result<()> {
    match state.get(node).copied().unwrap_or(0) {
        2 => Ok(()),
        1 => Err(FrameError::InvalidState(format!(
            "framework dependency cycle at {node}"
        ))),
        _ => {
            state.insert(node, 1);
            if let Some(requirements) = graph.get(node) {
                for requirement in *requirements {
                    visit_requirement(requirement.as_str(), graph, state)?;
                }
            }
            state.insert(node, 2);
            Ok(())
        }
    }
}

/// 栈档案根表允许的段。
const FRAMEWORK_ARCHIVE_KEYS: &[&str] = &["meta", "frameworks"];

/// 栈条目允许的键。
const FRAMEWORK_ENTRY_KEYS: &[&str] = &[
    "name", "feature", "status", "platform", "link", "requires", "deps",
];

/// 栈依赖条目允许的键。
const FRAMEWORK_DEP_KEYS: &[&str] = &["crate", "version", "features"];

/// 档案根表允许的段；拼写漂移键名在装配期直接报错，不静默忽略。
const ARCHIVE_KEYS: &[&str] = &["active", "devices", "meta", "compress"];

/// `[active]` 段允许的键。
const ACTIVE_KEYS: &[&str] = &["device", "framework"];

/// 设备条目允许的键；顺序与 [`DeviceEntry`] 字段序一致，按身份 / 软件 / 画像三轴分组。
const DEVICE_KEYS: &[&str] = &[
    // 身份轴
    "kind",
    "vendor",
    "model",
    // 软件轴
    "frameworks",
    "optimal_framework",
    // 画像轴
    "arch",
    "memory_mb",
    "compute_units",
    "compute_tops",
    "dtypes",
    "isas",
    "optimal_dtype",
    "optimal_isa",
    "accelerator",
];

fn parse_device(table: &Table) -> Result<DeviceEntry> {
    let kind = extract(table, "kind")
        .and_then(DeviceKind::from_name)
        .ok_or_else(|| FrameError::Format("device: unknown device kind".into()))?;
    let vendor = toml::required_str(table, "vendor", "device")?;
    let model = toml::required_str(table, "model", "device")?;

    let frameworks = extract_array(table, "frameworks");
    let optimal_framework = explicit_or_single(extract(table, "optimal_framework"), &frameworks);
    let dtypes = toml::enum_list(table, "dtypes", &model, "dtype", DType::from_name)?;
    let optimal_dtype = explicit_or_single(
        toml::enum_opt(table, "optimal_dtype", &model, DType::from_name)?,
        &dtypes,
    );
    let isas = toml::enum_list(table, "isas", &model, "isa", IsaPreference::from_name)?;
    let optimal_isa = explicit_or_single(
        toml::enum_opt(table, "optimal_isa", &model, IsaPreference::from_name)?,
        &isas,
    );

    Ok(DeviceEntry {
        kind,
        vendor,
        model,
        frameworks,
        optimal_framework,
        arch: extract(table, "arch"),
        memory_mb: extract(table, "memory_mb"),
        compute_units: extract(table, "compute_units"),
        compute_tops: extract(table, "compute_tops"),
        dtypes,
        isas,
        optimal_dtype,
        optimal_isa,
        accelerator: extract(table, "accelerator"),
    })
}

/// 最优值兜底：显式给定优先；省略时清单仅一项取该项，空清单返回 `None`。
fn explicit_or_single<T: Clone>(explicit: Option<T>, list: &[T]) -> Option<T> {
    explicit.or_else(|| (list.len() == 1).then(|| list[0].clone()))
}

/// 校验最优值落在其支持清单内；`what` 为清单名（framework/dtype/isa），`owner` 进错误信息。
fn ensure_optimal_in_list<T: PartialEq + std::fmt::Display>(
    list: &[T],
    optimal: Option<&T>,
    what: &str,
    owner: &str,
) -> Result<()> {
    if let Some(optimal) = optimal {
        if !list.contains(optimal) {
            return Err(FrameError::InvalidState(format!(
                "device {owner} optimal {what} {optimal} not in supported {what}s"
            )));
        }
    }
    Ok(())
}

/// 引用序列去重保序；相等判定走 `PartialEq`，保持首次出现顺序。
fn unique_refs<T: PartialEq>(items: impl Iterator<Item = T>) -> Vec<T> {
    let mut out: Vec<T> = Vec::new();
    for item in items {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

// ── 驱动 / 探测端口档案（L3）：库名、符号、原语、句柄 ──────────────────────

/// 符号来源分族：决定库名 / 符号从哪来。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DriverBinding {
    /// 高层 Rust 绑定（cudarc），符号在 crate 内。
    #[default]
    Cudarc,
    /// 系统 framework 直绑（objc2-metal）。
    Objc2Metal,
    /// 运行期 dlopen（libloading），需库名与符号表。
    Libloading,
}

crate::name_enum!(DriverBinding {
    Cudarc => "cudarc",
    Objc2Metal => "objc2-metal",
    Libloading => "libloading",
});

/// 原生句柄类别。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandleKind {
    /// 不透明指针。
    #[default]
    Opaque,
    /// 命令队列。
    Queue,
    /// 裸指针。
    Pointer,
    /// 整数句柄。
    Integer,
}

crate::name_enum!(HandleKind {
    Opaque => "opaque",
    Queue => "queue",
    Pointer => "pointer",
    Integer => "integer",
});

/// 一条库路径：可选厂商 / 平台限定 + 库名；同一栈多厂商 / 多平台库名不同。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryPath {
    pub vendor: Option<String>,
    pub platform: Option<String>,
    pub path: String,
}

/// 驱动登记条目：探测原语 + 驱动原语 + 库名 / 符号 + 句柄类别。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DriverEntry {
    pub name: String,
    pub binding: DriverBinding,
    pub library: Vec<LibraryPath>,
    pub probe: String,
    pub probe_symbols: HashMap<String, String>,
    pub driver: String,
    pub driver_symbols: HashMap<String, String>,
    pub handle: HandleKind,
    pub sync: bool,
    /// 固件上报的驱动版本串（Metal / CUDA / MUSA / ROCm / SYCL …）；缺失回退代码内默认。
    pub version: Option<String>,
    /// 固定探测厂商标签（apple / nvidia / mthreads …）；libloading 族厂商由设备名运行期归名，留空。
    pub vendor: Option<String>,
    /// L4 厂商内核算子名前缀（如 `cuda-`）；无预置内核的栈留空。
    pub kernel_prefix: Option<String>,
    /// 厂商 ID → 标签表（Vulkan vendorID 等）；查表事实上提档案，Rust 只留一次直取规则。
    pub vendor_ids: Vec<(u32, String)>,
}

/// 驱动档案：一条栈一条登记条目。
#[derive(Clone, Debug, Default)]
pub struct DriverArchive {
    pub drivers: Vec<DriverEntry>,
}

impl DriverArchive {
    /// 从 TOML 表装配；装配后过 [`Self::validate`] 不变量对账。
    pub fn from_table(table: &Table) -> Result<Self> {
        toml::reject_unknown(table, DRIVER_ARCHIVE_KEYS, "driver archive")?;
        crate::meta::validate_meta(extract::<&Table>(table, "meta"), "driver archive")?;
        let drivers = table_array(table, "drivers")
            .iter()
            .map(|entry| parse_driver(entry))
            .collect::<Result<Vec<_>>>()?;
        let archive = Self { drivers };
        archive.validate()?;
        Ok(archive)
    }

    /// 按栈名取条目。
    pub fn get(&self, name: &str) -> Option<&DriverEntry> {
        self.drivers.iter().find(|entry| entry.name == name)
    }

    /// 聚合装载随仓驱动档案：`driver.toml`（`[meta]` + 可选 `[[drivers]]`）+ 同目录各后端
    /// `<name>.toml` 的 `[driver]` 表（按文件名排序，确定性合并，同名重复由 `validate` 拦截）。
    /// 六端各自 owns 驱动档案；`driver.toml` 仅余元信息。自定义目录无后端文件时降级为 base。
    pub fn load(paths: &crate::meta::ArchivePaths) -> Result<Self> {
        let driver_path = paths
            .driver
            .to_str()
            .ok_or_else(|| FrameError::Format("driver archive path is not utf-8".into()))?;
        let base = Self::from_table(&crate::std::toml::load_table(driver_path)?)?;
        let mut drivers = base.drivers;
        let dir = paths
            .driver
            .parent()
            .ok_or_else(|| FrameError::Format("driver archive path has no parent dir".into()))?;
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok().map(|d| d.path()))
                    .filter(|p| {
                        // 仅非隐藏 .toml：跳过 `._*` AppleDouble / `.DS_Store` 等垃圾文件。
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| !n.starts_with('.'))
                            && p.extension().is_some_and(|ext| ext == "toml")
                    })
                    .collect()
            })
            .unwrap_or_default();
        files.sort();
        for path in files {
            if path == paths.driver {
                continue;
            }
            let Some(text) = path.to_str() else { continue };
            // 不可解析的文件视为非后端档案跳过；含 [driver] 的合法文件做 schema 校验并上抛错误。
            let Ok(table) = crate::std::toml::load_table(text) else {
                continue;
            };
            if let Some(spec) = extract::<&Table>(&table, "driver") {
                drivers.push(parse_driver(spec)?);
            }
        }
        let archive = Self { drivers };
        archive.validate()?;
        Ok(archive)
    }

    /// 按名合并 overlay：同名单条整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            drivers: merge_by_key(&base.drivers, &overlay.drivers, |entry| entry.name.clone()),
        }
    }

    /// 名非空唯一；原语名非空；libloading 族必须给库名。
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for entry in &self.drivers {
            if entry.name.trim().is_empty() {
                return Err(FrameError::InvalidState(
                    "driver name must not be empty".into(),
                ));
            }
            if !seen.insert(entry.name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate driver: {}",
                    entry.name
                )));
            }
            if entry.probe.trim().is_empty() || entry.driver.trim().is_empty() {
                return Err(FrameError::InvalidState(format!(
                    "driver {} probe/driver primitive must not be empty",
                    entry.name
                )));
            }
            if entry.binding == DriverBinding::Libloading && entry.library.is_empty() {
                return Err(FrameError::InvalidState(format!(
                    "driver {} libloading requires library",
                    entry.name
                )));
            }
            // 平台分表键必须是已知目标平台，拼写漂移（如 linx）在解析期暴露。
            for library in &entry.library {
                if let Some(platform) = &library.platform {
                    if TargetPlatform::from_name(platform).is_none() {
                        return Err(FrameError::InvalidState(format!(
                            "driver {} library unknown platform {platform}",
                            entry.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn parse_driver(table: &Table) -> Result<DriverEntry> {
    toml::reject_unknown(table, DRIVER_ENTRY_KEYS, "driver")?;
    let name = toml::required_str(table, "name", "driver")?;
    let binding =
        toml::enum_opt(table, "binding", &name, DriverBinding::from_name)?.unwrap_or_default();
    let library = parse_library(table);
    let probe = toml::required_str(table, "probe", "driver")?;
    let probe_symbols = parse_symbols(table, "probe_symbols");
    let driver = toml::required_str(table, "driver", "driver")?;
    let driver_symbols = parse_symbols(table, "driver_symbols");
    let handle = toml::enum_opt(table, "handle", &name, HandleKind::from_name)?.unwrap_or_default();
    let sync = extract::<bool>(table, "sync").unwrap_or(false);
    let version = extract::<String>(table, "version");
    let vendor = extract::<String>(table, "vendor");
    let kernel_prefix = extract::<String>(table, "kernel_prefix");
    let vendor_ids = parse_vendor_ids(table);
    Ok(DriverEntry {
        name,
        binding,
        library,
        probe,
        probe_symbols,
        driver,
        driver_symbols,
        handle,
        sync,
        version,
        vendor,
        kernel_prefix,
        vendor_ids,
    })
}

/// 厂商 ID → 标签表数组：`[{ id, vendor }]`；条目缺字段跳过，缺省为空。
fn parse_vendor_ids(table: &Table) -> Vec<(u32, String)> {
    crate::std::toml::table_array(table, "vendor_ids")
        .iter()
        .filter_map(|t| {
            let id = extract::<u32>(t, "id")?;
            let vendor = extract::<String>(t, "vendor")?;
            Some((id, vendor))
        })
        .collect()
}

/// 库名三形态归一：缺失（高层绑定）/ 厂商分支数组 / 平台分表。
fn parse_library(table: &Table) -> Vec<LibraryPath> {
    let Some(value) = table.get("library") else {
        return Vec::new();
    };
    if let Some(arr) = value.as_array() {
        return arr
            .iter()
            .filter_map(|v| {
                let t = v.as_table()?;
                Some(LibraryPath {
                    vendor: extract::<String>(t, "vendor"),
                    platform: extract::<String>(t, "platform"),
                    path: extract::<String>(t, "path")?,
                })
            })
            .collect();
    }
    if let Some(t) = value.as_table() {
        return t
            .iter()
            .filter_map(|(platform, path)| {
                path.as_str().map(|s| LibraryPath {
                    vendor: None,
                    platform: Some(platform.clone()),
                    path: s.to_string(),
                })
            })
            .collect();
    }
    Vec::new()
}

/// 符号表：内联表全收（键开放，不同原语用不同符号名）。
fn parse_symbols(table: &Table, key: &str) -> HashMap<String, String> {
    table
        .get(key)
        .and_then(Value::as_table)
        .map(|t| {
            t.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

// ── 固件上报端口档案（L3）：版本、健康、能力实测映射 ──────────────────────

/// 能力读取入口：`fn` + `attr`（C 符号 + 属性）或 `prop`（objc 属性）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttributeRef {
    pub fn_name: Option<String>,
    pub attr: Option<String>,
    pub prop: Option<String>,
}

/// 架构代际 → 能力标志映射；`min` 兼容数值（sm 代际）与字符串（gfx 代号）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchFlag {
    pub min: String,
    pub flags: Vec<CapabilityFlag>,
}

/// 能力实测段：共享内存 / 线程数 / 架构读取入口 + 代际映射。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilityProbe {
    pub shared_mem: Option<AttributeRef>,
    pub max_threads: Option<AttributeRef>,
    pub arch: Option<AttributeRef>,
    pub arch_flags: Vec<ArchFlag>,
}

/// 固件登记条目：版本符号 + 健康原语 + 能力实测。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FirmwareEntry {
    pub name: String,
    pub driver_version: String,
    pub runtime_version: Option<String>,
    pub health: String,
    pub capability: Option<CapabilityProbe>,
}

/// 固件档案：一条栈一条登记条目。
#[derive(Clone, Debug, Default)]
pub struct FirmwareArchive {
    pub firmwares: Vec<FirmwareEntry>,
}

impl FirmwareArchive {
    /// 从 TOML 表装配；装配后过 [`Self::validate`] 不变量对账。
    pub fn from_table(table: &Table) -> Result<Self> {
        toml::reject_unknown(table, FIRMWARE_ARCHIVE_KEYS, "firmware archive")?;
        crate::meta::validate_meta(extract::<&Table>(table, "meta"), "firmware archive")?;
        let firmwares = table_array(table, "firmwares")
            .iter()
            .map(|entry| parse_firmware(entry))
            .collect::<Result<Vec<_>>>()?;
        let archive = Self { firmwares };
        archive.validate()?;
        Ok(archive)
    }

    /// 按栈名取条目。
    pub fn get(&self, name: &str) -> Option<&FirmwareEntry> {
        self.firmwares.iter().find(|entry| entry.name == name)
    }

    /// 按名合并 overlay：同名单条整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            firmwares: merge_by_key(&base.firmwares, &overlay.firmwares, |entry| {
                entry.name.clone()
            }),
        }
    }

    /// 名非空唯一；版本 / 健康原语名非空。
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for entry in &self.firmwares {
            if entry.name.trim().is_empty() {
                return Err(FrameError::InvalidState(
                    "firmware name must not be empty".into(),
                ));
            }
            if !seen.insert(entry.name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate firmware: {}",
                    entry.name
                )));
            }
            if entry.driver_version.trim().is_empty() || entry.health.trim().is_empty() {
                return Err(FrameError::InvalidState(format!(
                    "firmware {} version/health must not be empty",
                    entry.name
                )));
            }
            // 代际映射 min 唯一：同一能力段内重复 min 会让“最高命中”语义歧义。
            if let Some(capability) = &entry.capability {
                let mut mins = HashSet::new();
                for flag in &capability.arch_flags {
                    if !mins.insert(flag.min.clone()) {
                        return Err(FrameError::InvalidState(format!(
                            "firmware {} duplicate arch_flags min {}",
                            entry.name, flag.min
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn parse_firmware(table: &Table) -> Result<FirmwareEntry> {
    toml::reject_unknown(table, FIRMWARE_ENTRY_KEYS, "firmware")?;
    let name = toml::required_str(table, "name", "firmware")?;
    let driver_version = toml::required_str(table, "driver_version", "firmware")?;
    let runtime_version = extract::<String>(table, "runtime_version");
    let health = toml::required_str(table, "health", "firmware")?;
    let capability = table
        .get("capability")
        .and_then(Value::as_table)
        .map(parse_capability)
        .transpose()?;
    Ok(FirmwareEntry {
        name,
        driver_version,
        runtime_version,
        health,
        capability,
    })
}

fn parse_capability(table: &Table) -> Result<CapabilityProbe> {
    toml::reject_unknown(table, CAPABILITY_KEYS, "capability")?;
    let shared_mem = table
        .get("shared_mem")
        .and_then(Value::as_table)
        .map(parse_attribute_ref);
    let max_threads = table
        .get("max_threads")
        .and_then(Value::as_table)
        .map(parse_attribute_ref);
    let arch = table
        .get("arch")
        .and_then(Value::as_table)
        .map(parse_attribute_ref);
    let arch_flags = table_array(table, "arch_flags")
        .iter()
        .map(|entry| parse_arch_flag(entry))
        .collect::<Result<Vec<_>>>()?;
    Ok(CapabilityProbe {
        shared_mem,
        max_threads,
        arch,
        arch_flags,
    })
}

fn parse_attribute_ref(table: &Table) -> AttributeRef {
    AttributeRef {
        fn_name: extract::<String>(table, "fn"),
        attr: extract::<String>(table, "attr"),
        prop: extract::<String>(table, "prop"),
    }
}

fn parse_arch_flag(table: &Table) -> Result<ArchFlag> {
    toml::reject_unknown(table, ARCH_FLAG_KEYS, "arch flag")?;
    let min = table
        .get("min")
        .map(|v| {
            v.as_integer()
                .map(|i| i.to_string())
                .or_else(|| v.as_str().map(str::to_string))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let flags = toml::enum_list(
        table,
        "flags",
        "arch flag",
        "capability flag",
        CapabilityFlag::from_name,
    )?;
    Ok(ArchFlag { min, flags })
}

// ── 内核实现形态轴：源语言 / 指令集 + 产物编译形态 ──────────────────────────

/// 内核源语言 / 指令集形态。封闭轴：名表只在此处登记一份。
///
/// 既有七栈按挂载路径分三类：厂商 BLAS / 预编译框架（`cuda`/`musa`/`sycl`/`metal`）
/// 不自编内核；`opencl` 运行时 JIT；`vulkan` 离线 SPIR-V 内嵌；其余变体为后续自定义
/// 内核预留槽位。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum KernelLanguage {
    /// 主机参考计算，无厂商内核。
    #[default]
    Native,
    /// 厂商 BLAS / 预编译框架调用，无自有内核源码。
    BlasLibrary,
    /// OpenCL C 程序（运行时 JIT 编译进上下文）。
    OpenClC,
    /// GLSL → SPIR-V（Vulkan compute shader，离线字节内嵌）。
    GlslSpirV,
    /// CUDA C / NVRTC（预留槽位）。
    CudaC,
    /// MUSA C（预留槽位）。
    MusaC,
    /// SYCL C++（预留槽位）。
    SyclCpp,
    /// Metal Shading Language（预留槽位）。
    MetalShader,
    /// HIP C++（ROCm 预留槽位）。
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

impl KernelLanguage {
    /// 按栈名取既有实现的内核语言形态；未知 / 未登记栈返回 `None`，由档案校验拦截漂移。
    pub fn for_stack(stack: &str) -> Option<Self> {
        Some(match stack.trim() {
            "native" => Self::Native,
            "cuda" | "musa" | "sycl" => Self::BlasLibrary,
            "metal" | "metal-mps" | "metal-mpsgraph" => Self::BlasLibrary,
            "opencl" => Self::OpenClC,
            "vulkan" => Self::GlslSpirV,
            "rocm" => Self::HipC,
            _ => return None,
        })
    }
}

/// 内核产物 / 编译形态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ArtifactKind {
    /// 主机参考计算，无产物。
    #[default]
    Native,
    /// 链接 / 动态加载厂商 BLAS 或预编译框架，不产出自有内核。
    Blas,
    /// 运行时源码 JIT。
    SourceJit,
    /// 离线编译二进制内嵌（SPIR-V / cubin / ptx / metallib）。
    OfflineBinary,
}

crate::name_enum!(ArtifactKind {
    Native => "native",
    Blas => "blas",
    SourceJit => "source_jit",
    OfflineBinary => "offline_binary",
});

impl ArtifactKind {
    /// 由语言形态派生默认产物形态；后续接自定义内核时产物口径随此派生。
    pub fn for_language(language: KernelLanguage) -> Self {
        match language {
            KernelLanguage::Native => Self::Native,
            KernelLanguage::BlasLibrary => Self::Blas,
            KernelLanguage::GlslSpirV => Self::OfflineBinary,
            _ => Self::SourceJit,
        }
    }
}

// ── 内核注册表（L4）：内核实现与算子族 / 后端 / 策略的绑定 ────────────────

/// 内核登记条目：工厂键 + 算子族 + 策略档位 + 后端 + 兜底标记 + 精度。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelEntry {
    pub name: String,
    pub kind: OpKind,
    pub strategy: KernelStrategy,
    pub backend: String,
    pub fallback: bool,
    pub dtypes: Vec<DType>,
    /// 厂商预置内核类名（如 `MPSMatrixMultiplication`）：声明式指定后端库内核，
    /// 无需手写着色器；仅厂商库后端（metal-mps 等）使用，缺省为 `None`。
    pub mps: Option<String>,
    /// 厂商预置内核函数名（如 `cublasSgemm`）：声明式指定 CUDA 厂商库内核，
    /// 无需手写 CUDA C++/PTX；仅 cudarc 绑定族（cuda 等）使用，缺省为 `None`。
    pub cublas: Option<String>,
    /// 厂商预置内核函数名（真机 MUSA SDK 为 mublas 前缀，如 `mublasSgemm`）：声明式指定
    /// MUSA 厂商库内核，无需手写 MUSA C++；仅 musa 后端使用，缺省为 `None`。
    pub musa: Option<String>,
    /// 厂商预置内核函数名（oneMKL SYCL 接口，如 `mklSgemm`）：声明式指定 Intel 厂商库
    /// 内核（SYCL 后端，Intel 集显/独显），无需手写 kernel；仅 sycl 后端使用，缺省为 `None`。
    pub sycl: Option<String>,
    /// OpenCL 内核名（如 `sgemmXe`）：声明式指定 opencl.toml 内嵌桥中的 OpenCL C
    /// 内核（Intel 核显走 sgemm_xe 实测最优形状）；仅 opencl 后端使用，缺省为 `None`。
    pub opencl: Option<String>,
    /// Vulkan 内核名（如 `vkSgemm`）：声明式指定 vulkan.toml 内嵌桥中的 compute
    /// shader（离线编译 SPIR-V 内嵌）；仅 vulkan 后端使用，缺省为 `None`。
    pub vulkan: Option<String>,
}

/// 内核档案：一条内核一条登记条目。
#[derive(Clone, Debug, Default)]
pub struct KernelArchive {
    pub kernels: Vec<KernelEntry>,
}

impl KernelArchive {
    /// 从 TOML 表装配；装配后过 [`Self::validate`] 不变量对账。
    pub fn from_table(table: &Table) -> Result<Self> {
        toml::reject_unknown(table, KERNEL_ARCHIVE_KEYS, "kernel archive")?;
        crate::meta::validate_meta(extract::<&Table>(table, "meta"), "kernel archive")?;
        let kernels = table_array(table, "kernels")
            .iter()
            .map(|entry| parse_kernel(entry))
            .collect::<Result<Vec<_>>>()?;
        let archive = Self { kernels };
        archive.validate()?;
        Ok(archive)
    }

    /// 按内核名取条目。
    pub fn get(&self, name: &str) -> Option<&KernelEntry> {
        self.kernels.iter().find(|entry| entry.name == name)
    }

    /// 按名合并 overlay：同名单条整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            kernels: merge_by_key(&base.kernels, &overlay.kernels, |entry| entry.name.clone()),
        }
    }

    /// 名非空唯一；后端名非空；兜底内核每族至多一个。
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        let mut fallback_kinds = HashSet::new();
        for entry in &self.kernels {
            if entry.name.trim().is_empty() {
                return Err(FrameError::InvalidState(
                    "kernel name must not be empty".into(),
                ));
            }
            if !seen.insert(entry.name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate kernel: {}",
                    entry.name
                )));
            }
            if entry.backend.trim().is_empty() {
                return Err(FrameError::InvalidState(format!(
                    "kernel {} backend must not be empty",
                    entry.name
                )));
            }
            if entry.fallback && !fallback_kinds.insert(entry.kind.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "kernel {}: duplicate fallback for kind {}",
                    entry.name,
                    entry.kind.as_str()
                )));
            }
        }
        Ok(())
    }
}

/// 随仓内核注册表档案：厂商内核映射与参考兜底轨共享同一路径事实源。
///
/// 路径 UTF-8 / TOML 解析 / 档案校验均为随仓资源的构建期不变量，失效即硬失败；
/// 装载三段断言在此集中一次，避免装配入口重复内联。运行期可恢复错误仍由
/// [`KernelArchive::from_table`] 返回 [`Result`] 上报。
pub(crate) fn shipped_kernel_archive() -> KernelArchive {
    let paths = crate::meta::archive_paths();
    let table = crate::std::toml::load_table(
        paths
            .registry
            .to_str()
            .expect("registry archive path utf-8"),
    )
    .expect("registry archive parses");
    KernelArchive::from_table(&table).expect("registry archive valid")
}

fn parse_kernel(table: &Table) -> Result<KernelEntry> {
    toml::reject_unknown(table, KERNEL_ENTRY_KEYS, "kernel")?;
    let name = toml::required_str(table, "name", "kernel")?;
    let raw_kind = toml::required_str(table, "kind", "kernel")?;
    let kind = OpKind::from_name(&raw_kind);
    // 档案目录只登记内置算子族；未知族名在此硬失败，不静默回落 `Custom` 留到派发端才暴露。
    // 配置层声明的扩展算子经运行时按名注册表登记，不进随仓档案目录。
    if matches!(kind, OpKind::Custom(_)) {
        return Err(FrameError::Format(format!(
            "kernel {name}: unknown op kind `{raw_kind}`; built-in family expected"
        )));
    }
    let strategy = toml::enum_opt(table, "strategy", &name, KernelStrategy::from_name)?
        .ok_or_else(|| FrameError::Format(format!("kernel {name} missing 'strategy'")))?;
    let backend = toml::required_str(table, "backend", "kernel")?;
    let fallback = extract::<bool>(table, "fallback").unwrap_or(false);
    let dtypes = toml::enum_list(table, "dtypes", &name, "dtype", DType::from_name)?;
    let mps = extract::<String>(table, "mps");
    let cublas = extract::<String>(table, "cublas");
    let musa = extract::<String>(table, "musa");
    let sycl = extract::<String>(table, "sycl");
    let opencl = extract::<String>(table, "opencl");
    let vulkan = extract::<String>(table, "vulkan");
    Ok(KernelEntry {
        name,
        kind,
        strategy,
        backend,
        fallback,
        dtypes,
        mps,
        cublas,
        musa,
        sycl,
        opencl,
        vulkan,
    })
}

/// 驱动档案根表允许的段。
const DRIVER_ARCHIVE_KEYS: &[&str] = &["meta", "drivers"];
/// 驱动条目允许的键。
const DRIVER_ENTRY_KEYS: &[&str] = &[
    "name",
    "binding",
    "library",
    "probe",
    "probe_symbols",
    "driver",
    "driver_symbols",
    "handle",
    "sync",
    "version",
    "vendor",
    "kernel_prefix",
    "vendor_ids",
];
/// 固件档案根表允许的段。
const FIRMWARE_ARCHIVE_KEYS: &[&str] = &["meta", "firmwares"];
/// 固件条目允许的键。
const FIRMWARE_ENTRY_KEYS: &[&str] = &[
    "name",
    "driver_version",
    "runtime_version",
    "health",
    "capability",
];
/// 能力实测段允许的键。
const CAPABILITY_KEYS: &[&str] = &["shared_mem", "max_threads", "arch", "arch_flags"];
/// 代际映射条目允许的键。
const ARCH_FLAG_KEYS: &[&str] = &["min", "flags"];
/// 内核档案根表允许的段。
const KERNEL_ARCHIVE_KEYS: &[&str] = &["meta", "kernels"];
/// 内核条目允许的键。
const KERNEL_ENTRY_KEYS: &[&str] = &[
    "name", "kind", "strategy", "backend", "fallback", "dtypes", "mps", "cublas", "musa", "sycl",
    "opencl", "vulkan",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::Vendor;
    use crate::meta::archive_paths;
    use crate::std::toml::{load_table, parse};
    use crate::test::fixture_archives;

    /// 装载随仓设备档案；测试不内联第二份设备画像，档案条目即配置事实源，
    /// 断言一律回查条目自身字段与派生关系，避免测试画像与档案漂移。
    fn shipped_archive() -> DeviceArchive {
        fixture_archives().expect("shipped archives valid").0
    }

    /// 按厂商 + 型号从档案取条目。
    fn entry<'a>(archive: &'a DeviceArchive, vendor: &str, model: &str) -> &'a DeviceEntry {
        archive
            .devices
            .iter()
            .find(|entry| entry.vendor == vendor && entry.model == model)
            .expect("archive entry present")
    }

    /// 解析内联档案文本；负向用例的薄封装，统一报错口径。
    fn parse_archive(text: &str) -> Result<DeviceArchive> {
        let table = parse(text)?;
        DeviceArchive::from_table(&table)
    }

    /// 最小合法条目骨架；负向用例只在 `extra` 覆写触发拒绝的差异字段，
    /// 公共身份与栈清单集中一处，不逐测试重复内联整段 TOML。
    fn entry_toml(kind: &str, vendor: &str, model: &str, frameworks: &str, extra: &str) -> String {
        format!(
            r#"
            [[devices]]
            kind = "{kind}"
            vendor = "{vendor}"
            model = "{model}"
            frameworks = [{frameworks}]
            {extra}
            "#
        )
    }

    crate::rstest!(archive_from_table, [] {
        let archive = shipped_archive();
        assert_eq!(archive.active.device, DeviceId::cpu());
        assert_eq!(archive.active.framework, Framework::native());

        let id = DeviceId::accelerator(Vendor::new("hygon"), 0);
        let dcu = archive.find(&id).expect("hygon DCU3 present");
        assert_eq!(dcu.model.as_str(), "Hygon DCU3");
        assert_eq!(dcu.frameworks, vec!["rocm".to_string()]);
        assert_eq!(dcu.optimal_framework, Some("rocm".to_string()));
        assert_eq!(dcu.dtypes, vec![DType::F32, DType::F16, DType::I8]);
        assert_eq!(dcu.optimal_dtype, Some(DType::F16));
        assert_eq!(dcu.optimal_isa, Some(IsaPreference::Vendor));

        assert_eq!(archive.devices_for_vendor("hygon").len(), 1);
        assert_eq!(archive.frameworks_for_vendor("hygon"), vec!["rocm"]);
        assert!(archive.vendors_for_framework("rocm").contains(&"hygon"));
        assert!(!archive.devices_for_framework("rocm").is_empty());
    });

    crate::rstest!(archive_multi_card_share_one_profile, [] {
        let archive = shipped_archive();
        // 同型号两张物理卡：运行时实例序号 0 / 1 共享同一份目录画像。
        let nvidia = Vendor::from_name("nvidia").expect("nvidia vendor");
        let first = DeviceId::gpu(nvidia.clone(), 0);
        let second = DeviceId::gpu(nvidia, 1);
        let profile_first = archive.find(&first).expect("instance 0 matches profile");
        let profile_second = archive.find(&second).expect("instance 1 matches profile");
        assert_eq!(profile_first.key(), profile_second.key());
        let by_model = archive
            .device(DeviceKind::Gpu, "nvidia", "NVIDIA RTX A3000 12GB Laptop GPU")
            .expect("profile resolves by model");
        assert_eq!(by_model.model, "NVIDIA RTX A3000 12GB Laptop GPU");
    });

    crate::rstest!(archive_accelerator_name, [] {
        let archive = shipped_archive();
        let entry = entry(&archive, "nvidia", "NVIDIA RTX A3000 12GB Laptop GPU");
        assert_eq!(entry.accelerator, Some("tensor_core".to_string()));
    });

    crate::rstest!(archive_empty_accelerator_rejected, [] {
        let text = entry_toml("gpu", "v", "M", "\"native\"", "accelerator = \"  \"");
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_duplicate_device_rejected, [] {
        let one = entry_toml("gpu", "v", "M", "\"native\"", "");
        let text = format!("{one}{one}");
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_blank_framework_rejected, [] {
        let text = entry_toml("gpu", "v", "M", "\"  \"", "");
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_open_framework_accepted, [] {
        // 未在代码登记的新栈名作为开放标签接受；是否可用由编译门控与适配器装配决定。
        let text = entry_toml("npu", "future_chip", "FC-1", "\"future_rt\"", "");
        let archive = parse_archive(&text).expect("open framework accepted");
        assert_eq!(archive.devices[0].frameworks, vec!["future_rt".to_string()]);
    });

    crate::rstest!(archive_optimal_framework_outside_list_rejected, [] {
        let text = entry_toml(
            "gpu",
            "v",
            "M",
            "\"native\"",
            "optimal_framework = \"cuda\"",
        );
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_optimal_dtype_outside_list_rejected, [] {
        let text = entry_toml(
            "gpu",
            "v",
            "M",
            "\"native\"",
            "dtypes = [\"f32\", \"i8\"]\noptimal_dtype = \"f16\"",
        );
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_unknown_dtype_rejected, [] {
        let text = entry_toml("gpu", "v", "M", "\"native\"", "dtypes = [\"f99\"]");
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_optimal_falls_back_to_sole_entry, [] {
        let archive = shipped_archive();
        // T600 栈清单与 ISA 清单均仅一项，省略最优值时由该项兜底。
        let entry = entry(&archive, "nvidia", "T600");
        assert_eq!(entry.optimal_framework, Some("cuda".to_string()));
        assert_eq!(entry.optimal_isa, Some(IsaPreference::Vendor));
    });

    crate::rstest!(framework_order_puts_optimal_first, [] {
        let archive = shipped_archive();
        // qualcomm 清单 [vulkan, qnn]，最优为 qnn（非首项）；优先级序把最优栈提前，其余保序。
        let qcom = entry(&archive, "qualcomm", "Hexagon NPU v69");
        assert_eq!(qcom.framework_order(), vec!["qnn", "vulkan"]);
        // 无显式最优时保持清单原序。
        let t600 = entry(&archive, "nvidia", "T600");
        assert_eq!(t600.framework_order(), vec!["cuda"]);
    });

    crate::rstest!(archive_unknown_kind_rejected, [] {
        let text = entry_toml("quantum", "v", "M", "\"native\"", "");
        assert!(parse_archive(&text).is_err());
    });

    crate::rstest!(archive_unknown_key_rejected, [] {
        let text = entry_toml("cpu", "intel", "X", "\"native\"", "bogus_field = 1");
        assert!(parse_archive(&text).is_err());
    });

    // ── 栈档案 ────────────────────────────────────────────────────────────

    fn shipped_framework_archive() -> FrameworkArchive {
        fixture_archives().expect("shipped archives valid").1
    }

    fn parse_framework_archive(text: &str) -> Result<FrameworkArchive> {
        let table = parse(text)?;
        FrameworkArchive::from_table(&table)
    }

    crate::rstest!(shipped_framework_archive_loads, [] {
        let archive = shipped_framework_archive();
        let native = archive.get("native").expect("native reference stack present");
        assert_eq!(native.status, FrameworkStatus::Reference);
        assert!(native.feature.is_none());
        assert!(native.cross_platform());
        assert_eq!(native.link, LinkMode::None);

        let cuda = archive.get("cuda").expect("cuda stack present");
        assert_eq!(cuda.feature.as_deref(), Some("cuda"));
        assert_eq!(cuda.link, LinkMode::DynamicLoading);
        assert!(cuda.deps.iter().any(|dep| dep.crate_name == "cudarc"));

        let metal = archive.get("metal").expect("metal stack present");
        assert!(metal.platform.contains(&TargetPlatform::Apple));
        assert_eq!(metal.link, LinkMode::SystemFramework);

        // 子能力位从属主栈。
        assert_eq!(archive.requires("cuda-cudnn"), &["cuda".to_string()]);
        assert_eq!(archive.requires("metal-mps"), &["metal".to_string()]);
    });

    crate::rstest!(framework_reference_stack_carries_no_feature, [] {
        let text = r#"
        [[frameworks]]
        name = "native"
        status = "reference"
        feature = "native"
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_unknown_platform_rejected, [] {
        let text = r#"
        [[frameworks]]
        name = "cuda"
        platform = ["quantum"]
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_unknown_requirement_rejected, [] {
        let text = r#"
        [[frameworks]]
        name = "cuda-cudnn"
        requires = ["cuda"]
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_dependency_cycle_rejected, [] {
        let text = r#"
        [[frameworks]]
        name = "a"
        requires = ["b"]
        [[frameworks]]
        name = "b"
        requires = ["a"]
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_duplicate_rejected, [] {
        let text = r#"
        [[frameworks]]
        name = "cuda"
        [[frameworks]]
        name = "cuda"
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_unknown_key_rejected, [] {
        let text = r#"
        [[frameworks]]
        name = "cuda"
        bogus_field = 1
        "#;
        assert!(parse_framework_archive(text).is_err());
    });

    crate::rstest!(framework_feature_blank_normalized_to_none, [] {
        let text = r#"
        [[frameworks]]
        name = "native"
        status = "reference"
        feature = "   "
        "#;
        let archive = parse_framework_archive(text).expect("blank feature accepted");
        assert!(archive.get("native").expect("entry").feature.is_none());
    });

    crate::rstest!(platform_gate_follows_archive_constraint, [] {
        let archive = shipped_framework_archive();
        for entry in &archive.frameworks {
            // 跨平台恒通过；约束清单任一命中当前 target 即通过。
            let expected =
                entry.cross_platform() || entry.platform.iter().any(TargetPlatform::matches_current);
            assert_eq!(entry.platform_matches_current(), expected);
        }
    });

    // ── 驱动 / 固件 / 内核档案 ─────────────────────────────────────────────

    /// 装载随仓驱动 / 固件 / 内核档案；与装配入口共享同一路径事实源。
    fn shipped_port_archives() -> (DriverArchive, FirmwareArchive, KernelArchive) {
        let paths = archive_paths();
        let load = |path: &std::path::Path| {
            load_table(path.to_str().expect("archive path utf-8")).expect("archive parses")
        };
        (
            DriverArchive::load(paths).expect("driver archive valid"),
            FirmwareArchive::from_table(&load(&paths.firmware)).expect("firmware archive valid"),
            KernelArchive::from_table(&load(&paths.registry)).expect("kernel archive valid"),
        )
    }

    crate::rstest!(driver_archive_loads_and_matches_framework, [] {
        let (drivers, _, _) = shipped_port_archives();
        let frameworks = shipped_framework_archive();
        // 每条驱动声明的栈名都必须在栈档案登记，防死条目。
        for entry in &drivers.drivers {
            assert!(frameworks.get(&entry.name).is_some(), "driver {} not in framework archive", entry.name);
        }
        let cuda = drivers.get("cuda").expect("cuda driver");
        assert_eq!(cuda.binding, DriverBinding::Cudarc);
        assert_eq!(cuda.probe, "cuda-enum");
        assert_eq!(cuda.handle, HandleKind::Opaque);
        assert!(cuda.library.is_empty(), "cudarc needs no library");
        // rocm 多厂商库名分支：AMD 与海光 DCU 各一条。
        let rocm = drivers.get("rocm").expect("rocm driver");
        assert_eq!(rocm.binding, DriverBinding::Libloading);
        assert_eq!(rocm.library.len(), 2);
        assert!(rocm.library.iter().any(|l| l.vendor.as_deref() == Some("hygon")));
        assert_eq!(rocm.probe_symbols.get("count").map(String::as_str), Some("hipGetDeviceCount"));
        // musa 运行期装载自编译桥，归 libloading 族（非高层 cudarc 绑定）。
        let musa = drivers.get("musa").expect("musa driver");
        assert_eq!(musa.binding, DriverBinding::Libloading);
        // opencl 平台分表库名 + 队列句柄。
        let opencl = drivers.get("opencl").expect("opencl driver");
        assert!(opencl.library.iter().any(|l| l.platform.as_deref() == Some("linux")));
        assert_eq!(opencl.handle, HandleKind::Queue);
        // 固件版本串上提为档案配置：七栈各自声明，代码侧只留通用装配与字面量回退。
        let expect_version = [
            ("metal", "Metal"),
            ("cuda", "CUDA"),
            ("musa", "MUSA"),
            ("opencl", "OpenCL"),
            ("rocm", "ROCm"),
            ("vulkan", "Vulkan"),
            ("sycl", "SYCL"),
        ];
        for (name, want) in expect_version {
            let entry = drivers.get(name).expect(name);
            assert_eq!(entry.version.as_deref(), Some(want), "{name} version");
        }
        // 固定厂商标签与 L4 算子前缀上提为档案配置；libloading 族厂商由设备名运行期归名。
        let expect_vendor = [("metal", Some("apple")), ("cuda", Some("nvidia")), ("musa", Some("mthreads"))];
        for (name, want) in expect_vendor {
            let entry = drivers.get(name).expect(name);
            assert_eq!(entry.vendor.as_deref(), want, "{name} vendor");
        }
        let expect_prefix = [
            ("metal", "metal-"),
            ("cuda", "cuda-"),
            ("musa", "musa-"),
            ("opencl", "opencl-"),
            ("vulkan", "vulkan-"),
            ("sycl", "sycl-"),
        ];
        for (name, want) in expect_prefix {
            let entry = drivers.get(name).expect(name);
            assert_eq!(entry.kernel_prefix.as_deref(), Some(want), "{name} kernel_prefix");
        }
        let rocm = drivers.get("rocm").expect("rocm driver");
        assert_eq!(rocm.vendor.as_deref(), Some("amd"), "rocm fixed vendor label");
        assert!(rocm.kernel_prefix.is_none(), "rocm no vendor kernel prefix");
        let vulkan = drivers.get("vulkan").expect("vulkan driver");
        let vendor_of: std::collections::HashMap<u32, &str> = vulkan
            .vendor_ids
            .iter()
            .map(|(id, vendor)| (*id, vendor.as_str()))
            .collect();
        assert_eq!(vendor_of.get(&4318), Some(&"nvidia"));
        assert_eq!(vendor_of.get(&32902), Some(&"intel"));
        assert_eq!(vendor_of.get(&4098), Some(&"amd"));
        assert_eq!(vendor_of.get(&4203), Some(&"apple"));
    });

    crate::rstest!(firmware_archive_loads_with_capability_map, [] {
        let (_, firmwares, _) = shipped_port_archives();
        let frameworks = shipped_framework_archive();
        for entry in &firmwares.firmwares {
            assert!(frameworks.get(&entry.name).is_some(), "firmware {} not in framework archive", entry.name);
        }
        let cuda = firmwares.get("cuda").expect("cuda firmware");
        assert_eq!(cuda.driver_version, "cuDriverGetVersion");
        assert_eq!(cuda.health, "always-healthy");
        let cap = cuda.capability.as_ref().expect("cuda capability");
        // NVIDIA 官方代际表：sm70 FP16+TensorCore / sm75 INT8 / sm80 BF16 / sm89 FP8。
        assert_eq!(cap.arch_flags.len(), 4);
        let has = |min: &str, flag: CapabilityFlag| {
            cap.arch_flags.iter().any(|f| f.min == min && f.flags.contains(&flag))
        };
        assert!(has("7000", CapabilityFlag::TensorCore) && has("7000", CapabilityFlag::Fp16));
        assert!(has("7500", CapabilityFlag::Int8));
        assert!(has("8000", CapabilityFlag::Bf16));
        assert!(has("8900", CapabilityFlag::Fp8));
        assert_eq!(cap.shared_mem.as_ref().and_then(|a| a.attr.as_deref()), Some("SHARED_MEMORY_PER_BLOCK"));
        // ROCm / OpenCL 代际非线性或半精度可选：不做错误的线性 / 无条件兜底，留空待运行期实测。
        let rocm = firmwares.get("rocm").expect("rocm firmware");
        assert!(rocm.capability.as_ref().expect("rocm capability").arch_flags.is_empty());
        let opencl = firmwares.get("opencl").expect("opencl firmware");
        assert!(opencl.capability.as_ref().expect("opencl capability").arch_flags.is_empty());
        // metal 走 objc 属性，无 C 符号；fp16 全家族、bf16 自 Apple9 门控。
        let metal = firmwares.get("metal").expect("metal firmware");
        assert_eq!(metal.driver_version, "none");
        let mcap = metal.capability.as_ref().expect("metal capability");
        assert_eq!(mcap.shared_mem.as_ref().and_then(|a| a.prop.as_deref()), Some("maxThreadgroupMemoryLength"));
        assert!(mcap.arch_flags.iter().any(|f| f.min == "apple1" && f.flags.contains(&CapabilityFlag::Fp16)));
        assert!(mcap.arch_flags.iter().any(|f| f.min == "apple9" && f.flags.contains(&CapabilityFlag::Bf16)));
    });

    crate::rstest!(kernel_archive_loads_reference_kernels, [] {
        let (_, _, kernels) = shipped_port_archives();
        let frameworks = shipped_framework_archive();
        // 28 个参考兜底（native）+ 3 个 native 精确键（ref-qmatmul 量化族 / ref-fp8matmul FP8 族 / ref-rope-pairwise）
        // + 2 个 Metal MPS 精确键（metal-mps）+ 1 个 CUDA cuBLAS 精确键（cuda）
        // + 1 个 MUSA muBLAS 精确键（musa）+ 1 个 SYCL oneMKL 精确键（sycl）
        // + 1 个 OpenCL sgemm_xe 精确键（opencl）+ 1 个 Vulkan compute shader 精确键（vulkan）。
        assert_eq!(kernels.kernels.len(), 40);
        let native: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "native").collect();
        assert_eq!(native.len(), 33);
        for entry in &native {
            assert_eq!(entry.strategy, KernelStrategy::Reference);
            assert!(frameworks.get(&entry.backend).is_some());
        }
        let native_fallback: Vec<_> = native.iter().filter(|e| e.fallback).collect();
        assert_eq!(native_fallback.len(), 30);
        let native_exact: Vec<_> = native.iter().filter(|e| !e.fallback).collect();
        assert_eq!(native_exact.len(), 3);
        let find = |name: &str| native_exact.iter().find(|e| e.name == name).expect("exact kernel");
        // 参考档量化 GEMM 逐族解码在位；打包夹具覆盖 12 个可打包族（含 Q4_K/Q6_K）。
        assert_eq!(
            find("ref-qmatmul").dtypes,
            vec![
                DType::Q8_0,
                DType::Q4_0,
                DType::Q4_1,
                DType::Q5_0,
                DType::Q5_1,
                DType::Q8_1,
                DType::Q2_K,
                DType::Q3_K,
                DType::Q4_K,
                DType::Q5_K,
                DType::Q6_K,
                DType::Q8_K,
            ]
        );
        // 参考档 FP8 权重矩阵乘：e4m3 / e5m2 两档主机解码基准，真机 FP8 内核留 P2。
        assert_eq!(
            find("ref-fp8matmul").dtypes,
            vec![DType::F8E4M3, DType::F8E5M2]
        );
        let metal: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "metal-mps").collect();
        assert_eq!(metal.len(), 2);
        for entry in &metal {
            assert!(!entry.fallback);
            // matmul 登记 f32+f16（MPS fp16 内核），其余算子仅 f32。
            let expected = if entry.kind == OpKind::Matmul {
                vec![DType::F32, DType::F16]
            } else {
                vec![DType::F32]
            };
            assert_eq!(entry.dtypes, expected);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式厂商内核：每条 metal-mps 精确键必须指定 MPS 内核类名。
            assert!(entry.mps.as_deref().is_some_and(|m| m.starts_with("MPS")));
        }
        let cuda: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "cuda").collect();
        assert_eq!(cuda.len(), 1);
        for entry in &cuda {
            assert!(!entry.fallback);
            // matmul 登记 f32+f16（cuBLAS Sgemm/Hgemm），其余算子仅 f32。
            assert_eq!(entry.dtypes, vec![DType::F32, DType::F16]);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式厂商内核：每条 cuda 精确键必须指定 cuBLAS 内核函数名。
            assert!(entry.cublas.as_deref().is_some_and(|c| c.starts_with("cublas")));
        }
        let musa: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "musa").collect();
        assert_eq!(musa.len(), 1);
        for entry in &musa {
            assert!(!entry.fallback);
            // matmul 登记 f32+f16（muBLAS fp16 张量核），其余算子仅 f32。
            assert_eq!(entry.dtypes, vec![DType::F32, DType::F16]);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式厂商内核：musa 精确键必须指定 muBLAS 内核函数名（兼容 cuBLAS 命名）。
            assert!(entry.musa.as_deref().is_some_and(|c| c.starts_with("mublas")));
        }
        let sycl: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "sycl").collect();
        assert_eq!(sycl.len(), 1);
        for entry in &sycl {
            assert!(!entry.fallback);
            assert_eq!(entry.dtypes, vec![DType::F32, DType::F16]);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式厂商内核：sycl 精确键必须指定 oneMKL SYCL GEMM 预置内核。
            assert!(entry.sycl.as_deref().is_some_and(|c| c.starts_with("mkl")));
        }
        let opencl: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "opencl").collect();
        assert_eq!(opencl.len(), 1);
        for entry in &opencl {
            assert!(!entry.fallback);
            // matmul 登记 f32+f16（Xe iGPU half 内积 GEMM），其余算子仅 f32。
            assert_eq!(entry.dtypes, vec![DType::F32, DType::F16]);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式内核：opencl 精确键必须指定内嵌桥的 sgemm_xe 内核族。
            assert_eq!(entry.opencl.as_deref(), Some("sgemmXe"));
        }
        let vulkan: Vec<_> = kernels.kernels.iter().filter(|e| e.backend == "vulkan").collect();
        assert_eq!(vulkan.len(), 1);
        for entry in &vulkan {
            assert!(!entry.fallback);
            // matmul 登记 f32+f16；f16 为桥内 fp32 物化适配，非原生 half compute 内核。
            assert_eq!(entry.dtypes, vec![DType::F32, DType::F16]);
            assert!(frameworks.get(&entry.backend).is_some());
            // 声明式内核：vulkan 精确键必须指定内嵌桥的 compute shader GEMM 符号。
            assert_eq!(entry.vulkan.as_deref(), Some("vkSgemm"));
        }
        let matmul = kernels.get("ref-matmul").expect("ref-matmul");
        assert_eq!(matmul.kind, OpKind::Matmul);
        assert_eq!(matmul.dtypes, vec![DType::F32]);
        // 每族至多一个兜底（仅 fallback 条目；Metal 精确键不参与）。
        let mut kinds = HashSet::new();
        for entry in kernels.kernels.iter().filter(|e| e.fallback) {
            assert!(kinds.insert(entry.kind.clone()), "duplicate fallback kind");
        }
    });

    crate::rstest!(vendor_kernels_match_shader_language_and_artifact, [] {
        let (_, _, kernels) = shipped_port_archives();
        for entry in kernels.kernels.iter().filter(|e| e.backend != "native") {
            let language = KernelLanguage::for_stack(&entry.backend)
                .expect("vendor backend maps to a shader language");
            let artifact = ArtifactKind::for_language(language);
            match language {
                // BLAS / 预编译框架：库函数 / 类名槽非空，产物为链接库，无自有 shader。
                KernelLanguage::BlasLibrary => {
                    let has_slot = entry.mps.is_some()
                        || entry.cublas.is_some()
                        || entry.musa.is_some()
                        || entry.sycl.is_some();
                    assert!(has_slot, "{}: blas library slot absent", entry.name);
                    assert_eq!(artifact, ArtifactKind::Blas);
                }
                // OpenCL C：内嵌桥 JIT 内核名槽非空。
                KernelLanguage::OpenClC => {
                    assert!(entry.opencl.is_some(), "{}: opencl kernel slot absent", entry.name);
                    assert_eq!(artifact, ArtifactKind::SourceJit);
                }
                // Vulkan GLSL：离线 SPIR-V compute shader 符号槽非空。
                KernelLanguage::GlslSpirV => {
                    assert!(entry.vulkan.is_some(), "{}: vulkan shader slot absent", entry.name);
                    assert_eq!(artifact, ArtifactKind::OfflineBinary);
                }
                // 预留自定义内核语言槽：既有档案暂无精确键，不强制槽位。
                _ => {}
            }
        }
    });

    crate::rstest!(kernel_language_maps_known_stacks, [] {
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

    crate::rstest!(kernel_language_rejects_unknown_stack, [] {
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

    crate::rstest!(kernel_language_name_roundtrip, [] {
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
        for artifact in [
            ArtifactKind::Native,
            ArtifactKind::Blas,
            ArtifactKind::SourceJit,
            ArtifactKind::OfflineBinary,
        ] {
            assert_eq!(ArtifactKind::from_name(artifact.as_str()), Some(artifact));
        }
    });

    crate::rstest!(driver_unknown_key_rejected, [] {
        let text = r#"
        [[drivers]]
        name = "cuda"
        probe = "cuda-enum"
        driver = "cuda-context"
        bogus_field = 1
        "#;
        let table = parse(text).expect("toml");
        assert!(DriverArchive::from_table(&table).is_err());
    });

    crate::rstest!(driver_libloading_requires_library, [] {
        let text = r#"
        [[drivers]]
        name = "rocm"
        binding = "libloading"
        probe = "indexed"
        driver = "init-context"
        "#;
        let table = parse(text).expect("toml");
        assert!(DriverArchive::from_table(&table).is_err());
    });

    crate::rstest!(kernel_duplicate_fallback_rejected, [] {
        let text = r#"
        [[kernels]]
        name = "a"
        kind = "matmul"
        strategy = "reference"
        backend = "native"
        fallback = true
        [[kernels]]
        name = "b"
        kind = "matmul"
        strategy = "reference"
        backend = "native"
        fallback = true
        "#;
        let table = parse(text).expect("toml");
        assert!(KernelArchive::from_table(&table).is_err());
    });

    crate::rstest!(kernel_archive_unknown_kind_rejected, [] {
        // 拼写漂移的族名不得静默成 Custom：装配期硬失败。
        let text = r#"
        [[kernels]]
        name = "ref-quantum"
        kind = "quantum_act"
        strategy = "reference"
        backend = "native"
        fallback = true
        "#;
        let table = parse(text).expect("toml");
        assert!(KernelArchive::from_table(&table).is_err());
    });

    crate::rstest!(driver_library_unknown_platform_rejected, [] {
        let text = r#"
        [[drivers]]
        name = "opencl"
        binding = "libloading"
        library = { linx = "libOpenCL.so.1" }
        probe = "enumerate"
        driver = "opencl-queue"
        "#;
        let table = parse(text).expect("toml");
        assert!(DriverArchive::from_table(&table).is_err());
    });

    crate::rstest!(firmware_duplicate_arch_min_rejected, [] {
        let text = r#"
        [[firmwares]]
        name = "cuda"
        driver_version = "cuDriverGetVersion"
        health = "always-healthy"
        [firmwares.capability]
        arch_flags = [
            { min = 7000, flags = ["fp16"] },
            { min = 7000, flags = ["tensor_core"] },
        ]
        "#;
        let table = parse(text).expect("toml");
        assert!(FirmwareArchive::from_table(&table).is_err());
    });
}
