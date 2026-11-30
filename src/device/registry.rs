//! 设备登记表：一张设备表，身份轴 / 软件轴 / 画像轴正交。
//!
//! - 身份轴：[`DeviceEntry::kind`]（大类）+ [`DeviceEntry::vendor`]（厂商分类标签）+
//!   [`DeviceEntry::model`]（型号 SKU）。序号只属于运行时实例 [`crate::device::DeviceId`]：
//!   同一型号画像可被多个物理实例（多 CPU / 多 GPU / 多 NPU）按序号共享，目录不按卡复制条目。
//! - 软件轴：[`DeviceEntry::frameworks`] 支持栈清单 + [`DeviceEntry::optimal_framework`]
//!   最优栈；栈名开放登记（代码不维护封闭枚举），是否随编译启用由 feature 门控把关。
//! - 画像轴：架构代号、精度 / 指令集集合与偏好、容量、算力。
//!
//! 厂商只是设备上的分类标签，不建独立厂商表；厂商→设备、框架→设备等反向关系全部派生，
//! 不在条目里重复存字段。登记表只承载装配期元数据；真实句柄、运行时能力画像与内核注册
//! 属后续阶段。

use crate::device::framework::Framework;
use crate::device::{DeviceId, DeviceKind, IsaPreference};
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, extract_array, table_array, Table};
use std::collections::HashSet;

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
/// [`crate::device::framework::Capability`]；本表只承载目录静态画像与选核偏好，两层不混层。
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
            .filter(|d| d.frameworks.iter().any(|f| f == framework))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;
    use crate::meta::archive_paths;
    use crate::std::toml::{load_table, parse};

    /// 装载随仓生产设备档案；测试不内联第二份设备画像，档案条目即配置事实源，
    /// 断言一律回查条目自身字段与派生关系，避免测试画像与档案漂移。
    fn shipped_archive() -> DeviceArchive {
        let path = archive_paths()
            .device
            .to_str()
            .expect("device archive path is utf-8");
        let table = load_table(path).expect("shipped device archive parses");
        DeviceArchive::from_table(&table).expect("shipped archive validates")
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
            .device(DeviceKind::Gpu, "nvidia", "RTX A3000M")
            .expect("profile resolves by model");
        assert_eq!(by_model.model, "RTX A3000M");
    });

    crate::rstest!(archive_accelerator_name, [] {
        let archive = shipped_archive();
        let entry = entry(&archive, "nvidia", "RTX A3000M");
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
}
