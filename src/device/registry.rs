//! 设备登记表：一张设备表，身份轴 / 软件轴 / 画像轴正交。
//!
//! - 身份轴：[`DeviceEntry::kind`]（大类）+ [`DeviceEntry::vendor`]（厂商分类标签）+
//!   [`DeviceEntry::model`]（型号 SKU）。序号只属于运行时实例 [`crate::device::DeviceId`]：
//!   同一型号画像可被多个物理实例（多 CPU / 多 GPU / 多 NPU）按序号共享，目录不按卡复制条目。
//! - 软件轴：[`DeviceEntry::frameworks`] 支持栈清单 + [`DeviceEntry::optimal_framework`]
//!   最优栈；栈名合法性由 [`Framework::from_name`] 枚举把关，不建独立框架登记表。
//! - 画像轴：架构代号、精度 / 指令集集合与偏好、容量、算力。
//!
//! 厂商只是设备上的分类标签，不建独立厂商表；厂商→设备、框架→设备等反向关系全部派生，
//! 不在条目里重复存字段。登记表只承载装配期元数据；真实句柄、运行时能力画像与内核注册
//! 属后续阶段。

use crate::config::{DeviceConfig, IsaPreference};
use crate::device::framework::Framework;
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{section, str_array, str_field, table_array};
use std::collections::HashSet;
use toml::{Table, Value};

/// 设备登记条目：身份 + 软件栈 + 型号目录画像。
///
/// 运行时实测能力（fp16/bf16 标志、tensor core、线程与共享内存）由适配器上报到
/// [`crate::device::framework::Capability`]；本表只承载目录静态画像与选核偏好，两层不混层。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DeviceEntry {
    /// 硬件大类。
    pub kind: DeviceKind,
    /// 厂商分类标签（枚举归一，未知名走 `Generic` 兜底）；不做表间引用对账。
    pub vendor: String,
    /// 型号 / SKU（英文目录名）。
    pub model: String,
    /// 支持的框架栈名清单（必须命中 [`Framework`] 枚举）。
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
        let active = match section(table, "active") {
            Some(active) => {
                let device = str_field(active, "device")
                    .and_then(DeviceId::parse)
                    .ok_or_else(|| FrameError::Format("active.device: unknown device".into()))?;
                let framework = str_field(active, "framework")
                    .and_then(Framework::from_name)
                    .unwrap_or(Framework::Native);
                DeviceConfig { device, framework }
            }
            None => DeviceConfig::default(),
        };

        let devices = table_array(table, "devices")
            .iter()
            .map(|entry| parse_device(entry))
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
        let mut names: Vec<&str> = Vec::new();
        for device in self.devices_for_vendor(vendor) {
            for framework in &device.frameworks {
                if !names.contains(&framework.as_str()) {
                    names.push(framework.as_str());
                }
            }
        }
        names
    }

    /// 用到某框架栈的厂商标签（派生反查，去重）。
    pub fn vendors_for_framework(&self, framework: &str) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for device in self.devices_for_framework(framework) {
            if !names.contains(&device.vendor.as_str()) {
                names.push(device.vendor.as_str());
            }
        }
        names
    }

    /// 身份键唯一；框架名命中枚举；最优框架 / 精度 / 指令集必须落在各自支持清单内。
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
                if Framework::from_name(framework).is_none() {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {}: unknown framework {framework}",
                        entry.vendor, entry.model
                    )));
                }
            }
            if let Some(optimal) = &entry.optimal_framework {
                if !entry.frameworks.contains(optimal) {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {} optimal framework {optimal} not in supported frameworks",
                        entry.vendor, entry.model
                    )));
                }
            }
            if let Some(optimal) = entry.optimal_dtype {
                if !entry.dtypes.contains(&optimal) {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {} optimal dtype {} not in supported dtypes",
                        entry.vendor,
                        entry.model,
                        optimal.as_str()
                    )));
                }
            }
            if let Some(accel) = &entry.accelerator {
                if accel.trim().is_empty() {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {} accelerator name must not be empty",
                        entry.vendor, entry.model
                    )));
                }
            }
            if let Some(optimal) = entry.optimal_isa {
                if !entry.isas.contains(&optimal) {
                    return Err(FrameError::InvalidState(format!(
                        "device {} {} optimal isa {} not in supported isas",
                        entry.vendor,
                        entry.model,
                        optimal.as_str()
                    )));
                }
            }
        }
        Ok(())
    }

    /// 按身份键合并 overlay：同键条目整条覆盖，新条目并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            active: overlay.active.clone(),
            devices: merge_by_key(&base.devices, &overlay.devices, |d| d.key()),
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

fn parse_device(table: &Table) -> Result<DeviceEntry> {
    let kind = str_field(table, "kind")
        .and_then(DeviceKind::from_name)
        .ok_or_else(|| FrameError::Format("device: unknown device kind".into()))?;
    let vendor = required_str(table, "vendor", "device")?;
    let model = required_str(table, "model", "device")?;

    let frameworks = str_array(table, "frameworks");
    let optimal_framework = match str_field(table, "optimal_framework") {
        Some(name) => Some(name.to_string()),
        None => sole_or(&frameworks, None),
    };
    let dtypes = typed_list(table, "dtypes", "dtype", &model, DType::from_name)?;
    let optimal_dtype = sole_or(
        &dtypes,
        optimal_enum(table, "optimal_dtype", &model, DType::from_name)?,
    );
    let isas = typed_list(table, "isas", "isa", &model, IsaPreference::from_name)?;
    let optimal_isa = sole_or(
        &isas,
        optimal_enum(table, "optimal_isa", &model, IsaPreference::from_name)?,
    );

    Ok(DeviceEntry {
        kind,
        vendor,
        model,
        frameworks,
        optimal_framework,
        arch: str_field(table, "arch").map(str::to_string),
        memory_mb: opt_u64(table, "memory_mb"),
        compute_units: opt_u32(table, "compute_units"),
        compute_tops: opt_u32(table, "compute_tops"),
        dtypes,
        isas,
        optimal_dtype,
        optimal_isa,
        accelerator: str_field(table, "accelerator").map(str::to_string),
    })
}

/// 最优值兜底：显式给定优先；省略时清单只有一项就取该项，空清单返回 `None`。
fn sole_or<T: Clone>(list: &[T], explicit: Option<T>) -> Option<T> {
    explicit.or_else(|| (list.len() == 1).then(|| list[0].clone()))
}

/// 字符串数组 → 枚举清单；未知名在装配期报错，不把拼写漂移带进运行时。
fn typed_list<T>(
    table: &Table,
    key: &str,
    marker: &str,
    model: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Vec<T>> {
    str_array(table, key)
        .iter()
        .map(|name| {
            parse(name).ok_or_else(|| {
                FrameError::Format(format!("device {model}: unknown {marker} {name}"))
            })
        })
        .collect()
}

/// 单值可选枚举字段；缺失返回 `None`，未知名报错。
fn optimal_enum<T>(
    table: &Table,
    key: &str,
    model: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Option<T>> {
    match str_field(table, key) {
        Some(name) => parse(name)
            .map(Some)
            .ok_or_else(|| FrameError::Format(format!("device {model}: unknown {key} {name}"))),
        None => Ok(None),
    }
}

fn opt_u32(table: &Table, key: &str) -> Option<u32> {
    table
        .get(key)
        .and_then(Value::as_integer)
        .and_then(|v| u32::try_from(v).ok())
}

fn opt_u64(table: &Table, key: &str) -> Option<u64> {
    table
        .get(key)
        .and_then(Value::as_integer)
        .and_then(|v| u64::try_from(v).ok())
}

fn required_str(table: &Table, key: &str, marker: &str) -> Result<String> {
    str_field(table, key)
        .map(str::to_string)
        .ok_or_else(|| FrameError::Format(format!("{marker} entry missing '{key}'")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;

    const SAMPLE: &str = r#"
[active]
device = "cpu"
framework = "native"

[[devices]]
kind = "accelerator"
vendor = "hygon"
model = "Hygon DCU3"
frameworks = ["rocm"]
optimal_framework = "rocm"
arch = "dcu3"
memory_mb = 32768
compute_units = 64
dtypes = ["f32", "f16", "i8"]
isas = ["vendor"]
optimal_dtype = "f16"
optimal_isa = "vendor"
"#;

    crate::rstest!(archive_from_table, [] {
        let table: Table = toml::from_str(SAMPLE).expect("sample TOML parses");
        let archive = DeviceArchive::from_table(&table).expect("archive validates");
        assert_eq!(archive.active.device, DeviceId::cpu());
        assert_eq!(archive.active.framework, Framework::Native);
        assert_eq!(archive.devices.len(), 1);

        let id = DeviceId::new(
            DeviceKind::Accelerator,
            Vendor::Generic(Box::from("hygon")),
            0,
        );
        let dcu = archive.find(&id).expect("device present");
        assert_eq!(dcu.frameworks, vec!["rocm".to_string()]);
        assert_eq!(dcu.optimal_framework, Some("rocm".to_string()));
        assert_eq!(dcu.dtypes, vec![DType::F32, DType::F16, DType::I8]);
        assert_eq!(dcu.optimal_dtype, Some(DType::F16));
        assert_eq!(dcu.optimal_isa, Some(IsaPreference::Vendor));
        assert_eq!(dcu.model.as_str(), "Hygon DCU3");
        assert_eq!(dcu.memory_mb, Some(32768));
        assert_eq!(dcu.compute_units, Some(64));

        assert_eq!(archive.devices_for_vendor("hygon").len(), 1);
        assert_eq!(archive.frameworks_for_vendor("hygon"), vec!["rocm"]);
        assert_eq!(archive.vendors_for_framework("rocm"), vec!["hygon"]);
        assert_eq!(archive.devices_for_framework("rocm").len(), 1);
    });

    crate::rstest!(archive_multi_card_share_one_profile, [] {
        let sample = r#"
[[devices]]
kind = "gpu"
vendor = "nvidia"
model = "RTX A3000M"
frameworks = ["cuda"]
"#;
        let table: Table = toml::from_str(sample).expect("toml parses");
        let archive = DeviceArchive::from_table(&table).expect("one profile registered");
        assert_eq!(archive.devices.len(), 1);
        // 同型号两张物理卡：运行时实例序号 0 / 1 共享同一份目录画像。
        let first = DeviceId::gpu(Vendor::Nvidia, 0);
        let second = DeviceId::gpu(Vendor::Nvidia, 1);
        let profile_first = archive.find(&first).expect("instance 0 matches profile");
        let profile_second = archive.find(&second).expect("instance 1 matches profile");
        assert_eq!(profile_first.key(), profile_second.key());
        let by_model = archive
            .device(DeviceKind::Gpu, "nvidia", "RTX A3000M")
            .expect("profile resolves by model");
        assert_eq!(by_model.model, "RTX A3000M");
    });

    crate::rstest!(archive_accelerator_name, [] {
        let sample = r#"
[[devices]]
kind = "gpu"
vendor = "nvidia"
model = "RTX A3000M"
frameworks = ["cuda"]
accelerator = "tensor_core"
"#;
        let table: Table = toml::from_str(sample).expect("toml parses");
        let archive = DeviceArchive::from_table(&table).expect("archive validates");
        let entry = &archive.devices[0];
        assert_eq!(entry.accelerator, Some("tensor_core".to_string()));
    });

    crate::rstest!(archive_empty_accelerator_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]
accelerator = "  "
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_duplicate_device_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]

[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_unknown_framework_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["ghost"]
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_optimal_framework_outside_list_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]
optimal_framework = "cuda"
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_optimal_dtype_outside_list_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]
dtypes = ["f32", "i8"]
optimal_dtype = "f16"
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_unknown_dtype_rejected, [] {
        let bad = r#"
[[devices]]
kind = "gpu"
vendor = "v"
model = "M"
frameworks = ["native"]
dtypes = ["f99"]
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });

    crate::rstest!(archive_optimal_falls_back_to_sole_entry, [] {
        let sample = r#"
[[devices]]
kind = "gpu"
vendor = "nvidia"
model = "Sole Stack"
frameworks = ["cuda"]
dtypes = ["f32"]
isas = ["vendor"]
"#;
        let table: Table = toml::from_str(sample).expect("toml parses");
        let archive = DeviceArchive::from_table(&table)
            .expect("sole entry fills optimal on omission");
        let entry = &archive.devices[0];
        assert_eq!(entry.optimal_framework, Some("cuda".to_string()));
        assert_eq!(entry.optimal_dtype, Some(DType::F32));
        assert_eq!(entry.optimal_isa, Some(IsaPreference::Vendor));
    });

    crate::rstest!(archive_unknown_kind_rejected, [] {
        let bad = r#"
[[devices]]
kind = "quantum"
vendor = "v"
model = "M"
frameworks = ["native"]
"#;
        let table: Table = toml::from_str(bad).expect("toml parses");
        assert!(DeviceArchive::from_table(&table).is_err());
    });
}
