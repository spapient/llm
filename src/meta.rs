//! 档案 schema 版本锚点：装配期核对档案版本，拒绝未来 / 过期档案；meta 段同样走键白名单。
//!
//! 对标 GGUF 头部 schema version：档案格式不兼容演进时递增 [`SCHEMA_VERSION`]，旧档不被
//! 静默加载；与“拒绝未知键”一致，meta 段未登记的拼写漂移也在解析期暴露。

use crate::std::error::{FrameError, Result};
use crate::std::toml::{extract, load_table, Table, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// 当前档案 schema 版本；格式不兼容演进时递增。
pub const SCHEMA_VERSION: u32 = 1;

const META_KEYS: &[&str] = &["schema_version"];

/// 校验可选 `[meta]` 段：键白名单 + 版本必须命中当前支持版本。段缺失视为按当前版本。
/// `owner` 为档案标识，仅用于错误消息前缀。
pub fn validate_meta(meta: Option<&Table>, owner: &str) -> Result<()> {
    let Some(meta) = meta else {
        return Ok(());
    };
    for key in meta.keys() {
        if !META_KEYS.contains(&key.as_str()) {
            return Err(FrameError::Format(format!(
                "{owner}: meta unknown key '{key}'"
            )));
        }
    }
    match extract::<u32>(meta, "schema_version") {
        Some(version) if version != SCHEMA_VERSION => Err(FrameError::Format(format!(
            "{owner}: schema_version {version} unsupported (current {SCHEMA_VERSION})"
        ))),
        _ => Ok(()),
    }
}

/// 内置约定相对路径（清单缺键兜底）；与随仓档案布局一致。
const DEFAULT_DEVICE: &str = ".cargo/device/device.toml";
const DEFAULT_FRAMEWORK: &str = ".cargo/device/framework.toml";
const DEFAULT_OPERATORS: &str = ".cargo/device/operators.toml";
/// 内核注册表（L4：内核实现与算子族 / 后端 / 策略的绑定关系）。
const DEFAULT_REGISTRY: &str = ".cargo/device/registry.toml";
/// 驱动 / 探测端口档案（L3：库名、符号、原语、句柄）。
const DEFAULT_DRIVER: &str = ".cargo/device/driver.toml";
/// 固件上报端口档案（L3：版本、健康、能力实测映射）。
const DEFAULT_FIRMWARE: &str = ".cargo/device/firmware.toml";
/// 引擎运行预算基线档案（批大小 / 序列长度 / KV 块 / 显存利用率 / token 预算）。
const DEFAULT_ENGINE: &str = ".cargo/engine.toml";
/// 权重线格式档案（魔数 / 版本 / 索引段上限 / 对齐 / 成员命名）。
const DEFAULT_FORMAT: &str = ".cargo/format.toml";
/// 权重装载策略档案（分片阈值 / 适配规则 / 账本参数）。
const DEFAULT_WEIGHT: &str = ".cargo/weight.toml";
/// 随仓运行画像基线（精度 / 并行 / 量化 / 训练；引擎预算归 [`DEFAULT_ENGINE`]）。
const DEFAULT_PROFILE: &str = ".cargo/profile.toml";
/// 顶层用户覆写档案；段存在即覆盖画像基线，缺失段保留基线。
const DEFAULT_LLM: &str = ".cargo/llm.toml";
/// 层蓝图档案：[[layer]] 条目（族 / 名 / IO / attrs / params / children / op_chain）。
const DEFAULT_NN: &str = ".cargo/nn/nn.toml";
/// 层族登记与模块树元数据档案（族名 ↔ 注册表键、enabled、默认 attrs）。
const DEFAULT_MODULE: &str = ".cargo/nn/module.toml";
/// 分词器词表档案（piece 条目 / eos / unk；下标即 token id）。
const DEFAULT_TOKENIZER: &str = ".cargo/tokenizer.toml";
/// 推理服务部署档档案（监听地址 / 生成长度上限 / 流式 / 鉴权 / 连接上限）。
const DEFAULT_SERVE: &str = ".cargo/serve.toml";

/// 仓根目录：主 crate 清单目录即仓根；外部成员经本层入口取绝对路径，不各自回溯 manifest。
fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// 档案布局锚点：设备 / 栈 / 算子 / 驱动 / 固件 / 画像基线 / 顶层覆写档案绝对路径。
/// 相对路径由清单 `[package.metadata.paths]` 声明。
#[derive(Clone, Debug)]
pub struct ArchivePaths {
    /// 设备档案绝对路径。
    pub device: PathBuf,
    /// 栈登记档案绝对路径（编译门控 / 绑定元数据）。
    pub framework: PathBuf,
    /// 算子档案绝对路径。
    pub operators: PathBuf,
    /// 内核注册表绝对路径。
    pub registry: PathBuf,
    /// 驱动 / 探测端口档案绝对路径。
    pub driver: PathBuf,
    /// 固件上报端口档案绝对路径。
    pub firmware: PathBuf,
    /// 权重线格式档案绝对路径。
    pub format: PathBuf,
    /// 权重装载策略档案绝对路径。
    pub weight: PathBuf,
    /// 引擎运行预算基线档案绝对路径。
    pub engine: PathBuf,
    /// 随仓运行画像基线绝对路径。
    pub profile: PathBuf,
    /// 顶层用户覆写档案绝对路径。
    pub llm: PathBuf,
    /// 层蓝图档案绝对路径。
    pub nn: PathBuf,
    /// 层族登记与模块树元数据档案绝对路径。
    pub module: PathBuf,
    /// 分词器词表档案绝对路径。
    pub tokenizer: PathBuf,
    /// 推理服务部署档档案绝对路径。
    pub serve: PathBuf,
}

/// 从 `[package.metadata.paths]` 段取键；缺失或非字符串回退约定相对路径。
fn pick_path<'a>(paths: Option<&'a Table>, key: &str, default: &'a str) -> &'a str {
    paths
        .and_then(|paths| extract::<&str>(paths, key))
        .unwrap_or(default)
}

impl ArchivePaths {
    /// 从清单表装配；`package.metadata.paths` 段缺失或键非字符串时回退约定相对路径。
    fn from_table(table: &Table) -> Self {
        let paths = extract::<&Table>(table, "package")
            .and_then(|pkg| extract::<&Table>(pkg, "metadata"))
            .and_then(|meta| extract::<&Table>(meta, "paths"));
        let root = workspace_root();
        Self {
            device: root.join(pick_path(paths, "device_archive", DEFAULT_DEVICE)),
            framework: root.join(pick_path(paths, "framework_archive", DEFAULT_FRAMEWORK)),
            operators: root.join(pick_path(paths, "operators_archive", DEFAULT_OPERATORS)),
            registry: root.join(pick_path(paths, "registry_archive", DEFAULT_REGISTRY)),
            driver: root.join(pick_path(paths, "driver_archive", DEFAULT_DRIVER)),
            firmware: root.join(pick_path(paths, "firmware_archive", DEFAULT_FIRMWARE)),
            format: root.join(pick_path(paths, "format_archive", DEFAULT_FORMAT)),
            weight: root.join(pick_path(paths, "weight_archive", DEFAULT_WEIGHT)),
            engine: root.join(pick_path(paths, "engine_archive", DEFAULT_ENGINE)),
            profile: root.join(pick_path(paths, "profile_archive", DEFAULT_PROFILE)),
            llm: root.join(pick_path(paths, "llm_archive", DEFAULT_LLM)),
            nn: root.join(pick_path(paths, "nn_archive", DEFAULT_NN)),
            module: root.join(pick_path(paths, "module_archive", DEFAULT_MODULE)),
            tokenizer: root.join(pick_path(paths, "tokenizer_archive", DEFAULT_TOKENIZER)),
            serve: root.join(pick_path(paths, "serve_archive", DEFAULT_SERVE)),
        }
    }

    /// 读清单装配；清单缺失时按空表处理，回退约定路径。
    fn load() -> Self {
        let manifest = workspace_root().join("Cargo.toml");
        let table = load_table(&manifest).unwrap_or_default();
        Self::from_table(&table)
    }
}

static PATHS: OnceLock<ArchivePaths> = OnceLock::new();

/// 取只读缓存的档案布局锚点；首次调用时装配。
pub fn archive_paths() -> &'static ArchivePaths {
    PATHS.get_or_init(ArchivePaths::load)
}

/// 随仓档案“基线 + 覆写”口径：读基线档案，再以用户覆写档案（`llm.toml`）的 `[section]` 段
/// 逐键覆写；任一档案缺失退空表，覆写档案无该段则保留基线。专属档案（顶层直写）的
/// 装配入口共用本口径，不在各处手写两段读取与合并。
pub fn overlay_table(base: &Path, overlay: &Path, section: &str) -> Result<Table> {
    let mut table = load_table(base)?;
    if let Some(layer) = load_table(overlay)?.get(section).and_then(Value::as_table) {
        table.extend(
            layer
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::toml::parse;

    crate::rstest!(meta_absent_valid, [] {
        validate_meta(None, "x").expect("absent meta valid");
    });

    crate::rstest!(meta_matching_version_valid, [] {
        let table: Table = parse("[meta]\nschema_version = 1\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        validate_meta(meta, "x").expect("matching version valid");
    });

    crate::rstest!(meta_rejects_unsupported_version, [] {
        let table: Table = parse("[meta]\nschema_version = 99\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        assert!(validate_meta(meta, "x").is_err());
    });

    crate::rstest!(meta_rejects_unknown_key, [] {
        let table: Table = parse("[meta]\nschema_version = 1\nbogus = 0\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        assert!(validate_meta(meta, "x").is_err());
    });

    crate::rstest!(shipped_config_resolves_under_workspace_root, [] {
        let paths = archive_paths();
        assert!(paths.device.starts_with(workspace_root()));
        assert!(paths.framework.starts_with(workspace_root()));
        assert!(paths.operators.starts_with(workspace_root()));
        assert!(paths.registry.starts_with(workspace_root()));
        assert!(paths.driver.starts_with(workspace_root()));
        assert!(paths.firmware.starts_with(workspace_root()));
        assert!(paths.format.starts_with(workspace_root()));
        assert!(paths.weight.starts_with(workspace_root()));
        assert!(paths.profile.starts_with(workspace_root()));
        assert!(paths.llm.starts_with(workspace_root()));
        assert!(paths.nn.starts_with(workspace_root()));
        assert!(paths.module.starts_with(workspace_root()));
        assert!(paths.device.ends_with("device.toml"));
        assert!(paths.framework.ends_with("framework.toml"));
        assert!(paths.operators.ends_with("operators.toml"));
        assert!(paths.registry.ends_with("registry.toml"));
        assert!(paths.driver.ends_with("driver.toml"));
        assert!(paths.firmware.ends_with("firmware.toml"));
        assert!(paths.format.ends_with("format.toml"));
        assert!(paths.weight.ends_with("weight.toml"));
        assert!(paths.engine.ends_with("engine.toml"));
        assert!(paths.profile.ends_with("profile.toml"));
        assert!(paths.llm.ends_with("llm.toml"));
        assert!(paths.nn.ends_with("nn.toml"));
        assert!(paths.module.ends_with("module.toml"));
        assert!(paths.tokenizer.ends_with("tokenizer.toml"));
    });

    crate::rstest!(empty_table_falls_back_to_default_paths, [] {
        let paths = ArchivePaths::from_table(&Table::new());
        assert_eq!(paths.device, workspace_root().join(DEFAULT_DEVICE));
        assert_eq!(paths.framework, workspace_root().join(DEFAULT_FRAMEWORK));
        assert_eq!(paths.operators, workspace_root().join(DEFAULT_OPERATORS));
        assert_eq!(paths.registry, workspace_root().join(DEFAULT_REGISTRY));
        assert_eq!(paths.driver, workspace_root().join(DEFAULT_DRIVER));
        assert_eq!(paths.firmware, workspace_root().join(DEFAULT_FIRMWARE));
        assert_eq!(paths.format, workspace_root().join(DEFAULT_FORMAT));
        assert_eq!(paths.weight, workspace_root().join(DEFAULT_WEIGHT));
        assert_eq!(paths.engine, workspace_root().join(DEFAULT_ENGINE));
        assert_eq!(paths.profile, workspace_root().join(DEFAULT_PROFILE));
        assert_eq!(paths.llm, workspace_root().join(DEFAULT_LLM));
        assert_eq!(paths.nn, workspace_root().join(DEFAULT_NN));
        assert_eq!(paths.module, workspace_root().join(DEFAULT_MODULE));
        assert_eq!(paths.tokenizer, workspace_root().join(DEFAULT_TOKENIZER));
    });

    crate::rstest!(metadata_paths_section_overrides_defaults, [] {
        let table: Table = parse(
            "[package.metadata.paths]\ndevice_archive = \"data/custom-device.toml\"\nframework_archive = \"data/custom-framework.toml\"\noperators_archive = \"data/custom-ops.toml\"\nregistry_archive = \"data/custom-registry.toml\"\ndriver_archive = \"data/custom-driver.toml\"\nfirmware_archive = \"data/custom-firmware.toml\"\nformat_archive = \"data/custom-format.toml\"\nweight_archive = \"data/custom-weight.toml\"\nengine_archive = \"data/custom-engine.toml\"\nprofile_archive = \"data/custom-profile.toml\"\nllm_archive = \"data/custom-llm.toml\"\nnn_archive = \"data/custom-nn.toml\"\nmodule_archive = \"data/custom-module.toml\"\ntokenizer_archive = \"data/custom-tokenizer.toml\"\n",
        )
        .expect("toml parses");
        let paths = ArchivePaths::from_table(&table);
        assert_eq!(paths.device, workspace_root().join("data/custom-device.toml"));
        assert_eq!(paths.framework, workspace_root().join("data/custom-framework.toml"));
        assert_eq!(paths.operators, workspace_root().join("data/custom-ops.toml"));
        assert_eq!(paths.registry, workspace_root().join("data/custom-registry.toml"));
        assert_eq!(paths.driver, workspace_root().join("data/custom-driver.toml"));
        assert_eq!(paths.firmware, workspace_root().join("data/custom-firmware.toml"));
        assert_eq!(paths.format, workspace_root().join("data/custom-format.toml"));
        assert_eq!(paths.weight, workspace_root().join("data/custom-weight.toml"));
        assert_eq!(paths.engine, workspace_root().join("data/custom-engine.toml"));
        assert_eq!(paths.profile, workspace_root().join("data/custom-profile.toml"));
        assert_eq!(paths.llm, workspace_root().join("data/custom-llm.toml"));
        assert_eq!(paths.nn, workspace_root().join("data/custom-nn.toml"));
        assert_eq!(paths.module, workspace_root().join("data/custom-module.toml"));
        assert_eq!(paths.tokenizer, workspace_root().join("data/custom-tokenizer.toml"));
    });

    crate::rstest!(absolute_path_is_preserved, [] {
        // 绝对路径按平台语义取：Windows 需盘符，Unix 用根斜杠；Path::join 对绝对路径整体替换。
        let abs = if cfg!(windows) {
            "C:/var/lib/device.toml"
        } else {
            "/var/lib/device.toml"
        };
        let src = format!("[package.metadata.paths]\ndevice_archive = \"{abs}\"\n");
        let table: Table = parse(&src).expect("toml parses");
        let paths = ArchivePaths::from_table(&table);
        assert_eq!(paths.device, PathBuf::from(abs));
        assert_eq!(paths.framework, workspace_root().join(DEFAULT_FRAMEWORK));
        assert_eq!(paths.operators, workspace_root().join(DEFAULT_OPERATORS));
        assert_eq!(paths.registry, workspace_root().join(DEFAULT_REGISTRY));
        assert_eq!(paths.driver, workspace_root().join(DEFAULT_DRIVER));
        assert_eq!(paths.firmware, workspace_root().join(DEFAULT_FIRMWARE));
        assert_eq!(paths.format, workspace_root().join(DEFAULT_FORMAT));
        assert_eq!(paths.weight, workspace_root().join(DEFAULT_WEIGHT));
        assert_eq!(paths.engine, workspace_root().join(DEFAULT_ENGINE));
        assert_eq!(paths.profile, workspace_root().join(DEFAULT_PROFILE));
        assert_eq!(paths.llm, workspace_root().join(DEFAULT_LLM));
        assert_eq!(paths.nn, workspace_root().join(DEFAULT_NN));
        assert_eq!(paths.module, workspace_root().join(DEFAULT_MODULE));
        assert_eq!(paths.tokenizer, workspace_root().join(DEFAULT_TOKENIZER));
    });

    crate::rstest!(overlay_table_applies_section_keys, [] {
        let dir = std::env::temp_dir().join(format!("llm-meta-overlay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.join("base.toml");
        let user = dir.join("llm.toml");
        std::fs::write(&base, "host = \"base\"\nport = 1\n").expect("base archive");
        std::fs::write(&user, "[serve]\nport = 2\nmax_tokens = 8\n").expect("user archive");
        let merged = overlay_table(&base, &user, "serve").expect("overlay loads");
        assert_eq!(extract::<&str>(&merged, "host"), Some("base"));
        assert_eq!(extract::<i64>(&merged, "port"), Some(2));
        assert_eq!(extract::<i64>(&merged, "max_tokens"), Some(8));
        let _ = std::fs::remove_dir_all(&dir);
    });

    crate::rstest!(overlay_table_keeps_base_without_section, [] {
        let dir = std::env::temp_dir().join(format!("llm-meta-overlay-absent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.join("base.toml");
        let user = dir.join("llm.toml");
        std::fs::write(&base, "port = 1\n").expect("base archive");
        let no_overlay = overlay_table(&base, &user, "serve").expect("missing user archive");
        assert_eq!(no_overlay.len(), 1);
        assert_eq!(extract::<i64>(&no_overlay, "port"), Some(1));
        std::fs::write(&user, "[tokenizer]\npieces = [\"<unk>\"]\n").expect("user archive");
        let other_section = overlay_table(&base, &user, "serve").expect("section absent");
        assert_eq!(other_section.len(), 1);
        assert_eq!(extract::<i64>(&other_section, "port"), Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    });
}
