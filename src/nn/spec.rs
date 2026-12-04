//! 层蓝图档案条目：纯事实结构（族 / 超参 / 参数规格 / 子层引用 / 算子链），不绑内核、
//! 不绑后端设备。装配期 [`LayerSpec::validate`] 对账不变量；TOML 装载留配置层补
//! （对标 [`OperatorConfig`](crate::profile::OperatorConfig) 与 [`DeviceEntry`](crate::device::registry::DeviceEntry)）。

use crate::dtype::DType;
use crate::nn::kind::LayerKind;
use crate::prof::operator::{AttrMap, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::toml::{
    enum_opt, extract, extract_array, extract_or, load_table, reject_unknown, required_str,
    table_array, Table,
};

/// 单条参数规格：秩 / 维度画像 / 精度 / 可训练标记。`dims` 空表表示整层任意；
/// 单轴置 `0` 表示该维以权重实测形状为准（配置隐层宽与权重漂移时不硬对账），其余轴严格相等。
#[derive(Clone, Debug, PartialEq)]
pub struct ParamSpec {
    pub name: String,
    pub rank: usize,
    pub dims: Vec<usize>,
    pub dtype: Option<DType>,
    pub trainable: bool,
}

impl ParamSpec {
    /// 从档案 `[[params]]` 条目装配；`rank` 缺省取 `dims` 长度，`trainable` 缺省 `true`。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, PARAM_KEYS, "param")?;
        let name = required_str(table, "name", "param")?;
        let dims = extract_array::<usize>(table, "dims");
        let rank = extract_or(table, "rank", dims.len());
        let dtype = enum_opt(table, "dtype", "param", DType::from_name)?;
        let trainable = extract_or(table, "trainable", true);
        Ok(Self {
            name,
            rank,
            dims,
            dtype,
            trainable,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(FrameError::InvalidState("param name empty".into()));
        }
        if !self.dims.is_empty() && self.dims.len() != self.rank {
            return Err(FrameError::InvalidState(format!(
                "param `{}` rank {} != dims {}",
                self.name,
                self.rank,
                self.dims.len()
            )));
        }
        Ok(())
    }
}

/// 声明式算子链一步：算子族 + 上游张量名 + 输出名（层内中间量 / 参数名 / 输入 `"x"`）。
#[derive(Clone, Debug, PartialEq)]
pub struct OpStep {
    pub op: OpKind,
    pub inputs: Vec<String>,
    pub output: String,
}

impl OpStep {
    /// 从档案 `[[op_chain]]` 条目装配；算子名经开放族回退 `Custom`。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, STEP_KEYS, "op step")?;
        let op = extract::<String>(table, "op")
            .ok_or_else(|| FrameError::Format("op step missing 'op'".into()))?;
        let inputs = extract_array::<String>(table, "inputs");
        let output = required_str(table, "output", "op step")?;
        Ok(Self {
            op: OpKind::from_name(&op),
            inputs,
            output,
        })
    }
}

/// 层蓝图条目：档案只声明事实，工厂按此构造实例。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub kind: LayerKind,
    pub name: String,
    pub inputs: usize,
    pub outputs: usize,
    pub attrs: AttrMap,
    pub params: Vec<ParamSpec>,
    pub children: Vec<LayerSpec>,
    pub op_chain: Vec<OpStep>,
}

impl LayerSpec {
    /// 从档案 `[[layer]]` 条目装配；`inputs`/`outputs` 缺省 `1`，子蓝图递归解析。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, LAYER_KEYS, "layer")?;
        let kind = required_str(table, "kind", "layer")?;
        let name = required_str(table, "name", "layer")?;
        let inputs = extract_or(table, "inputs", 1);
        let outputs = extract_or(table, "outputs", 1);
        let attrs = AttrMap::from_toml(extract::<&Table>(table, "attrs"));
        let params = table_array(table, "params")
            .iter()
            .map(|t| ParamSpec::from_table(t))
            .collect::<Result<Vec<_>>>()?;
        let children = table_array(table, "children")
            .iter()
            .map(|t| LayerSpec::from_table(t))
            .collect::<Result<Vec<_>>>()?;
        let op_chain = table_array(table, "op_chain")
            .iter()
            .map(|t| OpStep::from_table(t))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            kind: LayerKind::from_name(&kind),
            name,
            inputs,
            outputs,
            attrs,
            params,
            children,
            op_chain,
        })
    }

    /// 装配期不变量对账：名非空且同级唯一、IO 弧数 ≥ 1、`eps > 0`、子蓝图递归通过、
    /// 算子链槽位名非空且定义-使用连通。
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(FrameError::InvalidState("layer name empty".into()));
        }
        if self.inputs == 0 || self.outputs == 0 {
            return Err(FrameError::InvalidState(format!(
                "layer `{}` io arcs must be >= 1",
                self.name
            )));
        }
        if let Some(eps) = self.attrs.f32("eps") {
            // NaN 上的“非正”比较为假，显式拒绝。
            if eps.is_nan() || eps <= 0.0 {
                return Err(FrameError::InvalidState(format!(
                    "layer `{}` eps must be > 0",
                    self.name
                )));
            }
        }
        let param_names: Vec<&str> = self.params.iter().map(|p| p.name.as_str()).collect();
        let child_names: Vec<&str> = self.children.iter().map(|c| c.name.as_str()).collect();
        unique_names("param", &param_names)?;
        unique_names("child", &child_names)?;
        for param in &self.params {
            param.validate()?;
        }
        self.validate_op_chain()?;
        for child in &self.children {
            child.validate()?;
        }
        Ok(())
    }

    /// 算子链层内槽位定义-使用对账：输入槽须为层输入 `x`、本层参数或此前步已定义的输出；
    /// 输出槽不得重名、不得覆盖层输入；按声明序入集，后向引用未定义槽在引用步即被拒绝。
    fn validate_op_chain(&self) -> Result<()> {
        let mut defined: std::collections::HashSet<&str> = std::collections::HashSet::new();
        defined.insert("x");
        for param in &self.params {
            defined.insert(param.name.as_str());
        }
        for step in &self.op_chain {
            if step.output.trim().is_empty() {
                return Err(FrameError::InvalidState("op step output empty".into()));
            }
            if step.inputs.iter().any(|i| i.trim().is_empty()) {
                return Err(FrameError::InvalidState("op step input empty".into()));
            }
            for input in &step.inputs {
                if !defined.contains(input.as_str()) {
                    return Err(FrameError::InvalidState(format!(
                        "op step `{}` references undefined slot `{input}`",
                        step.output
                    )));
                }
            }
            if step.output == "x" {
                return Err(FrameError::InvalidState(
                    "op step output shadows layer input `x`".into(),
                ));
            }
            if !defined.insert(step.output.as_str()) {
                return Err(FrameError::InvalidState(format!(
                    "op step output `{}` redefines existing slot",
                    step.output
                )));
            }
        }
        Ok(())
    }
}

/// 表级纯解析：一份层蓝图表 → 全部 `[[layer]]` 条目；文件装载与内存档案共用此路径。
pub fn specs_from_table(table: &Table) -> Result<Vec<LayerSpec>> {
    table_array(table, "layer")
        .iter()
        .map(|t| LayerSpec::from_table(t))
        .collect()
}

/// 从层蓝图档案装载全部 `[[layer]]` 条目；档案缺失回退空清单（对标算子档案口径）。
pub fn load_layer_specs(path: &str) -> Result<Vec<LayerSpec>> {
    let table = load_table(path)?;
    specs_from_table(&table)
}

/// 经档案布局锚点装载随仓层蓝图档案；档案无条目时返回空清单。
pub fn load_shipped_layer_specs() -> Result<Vec<LayerSpec>> {
    let path = crate::meta::archive_paths()
        .nn
        .to_string_lossy()
        .into_owned();
    load_layer_specs(&path)
}

/// 层族登记条目：族标识 / 启用开关 / 参数树前缀 / 默认属性。新增同类架构在此追加登记，
/// 不为每族写 Rust 配置结构体；工厂闭包仍经注册表登记。
#[derive(Clone, Debug, PartialEq)]
pub struct FamilySpec {
    pub kind: LayerKind,
    pub enabled: bool,
    pub prefix: Option<String>,
    pub attrs: AttrMap,
}

const FAMILY_KEYS: &[&str] = &["kind", "enabled", "prefix", "attrs"];

impl FamilySpec {
    /// 从档案 `[[family]]` 条目装配；`enabled` 缺省 `true`，`prefix` 可选。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, FAMILY_KEYS, "family")?;
        let kind = required_str(table, "kind", "family")?;
        let enabled = extract_or(table, "enabled", true);
        let prefix = extract::<String>(table, "prefix");
        let attrs = AttrMap::from_toml(extract::<&Table>(table, "attrs"));
        Ok(Self {
            kind: LayerKind::from_name(&kind),
            enabled,
            prefix,
            attrs,
        })
    }
}

/// 表级纯解析：一份族登记表 → 全部 `[[family]]` 条目；文件装载与内存档案共用此路径。
pub fn families_from_table(table: &Table) -> Result<Vec<FamilySpec>> {
    table_array(table, "family")
        .iter()
        .map(|t| FamilySpec::from_table(t))
        .collect()
}

/// 从族登记档案装载全部 `[[family]]` 条目；档案缺失回退空清单。
pub fn load_module_families(path: &str) -> Result<Vec<FamilySpec>> {
    let table = load_table(path)?;
    families_from_table(&table)
}

/// 经档案布局锚点装载随仓族登记档案；无条目时返回空清单。
pub fn load_shipped_module_families() -> Result<Vec<FamilySpec>> {
    let path = crate::meta::archive_paths()
        .module
        .to_string_lossy()
        .into_owned();
    load_module_families(&path)
}

/// 层蓝图 + 族登记聚合档案：一份门面承接两层 TOML，装配链经此取树与族默认表，
/// 不再分散调用两个裸装载函数。档案只声明事实，不绑内核 / 后端（对标
/// [`DriverArchive`](crate::device::registry::DriverArchive) 聚合装载口径）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NnArchive {
    /// 顶层层蓝图条目；嵌套子层随各条目 `children` 携带。
    pub layers: Vec<LayerSpec>,
    /// 族登记条目：启用开关 / 参数树前缀 / 默认属性。
    pub families: Vec<FamilySpec>,
}

impl NnArchive {
    /// 由两份内存表组合：层蓝图表 + 族登记表；不读文件，供内嵌档案 / 测试 / 上游 config
    /// 归一化后直接装配。表级解析与文件装载走同一 [`specs_from_table`] /
    /// [`families_from_table`] 路径。
    pub fn from_tables(layers: &Table, families: &Table) -> Result<Self> {
        Ok(Self {
            layers: specs_from_table(layers)?,
            families: families_from_table(families)?,
        })
    }

    /// 按布局锚点分列装载两层档案；档案缺失回退空清单（不抛错）。
    pub fn from_paths(paths: &crate::meta::ArchivePaths) -> Result<Self> {
        let nn_path = paths.nn.to_string_lossy().into_owned();
        let module_path = paths.module.to_string_lossy().into_owned();
        let layer_table = load_table(&nn_path)?;
        let family_table = load_table(&module_path)?;
        Self::from_tables(&layer_table, &family_table)
    }

    /// 装载随仓 nn 蓝图档案与族登记档案。
    pub fn load() -> Result<Self> {
        Self::from_paths(crate::meta::archive_paths())
    }

    /// 按族标识取族登记条目。
    pub fn family(&self, kind: &LayerKind) -> Option<&FamilySpec> {
        self.families.iter().find(|f| &f.kind == kind)
    }

    /// 装配期不变量对账：族标识唯一、顶层层名唯一、每条蓝图递归通过校验。
    pub fn validate(&self) -> Result<()> {
        let family_kinds: Vec<&LayerKind> = self.families.iter().map(|f| &f.kind).collect();
        unique_entries("family", &family_kinds)?;
        let layer_names: Vec<&str> = self.layers.iter().map(|l| l.name.as_str()).collect();
        unique_names("layer", &layer_names)?;
        for layer in &self.layers {
            layer.validate()?;
        }
        Ok(())
    }
}

/// 族标识唯一对账；`LayerKind` 开放族含 `Custom`，按标识整体比较。
fn unique_entries<T: Eq + std::hash::Hash>(label: &str, entries: &[T]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for entry in entries {
        if !seen.insert(entry) {
            return Err(FrameError::InvalidState(format!("duplicate {label} entry")));
        }
    }
    Ok(())
}

/// 层条目允许键；拼写漂移在解析期经 [`reject_unknown`] 暴露。
const LAYER_KEYS: &[&str] = &[
    "kind", "name", "inputs", "outputs", "attrs", "params", "children", "op_chain",
];
/// 参数条目允许键。
const PARAM_KEYS: &[&str] = &["name", "rank", "dims", "dtype", "trainable"];
/// 算子链条目允许键。
const STEP_KEYS: &[&str] = &["op", "inputs", "output"];

fn unique_names(label: &str, names: &[&str]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(FrameError::InvalidState(format!(
                "duplicate {label} name `{name}`"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::operator::{AttrValue, OpKind};
    use crate::std::toml::{parse, table_array};

    fn attr_eps(eps: f32) -> AttrMap {
        let mut attrs = AttrMap::default();
        attrs.set("eps", AttrValue::F32(eps));
        attrs
    }

    fn param(name: &str) -> ParamSpec {
        ParamSpec {
            name: name.to_string(),
            rank: 1,
            dims: vec![3],
            dtype: None,
            trainable: true,
        }
    }

    fn baseline() -> LayerSpec {
        LayerSpec {
            kind: LayerKind::RmsNorm,
            name: "norm".to_string(),
            inputs: 1,
            outputs: 1,
            attrs: attr_eps(1e-5),
            params: vec![param("w")],
            children: vec![],
            op_chain: vec![OpStep {
                op: OpKind::RmsNorm,
                inputs: vec!["x".to_string()],
                output: "y".to_string(),
            }],
        }
    }

    fn first_layer(text: &str) -> LayerSpec {
        let table = parse(text).expect("toml parses");
        let entries = table_array(&table, "layer");
        let entry = entries.first().expect("one layer entry");
        LayerSpec::from_table(entry).expect("entry parses")
    }

    crate::rstest!(layer_entry_roundtrips_from_toml, [] {
        let spec = first_layer(
            r#"
            [[layer]]
            kind = "rms_norm"
            name = "norm"

            [layer.attrs]
            eps = 1e-5

            [[layer.params]]
            name = "weight"
            dims = [3]
            dtype = "f32"

            [[layer.children]]
            kind = "gelu"
            name = "act"

            [[layer.op_chain]]
            op = "rms_norm"
            inputs = ["x"]
            output = "y"
            "#,
        );
        assert_eq!(spec.kind, LayerKind::RmsNorm);
        assert_eq!(spec.name, "norm");
        assert_eq!(spec.inputs, 1);
        assert_eq!(spec.outputs, 1);
        assert_eq!(spec.attrs.f32("eps"), Some(1e-5));
        assert_eq!(spec.params.len(), 1);
        assert_eq!(spec.params[0].name, "weight");
        assert_eq!(spec.params[0].rank, 1);
        assert_eq!(spec.params[0].dims, vec![3]);
        assert_eq!(spec.params[0].dtype, Some(DType::F32));
        assert!(spec.params[0].trainable);
        assert_eq!(spec.children.len(), 1);
        assert_eq!(spec.children[0].kind, LayerKind::Gelu);
        assert_eq!(spec.children[0].name, "act");
        assert_eq!(spec.op_chain.len(), 1);
        assert_eq!(spec.op_chain[0].op, OpKind::RmsNorm);
        assert_eq!(spec.op_chain[0].inputs, vec!["x"]);
        assert_eq!(spec.op_chain[0].output, "y");
    });

    crate::rstest!(nested_layer_tree_parses_and_validates_from_toml, [] {
        // 两层深嵌套蓝图经档案表递归解析：带子参数 / 几何属性 / 嵌套子层逐层回环，
        // 整树 `validate` 经子蓝图递归传播不变量；覆盖既有单层夹具未触达的深路径。
        let spec = first_layer(
            r#"
            [[layer]]
            kind = "sequential"
            name = "model"

            [[layer.children]]
            kind = "embedding"
            name = "embedding"

            [[layer.children.params]]
            name = "weight"
            dims = [16, 8]
            dtype = "f32"

            [[layer.children]]
            kind = "sequential"
            name = "layer.0"

            [[layer.children.children]]
            kind = "rms_norm"
            name = "norm1"

            [layer.children.children.attrs]
            eps = 1e-5

            [[layer.children.children]]
            kind = "linear"
            name = "in_proj"

            [[layer.children.children.params]]
            name = "weight"
            dims = [8, 16]
            trainable = false
            "#,
        );
        spec.validate().expect("nested tree valid");

        assert_eq!(spec.kind, LayerKind::Sequential);
        assert_eq!(spec.name, "model");
        assert_eq!(spec.children.len(), 2);

        let embed = &spec.children[0];
        assert_eq!(embed.kind, LayerKind::Embedding);
        assert_eq!(embed.name, "embedding");
        assert_eq!(embed.params[0].dims, vec![16, 8]);
        assert_eq!(embed.params[0].dtype, Some(DType::F32));
        assert!(embed.params[0].trainable);

        let block = &spec.children[1];
        assert_eq!(block.kind, LayerKind::Sequential);
        assert_eq!(block.name, "layer.0");
        assert_eq!(block.children.len(), 2);

        let norm = &block.children[0];
        assert_eq!(norm.kind, LayerKind::RmsNorm);
        assert_eq!(norm.name, "norm1");
        assert_eq!(norm.attrs.f32("eps"), Some(1e-5));

        let proj = &block.children[1];
        assert_eq!(proj.kind, LayerKind::Linear);
        assert_eq!(proj.name, "in_proj");
        assert_eq!(proj.params[0].dims, vec![8, 16]);
        assert!(!proj.params[0].trainable);
    });

    crate::rstest!(entry_missing_fields_take_defaults, [] {
        let spec = first_layer(
            r#"
            [[layer]]
            kind = "linear"
            name = "lin"

            [[layer.params]]
            name = "w"
            dims = [4, 8]
            "#,
        );
        assert_eq!(spec.inputs, 1);
        assert_eq!(spec.outputs, 1);
        assert_eq!(spec.params[0].rank, 2);
        assert!(spec.params[0].trainable);
        assert_eq!(spec.params[0].dtype, None);
    });

    crate::rstest!(unknown_layer_key_rejected, [] {
        let table = parse(
            r#"
            [[layer]]
            kind = "linear"
            name = "lin"
            bogus = 1
            "#,
        )
        .expect("toml parses");
        let entries = table_array(&table, "layer");
        let entry = &entries[0];
        assert!(LayerSpec::from_table(entry).is_err());
    });

    crate::rstest!(missing_archive_yields_empty_specs, [] {
        let specs = load_layer_specs("/nonexistent/llm/nn-missing.toml")
            .expect("missing archive falls back to empty");
        assert!(specs.is_empty());
    });

    crate::rstest!(archive_collects_all_layer_entries, [] {
        let table = parse(
            r#"
            [[layer]]
            kind = "linear"
            name = "a"

            [[layer]]
            kind = "rms_norm"
            name = "b"
            "#,
        )
        .expect("toml parses");
        let entries = table_array(&table, "layer");
        let specs = entries
            .iter()
            .map(|t| LayerSpec::from_table(t))
            .collect::<Result<Vec<_>>>()
            .expect("entries parse");
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].name, "a");
        assert_eq!(specs[1].name, "b");
    });

    crate::rstest!(shipped_archive_loads_without_error, [] {
        load_shipped_layer_specs().expect("shipped archive loads");
    });

    fn first_family(text: &str) -> FamilySpec {
        let table = parse(text).expect("toml parses");
        let entries = table_array(&table, "family");
        let entry = entries.first().expect("one family entry");
        FamilySpec::from_table(entry).expect("entry parses")
    }

    crate::rstest!(family_entry_roundtrips_from_toml, [] {
        let family = first_family(
            r#"
            [[family]]
            kind = "rms_norm"
            enabled = true
            prefix = "norm"

            [family.attrs]
            eps = 1e-5
            "#,
        );
        assert_eq!(family.kind, LayerKind::RmsNorm);
        assert!(family.enabled);
        assert_eq!(family.prefix, Some("norm".to_string()));
        assert_eq!(family.attrs.f32("eps"), Some(1e-5));
    });

    crate::rstest!(family_entry_takes_defaults, [] {
        let family = first_family(
            r#"
            [[family]]
            kind = "gelu"
            "#,
        );
        assert_eq!(family.kind, LayerKind::Gelu);
        assert!(family.enabled);
        assert_eq!(family.prefix, None);
        assert!(family.attrs.is_empty());
    });

    crate::rstest!(unknown_family_key_rejected, [] {
        let table = parse(
            r#"
            [[family]]
            kind = "linear"
            bogus = 1
            "#,
        )
        .expect("toml parses");
        let entries = table_array(&table, "family");
        let entry = &entries[0];
        assert!(FamilySpec::from_table(entry).is_err());
    });

    crate::rstest!(missing_family_archive_yields_empty, [] {
        let families = load_module_families("/nonexistent/llm/module-missing.toml")
            .expect("missing archive falls back to empty");
        assert!(families.is_empty());
    });

    crate::rstest!(shipped_module_archive_loads_without_error, [] {
        load_shipped_module_families().expect("shipped module archive loads");
    });

    crate::rstest!(valid_spec_passes_invariants, [] {
        assert!(baseline().validate().is_ok());
    });

    crate::rstest!(empty_layer_name_rejected, [] {
        let mut spec = baseline();
        spec.name = String::new();
        assert!(spec.validate().is_err());
    });

    crate::rstest!(zero_io_arcs_rejected, [] {
        let mut no_in = baseline();
        no_in.inputs = 0;
        assert!(no_in.validate().is_err());

        let mut no_out = baseline();
        no_out.outputs = 0;
        assert!(no_out.validate().is_err());
    });

    crate::rstest!(non_positive_eps_rejected, [] {
        let mut zero = baseline();
        zero.attrs = attr_eps(0.0);
        assert!(zero.validate().is_err());

        let mut neg = baseline();
        neg.attrs = attr_eps(-1.0);
        assert!(neg.validate().is_err());

        let mut nan = baseline();
        nan.attrs = attr_eps(f32::NAN);
        assert!(nan.validate().is_err());
    });

    crate::rstest!(duplicate_param_name_rejected, [] {
        let mut spec = baseline();
        spec.params = vec![param("w"), param("w")];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(duplicate_child_name_rejected, [] {
        let mut spec = baseline();
        let child = || {
            let mut c = baseline();
            c.name = "child".to_string();
            c
        };
        spec.children = vec![child(), child()];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(param_rank_dims_mismatch_rejected, [] {
        let mut spec = baseline();
        spec.params = vec![ParamSpec {
            name: "w".to_string(),
            rank: 2,
            dims: vec![3],
            dtype: None,
            trainable: true,
        }];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(param_zero_dim_is_any_axis, [] {
        // `0` 为任意轴：该维以权重实测形状为准，校验通过；非零轴仍按画像对账。
        let mut spec = baseline();
        spec.params = vec![ParamSpec {
            name: "w".to_string(),
            rank: 1,
            dims: vec![0],
            dtype: None,
            trainable: true,
        }];
        assert!(spec.validate().is_ok());
    });

    crate::rstest!(param_empty_name_rejected, [] {
        let mut spec = baseline();
        spec.params = vec![param("")];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_step_empty_output_rejected, [] {
        let mut spec = baseline();
        spec.op_chain[0].output = String::new();
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_step_empty_input_rejected, [] {
        let mut spec = baseline();
        spec.op_chain[0].inputs = vec![String::new()];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(child_invalid_spec_propagated, [] {
        let mut spec = baseline();
        let mut invalid = baseline();
        invalid.name = String::new();
        spec.children = vec![invalid];
        assert!(spec.validate().is_err());
    });

    crate::rstest!(param_spec_fields_roundtrip, [] {
        let spec = ParamSpec {
            name: "weight".to_string(),
            rank: 2,
            dims: vec![3, 4],
            dtype: Some(DType::F32),
            trainable: false,
        };
        assert_eq!(spec.name, "weight");
        assert_eq!(spec.rank, 2);
        assert_eq!(spec.dims, vec![3, 4]);
        assert_eq!(spec.dtype, Some(DType::F32));
        assert!(!spec.trainable);
    });

    crate::rstest!(op_step_fields_roundtrip, [] {
        let step = OpStep {
            op: OpKind::Matmul,
            inputs: vec!["x".to_string(), "w".to_string()],
            output: "y".to_string(),
        };
        assert_eq!(step.op, OpKind::Matmul);
        assert_eq!(step.inputs, vec!["x", "w"]);
        assert_eq!(step.output, "y");
    });

    crate::rstest!(eps_non_f32_value_skips_numeric_check, [] {
        let mut spec = baseline();
        // eps 以非 f32 类型登记：数值对账只对 f32 生效，不按类型误拒。
        spec.attrs.set("eps", AttrValue::I64(0));
        assert!(spec.validate().is_ok());
    });

    crate::rstest!(spec_validates_invariants, [] {
        let spec = LayerSpec {
            kind: LayerKind::Linear,
            name: "mlp.down".into(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![ParamSpec {
                name: "weight".into(),
                rank: 2,
                dims: vec![4096, 11008],
                dtype: None,
                trainable: true,
            }],
            children: Vec::new(),
            op_chain: Vec::new(),
        };
        spec.validate().expect("valid spec");

        let mut empty_name = spec.clone();
        empty_name.name = " ".into();
        assert!(empty_name.validate().is_err());

        let mut duplicate = spec.clone();
        duplicate.params.push(ParamSpec {
            name: "weight".into(),
            rank: 2,
            dims: vec![4096, 11008],
            dtype: None,
            trainable: true,
        });
        assert!(duplicate.validate().is_err());

        let mut bad_eps = spec.clone();
        bad_eps.attrs.set("eps", AttrValue::F32(0.0));
        assert!(bad_eps.validate().is_err());
    });

    fn family(kind: LayerKind) -> FamilySpec {
        FamilySpec {
            kind,
            enabled: true,
            prefix: None,
            attrs: AttrMap::default(),
        }
    }

    crate::rstest!(shipped_nn_archive_loads_and_validates, [] {
        let archive = NnArchive::load().expect("shipped nn archive loads");
        archive.validate().expect("shipped archive invariants hold");
    });

    crate::rstest!(archive_composes_two_memory_tables, [] {
        // 两份内存表（蓝图 + 族登记）组合成档案：不经文件 IO，表级解析与文件装载同路径；
        // 上游 config 归一化后可直接构造档案进装配门面。
        let layer_table = parse(
            r#"
            [[layer]]
            kind = "linear"
            name = "head"

            [[layer.params]]
            name = "weight"
            dims = [3, 4]
            "#,
        )
        .expect("layer toml");
        let family_table = parse(
            r#"
            [[family]]
            kind = "linear"
            enabled = true

            [family.attrs]
            eps = 1e-5
            "#,
        )
        .expect("family toml");

        let archive = NnArchive::from_tables(&layer_table, &family_table)
            .expect("two tables compose into archive");
        archive.validate().expect("composed archive valid");

        assert_eq!(archive.layers.len(), 1);
        assert_eq!(archive.layers[0].kind, LayerKind::Linear);
        assert_eq!(archive.layers[0].params[0].dims, vec![3, 4]);
        assert_eq!(archive.families.len(), 1);
        assert_eq!(archive.families[0].kind, LayerKind::Linear);
        assert!(archive.families[0].enabled);
        assert_eq!(archive.families[0].attrs.f32("eps"), Some(1e-5));
    });

    crate::rstest!(archive_rejects_duplicate_family_kind, [] {
        let archive = NnArchive {
            layers: vec![],
            families: vec![family(LayerKind::Gelu), family(LayerKind::Gelu)],
        };
        assert!(archive.validate().is_err());
    });

    crate::rstest!(archive_rejects_duplicate_top_level_layer_name, [] {
        let archive = NnArchive {
            layers: vec![baseline(), baseline()],
            families: vec![],
        };
        assert!(archive.validate().is_err());
    });

    fn chain_step(op: OpKind, inputs: &[&str], output: &str) -> OpStep {
        OpStep {
            op,
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            output: output.to_string(),
        }
    }

    fn chain_spec(steps: Vec<OpStep>) -> LayerSpec {
        let mut spec = baseline();
        spec.op_chain = steps;
        spec
    }

    crate::rstest!(op_chain_accepts_linear_dependency, [] {
        let spec = chain_spec(vec![
            chain_step(OpKind::Add, &["x"], "a"),
            chain_step(OpKind::Add, &["a"], "b"),
        ]);
        assert!(spec.validate().is_ok());
    });

    crate::rstest!(op_chain_rejects_undefined_input_slot, [] {
        let spec = chain_spec(vec![chain_step(OpKind::Add, &["ghost"], "a")]);
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_chain_rejects_duplicate_output_slot, [] {
        let spec = chain_spec(vec![
            chain_step(OpKind::Add, &["x"], "a"),
            chain_step(OpKind::Add, &["x"], "a"),
        ]);
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_chain_rejects_output_shadowing_layer_input, [] {
        let spec = chain_spec(vec![chain_step(OpKind::Add, &["x"], "x")]);
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_chain_rejects_forward_reference, [] {
        // 第二步输出 `b` 在第一步时尚未定义，前向引用在引用步即被拒绝。
        let spec = chain_spec(vec![
            chain_step(OpKind::Add, &["b"], "a"),
            chain_step(OpKind::Add, &["x"], "b"),
        ]);
        assert!(spec.validate().is_err());
    });

    crate::rstest!(op_chain_allows_param_slot_as_input, [] {
        // 参数名进入已定义槽位集：步可直接读本层参数。
        let spec = chain_spec(vec![chain_step(OpKind::Add, &["x", "w"], "y")]);
        assert!(spec.validate().is_ok());
    });
}
