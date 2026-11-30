//! 层蓝图档案条目：纯事实结构（族 / 超参 / 参数规格 / 子层引用 / 算子链），不绑内核、
//! 不绑后端设备。装配期 [`LayerSpec::validate`] 对账不变量；TOML 装载留配置层补
//! （对标 [`OperatorConfig`](crate::profile::OperatorConfig) 与 [`DeviceEntry`](crate::device::registry::DeviceEntry)）。

use crate::dtype::DType;
use crate::nn::kind::LayerKind;
use crate::prof::operator::{AttrMap, OpKind};
use crate::std::error::{FrameError, Result};

/// 单条参数规格：秩 / 维度画像 / 精度 / 可训练标记。`dims` 空表表示该轴任意。
#[derive(Clone, Debug, PartialEq)]
pub struct ParamSpec {
    pub name: String,
    pub rank: usize,
    pub dims: Vec<usize>,
    pub dtype: Option<DType>,
    pub trainable: bool,
}

impl ParamSpec {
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
        if self.dims.contains(&0) {
            return Err(FrameError::InvalidState(format!(
                "param `{}` has zero dim",
                self.name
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
    /// 装配期不变量对账：名非空且同级唯一、IO 弧数 ≥ 1、`eps > 0`、子蓝图递归通过、
    /// 算子链槽位名非空。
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
            if eps <= 0.0 {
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
        for step in &self.op_chain {
            if step.output.trim().is_empty() {
                return Err(FrameError::InvalidState("op step output empty".into()));
            }
            if step.inputs.iter().any(|i| i.trim().is_empty()) {
                return Err(FrameError::InvalidState("op step input empty".into()));
            }
        }
        for child in &self.children {
            child.validate()?;
        }
        Ok(())
    }
}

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
