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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::operator::{AttrValue, OpKind};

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

    crate::rstest!(param_zero_dim_rejected, [] {
        let mut spec = baseline();
        spec.params = vec![ParamSpec {
            name: "w".to_string(),
            rank: 1,
            dims: vec![0],
            dtype: None,
            trainable: true,
        }];
        assert!(spec.validate().is_err());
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
}
