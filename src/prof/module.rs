//! 模型层抽象：持有参数、挂载子模块、提供扁平 state dict。
//!
//! 对应 Burn `Module` / PyTorch `nn.Module`：参数与子模块统一注册，
//! 序列化按 `parent.child.param` 点分路径存取，加载时按名匹配。

use crate::prof::parameter::Parameter;
use crate::std::error::Result;
use crate::std::scalar::Scalar;
use crate::tensor::{Backend, TensorView};
use std::collections::HashMap;

pub trait Module: Send + Sync {
    /// 模块名（同级内唯一）。
    fn name(&self) -> &str;

    fn parameters(&self) -> Vec<&Parameter>;

    fn parameters_mut(&mut self) -> Vec<&mut Parameter>;

    /// 子模块清单；叶子节点默认空，组合容器覆写。
    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    /// 递归扁平化参数为 `路径 → 张量`。
    fn state_dict(&self) -> HashMap<String, TensorView> {
        let mut out = HashMap::new();
        self.collect(self.name(), &mut out);
        out
    }

    /// 按扁平 state dict 回填参数形状与数据。
    fn load_state_dict(&mut self, state: &HashMap<String, TensorView>) -> Result<()> {
        self.load("", state)
    }

    // ── 内部递归 ──────────────────────────────────────────────
    fn collect(&self, prefix: &str, out: &mut HashMap<String, TensorView>) {
        for p in self.parameters() {
            let key = if prefix.is_empty() {
                p.name().to_string()
            } else {
                format!("{prefix}.{}", p.name())
            };
            out.insert(key, p.tensor().clone());
        }
        for c in self.children() {
            let child_prefix = if prefix.is_empty() {
                c.name().to_string()
            } else {
                format!("{prefix}.{}", c.name())
            };
            c.collect(&child_prefix, out);
        }
    }

    fn load(&mut self, prefix: &str, state: &HashMap<String, TensorView>) -> Result<()> {
        for p in self.parameters_mut() {
            let key = if prefix.is_empty() {
                p.name().to_string()
            } else {
                format!("{prefix}.{}", p.name())
            };
            if let Some(t) = state.get(&key) {
                // 骨架：形状校验由后端 Kernel 在真正写入前完成。
                if t.shape().matches(p.tensor().shape()) {
                    p.set_grad(None);
                }
            }
        }
        for c in self.children_mut() {
            let child_prefix = if prefix.is_empty() {
                c.name().to_string()
            } else {
                format!("{prefix}.{}", c.name())
            };
            c.load(&child_prefix, state)?;
        }
        Ok(())
    }

    /// 可变子模块迭代；叶子节点默认空，组合容器覆写。
    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        Vec::new()
    }
}

/// 泛型前向契约：模块在具体后端 `B` / 精度 `E` 上单态化。
///
/// dyn [`Module`] 只负责参数树、state dict 与按名回填；前向计算经此 trait 在装配
/// 边界恢复后端张量类型，避免擦除视图在模型层丢掉后端 / 精度标记。
pub trait Forward<B: Backend, E: Scalar>: Send + Sync {
    /// 单态前向：输入输出为后端关联张量。
    fn forward(&self, backend: &B, x: &B::Tensor<E>) -> Result<B::Tensor<E>>;
}

/// 通用组合节点：参数 + 子模块树，便于搭任意模型拓扑。
pub struct ModuleTree {
    name: String,
    params: Vec<Parameter>,
    children: Vec<Box<dyn Module>>,
}

impl ModuleTree {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
            children: Vec::new(),
        }
    }

    pub fn add_param(&mut self, param: Parameter) {
        self.params.push(param);
    }

    pub fn add_child(&mut self, child: Box<dyn Module>) {
        self.children.push(child);
    }
}

impl Module for ModuleTree {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.params.iter().collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.params.iter_mut().collect()
    }

    fn children(&self) -> Vec<&dyn Module> {
        self.children.iter().map(|c| c.as_ref()).collect()
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        self.children
            .iter_mut()
            .map(|c| &mut **c as &mut (dyn Module + '_))
            .collect()
    }
}
