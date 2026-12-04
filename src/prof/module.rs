//! 模型层抽象：持有参数、挂载子模块、提供扁平 state dict。
//!
//! 对应 Burn `Module` / PyTorch `nn.Module`：参数与子模块统一注册，
//! 序列化按 `parent.child.param` 点分路径存取，加载时按名匹配。

use crate::prof::parameter::{Parameter, ParameterSet};
use crate::prof::store::ParamStore;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Scalar;
use crate::tensor::{Backend, TensorView};
use std::collections::HashMap;

pub trait Module: Send + Sync {
    /// 模块名（同级内唯一）。
    fn name(&self) -> &str;

    /// 直接持有的参数；叶子节点默认空，参数层覆写。
    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }

    /// 子模块清单；叶子节点默认空，组合容器覆写。
    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    /// 递归扁平化全部参数（含子树）；装配层据此把模型树汇集进 [`ParameterSet`]。
    fn flatten_parameters(&self) -> Vec<&Parameter> {
        let mut out = self.parameters();
        for child in self.children() {
            out.extend(child.flatten_parameters());
        }
        out
    }

    /// 递归汇集整棵参数树为独立 [`ParameterSet`]：参数张量按句柄
    /// 克隆（不复制存储字节），梯度槽置空，供反传引擎落梯度；与层实例解耦，避免反传期间借用层树可变句柄。
    /// 层实例上残留的旧梯度不带入——反传累加会叠加到已有梯度，带入即跨步重复计梯。
    fn collect_parameters(&self) -> ParameterSet {
        let flat = self.flatten_parameters();
        let mut set = ParameterSet::new(flat.into_iter().cloned().collect());
        for p in set.iter_mut() {
            p.zero_grad();
        }
        set
    }

    /// 把参数集里已算梯度按名回填回参数树：递归匹配 [`parameters_mut`](Self::parameters_mut)，
    /// 梯度形状与参数张量几何对账；冻结 / 无梯度 / 集内未登记的参数保持原梯度槽不变。
    ///
    /// 反传落进独立参数集后，经本方法把梯度回写到层实例自身参数，优化器步长再据此更新权重。
    fn import_grads(&mut self, set: &ParameterSet) -> Result<()> {
        for p in self.parameters_mut() {
            if !p.requires_grad() {
                continue;
            }
            let Some(g) = set.get(p.name()).and_then(|src| src.grad()) else {
                continue;
            };
            check_shape(p, g)?;
            p.set_grad(Some(g.clone()));
        }
        for c in self.children_mut() {
            c.import_grads(set)?;
        }
        Ok(())
    }

    /// 把参数集里已更新的权重张量按名回填回参数树：递归匹配 [`parameters_mut`](Self::parameters_mut)，
    /// 几何形状对账后 `set_tensor`；集内未登记的参数保持原张量不变（冻结参数的权重照常回填）。优化器步长在独立参数集上更新后，
    /// 经本方法把新权重回写到层实例自身参数。
    fn import_tensors(&mut self, set: &ParameterSet) -> Result<()> {
        for p in self.parameters_mut() {
            let Some(src) = set.get(p.name()) else {
                continue;
            };
            check_shape(p, src.tensor())?;
            p.set_tensor(src.tensor().clone());
        }
        for c in self.children_mut() {
            c.import_tensors(set)?;
        }
        Ok(())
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
            let key = crate::prof::join_path(prefix, p.name());
            out.insert(key, p.tensor().clone());
        }
        for c in self.children() {
            let child_prefix = crate::prof::join_path(prefix, c.name());
            c.collect(&child_prefix, out);
        }
    }

    fn load(&mut self, prefix: &str, state: &HashMap<String, TensorView>) -> Result<()> {
        for p in self.parameters_mut() {
            let key = crate::prof::join_path(prefix, p.name());
            let Some(t) = state.get(&key) else {
                continue;
            };
            check_shape(p, t)?;
            // 形状一致：回填权重数据并清掉旧梯度；设备侧真正写入仍由后端 Kernel 落地。
            p.set_tensor(t.clone());
            p.set_grad(None);
        }
        for c in self.children_mut() {
            let child_prefix = crate::prof::join_path(prefix, c.name());
            c.load(&child_prefix, state)?;
        }
        Ok(())
    }

    /// 可变子模块迭代；叶子节点默认空，组合容器覆写。
    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        Vec::new()
    }
}

/// 回填形状对账：来源张量与参数张量几何不一致即报 ShapeMismatch。
fn check_shape(p: &Parameter, src: &TensorView) -> Result<()> {
    let want = p.tensor().shape();
    if src.shape() != want {
        return Err(FrameError::shape_mismatch(want.dims(), src.shape().dims()));
    }
    Ok(())
}

/// 泛型前向契约：模块在具体后端 `B` / 精度 `E` 上单态化。
///
/// dyn [`Module`] 只负责参数树、state dict 与按名回填；前向计算经此 trait 在装配
/// 边界恢复后端张量类型，避免擦除视图在模型层丢掉后端 / 精度标记。
pub trait Forward<B: Backend, E: Scalar>: Send + Sync {
    /// 单态前向：输入输出为后端关联张量。
    fn forward(&self, backend: &B, x: &B::Tensor<E>) -> Result<B::Tensor<E>>;
}

/// 通用组合节点：参数存储 + 子模块树，便于搭任意模型拓扑。参数侧委托 [`ParamStore`]。
pub struct ModuleTree {
    store: ParamStore,
    children: Vec<Box<dyn Module>>,
}

impl ModuleTree {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            store: ParamStore::new(name),
            children: Vec::new(),
        }
    }

    pub fn add_param(&mut self, param: Parameter) {
        self.store.add_param(param);
    }

    pub fn add_child(&mut self, child: Box<dyn Module>) {
        self.children.push(child);
    }
}

impl Module for ModuleTree {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.store.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.store.parameters_mut()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::parameter::ParameterSet;
    use crate::test::{fixture_f32, read_f32};

    crate::rstest!(module_load_backfills_matching_shape, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[2], &[0.0, 0.0])));

        let state = HashMap::from([(
            String::from("w"),
            fixture_f32(&[2], &[3.0, 4.0]),
        )]);
        tree.load_state_dict(&state).expect("loads matching shape");

        let w = tree.parameters().first().expect("param").tensor().clone();
        assert_eq!(read_f32(&w), &[3.0, 4.0]);
    });

    crate::rstest!(module_load_rejects_shape_mismatch, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[2], &[0.0, 0.0])));

        let state = HashMap::from([(
            String::from("w"),
            fixture_f32(&[3], &[1.0, 2.0, 3.0]),
        )]);
        assert!(tree.load_state_dict(&state).is_err());
    });

    crate::rstest!(module_tree_child_state_dict_paths, [] {
        let mut root = ModuleTree::new("net");
        let mut blk = ModuleTree::new("blk");
        blk.add_param(Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0])));
        root.add_child(Box::new(blk));

        let state = root.state_dict();
        assert!(state.contains_key("net.blk.w"));
    });

    crate::rstest!(module_load_missing_key_skips, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[2], &[0.0, 0.0])));

        tree.load_state_dict(&HashMap::new())
            .expect("missing keys skip without error");
        assert_eq!(
            read_f32(tree.parameters().first().expect("param").tensor()),
            &[0.0, 0.0]
        );
    });

    crate::rstest!(flatten_parameters_recurses_into_child_trees, [] {
        let mut inner = ModuleTree::new("inner");
        inner.add_param(Parameter::trainable("v", fixture_f32(&[1], &[1.0])));
        let mut blk = ModuleTree::new("blk");
        blk.add_param(Parameter::trainable("w", fixture_f32(&[1], &[2.0])));
        blk.add_child(Box::new(inner));
        let mut root = ModuleTree::new("net");
        root.add_param(Parameter::trainable("x", fixture_f32(&[1], &[3.0])));
        root.add_child(Box::new(blk));

        let flat = root.flatten_parameters();
        let mut names: Vec<&str> = flat.iter().map(|p| p.name()).collect();
        names.sort_unstable();
        assert_eq!(names, vec!["v", "w", "x"]);
    });

    crate::rstest!(module_import_grads_recurses_into_child, [] {
        let mut inner = ModuleTree::new("inner");
        inner.add_param(Parameter::trainable("v", fixture_f32(&[1], &[1.0])));
        let mut blk = ModuleTree::new("blk");
        blk.add_param(Parameter::trainable("w", fixture_f32(&[1], &[2.0])));
        blk.add_child(Box::new(inner));
        let mut root = ModuleTree::new("net");
        root.add_param(Parameter::trainable("x", fixture_f32(&[1], &[3.0])));
        root.add_child(Box::new(blk));

        let mut set = ParameterSet::new(vec![
            Parameter::trainable("x", fixture_f32(&[1], &[3.0])),
            Parameter::trainable("w", fixture_f32(&[1], &[2.0])),
            Parameter::trainable("v", fixture_f32(&[1], &[1.0])),
        ]);
        set.get_mut("x").unwrap().set_grad(Some(fixture_f32(&[1], &[0.1])));
        set.get_mut("w").unwrap().set_grad(Some(fixture_f32(&[1], &[0.2])));
        set.get_mut("v").unwrap().set_grad(Some(fixture_f32(&[1], &[0.3])));

        root.import_grads(&set).expect("import grads recurses");

        let by_name: HashMap<&str, &Parameter> = root
            .flatten_parameters()
            .iter()
            .map(|p| (p.name(), *p))
            .collect();
        assert_eq!(read_f32(by_name["x"].grad().unwrap()), &[0.1]);
        assert_eq!(read_f32(by_name["w"].grad().unwrap()), &[0.2]);
        assert_eq!(read_f32(by_name["v"].grad().unwrap()), &[0.3]);
    });

    crate::rstest!(module_import_grads_rejects_shape_mismatch, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[2], &[0.0, 0.0])));
        let mut set = ParameterSet::new(vec![Parameter::trainable(
            "w",
            fixture_f32(&[2], &[0.0, 0.0]),
        )]);
        set.get_mut("w")
            .unwrap()
            .set_grad(Some(fixture_f32(&[3], &[1.0, 2.0, 3.0])));
        assert!(tree.import_grads(&set).is_err());
    });

    crate::rstest!(module_import_tensors_recurses_into_child, [] {
        let mut inner = ModuleTree::new("inner");
        inner.add_param(Parameter::trainable("v", fixture_f32(&[1], &[1.0])));
        let mut blk = ModuleTree::new("blk");
        blk.add_param(Parameter::trainable("w", fixture_f32(&[1], &[2.0])));
        blk.add_child(Box::new(inner));
        let mut root = ModuleTree::new("net");
        root.add_param(Parameter::trainable("x", fixture_f32(&[1], &[3.0])));
        root.add_child(Box::new(blk));

        let set = ParameterSet::new(vec![
            Parameter::trainable("x", fixture_f32(&[1], &[3.1])),
            Parameter::trainable("w", fixture_f32(&[1], &[2.2])),
            Parameter::trainable("v", fixture_f32(&[1], &[1.3])),
        ]);
        root.import_tensors(&set).expect("import tensors recurses");

        let by_name: HashMap<&str, &Parameter> = root
            .flatten_parameters()
            .iter()
            .map(|p| (p.name(), *p))
            .collect();
        assert_eq!(read_f32(by_name["x"].tensor()), &[3.1]);
        assert_eq!(read_f32(by_name["w"].tensor()), &[2.2]);
        assert_eq!(read_f32(by_name["v"].tensor()), &[1.3]);
    });

    crate::rstest!(module_import_tensors_rejects_shape_mismatch, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[2], &[0.0, 0.0])));
        let set = ParameterSet::new(vec![Parameter::trainable(
            "w",
            fixture_f32(&[3], &[1.0, 2.0, 3.0]),
        )]);
        assert!(tree.import_tensors(&set).is_err());
    });

    crate::rstest!(module_collect_parameters_drops_stale_grads, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[1], &[2.0])));
        let mut set = ParameterSet::new(vec![Parameter::trainable("w", fixture_f32(&[1], &[2.0]))]);
        set.get_mut("w").unwrap().set_grad(Some(fixture_f32(&[1], &[0.5])));
        tree.import_grads(&set).expect("import grads");
        assert!(tree.parameters()[0].grad().is_some());

        // 汇集出的参数集梯度槽置空：反传累加不叠加层实例上残留的旧梯度。
        let fresh = tree.collect_parameters();
        assert!(fresh.iter().all(|p| p.grad().is_none()));
        // 层实例自身的梯度槽不受汇集影响。
        assert!(tree.parameters()[0].grad().is_some());
    });

    crate::rstest!(module_import_grads_keeps_frozen_slot, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::trainable("w", fixture_f32(&[1], &[1.0])));
        tree.add_param(Parameter::frozen("b", fixture_f32(&[1], &[0.0])));
        let mut set = tree.collect_parameters();
        set.get_mut("w").unwrap().set_grad(Some(fixture_f32(&[1], &[0.1])));
        set.get_mut("b").unwrap().set_grad(Some(fixture_f32(&[1], &[9.0])));
        tree.import_grads(&set).expect("import grads");

        let by_name: HashMap<&str, &Parameter> =
            tree.parameters().iter().map(|p| (p.name(), *p)).collect();
        assert_eq!(read_f32(by_name["w"].grad().unwrap()), &[0.1]);
        assert!(by_name["b"].grad().is_none());
    });

    crate::rstest!(module_import_tensors_writes_frozen_weights, [] {
        let mut tree = ModuleTree::new("net");
        tree.add_param(Parameter::frozen("b", fixture_f32(&[1], &[0.0])));
        let set = ParameterSet::new(vec![Parameter::frozen("b", fixture_f32(&[1], &[5.0]))]);
        tree.import_tensors(&set).expect("import tensors");
        assert_eq!(read_f32(tree.parameters()[0].tensor()), &[5.0]);
    });
}
