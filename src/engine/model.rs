//! 模型前向端口：引擎只依赖该抽象，不接触具体网络结构与后端装配。
//!
//! 真实模型实现内部组合 nn 层栈、注册表选核与权重包；引擎经本端口取一维 logits，
//! 再交采样器抽 token。参数、设备句柄与编译产物归模型持有，引擎不重复保存第二份
//! 参数源，避免权重与前向状态双向漂移。

use crate::context::Context;
use crate::device::framework::Framework;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::nn::Layer;
use crate::reference::register_reference;
use crate::registry::Dispatcher;
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::{first_view, TensorView};

/// 前向端口：已编码 token 序列 → 词表长度的一维 logits 视图。
pub trait Model: Send + Sync {
    /// `ids` 为本步整段序列（prompt + 已生成）；`vocab_size` 为词表长度，决定输出
    /// 视图元素数。返回视图须为一维、长度等于 `vocab_size`，供采样器读取。
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView>;
}

/// 装配树模型：包住在装配出口的层栈，自持调度器与设备上下文，实现 [`Model`] 前向端口。
///
/// 序列前向走层树的 `forward`（整段序列状态在主机 oracle 栈上流转）；引擎每步传入
/// 整段 `ids`，末位序列行物化成一维连续 vocab logits 交采样器。后端内核登记与设备档
/// 由上层画像装配后经 [`AssembledModel::new`] 注入；主机参考轨便利构造见
/// [`AssembledModel::host_reference`]。
pub struct AssembledModel {
    root: Box<dyn Layer>,
    runner: Dispatcher,
    ctx: Context,
}

impl AssembledModel {
    /// 显式注入调度器与上下文（后端内核登记 / 设备档由上层画像装配）。
    pub fn new(root: Box<dyn Layer>, runner: Dispatcher, ctx: Context) -> Self {
        Self { root, runner, ctx }
    }

    /// 主机 native 参考轨便利构造：登记随仓参考内核到 CPU，上下文为 native 设备。
    pub fn host_reference(root: Box<dyn Layer>) -> Self {
        let mut runner = Dispatcher::new();
        register_reference(&mut runner, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        Self { root, runner, ctx }
    }

    /// 把整段 token id 编码为 I32 索引视图（嵌入查表读取口径，小端）。
    fn ids_view(ids: &[u32], device: &DeviceId) -> Result<TensorView> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, device.clone());
        TensorView::contiguous(storage, Shape::new(&[ids.len()]))
    }

    /// 从整树前向输出取末位序列行，物化为一维连续 vocab logits。
    fn last_row_logits(outs: Vec<TensorView>, vocab: usize) -> Result<TensorView> {
        let logits = first_view(outs, "assembled model forward")?;
        let rows = match logits.rank() {
            1 => {
                let flat = logits.to_contiguous()?;
                check_vocab(flat.numel_checked()?, vocab)?;
                return Ok(flat);
            }
            2 => logits.shape().dims()[0],
            rank => {
                return Err(FrameError::InvalidState(format!(
                    "assembled model: logits rank {} unsupported",
                    rank
                )))
            }
        };
        if rows == 0 {
            return Err(FrameError::InvalidState(
                "assembled model: empty logits sequence".into(),
            ));
        }
        let last = logits.slice(0, rows - 1, rows)?;
        let flat = last.to_contiguous()?;
        check_vocab(flat.numel_checked()?, vocab)?;
        flat.view(Shape::new(&[vocab]))
    }
}

fn check_vocab(elements: usize, vocab: usize) -> Result<()> {
    if elements != vocab {
        return Err(FrameError::shape_mismatch(&[elements], &[vocab]));
    }
    Ok(())
}

impl Model for AssembledModel {
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView> {
        if ids.is_empty() {
            return Err(FrameError::InvalidState(
                "assembled model: empty ids".into(),
            ));
        }
        let ids_view = Self::ids_view(ids, &self.ctx.device())?;
        let outs = self.root.forward(&self.ctx, &self.runner, &[ids_view])?;
        Self::last_row_logits(outs, vocab_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::nn::{Embedding, Linear, Sequential};
    use crate::prof::parameter::Parameter;

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        let storage = Storage::from_host_f32(elems.to_vec(), DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    crate::rstest!(assembled_model_forward_returns_last_row_vocab_logits, [] {
        // 最小序列树：embedding [V,D] → unembed linear [D,V]；两段 ids 整段前向，
        // 出口取末位序列行，物化为一维连续 vocab logits。数值不参与对账，只校验接缝形状。
        const V: usize = 4;
        const D: usize = 3;
        let embed = Embedding::new(
            "embed",
            Parameter::frozen("emb_w", f32_view(&[V, D], &[1.0; V * D])),
        )
        .expect("embed constructs");
        let unembed = Linear::new(
            "unembed",
            Parameter::frozen("lin_w", f32_view(&[D, V], &[0.0; D * V])),
            None,
        )
        .expect("unembed constructs");
        let mut root = Sequential::new("root");
        root.push(Box::new(embed));
        root.push(Box::new(unembed));

        let model = AssembledModel::host_reference(Box::new(root));
        let logits = model.forward(&[0, 2], V).expect("assembled forward");
        assert_eq!(logits.rank(), 1);
        assert_eq!(logits.numel_checked().expect("numel"), V);
        assert_eq!(logits.dtype(), DType::F32);
        assert!(logits.is_contiguous());
    });
}
