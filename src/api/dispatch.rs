//! 选核 / 执行族端口：按算子族 / 名解析候选，选中后立即派发前向；注册表为两者组合别名。

use crate::api::contract::{Inputs, Outputs, Port, Result, TensorView};
use crate::api::operator::{ExecutionContext, Kernel};
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::OpKind;
use crate::profile::OperatorConfig;
use crate::shape::MemoryLayout;
use std::sync::Arc;

/// 内核选择端口：只查询候选与配置，不触发 forward。
pub trait KernelSelector: Port {
    /// 按算子族选核：精确键候选按策略链 / 代价排序，未命中退回族回退实现。
    fn select(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: Inputs,
    ) -> Result<Arc<dyn Kernel>>;

    /// 按算子名选核：应用配置偏好与资格谓词，沿回退链逐级降级。
    fn select_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: Inputs,
    ) -> Result<Arc<dyn Kernel>>;

    /// 读取算子配置（签名 / 偏好 / 容差 / 回退链）；未登记返回 `None`。
    fn config(&self, name: &str) -> Option<&OperatorConfig>;
}

/// 内核执行端口：选核后立即 redispatch forward，候选依次顺延，首个成功即返回。
pub trait KernelRunner: Port {
    /// 便捷执行：按算子族选核后立即 forward。
    fn run(
        &self,
        kind: OpKind,
        ctx: &dyn ExecutionContext,
        inputs: Inputs,
        layout: MemoryLayout,
    ) -> Result<Outputs>;

    /// 便捷执行：按算子名选核后立即 forward；同算子无合格候选时走兜底选核。
    fn run_named(
        &self,
        name: &str,
        ctx: &dyn ExecutionContext,
        inputs: Inputs,
        layout: MemoryLayout,
    ) -> Result<Outputs>;
}

/// 内核注册表端口：选择族 + 执行族组合；上层面向本别名。
pub trait KernelRegistry: KernelSelector + KernelRunner {}

impl<T: KernelSelector + KernelRunner> KernelRegistry for T {}

/// 经注册表跑单输出算子（行主序）并取首输出；标签进错误信息便于定位。
///
/// nn 层与优化器共用这一“选核 → 前向 → 取首视图”序列，避免两侧各写一遍
/// `registry.run` + [`tensor::first_view`](crate::tensor::first_view)。
pub fn run_one<R: KernelRunner + ?Sized>(
    ctx: &dyn ExecutionContext,
    registry: &R,
    op: OpKind,
    inputs: &[TensorView],
    label: &str,
) -> Result<TensorView> {
    let outs = registry.run(op, ctx, inputs, MemoryLayout::RowMajor)?;
    crate::tensor::first_view(outs, label)
}

#[cfg(test)]
mod tests {
    use crate::prof::operator::OpKind;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry};

    crate::rstest!(run_one_dispatches_first_output, [] {
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let input = fixture_f32(&[2], &[0.0, 1.0]);
        let out = super::run_one(&ctx, &registry, OpKind::Silu, &[input], "silu")
            .expect("run_one dispatches");
        assert_eq!(out.shape().dims(), &[2]);
    });
}
