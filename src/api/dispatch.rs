//! 选核 / 执行族端口：按算子族 / 名解析候选，选中后立即派发前向；注册表为两者组合别名。

use crate::api::contract::{Inputs, Outputs, Port, Result};
use crate::api::operator::{ExecutionContext, Kernel};
use crate::device::DeviceId;
use crate::dtype::DType;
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
