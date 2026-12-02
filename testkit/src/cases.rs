//! 基准边界契约：bench / iai 两个 harness 共用的待测操作面与工作量口径。
//!
//! 本层只定义抽象契约，不承载具体夹具；harness 经泛型 `B: Boundary` 装配报告，
//! 不为每个夹具各写一套实现。夹具一律落在主机 CPU 参考路径，不触设备侧句柄。

/// 基准边界契约：待测操作 + 标签 + 归属区域 + 每轮工作量，与具体 harness（wall-clock / 确定性）解耦。
pub trait Boundary {
    /// 用例标签（报告行 / 归档记录定位用）。
    const LABEL: &'static str;

    /// 归属子系统区域（`shape` / `archive` / `dispatch` / `weight` / `kv` / `format`）。
    const AREA: &'static str;

    /// 跑一轮待测操作；可变接收者容纳有状态用例（如 KV 块分配 / 释放循环）。
    fn step(&mut self, iter: u64);

    /// 每轮搬运字节数；0 表示只报延迟，不推算吞吐。
    fn bytes_per_iter(&self) -> usize {
        0
    }

    /// 每轮完成的操作数（MAC/元素/次）；0 表示该边界不登记 ops 口径，不推算 ops/s。
    fn ops_per_iter(&self) -> u64 {
        0
    }
}

/// 对象安全的待测操作面：档案驱动入口按名取执行体后以 `dyn BoundaryOp` 持有。
///
/// [`Boundary`] 带关联常量（标签 / 区域）故非对象安全；本 trait 只暴露逐轮操作与
/// 工作量口径，由 blanket impl 自动覆盖全部 `Boundary` 实现，夹具无需二次实现。
pub trait BoundaryOp {
    /// 跑一轮待测操作。
    fn step(&mut self, iter: u64);
    /// 每轮搬运字节数。
    fn bytes_per_iter(&self) -> usize;
    /// 每轮完成的操作数。
    fn ops_per_iter(&self) -> u64;
}

impl<T: Boundary> BoundaryOp for T {
    fn step(&mut self, iter: u64) {
        Boundary::step(self, iter);
    }

    fn bytes_per_iter(&self) -> usize {
        Boundary::bytes_per_iter(self)
    }

    fn ops_per_iter(&self) -> u64 {
        Boundary::ops_per_iter(self)
    }
}
