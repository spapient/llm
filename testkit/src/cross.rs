//! 跨后端数值一致性矩阵：共享 f32 matmul 形状在各已编译后端栈上双跑厂商内核与主机 oracle。
//!
//! 分层口径：
//! - oracle 构造、双跑与逐元素比对复用 [`verify`](crate::verify) 的 `reference_dispatcher` /
//!   `dual_run` / `compare_outputs` / `all_matched`；本模块只做「按栈遍历 + 行状态归类 +
//!   聚合裁决」装配，不另写 oracle 或比对器。
//! - 选核键设备为 cpu（厂商桥缺失 / 未编译，回退参考档）记 `Skipped`，不计失配；命中厂商精确键
//!   才进入双跑对账。在位栈任一形状失配 → 整份报告 `Failed`。
//! - 形状清单来自 `verify.toml [cross.shapes]`；容差由比对器按 dtype 分级默认取档。f16 hgemm
//!   对拍仍由各栈驱动单测按精度容差覆盖，本矩阵 v1 只跑 f32 matmul。

use llm::context::Context;
use llm::dtype::DType;
use llm::identity::{DeviceId, Vendor};
use llm::pipeline::{assemble_dispatcher, backend_factories};
use llm::prof::operator::OpKind;
use llm::reference::CompareReport;
use llm::registry::Dispatcher;
use llm::shape::MemoryLayout;
use llm::std::error::{FrameError, Result};
use llm::tensor::TensorView;

use crate::unit::f32_view_on;
use crate::verify;

/// 单栈单形状对拍行状态。
#[derive(Clone, Debug)]
pub(crate) enum RowStatus {
    /// 命中厂商内核且与 oracle 容差内一致；附全局最大绝对 / 相对偏差。
    Matched { max_abs: f64, max_rel: f64 },
    /// 厂商桥缺失 / 未编译，选核回退主机参考档；不构成失配。
    Skipped { reason: String },
    /// 命中厂商内核但数值超出容差，或前向执行报错。
    Failed {
        reason: String,
        max_abs: f64,
        max_rel: f64,
    },
}

/// 单栈单形状对拍行。
#[derive(Clone, Debug)]
pub(crate) struct CrossRow {
    pub backend: String,
    pub shape: [usize; 3],
    pub status: RowStatus,
}

/// 跨后端聚合报告：行按「栈 × 形状」展开。
#[derive(Clone, Debug, Default)]
pub(crate) struct CrossReport {
    pub rows: Vec<CrossRow>,
}

impl CrossReport {
    /// 在位厂商行全部匹配；跳过行不计失败。
    pub fn passed(&self) -> bool {
        self.rows
            .iter()
            .all(|row| !matches!(row.status, RowStatus::Failed { .. }))
    }

    /// 命中厂商内核且匹配的行数。
    pub fn matched_count(&self) -> usize {
        self.rows
            .iter()
            .filter(|row| matches!(row.status, RowStatus::Matched { .. }))
            .count()
    }

    /// 桥缺失 / 回退参考档的跳过行数。
    pub fn skipped_count(&self) -> usize {
        self.rows
            .iter()
            .filter(|row| matches!(row.status, RowStatus::Skipped { .. }))
            .count()
    }

    /// 一行式汇总：栈 × 形状 → 状态（偏差或原因），供真机日志与门禁定位。
    pub fn summary(&self) -> String {
        let head = format!(
            "matched={} skipped={}",
            self.matched_count(),
            self.skipped_count()
        );
        let body = self
            .rows
            .iter()
            .map(|row| {
                let shape = format!("{}x{}x{}", row.shape[0], row.shape[1], row.shape[2]);
                let status = match &row.status {
                    RowStatus::Matched { max_abs, max_rel } => {
                        format!("matched abs={max_abs:.3e} rel={max_rel:.3e}")
                    }
                    RowStatus::Skipped { reason } => format!("skipped: {reason}"),
                    RowStatus::Failed {
                        reason,
                        max_abs,
                        max_rel,
                    } => format!("failed abs={max_abs:.3e} rel={max_rel:.3e}: {reason}"),
                };
                format!("{} [{shape}] {status}", row.backend)
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!("{head} | {body}")
    }
}

/// 共享矩阵形状（M×K×N）。
#[derive(Clone, Copy, Debug)]
struct ShapeCase {
    m: usize,
    k: usize,
    n: usize,
}

/// 从 `verify.toml [cross.shapes]` 装载矩阵形状清单。
fn load_shapes() -> std::result::Result<Vec<ShapeCase>, String> {
    let root = crate::gate::harness_table("verify")?;
    let table = crate::gate::table_at(&root, "cross").ok_or("verify: missing [cross]")?;
    let arr = table
        .get("shapes")
        .and_then(|v| v.as_array())
        .ok_or("cross: missing [[shapes]]")?;
    arr.iter()
        .map(|item| {
            let c = item.as_table().ok_or("cross shape must be a table")?;
            let dim = |key: &str| {
                c.get(key)
                    .and_then(|v| v.as_integer())
                    .map(|n| n as usize)
                    .ok_or_else(|| format!("cross shape.{key}"))
            };
            Ok(ShapeCase {
                m: dim("m")?,
                k: dim("k")?,
                n: dim("n")?,
            })
        })
        .collect()
}

/// 确定性 f32 输入：sin/cos 序列，避免零值掩盖相对偏差。
fn matmul_inputs(shape: ShapeCase) -> Result<(TensorView, TensorView)> {
    let a: Vec<f32> = (0..shape.m * shape.k)
        .map(|i| (i as f32 * 0.3).sin() * 0.8)
        .collect();
    let b: Vec<f32> = (0..shape.k * shape.n)
        .map(|i| (i as f32 * 0.5).cos() * 0.7)
        .collect();
    let av = f32_view_on(DeviceId::cpu(), &[shape.m, shape.k], &a)?;
    let bv = f32_view_on(DeviceId::cpu(), &[shape.k, shape.n], &b)?;
    Ok((av, bv))
}

/// 汇总一组张量报告的全局最大绝对 / 相对偏差。
fn aggregate(reports: &[CompareReport]) -> (f64, f64) {
    reports.iter().fold((0.0, 0.0), |(abs, rel), r| {
        (abs.max(r.max_abs), rel.max(r.max_rel))
    })
}

/// 跑单栈单形状：选核命中厂商精确键才双跑对账，否则记跳过；cpu 基线直接双跑自洽。
fn check_stack(
    ctx: &Context,
    dispatcher: &Dispatcher,
    oracle: &Dispatcher,
    device: &DeviceId,
    shape: ShapeCase,
) -> RowStatus {
    let (a, b) = match matmul_inputs(shape) {
        Ok(v) => v,
        Err(e) => {
            return RowStatus::Failed {
                reason: e.to_string(),
                max_abs: f64::NAN,
                max_rel: f64::NAN,
            };
        }
    };
    let inputs = [a, b];

    let candidate = match dispatcher.select(
        OpKind::Matmul,
        device.clone(),
        DType::F32,
        MemoryLayout::RowMajor,
        &inputs,
    ) {
        Ok(kernel) => kernel,
        Err(e) => {
            return RowStatus::Skipped {
                reason: format!("select: {e}"),
            }
        }
    };
    // 非 cpu 栈若选核键回落到 cpu 参考档，说明厂商桥缺失，记跳过而非失配。
    if !device.is_cpu() && candidate.key().device.is_cpu() {
        return RowStatus::Skipped {
            reason: "vendor bridge absent; reference fallback".into(),
        };
    }

    let oracle_kernel = match oracle.select(
        OpKind::Matmul,
        DeviceId::cpu(),
        DType::F32,
        MemoryLayout::RowMajor,
        &inputs,
    ) {
        Ok(kernel) => kernel,
        Err(e) => {
            return RowStatus::Failed {
                reason: format!("oracle select: {e}"),
                max_abs: f64::NAN,
                max_rel: f64::NAN,
            };
        }
    };

    match verify::dual_run(
        ctx,
        oracle_kernel.as_ref(),
        candidate.as_ref(),
        &inputs,
        None,
    ) {
        Ok(reports) => {
            let (max_abs, max_rel) = aggregate(&reports);
            if verify::all_matched(&reports) {
                RowStatus::Matched { max_abs, max_rel }
            } else {
                let reason = reports
                    .iter()
                    .find_map(|r| r.first.as_ref())
                    .map(|m| {
                        format!(
                            "first mismatch @{}: expected {:.6}, actual {:.6}",
                            m.index, m.expected, m.actual
                        )
                    })
                    .unwrap_or_else(|| "output diverges from oracle".into());
                RowStatus::Failed {
                    reason,
                    max_abs,
                    max_rel,
                }
            }
        }
        Err(e) => RowStatus::Failed {
            reason: e.to_string(),
            max_abs: f64::NAN,
            max_rel: f64::NAN,
        },
    }
}

/// 跑完整跨后端矩阵：主机参考档自洽基线 + 各已编译后端栈逐形状对账。
pub(crate) fn run_matrix(ctx: &Context, dispatcher: &Dispatcher) -> Result<CrossReport> {
    let shapes = load_shapes().map_err(FrameError::InvalidState)?;
    let oracle = verify::reference_dispatcher();
    let mut report = CrossReport::default();

    // 主机参考档自洽基线：同一 oracle 双跑，锁定矩阵比对通路在无 GPU 时成立。
    for &shape in shapes.iter() {
        let status = check_stack(ctx, &oracle, &oracle, &DeviceId::cpu(), shape);
        report.rows.push(CrossRow {
            backend: "cpu-reference".into(),
            shape: [shape.m, shape.k, shape.n],
            status,
        });
    }

    for (device, _factory) in backend_factories() {
        let backend = device.to_string();
        for &shape in shapes.iter() {
            let status = check_stack(ctx, dispatcher, &oracle, &device, shape);
            report.rows.push(CrossRow {
                backend: backend.clone(),
                shape: [shape.m, shape.k, shape.n],
                status,
            });
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(cross_backend_matrix_matches_oracle, [] {
        let profile = crate::unit::fixture_profile();
        let ctx = Context::from_profile(&profile);
        let dispatcher = assemble_dispatcher(&profile);
        let report = run_matrix(&ctx, &dispatcher).expect("cross matrix runs");
        assert!(report.passed(), "cross matrix: {}", report.summary());
    });

    rstest!(report_adjudicates_failure_but_skips_pass, [] {
        let mut report = CrossReport::default();
        // 桥缺失跳过行不拖累整份报告通过。
        report.rows.push(CrossRow {
            backend: "gpu:nvidia:0".into(),
            shape: [2, 3, 2],
            status: RowStatus::Skipped {
                reason: "bridge absent".into(),
            },
        });
        assert!(report.passed());
        assert_eq!(report.skipped_count(), 1);
        assert_eq!(report.matched_count(), 0);

        // 在位厂商行失配 → 整份报告判不通过。
        report.rows.push(CrossRow {
            backend: "gpu:nvidia:0".into(),
            shape: [16, 16, 16],
            status: RowStatus::Failed {
                reason: "diverges from oracle".into(),
                max_abs: 0.5,
                max_rel: 0.1,
            },
        });
        assert!(!report.passed());
    });

    rstest!(unregistered_gpu_stack_falls_back_to_skipped, [] {
        let profile = crate::unit::fixture_profile();
        let ctx = Context::from_profile(&profile);
        let dispatcher = verify::reference_dispatcher();
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let shape = ShapeCase { m: 2, k: 3, n: 2 };
        let status = check_stack(&ctx, &dispatcher, &dispatcher, &gpu, shape);
        assert!(matches!(status, RowStatus::Skipped { .. }));
    });
}
