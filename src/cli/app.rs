//! 应用检视处理器：按子命令渲染随仓档案。
//!
//! 本层只做取值与格式化，不做参数解析、档案装载与退出码编排；上下文装配与派发归
//! CLI 编排根（`lib.rs`）。检视命令只读随仓档案，不启设备句柄；真实推理 / 训练装配留 P2。

use llm::profile::ProfileConfig;
use llm::{FrameError, Result};

/// 处理器上下文：入口按命令需要装载画像后下发；处理器经 [`Ctx::profile`] 取只读引用。
pub struct Ctx<'a> {
    /// 已装载画像；声明需要画像的命令才会填 `Some`。
    pub profile: Option<&'a ProfileConfig>,
}

impl<'a> Ctx<'a> {
    /// 取已装载画像；命令声明需要画像而上下文未装载时回报内部错误（不变量失守）。
    pub fn profile(&self) -> Result<&'a ProfileConfig> {
        self.profile
            .ok_or_else(|| FrameError::InvalidState("profile archive not loaded".into()))
    }
}

/// 处理器签名：统一收 [`Ctx`]；返回执行结果，边界写屏在处理器内完成。
pub type Action = fn(&Ctx) -> Result<()>;

/// 版本 / schema 检视：不依赖档案装载。
pub fn version(_ctx: &Ctx) -> Result<()> {
    println!("llm {}", env!("CARGO_PKG_VERSION"));
    println!("schema {}", llm::meta::SCHEMA_VERSION);
    Ok(())
}

/// 列出档案登记的设备画像：身份键 + 栈清单 + 精度 / 指令集集合。
pub fn list_devices(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for entry in &profile.archive.devices {
        let frameworks = entry.framework_order().join(",");
        let dtypes = join_strs(entry.dtypes.iter().map(|dtype| dtype.as_str()));
        let isas = join_strs(entry.isas.iter().map(|isa| isa.as_str()));
        println!(
            "{}:{}:{} | frameworks={frameworks} dtypes={dtypes} isas={isas}",
            entry.kind, entry.vendor, entry.model
        );
    }
    Ok(())
}

/// 打印活动设备与精度 / 量化 / 并行 / 引擎预算画像。
pub fn list_profile(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    let device = &profile.device;
    println!("active: {} [{}]", device.device, device.framework.as_str());

    let precision = &profile.precision;
    println!(
        "precision: compute={} storage={} kv_cache={}",
        precision.compute, precision.storage, precision.kv_cache
    );

    let quant = &profile.quant;
    println!(
        "quant: scheme={} group_size={}",
        quant.scheme.as_str(),
        quant.group_size
    );

    let parallel = &profile.parallel;
    println!(
        "parallel: data={}/{} tensor={}/{} pipeline={}/{}",
        parallel.data_rank,
        parallel.data_world,
        parallel.tensor_rank,
        parallel.tensor_world,
        parallel.pipeline_stage,
        parallel.pipeline_world
    );

    let engine = &profile.engine;
    let memory = engine
        .memory_bytes
        .map(|bytes| bytes.to_string())
        .unwrap_or_else(|| "auto".to_owned());
    println!(
        "engine: batch={} seq={} block={} util={} budget={} memory={memory}",
        engine.max_batch_size,
        engine.max_seq_len,
        engine.block_size,
        engine.gpu_memory_utilization,
        engine.token_budget,
    );
    Ok(())
}

/// 列出算子档案登记的算子名与族。
pub fn list_operators(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for op in &profile.operators.ops {
        println!("{} [{}]", op.name, op.kind().as_str());
    }
    Ok(())
}

/// 字符串条目渲染为逗号分隔串；空清单落空串，供设备 / 精度 / 指令集集合并列复用。
fn join_strs<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    items.into_iter().collect::<Vec<_>>().join(",")
}
