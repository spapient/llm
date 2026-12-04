//! 应用检视处理器：按子命令渲染随仓档案。
//!
//! 本层只做取值与格式化，不做参数解析、档案装载与退出码编排；上下文装配与派发归
//! CLI 编排根（`lib.rs`）。检视命令只读随仓档案，不启设备句柄；真实推理 / 训练装配留 P2。

use llm::engine::Engine;
use llm::prof::operator::{AttrMap, AttrValue};
use llm::profile::{ProfileConfig, TensorSpec};
use llm::{FrameError, Result};
use std::collections::HashMap;

use super::transport::{EngineService, ServeConfig, TcpServer};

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

/// 列出算子档案登记的算子名、族、允许精度、必备能力标志与输入 / 输出签名、属性。
pub fn list_operators(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for op in &profile.operators.ops {
        let dtypes = join_strs(op.dtypes.iter().map(|dtype| dtype.as_str()));
        let requires = join_strs(op.requires.iter().map(|flag| flag.as_str()));
        let inputs = specs_csv(&op.inputs);
        let outputs = specs_csv(&op.outputs);
        let attrs = attrs_render(&op.attrs);
        println!(
            "{} [{}] dtypes={dtypes} requires={requires} inputs={inputs} outputs={outputs} attrs={attrs}",
            op.name,
            op.kind().as_str()
        );
    }
    Ok(())
}

/// 列出栈登记档案：编译门控 feature、平台约束、链接模式、从属栈与绑定依赖。
pub fn list_frameworks(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for entry in &profile.frameworks.frameworks {
        let feature = entry.feature.as_deref().unwrap_or("none");
        let platforms = join_strs(entry.platform.iter().map(|item| item.as_str()));
        let requires = join_strs(entry.requires.iter().map(|item| item.as_str()));
        let deps = entry
            .deps
            .iter()
            .map(|dep| format!("{}@{}", dep.crate_name, dep.version))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{} | feature={feature} status={} platforms={platforms} link={} requires={requires} deps={deps}",
            entry.name,
            entry.status.as_str(),
            entry.link.as_str()
        );
    }
    Ok(())
}

/// 列出驱动档案：绑定族、句柄类别、同步标记、库路径、探测 / 驱动原语与符号表。
pub fn list_drivers(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for entry in &profile.drivers.drivers {
        let libs = join_strs(entry.library.iter().map(|lib| lib.path.as_str()));
        let probe_sym = map_sorted(&entry.probe_symbols);
        let driver_sym = map_sorted(&entry.driver_symbols);
        println!(
            "{} | binding={} handle={} sync={} libs={libs} probe={} driver={} probe_sym={probe_sym} driver_sym={driver_sym}",
            entry.name,
            entry.binding.as_str(),
            entry.handle.as_str(),
            yes_no(entry.sync),
            entry.probe,
            entry.driver
        );
    }
    Ok(())
}

/// 列出固件档案：驱动 / 运行时版本、健康原语与能力实测是否在册。
pub fn list_firmwares(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for entry in &profile.firmwares.firmwares {
        let runtime = entry.runtime_version.as_deref().unwrap_or("n/a");
        println!(
            "{} | driver={} runtime={runtime} health={} capability={}",
            entry.name,
            entry.driver_version,
            entry.health,
            yes_no(entry.capability.is_some())
        );
    }
    Ok(())
}

/// 列出内核档案：算子族、策略档位、后端、回退标记、允许精度与厂商预置入口。
pub fn list_kernels(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    for entry in &profile.kernels.kernels {
        let dtypes = join_strs(entry.dtypes.iter().map(|dtype| dtype.as_str()));
        let preset = kernel_preset(entry);
        println!(
            "{} | kind={} strategy={} backend={} fallback={} dtypes={dtypes} preset={preset}",
            entry.name,
            entry.kind.as_str(),
            entry.strategy.as_str(),
            entry.backend,
            yes_no(entry.fallback)
        );
    }
    Ok(())
}

/// 打印帧校验策略与块级并行编解码预算。
pub fn list_compress(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    let frame = profile.compress.frame();
    let parallel = profile.compress.parallel();
    println!("frame: checksum={}", yes_no(frame.checksum()));
    println!(
        "parallel: enabled={} block={} min={} workers={}",
        yes_no(parallel.enabled()),
        parallel.block_size(),
        parallel.min_parallel(),
        workers(parallel.max_workers())
    );
    Ok(())
}

/// 启动推理服务：画像装载后经 L2 门面装配引擎，绑定端口进入 accept 循环。
/// 后端内核 / 设备档由画像装配注入；服务适配与端口绑定属本层传输件，引擎装配不进 L3。
pub fn serve(ctx: &Ctx) -> Result<()> {
    let profile = ctx.profile()?;
    let config = ServeConfig::load_shipped()?;
    let connections = match config.max_connections {
        0 => "unlimited".to_owned(),
        limit => limit.to_string(),
    };
    println!(
        "serve: bind {} stream={} max_tokens={} connections={connections}",
        config.bind_addr(),
        yes_no(config.stream),
        config.max_tokens
    );
    let engine = Engine::assemble_engine(profile)?;
    let server = TcpServer::bind(config, EngineService::new(engine))?;
    server.serve()
}

/// 字符串条目渲染为逗号分隔串；空清单落空串，供设备 / 精度 / 指令集集合并列复用。
fn join_strs<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    items.into_iter().collect::<Vec<_>>().join(",")
}

/// 布尔标记渲染为 `yes` / `no`，检视输出统一口径。
fn yes_no(flag: bool) -> &'static str {
    if flag {
        "yes"
    } else {
        "no"
    }
}

/// 符号表按 key 升序渲染为 `key=value,…`，避免 HashMap 迭代序抖动。
fn map_sorted(map: &HashMap<String, String>) -> String {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    keys.iter()
        .map(|key| format!("{key}={}", map[*key]))
        .collect::<Vec<_>>()
        .join(",")
}

/// 内核厂商预置入口：固定字段顺序收集已登记的 `<字段>:<符号>`，空表落空串。
fn kernel_preset(entry: &llm::device::registry::KernelEntry) -> String {
    let preset: [(&str, Option<&str>); 6] = [
        ("mps", entry.mps.as_deref()),
        ("cublas", entry.cublas.as_deref()),
        ("musa", entry.musa.as_deref()),
        ("sycl", entry.sycl.as_deref()),
        ("opencl", entry.opencl.as_deref()),
        ("vulkan", entry.vulkan.as_deref()),
    ];
    preset
        .into_iter()
        .filter_map(|(field, value)| value.map(|value| format!("{field}:{value}")))
        .collect::<Vec<_>>()
        .join(",")
}

/// 算子签名清单渲染：每条规格为 `[dims,…]:<dtype|->:<layout|->`。
fn specs_csv(specs: &[TensorSpec]) -> String {
    specs.iter().map(tensor_spec).collect::<Vec<_>>().join(",")
}

fn tensor_spec(spec: &TensorSpec) -> String {
    let dims = format!(
        "[{}]",
        spec.dims
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    let dtype = spec.dtype.map(|dtype| dtype.as_str()).unwrap_or("-");
    let layout = spec.layout.map(|layout| layout.as_str()).unwrap_or("-");
    format!("{dims}:{dtype}:{layout}")
}

/// 属性表按 key 升序渲染为 `key=value,…`；空表落空串。
fn attrs_render(attrs: &AttrMap) -> String {
    let mut entries: Vec<(&String, &AttrValue)> = attrs.entries().collect();
    entries.sort_by_key(|(key, _)| *key);
    entries
        .iter()
        .map(|(key, value)| format!("{key}={}", attr_value(value)))
        .collect::<Vec<_>>()
        .join(",")
}

fn attr_value(value: &AttrValue) -> String {
    match value {
        AttrValue::I64(number) => number.to_string(),
        AttrValue::F32(number) => number.to_string(),
        AttrValue::Bool(flag) => yes_no(*flag).to_owned(),
        AttrValue::Str(text) => text.clone(),
        AttrValue::Shape(dims) => format!(
            "[{}]",
            dims.iter()
                .map(|dim| dim.to_string())
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

/// 并行工作位数：`0` 为自动，其余渲染数值。
fn workers(count: usize) -> String {
    if count == 0 {
        "auto".to_owned()
    } else {
        count.to_string()
    }
}
