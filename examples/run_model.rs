//! 真实模型装配 + 短序列前向探针：不做数值对拍，只验证整树装配对账与前向接缝贯通。
//!
//! 用法：`cargo run --example run_model -- <模型目录>`（目录含 `config.json` 与
//! `pytorch_model.bin`）。路径经 argv 传入，不硬编码本机样本；tokenizer 真实 BPE
//! 未接，ids 由探针手工给定（短序列），仅跑模型前向出口。

use llm::engine::model::{AssembledModel, Model};
use llm::format::read_file;
use llm::nn::{assemble, builtin_registry, stack_spec, MambaArch};
use llm::std::json::parse;
use std::path::Path;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: run_model <model_dir>");
    let config_path = Path::new(&dir).join("config.json");
    let bin_path = Path::new(&dir).join("pytorch_model.bin");

    let config_text = match std::fs::read_to_string(&config_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("config read failed: {e}");
            std::process::exit(1);
        }
    };
    let config_json = match parse(&config_text) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("config parse failed: {e:?}");
            std::process::exit(1);
        }
    };
    let arch = match MambaArch::from_json(&config_json) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("arch parse failed: {e:?}");
            std::process::exit(1);
        }
    };
    println!(
        "arch: d_model={} d_state={} heads={} rank={} headdim={} vocab={} layers={} \
         intermediate={} expand={} d_inner={} rope_angles={}",
        arch.d_model,
        arch.d_state,
        arch.heads,
        arch.rank,
        arch.headdim,
        arch.vocab,
        arch.layers,
        arch.intermediate,
        arch.expand,
        arch.d_inner(),
        arch.rope_angles()
    );
    eprintln!("[probe] loading checkpoint…");

    let bag = match read_file(&bin_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("read_file failed: {e:?}");
            std::process::exit(1);
        }
    };
    println!("bag entries={}", bag.entry_count());
    eprintln!("[probe] assembling tree…");

    let spec = stack_spec(&arch);
    let registry = builtin_registry();
    let root = match assemble(&registry, &spec, &bag) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("assemble failed: {e:?}");
            std::process::exit(2);
        }
    };
    println!("assemble ok");
    eprintln!("[probe] running forward (single token, host reference oracle)…");

    let model = AssembledModel::host_reference(root);
    let ids = vec![1u32];
    let logits = match model.forward(&ids, arch.vocab) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("forward failed: {e:?}");
            std::process::exit(3);
        }
    };
    println!(
        "logits dims={:?} dtype={:?} numel={} contiguous={}",
        logits.shape().dims(),
        logits.dtype(),
        logits.numel_checked().unwrap_or(0),
        logits.is_contiguous()
    );

    // 有限性统计：参考轨 f32 连续视图，按小端直读；NaN / Inf 计数与首项取值仅作贯通
    // 健康检查，不构成与上游的数值对拍（P1）。
    let bytes = logits
        .storage()
        .host_bytes()
        .expect("host reference storage readable");
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let nan = values.iter().filter(|v| v.is_nan()).count();
    let inf = values.iter().filter(|v| v.is_infinite()).count();
    let finite = values.len() - nan - inf;
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!(
        "logits finite={finite} nan={nan} inf={inf} max={top:.4} sample={:?}",
        &values[..3.min(values.len())]
    );
}
