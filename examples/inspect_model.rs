//! 临时真实模型装载探针：inspect 扫索引出条目清单 / 精度 / 形状 / 字节，不物化权重。
//! 用法：`cargo run --example inspect_model -- <model.bin 路径>`
use llm::format::inspect_lazy_file;
use std::env;

fn main() {
    let path = env::args()
        .nth(1)
        .expect("usage: inspect_model <model.bin>");
    match inspect_lazy_file(std::path::Path::new(&path)) {
        Ok(file) => {
            let entries = file.entries.len();
            let numel: usize = file.entries.iter().map(|e| e.numel).sum();
            let bytes: usize = file.entries.iter().map(|e| e.bytes).sum();
            println!(
                "format={:?} entries={entries} numel={numel} bytes={bytes}",
                file.format
            );
            for e in &file.entries {
                println!("{}|{:?}|{:?}|{}", e.name, e.dtype, e.shape, e.bytes);
            }

            // 全量物化装载：定位存储成员、装配视图、区间校验。
            match llm::format::read_file(std::path::Path::new(&path)) {
                Ok(bag) => {
                    println!("read_file ok entries={}", bag.entry_count());
                    let checks = [
                        "model.embedding.weight",
                        "model.layer.0.norm1.weight",
                        "model.layer.0.norm2.weight",
                        "model.layer.0.block.in_proj.weight",
                        "model.layer.0.block.out_proj.weight",
                        "model.layer.0.block.mixer.dt_bias",
                        "model.layer.0.block.mixer.B_norm.weight",
                        "model.layer.0.mlp.up.weight",
                        "model.layer.0.mlp.gate.weight",
                        "model.layer.0.mlp.down.weight",
                        "model.final_norm.weight",
                        "model.unembed.weight",
                    ];
                    for key in checks {
                        match bag.get(key) {
                            Some(entry) => println!(
                                "OK {key}|{:?}|{:?}",
                                entry.tensor.dtype(),
                                entry.tensor.shape().dims()
                            ),
                            None => println!("MISSING {key}"),
                        }
                    }
                }
                Err(err) => eprintln!("read_file failed: {err:?}"),
            }
        }
        Err(err) => {
            eprintln!("inspect failed: {err:?}");
            std::process::exit(1);
        }
    }
}
