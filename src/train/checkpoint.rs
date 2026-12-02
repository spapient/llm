//! 训练检查点：参数张量 + 优化器状态 + 元数据的保存 / 恢复。
//!
//! 落盘走 `format::WeightCodec`（自有权重格式或 safetensors 兼容导出），
//! 本结构只描述快照内容；`CheckpointIo` 是编解码适配点。

use super::optimizer::OptimizerSnapshot;
use crate::std::error::Result;
use crate::tensor::TensorView;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub step: u64,
    pub params: HashMap<String, TensorView>,
    pub optimizer: Option<OptimizerSnapshot>,
    pub metadata: HashMap<String, String>,
}

impl Checkpoint {
    pub fn new(step: u64) -> Self {
        Self {
            step,
            ..Default::default()
        }
    }

    pub fn insert_param(&mut self, name: impl Into<String>, tensor: TensorView) {
        self.params.insert(name.into(), tensor);
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }
}

/// 检查点读写契约：具体文件格式由实现选择（原生 L2MF / safetensors / gguf）。
///
/// 读写均以 provider 实例为接收者，保持对象安全与分派口径一致。
pub trait CheckpointIo: Send + Sync {
    fn save(&self, checkpoint: &Checkpoint, path: &str) -> Result<()>;

    fn load(&self, path: &str) -> Result<Checkpoint>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{read_as, write, FormatKind};
    use crate::std::error::FrameError;
    use crate::test::{fixture_f32, read_f32};
    use crate::train::optimizer::{AdamWState, OptimizerParamState};
    use crate::weight::{WeightBag, WeightEntry};
    use std::sync::Mutex;

    crate::rstest!(checkpoint_fields_roundtrip_in_memory, [] {
        let mut ckpt = Checkpoint::new(7);
        ckpt.insert_param("w", fixture_f32(&[2], &[1.0, 2.0]));
        ckpt.set_metadata("arch", "llm2");

        assert_eq!(ckpt.step, 7);
        assert!(ckpt.params.contains_key("w"));
        assert_eq!(ckpt.metadata.get("arch"), Some(&"llm2".to_string()));
        assert!(ckpt.optimizer.is_none());
    });

    /// 内存检查点帧：参数包 + 优化器状态包各占一段长度前缀字节；键约定挂在条目名 / 元数据上。
    struct MemoryCheckpoint {
        store: Mutex<HashMap<String, Vec<u8>>>,
    }

    impl MemoryCheckpoint {
        fn new() -> Self {
            Self {
                store: Mutex::new(HashMap::new()),
            }
        }

        fn state_bag(snapshot: &OptimizerSnapshot) -> Result<WeightBag> {
            let mut bag = WeightBag::new(FormatKind::L2m);
            for (name, state) in &snapshot.params {
                match state {
                    OptimizerParamState::AdamW(adam) => {
                        bag.set_metadata(format!("{name}.kind"), "AdamW");
                        bag.set_metadata(format!("{name}.step"), adam.step.to_string());
                        if let Some(m) = &adam.m {
                            bag.insert(format!("{name}.m"), WeightEntry::new(m.clone()))?;
                        }
                        if let Some(v) = &adam.v {
                            bag.insert(format!("{name}.v"), WeightEntry::new(v.clone()))?;
                        }
                    }
                    OptimizerParamState::Sgd { velocity } => {
                        bag.set_metadata(format!("{name}.kind"), "SGD");
                        if let Some(velocity) = velocity {
                            bag.insert(
                                format!("{name}.velocity"),
                                WeightEntry::new(velocity.clone()),
                            )?;
                        }
                    }
                }
            }
            Ok(bag)
        }

        fn restore_snapshot(bag: &WeightBag) -> OptimizerSnapshot {
            let mut params: HashMap<String, OptimizerParamState> = HashMap::new();
            for (entry_name, _) in bag.entries() {
                let Some((name, suffix)) = entry_name.rsplit_once('.') else {
                    continue;
                };
                let kind = bag.metadata(&format!("{name}.kind")).unwrap_or("AdamW");
                match (kind, suffix) {
                    ("AdamW", "m") | ("AdamW", "v") => {
                        let state = params.entry(name.to_string()).or_insert_with(|| {
                            OptimizerParamState::AdamW(Box::new(AdamWState {
                                m: None,
                                v: None,
                                vmax: None,
                                step: 0,
                            }))
                        });
                        let OptimizerParamState::AdamW(adam) = state else {
                            continue;
                        };
                        let view = bag.get(entry_name).expect("state entry").tensor.clone();
                        match suffix {
                            "m" => adam.m = Some(view),
                            "v" => adam.v = Some(view),
                            _ => {}
                        }
                    }
                    ("SGD", "velocity") => {
                        let view = bag.get(entry_name).expect("state entry").tensor.clone();
                        params.insert(
                            name.to_string(),
                            OptimizerParamState::Sgd {
                                velocity: Some(view),
                            },
                        );
                    }
                    _ => {}
                }
            }
            for (name, state) in params.iter_mut() {
                if let OptimizerParamState::AdamW(adam) = state {
                    if let Some(step) = bag.metadata(&format!("{name}.step")) {
                        adam.step = step.parse().unwrap_or(0);
                    }
                }
            }
            OptimizerSnapshot {
                kind: "AdamW".to_string(),
                params,
            }
        }
    }

    impl CheckpointIo for MemoryCheckpoint {
        fn save(&self, checkpoint: &Checkpoint, path: &str) -> Result<()> {
            let mut params = WeightBag::new(FormatKind::L2m);
            for (name, view) in &checkpoint.params {
                params.insert(name.clone(), WeightEntry::new(view.clone()))?;
            }
            for (key, value) in &checkpoint.metadata {
                params.set_metadata(key, value);
            }

            let opt_bag = checkpoint
                .optimizer
                .as_ref()
                .map(Self::state_bag)
                .transpose()?;
            let mut opt_bytes = Vec::new();
            if let Some(opt) = &opt_bag {
                write(FormatKind::L2m, opt, &mut opt_bytes)?;
            }
            let mut params_bytes = Vec::new();
            write(FormatKind::L2m, &params, &mut params_bytes)?;

            let mut frame = Vec::new();
            frame.extend_from_slice(&checkpoint.step.to_le_bytes());
            frame.extend_from_slice(&(params_bytes.len() as u64).to_le_bytes());
            frame.extend_from_slice(&params_bytes);
            frame.extend_from_slice(&(opt_bytes.len() as u64).to_le_bytes());
            frame.extend_from_slice(&opt_bytes);

            self.store
                .lock()
                .map_err(|_| FrameError::InvalidState("checkpoint lock poisoned".into()))?
                .insert(path.to_string(), frame);
            Ok(())
        }

        fn load(&self, path: &str) -> Result<Checkpoint> {
            let frame = self
                .store
                .lock()
                .map_err(|_| FrameError::InvalidState("checkpoint lock poisoned".into()))?
                .get(path)
                .cloned()
                .ok_or_else(|| FrameError::InvalidState("checkpoint missing".into()))?;

            let mut cur = frame.as_slice();
            let step = read_u64(&mut cur)?;
            let params_len = read_u64(&mut cur)? as usize;
            let params = read_as(FormatKind::L2m, &cur[..params_len])?;
            cur = &cur[params_len..];
            let opt_len = read_u64(&mut cur)? as usize;
            let optimizer = (opt_len > 0)
                .then(|| read_as(FormatKind::L2m, &cur[..opt_len]))
                .transpose()?
                .map(|bag| Self::restore_snapshot(&bag));

            let mut checkpoint = Checkpoint::new(step);
            for (name, entry) in params.entries() {
                checkpoint.insert_param(name, entry.tensor.clone());
            }
            for (key, value) in params.metadata_map() {
                checkpoint.set_metadata(key, value);
            }
            checkpoint.optimizer = optimizer;
            Ok(checkpoint)
        }
    }

    fn read_u64(cur: &mut &[u8]) -> Result<u64> {
        let (head, rest) = cur
            .split_first_chunk::<8>()
            .ok_or_else(|| FrameError::Format("checkpoint frame truncated".into()))?;
        *cur = rest;
        Ok(u64::from_le_bytes(*head))
    }

    crate::rstest!(checkpoint_roundtrips_params_metadata_optimizer, [] {
        let io = MemoryCheckpoint::new();
        let mut ckpt = Checkpoint::new(7);
        ckpt.insert_param("w", fixture_f32(&[2], &[1.0, 2.0]));
        ckpt.insert_param("bias", fixture_f32(&[2], &[0.1, -0.1]));
        ckpt.set_metadata("arch", "llm2");
        let snap = OptimizerSnapshot {
            kind: "AdamW".into(),
            params: HashMap::from([(
                "w".into(),
                OptimizerParamState::AdamW(Box::new(AdamWState {
                    m: Some(fixture_f32(&[2], &[0.1, 0.2])),
                    v: Some(fixture_f32(&[2], &[0.01, 0.02])),
                    vmax: None,
                    step: 3,
                })),
            )]),
        };
        ckpt.optimizer = Some(snap);

        io.save(&ckpt, "step-7.ckpt").expect("save checkpoint");
        let back = io.load("step-7.ckpt").expect("load checkpoint");

        assert_eq!(back.step, 7);
        assert_eq!(back.metadata.get("arch"), Some(&"llm2".to_string()));
        assert_eq!(read_f32(back.params.get("w").expect("param")), vec![1.0, 2.0]);
        assert_eq!(
            read_f32(back.params.get("bias").expect("param")),
            vec![0.1, -0.1]
        );

        let snap = back.optimizer.expect("optimizer snapshot");
        let OptimizerParamState::AdamW(state) = &snap.params["w"] else {
            panic!("expected AdamW state");
        };
        assert_eq!(state.step, 3);
        assert_eq!(read_f32(state.m.as_ref().expect("m")), vec![0.1, 0.2]);
        assert_eq!(read_f32(state.v.as_ref().expect("v")), vec![0.01, 0.02]);
    });
}
