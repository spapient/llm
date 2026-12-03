//! 推理服务端口与引擎适配：请求接入 → submit → 步进回路 → 同步聚合 / 流式回调。
//!
//! 端口只依赖 [`Engine`] 的 submit / step 步进回路，不接触调度器、KV 或模型内部；
//! 多请求并发排队、抢占与取消属调度侧后续适配点，本层按单请求回路闭环。

use crate::engine::Engine;
use crate::serve::protocol::{GenerateRequest, GenerateResponse, StreamChunk};
use crate::std::error::Result;

/// 推理服务端口：同步整段生成与逐 token 流式两通道。实现持有可变引擎状态，故只要求
/// [`Send`]；跨线程共享由上层经互斥锁串行化。
pub trait InferenceService: Send {
    /// 同步生成：聚合整段输出一次返回。
    fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse>;

    /// 流式生成：每产出一个 token 回调一次片段；结束片段携带 `finished` 标记。
    fn stream(
        &mut self,
        req: &GenerateRequest,
        on_chunk: &mut dyn FnMut(StreamChunk),
    ) -> Result<()>;
}

/// 引擎适配层：把 [`Engine`] 的 submit / step 步进回路包成 [`InferenceService`] 端口。
pub struct EngineService {
    engine: Engine,
}

impl EngineService {
    pub fn new(engine: Engine) -> Self {
        Self { engine }
    }
}

impl InferenceService for EngineService {
    fn stream(
        &mut self,
        req: &GenerateRequest,
        on_chunk: &mut dyn FnMut(StreamChunk),
    ) -> Result<()> {
        let id = self.engine.submit(&req.prompt, req.sampling.clone())?;
        // 硬上限兜底：引擎按 max_new_tokens 自回收，此处防异常状态下回路失控。
        let limit = req.sampling.max_new_tokens.max(1);
        let mut produced = 0usize;
        let mut steps = 0usize;

        loop {
            let outputs = self.engine.step()?;
            steps += 1;
            for out in outputs {
                if out.request_id != id {
                    continue;
                }
                produced += 1;
                let finished = out.finished;
                on_chunk(StreamChunk {
                    request_id: id,
                    token: out.token,
                    text: out.text,
                    finished,
                });
                if finished {
                    return Ok(());
                }
            }
            if produced >= limit || steps > limit + 1 {
                break;
            }
        }
        Ok(())
    }

    fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse> {
        let mut request_id = 0u64;
        let mut tokens = Vec::new();
        let mut text = String::new();
        let mut finished = false;

        self.stream(req, &mut |chunk: StreamChunk| {
            request_id = chunk.request_id;
            tokens.push(chunk.token);
            text.push_str(&chunk.text);
            finished = chunk.finished;
        })?;

        Ok(GenerateResponse {
            request_id,
            tokens,
            text,
            finished,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::engine::model::Model;
    use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use crate::engine::tokenizer::{Tokenizer, TokenizerConfig};
    use crate::shape::Shape;
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    /// 确定性桩模型：恒定抽指定 token，便于对账输出序列。
    struct FixedModel {
        pick: u32,
    }

    impl Model for FixedModel {
        fn forward(&self, _ids: &[u32], vocab: usize) -> Result<TensorView> {
            let mut logits = vec![-1.0f32; vocab];
            let pick = self.pick as usize % vocab;
            logits[pick] = 1.0;
            let storage = Storage::from_host_f32(logits, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[vocab]))
        }
    }

    fn test_engine() -> Engine {
        let tokenizer = TokenizerConfig {
            pieces: vec!["<unk>".into(), "the".into(), "dog".into(), "<eos>".into()],
            eos: Some(3),
            unk: Some(0),
        }
        .build()
        .expect("tokenizer");
        let kv = PagedKvManager::new(PagedKvConfig {
            block_size: 4,
            num_blocks: 8,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        });
        Engine::new(
            crate::profile::EngineConfig::default(),
            kv,
            Box::new(FixedModel { pick: 1 }),
            Box::new(tokenizer),
        )
    }

    crate::rstest!(service_generate_aggregates_streamed_tokens, [] {
        let engine = test_engine();
        let mut service = EngineService::new(engine);
        let req = GenerateRequest {
            prompt: "the dog".into(),
            sampling: crate::engine::sampler::SamplingConfig {
                max_new_tokens: 3,
                ..Default::default()
            },
        };
        let resp = service.generate(&req).expect("generate");
        assert_eq!(resp.tokens, vec![1, 1, 1]);
        assert_eq!(resp.text, "thethethe");
        assert!(resp.finished);
        assert!(resp.request_id > 0);
    });

    crate::rstest!(service_stream_emits_one_chunk_per_step, [] {
        let engine = test_engine();
        let mut service = EngineService::new(engine);
        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: crate::engine::sampler::SamplingConfig {
                max_new_tokens: 2,
                ..Default::default()
            },
        };
        let mut chunks = Vec::new();
        service
            .stream(&req, &mut |c| chunks.push(c))
            .expect("stream");
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|c| c.token == 1));
        assert!(chunks[1].finished);
    });

    crate::rstest!(service_propagates_tokenizer_encode_error, [] {
        struct FailTokenizer;
        impl Tokenizer for FailTokenizer {
            fn encode(&self, _text: &str) -> crate::std::error::Result<Vec<u32>> {
                Err(crate::std::error::FrameError::InvalidState("encode boom".into()))
            }
            fn decode(&self, _tokens: &[u32]) -> crate::std::error::Result<String> {
                Ok(String::new())
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn eos_token(&self) -> Option<u32> {
                None
            }
        }
        let kv = PagedKvManager::new(PagedKvConfig {
            block_size: 4,
            num_blocks: 8,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        });
        let engine = Engine::new(
            crate::profile::EngineConfig::default(),
            kv,
            Box::new(FixedModel { pick: 0 }),
            Box::new(FailTokenizer),
        );
        let mut service = EngineService::new(engine);
        let req = GenerateRequest {
            prompt: "x".into(),
            sampling: Default::default(),
        };
        assert!(service.generate(&req).is_err());
    });

    crate::rstest!(service_is_send, [] {
        fn assert_send<T: Send>() {}
        let engine = test_engine();
        let service = EngineService::new(engine);
        assert_send::<EngineService>();
        let _ = service;
    });
}
