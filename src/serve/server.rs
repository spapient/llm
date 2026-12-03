//! TCP 传输层：`std::net` 自描述长度前缀帧收发，单连接回路对接服务端口。
//!
//! 外层帧布局：`payload_len(u64, 小端) · payload`；载荷编解码见 [`crate::serve::protocol`]。
//! 阻塞 accept 循环、线程池、超时与鉴权属 P2 并发适配点，本轮只提供 bind 与单连接处理原语。

use crate::serve::config::ServeConfig;
use crate::serve::protocol::{GenerateRequest, StreamChunk};
use crate::serve::service::InferenceService;
use crate::std::error::{FrameError, Result};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> Result<()> {
    stream
        .read_exact(buf)
        .map_err(|e| FrameError::Internal(format!("serve stream: {e}")))
}

fn write_all(stream: &mut TcpStream, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| FrameError::Internal(format!("serve stream: {e}")))
}

fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 8];
    read_exact(stream, &mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    read_exact(stream, &mut payload)?;
    Ok(payload)
}

fn write_frame(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    write_all(stream, &(payload.len() as u64).to_le_bytes())?;
    write_all(stream, payload)
}

/// 推理服务 TCP 端：绑定监听地址，持有服务端口实例，按连接处理请求。
pub struct TcpServer<S: InferenceService> {
    config: ServeConfig,
    listener: TcpListener,
    service: S,
}

impl<S: InferenceService> TcpServer<S> {
    /// 按部署档绑定监听地址；绑定失败归 [`FrameError::Internal`]。
    pub fn bind(config: ServeConfig, service: S) -> Result<Self> {
        let listener = TcpListener::bind(config.bind_addr())
            .map_err(|e| FrameError::Internal(format!("serve bind: {e}")))?;
        Ok(Self {
            config,
            listener,
            service,
        })
    }

    /// 监听实际地址（端口为 0 时返回系统分配端口）。
    pub fn local_addr(&self) -> Result<std::net::SocketAddr> {
        self.listener
            .local_addr()
            .map_err(|e| FrameError::Internal(format!("serve addr: {e}")))
    }

    /// 处理一条已建连流：读请求帧 → 服务端口 → 按配置下发同步响应帧或逐片段帧。
    pub fn handle_stream(&mut self, stream: &mut TcpStream) -> Result<()> {
        let payload = read_frame(stream)?;
        let (mut req, consumed) = GenerateRequest::decode(&payload)?;
        if consumed != payload.len() {
            return Err(FrameError::Format(
                "serve request frame trailing bytes".into(),
            ));
        }
        // 服务端上限兜底：单请求生成长度不超过部署档 max_tokens，避免失控回路。
        req.sampling.max_new_tokens = req.sampling.max_new_tokens.min(self.config.max_tokens);

        if self.config.stream {
            let mut chunks: Vec<StreamChunk> = Vec::new();
            self.service.stream(&req, &mut |chunk| chunks.push(chunk))?;
            for chunk in &chunks {
                write_frame(stream, &chunk.encode())?;
            }
        } else {
            let resp = self.service.generate(&req)?;
            write_frame(stream, &resp.encode())?;
        }
        Ok(())
    }

    /// 接受下一条连接（阻塞）；accept 循环与并发派发留 P2 适配点。
    pub fn accept(&self) -> Result<TcpStream> {
        self.listener
            .accept()
            .map(|(stream, _)| stream)
            .map_err(|e| FrameError::Internal(format!("serve accept: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::engine::model::Model;
    use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use crate::engine::sampler::SamplingConfig;
    use crate::engine::tokenizer::TokenizerConfig;
    use crate::engine::Engine;
    use crate::serve::protocol::GenerateResponse;
    use crate::serve::service::EngineService;
    use crate::shape::Shape;
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    // TCP 回环测试串行化：并发 bind 回环端口在 macOS 偶发 EADDRINUSE。
    static NET_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    crate::rstest!(tcp_stream_reports_sync_response_over_frame, [] {
        let _guard = NET_LOCK.lock().unwrap();
        let engine = test_engine();
        let config = ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        };
        let mut server = TcpServer::bind(config, EngineService::new(engine))
            .expect("server");
        let (mut client, mut server_stream) = loopback_pair();

        let req = GenerateRequest {
            prompt: "the dog".into(),
            sampling: SamplingConfig {
                max_new_tokens: 2,
                ..Default::default()
            },
        };
        let payload = req.encode().expect("request");

        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_frame(&mut client, &payload)?;
            let resp_payload = read_frame(&mut client)?;
            let (resp, consumed) = GenerateResponse::decode(&resp_payload)?;
            assert_eq!(consumed, resp_payload.len());
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.tokens, vec![1, 1]);
        assert!(resp.finished);
    });

    crate::rstest!(tcp_stream_emits_one_frame_per_stream_chunk, [] {
        let _guard = NET_LOCK.lock().unwrap();
        let engine = test_engine();
        let config = ServeConfig {
            stream: true,
            port: 0,
            ..Default::default()
        };
        let mut server = TcpServer::bind(config, EngineService::new(engine))
            .expect("server");
        let (mut client, mut server_stream) = loopback_pair();

        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: SamplingConfig {
                max_new_tokens: 2,
                ..Default::default()
            },
        };
        let payload = req.encode().expect("request");

        let handle = std::thread::spawn(move || -> Result<Vec<StreamChunk>> {
            write_frame(&mut client, &payload)?;
            let mut chunks = Vec::new();
            for _ in 0..2 {
                let frame = read_frame(&mut client)?;
                let (chunk, consumed) = StreamChunk::decode(&frame)?;
                assert_eq!(consumed, frame.len());
                chunks.push(chunk);
            }
            Ok(chunks)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let chunks = handle.join().expect("join").expect("client");
        assert_eq!(chunks.len(), 2);
        assert!(chunks[1].finished);
    });

    crate::rstest!(server_clamps_request_to_config_max_tokens, [] {
        let _guard = NET_LOCK.lock().unwrap();
        let engine = test_engine();
        let config = ServeConfig {
            stream: false,
            max_tokens: 1,
            port: 0,
            ..Default::default()
        };
        let mut server = TcpServer::bind(config, EngineService::new(engine))
            .expect("server");
        let (mut client, mut server_stream) = loopback_pair();

        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: SamplingConfig {
                max_new_tokens: 3,
                ..Default::default()
            },
        };
        let payload = req.encode().expect("request");

        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_frame(&mut client, &payload)?;
            let resp_payload = read_frame(&mut client)?;
            let (resp, _) = GenerateResponse::decode(&resp_payload)?;
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert!(resp.tokens.len() <= 1, "服务端 max_tokens 钳制生效");
    });

    crate::rstest!(tcp_rejects_request_frame_with_trailing_bytes, [] {
        let _guard = NET_LOCK.lock().unwrap();
        let engine = test_engine();
        let config = ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        };
        let mut server = TcpServer::bind(config, EngineService::new(engine))
            .expect("server");
        let (mut client, mut server_stream) = loopback_pair();

        let req = GenerateRequest {
            prompt: "x".into(),
            sampling: Default::default(),
        };
        let mut payload = req.encode().expect("request");
        payload.push(0u8); // 尾随字节：帧长度与载荷消费不一致

        let handle = std::thread::spawn(move || {
            write_frame(&mut client, &payload).expect("write");
            // 服务端格式错误直接拒绝、不回写；对端不阻塞在读上，线程随写结束收尾。
        });
        let result = server.handle_stream(&mut server_stream);
        handle.join().expect("join");
        assert!(result.is_err(), "trailing bytes rejected");
    });
}
