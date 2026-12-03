//! 推理服务协议：请求 / 响应 / 流片段 DTO 与自描述线帧编解码。
//!
//! 布局全小端、长度前缀，接收方按游标逐项读取；与 [`crate::comm::frame`] 同一线帧范式，
//! 不引入第三方序列化框架。帧只承载文本与标量参数，张量载荷不走本通道。

use crate::engine::sampler::SamplingConfig;
use crate::std::error::{FrameError, Result};

/// 一次生成请求：prompt 文本 + 采样配置。
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    pub prompt: String,
    pub sampling: SamplingConfig,
}

/// 流式片段：单步新 token + 解码文本 + 是否结束。
#[derive(Clone, Debug, PartialEq)]
pub struct StreamChunk {
    pub request_id: u64,
    pub token: u32,
    pub text: String,
    pub finished: bool,
}

/// 同步生成响应：整段 token 序列 + 聚合文本 + 是否结束。
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateResponse {
    pub request_id: u64,
    pub tokens: Vec<u32>,
    pub text: String,
    pub finished: bool,
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| FrameError::Format("serve wire frame overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("serve wire frame truncated".into()))?;
    *at = end;
    Ok(u32::from_le_bytes(chunk.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], at: &mut usize) -> Result<u64> {
    let end = at
        .checked_add(8)
        .ok_or_else(|| FrameError::Format("serve wire frame overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("serve wire frame truncated".into()))?;
    *at = end;
    Ok(u64::from_le_bytes(chunk.try_into().unwrap()))
}

fn read_f32(bytes: &[u8], at: &mut usize) -> Result<f32> {
    Ok(f32::from_bits(read_u32(bytes, at)?))
}

fn read_bytes<'a>(bytes: &'a [u8], at: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = at
        .checked_add(len)
        .ok_or_else(|| FrameError::Format("serve wire frame overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("serve wire frame truncated".into()))?;
    *at = end;
    Ok(chunk)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    push_u32(out, value.to_bits());
}

fn push_text(out: &mut Vec<u8>, text: &str) {
    push_u64(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

fn read_text(bytes: &[u8], at: &mut usize) -> Result<String> {
    let len = read_u64(bytes, at)? as usize;
    let raw = read_bytes(bytes, at, len)?;
    String::from_utf8(raw.to_vec())
        .map_err(|_| FrameError::Format("serve wire text is not utf-8".into()))
}

impl GenerateRequest {
    /// 序列化为自描述请求帧载荷。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        push_text(&mut out, &self.prompt);
        push_f32(&mut out, self.sampling.temperature);
        push_u64(&mut out, self.sampling.top_k as u64);
        push_f32(&mut out, self.sampling.top_p);
        push_u64(&mut out, self.sampling.max_new_tokens as u64);
        push_u64(&mut out, self.sampling.stop.len() as u64);
        for &token in &self.sampling.stop {
            push_u32(&mut out, token);
        }
        Ok(out)
    }

    /// 从字节游标解码请求帧；返回请求与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut at = 0usize;
        let prompt = read_text(bytes, &mut at)?;
        let temperature = read_f32(bytes, &mut at)?;
        let top_k = read_u64(bytes, &mut at)? as usize;
        let top_p = read_f32(bytes, &mut at)?;
        let max_new_tokens = read_u64(bytes, &mut at)? as usize;
        let stop_len = read_u64(bytes, &mut at)? as usize;
        let mut stop = Vec::with_capacity(stop_len);
        for _ in 0..stop_len {
            stop.push(read_u32(bytes, &mut at)?);
        }
        let sampling = SamplingConfig {
            temperature,
            top_k,
            top_p,
            max_new_tokens,
            stop,
        };
        Ok((Self { prompt, sampling }, at))
    }
}

impl GenerateResponse {
    /// 序列化为同步响应帧载荷。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_u64(&mut out, self.request_id);
        push_u64(&mut out, self.tokens.len() as u64);
        for &token in &self.tokens {
            push_u32(&mut out, token);
        }
        push_text(&mut out, &self.text);
        out.push(self.finished as u8);
        out
    }

    /// 从字节游标解码响应帧；返回响应与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut at = 0usize;
        let request_id = read_u64(bytes, &mut at)?;
        let token_count = read_u64(bytes, &mut at)? as usize;
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            tokens.push(read_u32(bytes, &mut at)?);
        }
        let text = read_text(bytes, &mut at)?;
        let finished = match read_bytes(bytes, &mut at, 1)? {
            [0] => false,
            [_] => true,
            other => {
                return Err(FrameError::Format(format!(
                    "serve finished flag byte invalid: {other:?}"
                )))
            }
        };
        Ok((
            Self {
                request_id,
                tokens,
                text,
                finished,
            },
            at,
        ))
    }
}

impl StreamChunk {
    /// 序列化为流式片段帧载荷。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_u64(&mut out, self.request_id);
        push_u32(&mut out, self.token);
        push_text(&mut out, &self.text);
        out.push(self.finished as u8);
        out
    }

    /// 从字节游标解码片段帧；返回片段与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut at = 0usize;
        let request_id = read_u64(bytes, &mut at)?;
        let token = read_u32(bytes, &mut at)?;
        let text = read_text(bytes, &mut at)?;
        let finished = match read_bytes(bytes, &mut at, 1)? {
            [0] => false,
            [_] => true,
            other => {
                return Err(FrameError::Format(format!(
                    "serve finished flag byte invalid: {other:?}"
                )))
            }
        };
        Ok((
            Self {
                request_id,
                token,
                text,
                finished,
            },
            at,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(request_roundtrip_preserves_prompt_and_sampling, [] {
        let sampling = SamplingConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            max_new_tokens: 12,
            stop: vec![1, 2, 3],
        };
        let req = GenerateRequest {
            prompt: "the dog".into(),
            sampling,
        };
        let bytes = req.encode().expect("encode");
        let (decoded, consumed) = GenerateRequest::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, req);
    });

    crate::rstest!(response_roundtrip_preserves_tokens_and_text, [] {
        let resp = GenerateResponse {
            request_id: 9,
            tokens: vec![4, 5, 6],
            text: "hello".into(),
            finished: true,
        };
        let bytes = resp.encode();
        let (decoded, consumed) = GenerateResponse::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, resp);
    });

    crate::rstest!(chunk_roundtrip_preserves_token_and_finished, [] {
        let chunk = StreamChunk {
            request_id: 3,
            token: 7,
            text: "the".into(),
            finished: false,
        };
        let bytes = chunk.encode();
        let (decoded, consumed) = StreamChunk::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, chunk);
    });

    crate::rstest!(decode_rejects_truncated_frame, [] {
        let req = GenerateRequest {
            prompt: "x".into(),
            sampling: SamplingConfig::default(),
        };
        let bytes = req.encode().expect("encode");
        assert!(GenerateRequest::decode(&bytes[..bytes.len() - 3]).is_err());
    });

    crate::rstest!(decode_rejects_non_utf8_text, [] {
        let mut bytes = Vec::new();
        push_u64(&mut bytes, 2);
        bytes.extend([0xFFu8, 0xFE]);
        assert!(read_text(&bytes, &mut 0).is_err());
    });
}
