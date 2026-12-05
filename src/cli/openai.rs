//! OpenAI 兼容外部接口映射：`/v1/completions`（文本补全）与 `/v1/chat/completions`（对话补全）。
//!
//! 职责边界：只做「请求体 JSON → [`GenerateRequest`]」与「生成结果 → 同步 JSON / SSE 帧」两种线格式
//! 映射，不触达引擎、连接与路由；分发见 `transport::TcpServer::handle_http`。不支持的参数
//! （多候选 `n > 1`、字符串停止序列）显式拒绝，不静默降级。

use super::transport::{GenerateRequest, GenerateResponse, StreamChunk};
use llm::api::contract::Result;
use llm::engine::sampler::SamplingConfig;
use llm::std::error::FrameError;
use llm::std::json::{self, Json};

/// 外部接口族：两族共用采样参数映射，差异只在 prompt 来源与响应线格式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Completion,
    Chat,
}

/// 外部请求：生成请求 + 调用方是否要求流式下发（`None` 沿用部署档缺省）。
pub struct ApiRequest {
    pub generate: GenerateRequest,
    pub stream: Option<bool>,
}

fn bad(what: &str) -> FrameError {
    FrameError::Format(format!("http: {what}"))
}

fn obj(pairs: &[(&str, Json)]) -> Json {
    Json::Obj(
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_string(), value.clone()))
            .collect(),
    )
}

fn finish_reason(finished: bool) -> &'static str {
    if finished {
        "stop"
    } else {
        "length"
    }
}

/// 文本补全 prompt：字符串，或仅含一个字符串的数组（多 prompt 属多候选，拒绝）。
fn completion_prompt(value: &Json) -> Result<String> {
    match value.get("prompt") {
        Some(Json::Str(text)) => Ok(text.clone()),
        Some(Json::Arr(items)) if items.len() == 1 => items[0]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| bad("prompt array must hold one string")),
        Some(Json::Arr(_)) => Err(bad("multiple prompts are unsupported")),
        _ => Err(bad("prompt required")),
    }
}

/// 对话 prompt：`messages` 逐条按「角色 + 内容」拼接，末尾补 `assistant` 轮次标记。
/// 内容支持字符串或 `{type:"text", text}` 分段数组。
fn chat_prompt(value: &Json) -> Result<String> {
    let messages = value
        .get("messages")
        .and_then(Json::as_arr)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| bad("messages must be a non-empty array"))?;
    let mut prompt = String::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("message role required"))?;
        let content = match message.get("content") {
            Some(Json::Str(text)) => text.clone(),
            Some(Json::Arr(parts)) => {
                let mut text = String::new();
                for part in parts {
                    if part.get("type").and_then(Json::as_str) == Some("text") {
                        text.push_str(part.get("text").and_then(Json::as_str).unwrap_or(""));
                    }
                }
                text
            }
            _ => return Err(bad("message content must be a string or text parts")),
        };
        prompt.push_str(&format!("{role}\n{content}\n\n"));
    }
    prompt.push_str("assistant\n");
    Ok(prompt)
}

/// 采样参数映射：`max_tokens` / `max_completion_tokens`、`temperature`、`top_p`、`top_k`；
/// 停止序列（本引擎按 token 计）与多候选显式拒绝。
fn sampling(value: &Json) -> Result<SamplingConfig> {
    let mut sampling = SamplingConfig::default();
    if let Some(t) = value.get("temperature").and_then(Json::as_f64) {
        sampling.temperature = t as f32;
    }
    if let Some(p) = value.get("top_p").and_then(Json::as_f64) {
        sampling.top_p = p as f32;
    }
    if let Some(k) = value.get("top_k").and_then(Json::as_usize) {
        sampling.top_k = k;
    }
    if let Some(n) = value
        .get("max_tokens")
        .or_else(|| value.get("max_completion_tokens"))
        .and_then(Json::as_usize)
    {
        sampling.max_new_tokens = n;
    }
    if value
        .get("n")
        .and_then(Json::as_usize)
        .is_some_and(|n| n > 1)
    {
        return Err(bad("n > 1 is unsupported"));
    }
    if matches!(value.get("stop"), Some(stop) if !matches!(stop, Json::Null)) {
        return Err(bad("stop sequences are unsupported"));
    }
    Ok(sampling)
}

/// 模型清单响应：`{"object":"list","data":[{"id","object":"owned_by"}]}`。
pub fn models_json(model: &str) -> String {
    let data = obj(&[
        ("id", Json::Str(model.to_string())),
        ("object", Json::Str("model".into())),
        ("owned_by", Json::Str("llm".into())),
    ]);
    json::encode(&obj(&[
        ("object", Json::Str("list".into())),
        ("data", Json::Arr(vec![data])),
    ]))
}

impl Api {
    /// 请求体 → 生成请求；prompt 取 `prompt` 或由 `messages` 渲染。
    pub fn request(self, body: &[u8]) -> Result<ApiRequest> {
        let text = std::str::from_utf8(body)
            .map_err(|_| FrameError::Format("http: request body not utf-8".into()))?;
        let value = json::parse(text)?;
        let prompt = match self {
            Self::Completion => completion_prompt(&value)?,
            Self::Chat => chat_prompt(&value)?,
        };
        let stream = match value.get("stream") {
            None | Some(Json::Null) => None,
            Some(Json::Bool(want)) => Some(*want),
            Some(_) => return Err(bad("stream must be a boolean")),
        };
        Ok(ApiRequest {
            generate: GenerateRequest {
                prompt,
                sampling: sampling(&value)?,
            },
            stream,
        })
    }

    fn id(self, request_id: u64) -> String {
        format!(
            "{}-{request_id}",
            match self {
                Self::Completion => "cmpl",
                Self::Chat => "chatcmpl",
            }
        )
    }

    fn object(self) -> &'static str {
        match self {
            Self::Completion => "text_completion",
            Self::Chat => "chat.completion",
        }
    }

    /// 同步响应体：`choices` 单候选 + `usage`（仅生成侧 token 数，prompt 侧不在响应链路）。
    pub fn sync_json(self, request_id: u64, model: &str, resp: &GenerateResponse) -> String {
        let finish = finish_reason(resp.finished);
        let choice = match self {
            Self::Completion => obj(&[
                ("text", Json::Str(resp.text.clone())),
                ("index", Json::Num(0.0)),
                ("logprobs", Json::Null),
                ("finish_reason", Json::Str(finish.into())),
            ]),
            Self::Chat => obj(&[
                ("index", Json::Num(0.0)),
                (
                    "message",
                    obj(&[
                        ("role", Json::Str("assistant".into())),
                        ("content", Json::Str(resp.text.clone())),
                    ]),
                ),
                ("finish_reason", Json::Str(finish.into())),
            ]),
        };
        let tokens = Json::Num(resp.tokens.len() as f64);
        json::encode(&obj(&[
            ("id", Json::Str(self.id(request_id))),
            ("object", Json::Str(self.object().into())),
            ("model", Json::Str(model.to_string())),
            ("choices", Json::Arr(vec![choice])),
            (
                "usage",
                obj(&[
                    ("completion_tokens", tokens.clone()),
                    ("total_tokens", tokens),
                ]),
            ),
        ]))
    }

    /// SSE 帧序列（含末尾 `[DONE]`）：每片段一帧 `data: {...}`，末帧携带 `finish_reason`。
    pub fn sse_frames(self, request_id: u64, model: &str, chunks: &[StreamChunk]) -> Vec<String> {
        let mut frames = Vec::with_capacity(chunks.len() + 1);
        for (index, chunk) in chunks.iter().enumerate() {
            let finish = (index + 1 == chunks.len())
                .then(|| finish_reason(chunk.finished))
                .map_or(Json::Null, |reason| Json::Str(reason.into()));
            let choice = match self {
                Self::Completion => obj(&[
                    ("text", Json::Str(chunk.text.clone())),
                    ("index", Json::Num(0.0)),
                    ("logprobs", Json::Null),
                    ("finish_reason", finish),
                ]),
                Self::Chat => {
                    let delta = if index == 0 {
                        obj(&[
                            ("role", Json::Str("assistant".into())),
                            ("content", Json::Str(chunk.text.clone())),
                        ])
                    } else {
                        obj(&[("content", Json::Str(chunk.text.clone()))])
                    };
                    obj(&[
                        ("index", Json::Num(0.0)),
                        ("delta", delta),
                        ("finish_reason", finish),
                    ])
                }
            };
            let body = obj(&[
                ("id", Json::Str(self.id(request_id))),
                ("object", Json::Str(format!("{}.chunk", self.object()))),
                ("model", Json::Str(model.to_string())),
                ("choices", Json::Arr(vec![choice])),
            ]);
            frames.push(format!("data: {}\n\n", json::encode(&body)));
        }
        frames.push("data: [DONE]\n\n".into());
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 取帧序列 `data:` 负载并回解为 JSON 对象。
    fn data_frames(frames: &[String]) -> Vec<Json> {
        frames
            .iter()
            .filter_map(|frame| frame.strip_prefix("data: "))
            .map(|data| data.trim())
            .filter(|data| *data != "[DONE]")
            .map(|data| json::parse(data).expect("frame json"))
            .collect()
    }

    llm::rstest!(completion_request_maps_openai_fields, [] {
        let body = br#"{"prompt":"the dog","max_tokens":4,"temperature":0.2,"top_p":0.9,"stream":true}"#;
        let ask = Api::Completion.request(body).expect("request");
        assert_eq!(ask.generate.prompt, "the dog");
        assert_eq!(ask.generate.sampling.max_new_tokens, 4);
        assert_eq!(ask.generate.sampling.temperature, 0.2);
        assert_eq!(ask.generate.sampling.top_p, 0.9);
        assert_eq!(ask.stream, Some(true));
        let batch = br#"{"prompt":["a","b"]}"#;
        assert!(Api::Completion.request(batch).is_err());
    });

    llm::rstest!(chat_request_renders_messages_and_rejects_stop, [] {
        let body = br#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_completion_tokens":2}"#;
        let ask = Api::Chat.request(body).expect("request");
        assert_eq!(ask.generate.prompt, "system\nbe brief\n\nuser\nhi\n\nassistant\n");
        assert_eq!(ask.generate.sampling.max_new_tokens, 2);
        assert_eq!(ask.stream, None);
        let stopped = br#"{"messages":[{"role":"user","content":"hi"}],"stop":["\n"]}"#;
        assert!(Api::Chat.request(stopped).is_err());
        let empty = br#"{"messages":[]}"#;
        assert!(Api::Chat.request(empty).is_err());
    });

    llm::rstest!(sync_and_stream_bodies_follow_openai_shapes, [] {
        let chunks = vec![
            StreamChunk {
                request_id: 7,
                token: 3,
                text: "a".into(),
                finished: false,
            },
            StreamChunk {
                request_id: 7,
                token: 4,
                text: "b".into(),
                finished: true,
            },
        ];
        let resp = GenerateResponse {
            request_id: 7,
            tokens: vec![3, 4],
            text: "ab".into(),
            finished: true,
        };
        let completion = Api::Completion.sync_json(7, "llm", &resp);
        assert!(completion.contains(r#""id":"cmpl-7""#), "{completion}");
        assert!(completion.contains(r#""object":"text_completion""#));
        assert!(completion.contains(r#""text":"ab""#));
        assert!(completion.contains(r#""finish_reason":"stop""#));
        let chat = Api::Chat.sync_json(7, "llm", &resp);
        assert!(chat.contains(r#""object":"chat.completion""#), "{chat}");
        assert!(chat.contains(r#""content":"ab""#));

        let frames = Api::Chat.sse_frames(7, "llm", &chunks);
        assert_eq!(frames.last().map(String::as_str), Some("data: [DONE]\n\n"));
        let data = data_frames(&frames);
        assert_eq!(data.len(), 2);
        assert!(frames[0].contains(r#""role":"assistant""#));
        assert!(frames[0].contains(r#""finish_reason":null"#));
        assert!(frames[1].contains(r#""finish_reason":"stop""#));
        assert!(!frames[1].contains(r#""role""#));

        let models = models_json("llm");
        assert!(models.contains(r#""object":"list""#));
        assert!(models.contains(r#""id":"llm""#));
    });
}
