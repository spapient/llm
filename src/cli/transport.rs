//! TCP 传输层：连接生命周期状态机、按 peer 分锁的连接矩阵、信封收发原语与推理服务 TCP 端。
//!
//! 状态轴：`Disconnected → Handshaking → Connected → HalfClosed → Closed`，合法转移表显式
//! 登记，非法转移回 [`FrameError::InvalidState`]。每条 peer 槽独立 [`Mutex`]：同 peer 收发
//! 串行，不同 peer 槽互不阻塞。本层只装配流与收发信封；通信器后端见 [`super::protocol`]。
//! 跨进程集合协商握手为后续适配点，不编伪聚合数值。无第三方 RPC / FFI 依赖。
//!
//! 前置件豁免：服务端 TCP 端 / 鉴权 / 限流件已由传输层 loopback 对拍覆盖，命令轴
//! `serve` 已登记，推理 service 的模型 / 分词器档案装配与集合通信握手链接线后移除本豁免。

#![allow(dead_code)]

use super::openai::{self, Api};
use super::wire::{
    chunked_terminator, encode_chunk, read_http_request, Envelope, HttpMethod, HttpRequest,
    HttpResponse, MessageKind,
};
use llm::api::contract::Result;
use llm::engine::sampler::SamplingConfig;
use llm::engine::Engine;
use llm::meta::overlay_table;
use llm::profile::Config;
use llm::std::coord::{lock_mutex, validate_peer, validate_rank_world};
use llm::std::error::FrameError;
use llm::std::json::{self, Json};
use llm::std::stream::{read_prefixed, write_all, write_prefixed};
use llm::std::toml::{Table, Value};
use llm::std::wire::{Cursor, Writer};
use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};

// ── 连接状态机与矩阵 ─────────────────────────────────────────────────────────

/// 单条 peer 连接生命周期状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConnState {
    /// 未建连。
    #[default]
    Disconnected,
    /// 流已装配，握手进行中。
    Handshaking,
    /// 握手完成，可收发信封。
    Connected,
    /// 已发起关闭，等待对端收尾。
    HalfClosed,
    /// 已关闭，流已释放。
    Closed,
}

impl ConnState {
    /// 合法状态转移表；其余组合一律拒绝，不在运行期隐式回退。
    fn can_transition(from: Self, to: Self) -> bool {
        matches!(
            (from, to),
            (Self::Disconnected, Self::Handshaking)
                | (Self::Disconnected, Self::Closed)
                | (Self::Handshaking, Self::Connected)
                | (Self::Handshaking, Self::Closed)
                | (Self::Connected, Self::HalfClosed)
                | (Self::Connected, Self::Closed)
                | (Self::HalfClosed, Self::Closed)
        )
    }
}

/// 单条 peer 连接：流、状态与收发序号。
pub struct PeerConnection {
    peer: u32,
    stream: Option<TcpStream>,
    state: ConnState,
    send_seq: u64,
    recv_seq: u64,
}

impl PeerConnection {
    fn new(peer: u32) -> Self {
        Self {
            peer,
            stream: None,
            state: ConnState::Disconnected,
            send_seq: 0,
            recv_seq: 0,
        }
    }

    fn transition(&mut self, to: ConnState) -> Result<()> {
        if !ConnState::can_transition(self.state, to) {
            return Err(FrameError::InvalidState(format!(
                "connection {}: illegal transition {:?} → {:?}",
                self.peer, self.state, to
            )));
        }
        self.state = to;
        Ok(())
    }

    /// 装配流并进入握手态；仅允许从未建连转入。
    fn attach(&mut self, stream: TcpStream) -> Result<()> {
        self.transition(ConnState::Handshaking)?;
        self.stream = Some(stream);
        Ok(())
    }

    /// 握手完成进入连通态。
    fn mark_connected(&mut self) -> Result<()> {
        self.transition(ConnState::Connected)
    }

    /// 发起半关闭。
    fn half_close(&mut self) -> Result<()> {
        self.transition(ConnState::HalfClosed)
    }

    /// 收尾关闭并释放流；任意状态可转入 Closed（幂等）。
    fn close(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        self.state = ConnState::Closed;
    }

    /// 当前状态。
    pub fn state(&self) -> ConnState {
        self.state
    }

    /// 是否处于可收发的连通态。
    pub fn is_connected(&self) -> bool {
        self.state == ConnState::Connected
    }

    fn advance_send(&mut self) -> u64 {
        self.send_seq = self.send_seq.wrapping_add(1);
        self.send_seq
    }

    fn advance_recv(&mut self) -> u64 {
        self.recv_seq = self.recv_seq.wrapping_add(1);
        self.recv_seq
    }
}

/// 握手载荷：`rank(u32 LE) · world(u32 LE)`。
fn hello_payload(rank: u32, world: u32) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8);
    payload.extend(rank.to_le_bytes());
    payload.extend(world.to_le_bytes());
    payload
}

fn parse_hello(payload: &[u8]) -> Result<(u32, u32)> {
    if payload.len() != 8 {
        return Err(FrameError::Format("hello payload must be 8 bytes".into()));
    }
    let mut rank_bytes = [0u8; 4];
    let mut world_bytes = [0u8; 4];
    rank_bytes.copy_from_slice(&payload[..4]);
    world_bytes.copy_from_slice(&payload[4..8]);
    Ok((
        u32::from_le_bytes(rank_bytes),
        u32::from_le_bytes(world_bytes),
    ))
}

/// 连接矩阵：每 peer 一槽、独立锁；坐标一致性在装配与握手期校验。
pub struct ConnectionTable {
    rank: u32,
    world: u32,
    slots: Vec<Mutex<PeerConnection>>,
}

impl ConnectionTable {
    /// 按组内坐标建表；槽位数 = world，本 rank 槽为空位。
    pub fn new(rank: u32, world: u32) -> Result<Self> {
        validate_rank_world(rank, world)?;
        let slots = (0..world)
            .map(|peer| Mutex::new(PeerConnection::new(peer)))
            .collect();
        Ok(Self { rank, world, slots })
    }

    /// 本进程坐标。
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// 组内进程总数。
    pub fn world(&self) -> u32 {
        self.world
    }

    fn slot(&self, peer: u32) -> Result<MutexGuard<'_, PeerConnection>> {
        validate_peer(peer, self.world)?;
        let guard = lock_mutex(self.slots[peer as usize].lock())?;
        Ok(guard)
    }

    /// 校验槽处于连通态并取出可变流；未连通 / 流缺失回不变量错误。
    fn require_stream(guard: &mut PeerConnection, peer: u32) -> Result<&mut TcpStream> {
        if !guard.is_connected() {
            return Err(FrameError::InvalidState(format!(
                "connection to peer {peer} is not established"
            )));
        }
        guard
            .stream
            .as_mut()
            .ok_or_else(|| FrameError::Internal("connection stream missing".into()))
    }

    /// 装配一条到 peer 的流并进入握手态；重复建连被状态机拒绝。
    pub fn establish(&self, peer: u32, stream: TcpStream) -> Result<()> {
        self.slot(peer)?.attach(stream)
    }

    /// 握手校验通过后把该槽置为连通态。
    pub fn complete_handshake(&self, peer: u32) -> Result<()> {
        self.slot(peer)?.mark_connected()
    }

    /// 校验对端 Hello 信封：world 一致、rank 不与本进程冲突、路由指向本 rank。
    pub fn accept_hello(&self, env: &Envelope) -> Result<()> {
        let (remote_rank, remote_world) = parse_hello(&env.payload)?;
        if remote_world != self.world {
            return Err(FrameError::InvalidState(format!(
                "world mismatch: remote {remote_world} != local {}",
                self.world
            )));
        }
        if remote_rank == self.rank {
            return Err(FrameError::InvalidState(
                "duplicate rank in communication group".into(),
            ));
        }
        if env.dst != self.rank {
            return Err(FrameError::InvalidState(format!(
                "hello routed to rank {}, expected {}",
                env.dst, self.rank
            )));
        }
        Ok(())
    }

    /// 构造本侧 Hello 信封（序号 0，占位应答槽由上层配对）。
    pub fn hello_envelope(&self, dst: u32) -> Envelope {
        Envelope {
            id: 0,
            src: self.rank,
            dst,
            kind: MessageKind::Hello,
            payload: hello_payload(self.rank, self.world),
        }
    }

    /// 连通态下发信封；长度前缀 + 自描述帧。
    pub fn send(&self, peer: u32, env: &Envelope) -> Result<()> {
        let mut guard = self.slot(peer)?;
        let stream = Self::require_stream(&mut guard, peer)?;
        let bytes = env.encode()?;
        write_prefixed(stream, &bytes)?;
        guard.advance_send();
        Ok(())
    }

    /// 连通态收一帧信封。
    pub fn recv(&self, peer: u32) -> Result<Envelope> {
        let mut guard = self.slot(peer)?;
        let stream = Self::require_stream(&mut guard, peer)?;
        let payload = read_prefixed(stream)?;
        let (env, _) = Envelope::decode(&payload)?;
        guard.advance_recv();
        Ok(env)
    }

    /// 优雅关闭：半关闭后收尾释放流。
    pub fn disconnect(&self, peer: u32) -> Result<()> {
        let mut guard = self.slot(peer)?;
        if guard.state != ConnState::Closed {
            let _ = guard.half_close();
            guard.close();
        }
        Ok(())
    }

    /// 该槽是否连通。
    pub fn is_connected(&self, peer: u32) -> Result<bool> {
        Ok(self.slot(peer)?.is_connected())
    }
}

// ── 推理服务契约：线帧 DTO · 部署档 · 推理端口 ──────────────────────────────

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

impl GenerateRequest {
    /// 序列化为自描述请求帧载荷。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = Writer::new(&mut out);
        w.text_len_u64(&self.prompt)
            .u32(self.sampling.temperature.to_bits())
            .u64(self.sampling.top_k as u64)
            .u32(self.sampling.top_p.to_bits())
            .u64(self.sampling.max_new_tokens as u64)
            .u64(self.sampling.stop.len() as u64);
        for &token in &self.sampling.stop {
            w.u32(token);
        }
        out
    }

    /// 从字节游标解码请求帧；返回请求与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut cur = Cursor::le(bytes, "serve request");
        let prompt = cur.text_len_u64()?;
        let temperature = cur.f32()?;
        let top_k = cur.usize()?;
        let top_p = cur.f32()?;
        let max_new_tokens = cur.usize()?;
        let stop_len = cur.usize()?;
        let mut stop = Vec::with_capacity(stop_len);
        for _ in 0..stop_len {
            stop.push(cur.u32()?);
        }
        let sampling = SamplingConfig {
            temperature,
            top_k,
            top_p,
            max_new_tokens,
            stop,
        };
        Ok((Self { prompt, sampling }, cur.pos()))
    }

    /// 从 HTTP 请求体 JSON 解码请求；`prompt` 必需，`sampling` 缺省回退 [`Default`]。
    /// 数值 / 停止词类型不符或越界显式拒绝，不静默截断。
    pub fn from_json(body: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(body)
            .map_err(|_| FrameError::Format("http: request body not utf-8".into()))?;
        let value = json::parse(text)?;
        let prompt = value
            .get("prompt")
            .and_then(Json::as_str)
            .map(str::to_string)
            .ok_or_else(|| FrameError::Format("http: prompt required".into()))?;
        let mut sampling = SamplingConfig::default();
        if let Some(inner) = value.get("sampling").and_then(Json::as_obj) {
            if let Some(t) = inner.get("temperature").and_then(Json::as_f64) {
                sampling.temperature = t as f32;
            }
            if let Some(k) = inner.get("top_k").and_then(Json::as_usize) {
                sampling.top_k = k;
            }
            if let Some(p) = inner.get("top_p").and_then(Json::as_f64) {
                sampling.top_p = p as f32;
            }
            if let Some(n) = inner.get("max_new_tokens").and_then(Json::as_usize) {
                sampling.max_new_tokens = n;
            }
            if let Some(stop) = inner.get("stop").and_then(Json::as_arr) {
                let mut tokens = Vec::with_capacity(stop.len());
                for item in stop {
                    let token = item
                        .as_usize()
                        .ok_or_else(|| FrameError::Format("http: stop token invalid".into()))?;
                    if token > u32::MAX as usize {
                        return Err(FrameError::Format(
                            "http: stop token out of u32 range".into(),
                        ));
                    }
                    tokens.push(token as u32);
                }
                sampling.stop = tokens;
            }
        }
        Ok(Self { prompt, sampling })
    }
}

impl GenerateResponse {
    /// 序列化为同步响应帧载荷。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = Writer::new(&mut out);
        w.u64(self.request_id).u64(self.tokens.len() as u64);
        for &token in &self.tokens {
            w.u32(token);
        }
        w.text_len_u64(&self.text).u8(self.finished as u8);
        out
    }

    /// 从字节游标解码响应帧；返回响应与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut cur = Cursor::le(bytes, "serve response");
        let request_id = cur.u64()?;
        let token_count = cur.usize()?;
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            tokens.push(cur.u32()?);
        }
        let text = cur.text_len_u64()?;
        let finished = cur.u8()? != 0;
        Ok((
            Self {
                request_id,
                tokens,
                text,
                finished,
            },
            cur.pos(),
        ))
    }

    /// 编码为出站 JSON 响应体：`request_id/tokens/text/finished`，tokens 为数值数组。
    pub fn encode_json(&self) -> String {
        let tokens = Json::Arr(self.tokens.iter().map(|&t| Json::Num(t as f64)).collect());
        let obj = Json::Obj(HashMap::from([
            ("request_id".into(), Json::Num(self.request_id as f64)),
            ("tokens".into(), tokens),
            ("text".into(), Json::Str(self.text.clone())),
            ("finished".into(), Json::Bool(self.finished)),
        ]));
        json::encode(&obj)
    }
}

impl StreamChunk {
    /// 序列化为流式片段帧载荷。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = Writer::new(&mut out);
        w.u64(self.request_id)
            .u32(self.token)
            .text_len_u64(&self.text)
            .u8(self.finished as u8);
        out
    }

    /// 从字节游标解码片段帧；返回片段与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut cur = Cursor::le(bytes, "serve chunk");
        let request_id = cur.u64()?;
        let token = cur.u32()?;
        let text = cur.text_len_u64()?;
        let finished = cur.u8()? != 0;
        Ok((
            Self {
                request_id,
                token,
                text,
                finished,
            },
            cur.pos(),
        ))
    }

    /// 编码为一条 SSE（`text/event-stream`）事件帧：`event/id/data` 三行 + 空行分隔；
    /// data 负载为 JSON 片段，文本换行由 JSON 转义闭合，保持单行 data 行。
    pub fn encode_sse(&self) -> String {
        let data = Json::Obj(HashMap::from([
            ("request_id".into(), Json::Num(self.request_id as f64)),
            ("token".into(), Json::Num(self.token as f64)),
            ("text".into(), Json::Str(self.text.clone())),
            ("finished".into(), Json::Bool(self.finished)),
        ]));
        format!(
            "event: chunk\r\nid: {}\r\ndata: {}\r\n\r\n",
            self.request_id,
            json::encode(&data)
        )
    }

    /// 解码一条 SSE 事件帧；收集连续 `data:` 行（规范：多行以 LF 拼接，冒号后可选单空格），
    /// 经 JSON 片段回解片段字段。
    pub fn decode_sse(frame: &str) -> Result<Self> {
        let mut data_lines: Vec<&str> = Vec::new();
        for line in frame.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            let Some(rest) = line.strip_prefix("data:") else {
                continue;
            };
            // 规范：冒号后首个空格为分隔符，剥离一次；`data:` 无空格同样合法。
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
        let data = data_lines.join("\n");
        let data = if data.is_empty() {
            return Err(FrameError::Format("sse: missing data line".into()));
        } else {
            data
        };
        let Json::Obj(map) = json::parse(&data)? else {
            return Err(FrameError::Format("sse: data is not an object".into()));
        };
        let number = |key: &str| -> Result<usize> {
            map.get(key)
                .and_then(Json::as_usize)
                .ok_or_else(|| FrameError::Format(format!("sse: missing {key}")))
        };
        let request_id = number("request_id")? as u64;
        let token = number("token")? as u32;
        let text = map
            .get("text")
            .and_then(Json::as_str)
            .ok_or_else(|| FrameError::Format("sse: missing text".into()))?
            .to_string();
        let finished = match map.get("finished") {
            Some(Json::Bool(b)) => *b,
            _ => return Err(FrameError::Format("sse: missing finished".into())),
        };
        Ok(Self {
            request_id,
            token,
            text,
            finished,
        })
    }
}

/// 服务部署档：监听主机 / 端口 / 单请求 token 上限 / 默认是否流式下发。
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub max_tokens: usize,
    pub stream: bool,
    /// 鉴权令牌；`None` 或空串表示不校验 bearer。
    pub api_key: Option<String>,
    /// 并发连接上限；`0` 表示不限流。
    pub max_connections: usize,
    /// 对外模型标识：`/v1/models` 条目与补全响应的 `model` 字段。
    pub model: String,
    /// 连接读超时（毫秒），含协议探测与请求读取；`0` 表示不超时。
    pub read_timeout_ms: u64,
    /// 连接写超时（毫秒），含 JSON / SSE / 帧写回；`0` 表示不超时。
    pub write_timeout_ms: u64,
    /// 单请求推理超时（毫秒），超时回 504 且后台调用结果丢弃；`0` 表示不超时。
    pub request_timeout_ms: u64,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            max_tokens: 512,
            stream: true,
            api_key: None,
            max_connections: 0,
            model: "llm".into(),
            read_timeout_ms: 30_000,
            write_timeout_ms: 30_000,
            request_timeout_ms: 60_000,
        }
    }
}

impl Config for ServeConfig {
    fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            return Err(FrameError::InvalidState(
                "serve host must be non-empty".into(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(FrameError::InvalidState(
                "serve max_tokens must be > 0".into(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(FrameError::InvalidState(
                "serve model must be non-empty".into(),
            ));
        }
        Ok(())
    }
}

const SERVE_KEYS: &[&str] = &[
    "host",
    "port",
    "max_tokens",
    "stream",
    "api_key",
    "max_connections",
    "model",
    "read_timeout_ms",
    "write_timeout_ms",
    "request_timeout_ms",
];

impl ServeConfig {
    /// 连接读 / 写超时：`0` 映射为 `None`（不超时），供 `TcpStream` 直接消费。
    fn socket_timeouts(&self) -> (Option<std::time::Duration>, Option<std::time::Duration>) {
        let to_duration = |ms: u64| (ms > 0).then(|| std::time::Duration::from_millis(ms));
        (
            to_duration(self.read_timeout_ms),
            to_duration(self.write_timeout_ms),
        )
    }

    /// 单请求推理超时；`0` 表示不超时（调用在当线程内联执行）。
    fn request_timeout(&self) -> Option<std::time::Duration> {
        (self.request_timeout_ms > 0)
            .then(|| std::time::Duration::from_millis(self.request_timeout_ms))
    }

    /// 从档案表装配；白名单外键在解析期拒绝，装配后过不变量校验。
    pub fn from_table(table: &Table) -> Result<Self> {
        for key in table.keys() {
            if !SERVE_KEYS.contains(&key.as_str()) {
                return Err(FrameError::Format(format!("serve: unknown key '{key}'")));
            }
        }
        let default = Self::default();
        let host = table
            .get("host")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or(default.host);
        let port = table
            .get("port")
            .and_then(Value::as_integer)
            .unwrap_or(default.port as i64);
        let port = u16::try_from(port)
            .map_err(|_| FrameError::InvalidState("serve port out of range".into()))?;
        let max_tokens = table
            .get("max_tokens")
            .and_then(Value::as_integer)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(default.max_tokens);
        let stream = table
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(default.stream);
        let api_key = table
            .get("api_key")
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|value| !value.is_empty());
        let max_connections = table
            .get("max_connections")
            .and_then(Value::as_integer)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(default.max_connections);
        let model = table
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or(default.model);
        let timeout = |key: &str| {
            table
                .get(key)
                .and_then(Value::as_integer)
                .and_then(|value| u64::try_from(value).ok())
        };
        let config = Self {
            host,
            port,
            max_tokens,
            stream,
            api_key,
            max_connections,
            model,
            read_timeout_ms: timeout("read_timeout_ms").unwrap_or(default.read_timeout_ms),
            write_timeout_ms: timeout("write_timeout_ms").unwrap_or(default.write_timeout_ms),
            request_timeout_ms: timeout("request_timeout_ms").unwrap_or(default.request_timeout_ms),
        };
        config.validate()?;
        Ok(config)
    }

    /// 随仓档案装配：`serve.toml` 基线 → `llm.toml` `[serve]` 段覆写，叠加后过不变量校验。
    pub fn load_shipped() -> Result<Self> {
        let paths = llm::meta::archive_paths();
        Self::from_table(&overlay_table(&paths.serve, &paths.llm, "serve")?)
    }

    /// `host:port` 监听地址串。
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// 鉴权闸门：静态配置令牌；未配置时放行全部连接。双通道同口径校验裸令牌，HTTP 头额外剥离
/// `Bearer ` 前缀，前缀帧通道在握手期读令牌帧校验。
struct AuthGate {
    required: Option<String>,
}

impl AuthGate {
    fn from_config(config: &ServeConfig) -> Self {
        Self {
            required: config.api_key.clone(),
        }
    }

    /// 校验裸令牌；未配置时放行。
    fn check_token(&self, provided: Option<&str>) -> Result<()> {
        match (&self.required, provided) {
            (Some(required), Some(provided)) if provided == required => Ok(()),
            (Some(_), Some(_)) => Err(FrameError::InvalidState(
                "unauthorized: token mismatch".into(),
            )),
            (Some(_), None) => Err(FrameError::InvalidState(
                "unauthorized: missing bearer token".into(),
            )),
            (None, _) => Ok(()),
        }
    }

    /// 校验 HTTP `Authorization` 头：接受 `Bearer <token>` 前缀，裸令牌直通比对。
    fn check(&self, header: Option<&str>) -> Result<()> {
        let token = header.map(|value| value.strip_prefix("Bearer ").unwrap_or(value));
        self.check_token(token)
    }

    /// 帧通道握手：配置了令牌时先读一条令牌前缀帧校验；未配置直通旧请求帧，行为不变。
    fn check_stream(&self, stream: &mut std::net::TcpStream) -> Result<()> {
        match &self.required {
            None => Ok(()),
            Some(_) => {
                let raw = read_prefixed(stream)?;
                let token = String::from_utf8(raw)
                    .map_err(|_| FrameError::Format("serve: handshake token not utf-8".into()))?;
                self.check_token(Some(token.trim()))
            }
        }
    }
}

/// 并发连接计数闸门；`0` 上限表示不限流。许可证 drop 时自动归还计数。
struct ConnLimiter {
    max: usize,
    active: Mutex<usize>,
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            max,
            active: Mutex::new(0),
        }
    }

    /// 取一条连接许可证；超上限返回限流错误。
    fn acquire(&self) -> Result<ConnPermit<'_>> {
        let mut active = lock_mutex(self.active.lock())?;
        if self.max > 0 && *active >= self.max {
            return Err(FrameError::InvalidState("connection limit reached".into()));
        }
        *active += 1;
        Ok(ConnPermit { limiter: self })
    }
}

/// 连接许可证：生命周期内占用一个并发槽，drop 归还计数。
struct ConnPermit<'a> {
    limiter: &'a ConnLimiter,
}

impl Drop for ConnPermit<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.limiter.active.lock() {
            *active = active.saturating_sub(1);
        }
    }
}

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

    /// 权重来源实证标签（`/health` 上报）：`reference` 表示全 1.0 参考占位袋，非真实 checkpoint。
    fn weight_provenance(&self) -> &'static str {
        "unknown"
    }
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
    fn weight_provenance(&self) -> &'static str {
        self.engine.weight_provenance().as_str()
    }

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

// ── 推理服务 TCP 端 ───────────────────────────────────────────────────────────

/// 服务调用结果：流式片段聚合 或 同步整段响应；通道相关的写回编码留在各连接处理器。
enum Outcome {
    Stream(Vec<StreamChunk>),
    Sync(GenerateResponse),
}

/// 服务调用失败：超时单列（HTTP 映射 504，帧通道映射超时文本），其余为服务内部错误。
enum InvokeError {
    Timeout,
    Service(FrameError),
}

/// 推理服务 TCP 端：绑定监听地址，经互斥锁共享服务端口，按连接派发处理。
pub struct TcpServer<S: InferenceService> {
    config: ServeConfig,
    listener: TcpListener,
    service: Arc<Mutex<S>>,
    gate: AuthGate,
    limiter: ConnLimiter,
}

impl<S: InferenceService + 'static> TcpServer<S> {
    /// 按部署档绑定监听地址；绑定失败归 [`FrameError::Internal`]。
    pub fn bind(config: ServeConfig, service: S) -> Result<Self> {
        let listener = TcpListener::bind(config.bind_addr())
            .map_err(|e| FrameError::Internal(format!("serve bind: {e}")))?;
        Ok(Self {
            gate: AuthGate::from_config(&config),
            limiter: ConnLimiter::new(config.max_connections),
            config,
            listener,
            service: Arc::new(Mutex::new(service)),
        })
    }

    /// 监听实际地址（端口为 0 时返回系统分配端口）。
    pub fn local_addr(&self) -> Result<std::net::SocketAddr> {
        self.listener
            .local_addr()
            .map_err(|e| FrameError::Internal(format!("serve addr: {e}")))
    }

    /// 接受下一条连接（阻塞）。
    pub fn accept(&self) -> Result<TcpStream> {
        self.listener
            .accept()
            .map(|(stream, _)| stream)
            .map_err(|e| FrameError::Internal(format!("serve accept: {e}")))
    }

    /// accept 循环：取限流许可证 → 协议探测 → 作用域线程派发；连接级错误不中断主循环。
    /// 超限连接不再静默丢弃：HTTP 通道回 503 + `retry-after`，帧通道按协议无错误帧直接关闭。
    pub fn serve(&self) -> Result<()> {
        std::thread::scope(|scope| loop {
            let stream = self.accept()?;
            let permit = match self.limiter.acquire() {
                Ok(permit) => permit,
                Err(_) => {
                    scope.spawn(move || self.reject_overloaded(stream));
                    continue;
                }
            };
            scope.spawn(move || {
                let _permit = permit;
                if let Err(err) = self.handle(stream) {
                    eprintln!("serve connection: {err}");
                }
            });
        })
    }

    /// 超限连接背压响应：HTTP 回 503 `rate_limit_error` 并带 `retry-after: 1`。
    fn reject_overloaded(&self, mut stream: TcpStream) {
        if looks_http(&stream) {
            let mut response = error_response(503, "rate_limit_error", "connection limit reached");
            response.headers.push(("retry-after".into(), "1".into()));
            if write_all(&mut stream, &response.encode()).is_err() {
                return;
            }
            // 先半关闭写向再有界排空剩余请求字节：Windows 在接收缓冲仍有未读数据时直接 close
            // 会发 RST(10054)，把已写入的 503 一并丢弃；排空后正常 FIN，响应可送达。
            let _ = stream.shutdown(std::net::Shutdown::Write);
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(50)));
            let mut sink = [0u8; 512];
            for _ in 0..8 {
                match std::io::Read::read(&mut stream, &mut sink) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        }
    }

    /// 单连接入口：按部署档施加读 / 写超时，再 peek 首行判别 HTTP/1.1 与前缀帧两通道。
    fn handle(&self, mut stream: TcpStream) -> Result<()> {
        let (read, write) = self.config.socket_timeouts();
        stream
            .set_read_timeout(read)
            .map_err(|e| FrameError::Internal(format!("serve read timeout: {e}")))?;
        stream
            .set_write_timeout(write)
            .map_err(|e| FrameError::Internal(format!("serve write timeout: {e}")))?;
        if looks_http(&stream) {
            self.handle_http(&mut stream)
        } else {
            self.handle_stream(&mut stream)
        }
    }

    /// 单请求生成上限兜底：不超过部署档 max_tokens，避免失控回路。
    fn clamp_tokens(&self, req: &mut GenerateRequest) {
        req.sampling.max_new_tokens = req.sampling.max_new_tokens.min(self.config.max_tokens);
    }

    /// 取服务锁并按通道选择流式 / 同步聚合产出；锁释放后再由各通道编码写回。
    /// 配置请求超时时改由后台线程执行并限时等待：超时回 [`InvokeError::Timeout`]，
    /// 后台调用自然结束后结果被丢弃（服务锁随后台线程持有一段时间，属预期背压）。
    fn invoke(
        &self,
        req: &GenerateRequest,
        stream: bool,
    ) -> std::result::Result<Outcome, InvokeError> {
        fn call<S: InferenceService>(
            service: Arc<Mutex<S>>,
            req: &GenerateRequest,
            stream: bool,
        ) -> Result<Outcome> {
            let mut service = lock_mutex(service.lock())?;
            if stream {
                let mut chunks = Vec::new();
                service.stream(req, &mut |chunk| chunks.push(chunk))?;
                Ok(Outcome::Stream(chunks))
            } else {
                let resp = service.generate(req)?;
                Ok(Outcome::Sync(resp))
            }
        }
        let Some(limit) = self.config.request_timeout() else {
            return call(Arc::clone(&self.service), req, stream).map_err(InvokeError::Service);
        };
        let service = Arc::clone(&self.service);
        let req = req.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let _ = tx.send(call(service, &req, stream));
        });
        match rx.recv_timeout(limit) {
            Ok(result) => result.map_err(InvokeError::Service),
            Err(_) => Err(InvokeError::Timeout),
        }
    }

    /// 处理一条已建连流：握手鉴权 → 读请求帧 → 服务端口 → 按配置下发同步响应帧或逐片段帧。
    pub fn handle_stream(&self, stream: &mut TcpStream) -> Result<()> {
        self.gate.check_stream(stream)?;
        let payload = read_prefixed(stream)?;
        let (mut req, consumed) = GenerateRequest::decode(&payload)?;
        if consumed != payload.len() {
            return Err(FrameError::Format(
                "serve request frame trailing bytes".into(),
            ));
        }
        self.clamp_tokens(&mut req);

        match self.invoke(&req, self.config.stream).map_err(|e| match e {
            InvokeError::Timeout => FrameError::InvalidState("serve request timeout".into()),
            InvokeError::Service(e) => e,
        })? {
            Outcome::Stream(chunks) => {
                for chunk in &chunks {
                    write_prefixed(stream, &chunk.encode())?;
                }
            }
            Outcome::Sync(resp) => write_prefixed(stream, &resp.encode())?,
        }
        Ok(())
    }

    /// 处理一条 HTTP/1.1 连接：路由查表 → 鉴权（`/health` 除外）→ 请求体映射 → 服务端口 →
    /// JSON 同步响应或 SSE 分块流。未知路径 404、方法不符 405、请求体不合法 400、服务失败 500，
    /// 均以 JSON 错误体回包，不再以断连表达请求错误。
    pub fn handle_http(&self, stream: &mut TcpStream) -> Result<()> {
        let request = read_http_request(stream)?;
        write_all(stream, &self.respond(&request).encode())
    }

    /// 单条 HTTP 请求 → 响应；状态码口径见 [`handle_http`](Self::handle_http)。
    fn respond(&self, request: &HttpRequest) -> HttpResponse {
        let path = request.path.split('?').next().unwrap_or("");
        let Some(route) = route(request.method, path) else {
            return match allowed_method(path) {
                Some(allow) => HttpResponse {
                    status: 405,
                    reason: "METHOD NOT ALLOWED".into(),
                    headers: vec![
                        ("allow".into(), allow.into()),
                        ("content-type".into(), "application/json".into()),
                    ],
                    body: error_body("method_not_allowed", path).into_bytes(),
                },
                None => error_response(
                    404,
                    "not_found",
                    &format!("no route for {} {path}", request.method.as_str()),
                ),
            };
        };
        if route != Route::Health && self.gate.check(authorization(request)).is_err() {
            return HttpResponse {
                status: 401,
                reason: "UNAUTHORIZED".into(),
                headers: vec![("www-authenticate".into(), "Bearer".into())],
                body: Vec::new(),
            };
        }
        match route {
            Route::Health => {
                let weights = lock_mutex(self.service.lock())
                    .map(|service| service.weight_provenance())
                    .unwrap_or("unknown");
                json_response(200, &format!(r#"{{"status":"ok","weights":"{weights}"}}"#))
            }
            Route::Models => json_response(200, &openai::models_json(&self.config.model)),
            Route::Generate => GenerateRequest::from_json(&request.body).map_or_else(
                |e| error_response(400, "invalid_request_error", &e.to_string()),
                |mut req| self.generate(Wire::Native, &mut req, self.config.stream),
            ),
            Route::External(api) => api.request(&request.body).map_or_else(
                |e| error_response(400, "invalid_request_error", &e.to_string()),
                |mut ask| {
                    self.generate(
                        Wire::External(api),
                        &mut ask.generate,
                        ask.stream.unwrap_or(self.config.stream),
                    )
                },
            ),
        }
    }

    /// 生成并按线格式编码：同步走 JSON 体，流式走 SSE 分块流；服务失败回 500。
    fn generate(&self, wire: Wire, req: &mut GenerateRequest, stream: bool) -> HttpResponse {
        self.clamp_tokens(req);
        match self.invoke(req, stream) {
            Ok(Outcome::Sync(resp)) => json_response(200, &wire.sync(&resp, &self.config.model)),
            Ok(Outcome::Stream(chunks)) => sse_response(&wire.frames(&chunks, &self.config.model)),
            Err(InvokeError::Timeout) => {
                error_response(504, "timeout_error", "inference request timed out")
            }
            Err(InvokeError::Service(e)) => error_response(500, "internal_error", &e.to_string()),
        }
    }
}

/// 外部路由：`/health` 免鉴权，其余先过鉴权闸门。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Health,
    Models,
    Generate,
    External(Api),
}

/// 响应线格式：原生生成的 `request_id/tokens/text/finished` JSON 与 `event: chunk` 帧，
/// 或 OpenAI 兼容补全体与 `data:` 帧（见 [`openai`]）。
#[derive(Clone, Copy)]
enum Wire {
    Native,
    External(Api),
}

impl Wire {
    fn sync(self, resp: &GenerateResponse, model: &str) -> String {
        match self {
            Self::Native => resp.encode_json(),
            Self::External(api) => api.sync_json(resp.request_id, model, resp),
        }
    }

    fn frames(self, chunks: &[StreamChunk], model: &str) -> Vec<String> {
        match self {
            Self::Native => chunks.iter().map(StreamChunk::encode_sse).collect(),
            Self::External(api) => api.sse_frames(
                chunks.first().map_or(0, |chunk| chunk.request_id),
                model,
                chunks,
            ),
        }
    }
}

/// 路由表：路径 → 允许的方法。单表同时驱动分发与 405 的 `Allow` 头。
const ROUTES: &[(&str, &str)] = &[
    ("/health", "GET"),
    ("/v1/models", "GET"),
    ("/v1/completions", "POST"),
    ("/v1/chat/completions", "POST"),
    ("/generate", "POST"),
    ("/v1/generate", "POST"),
];

fn allowed_method(path: &str) -> Option<&'static str> {
    ROUTES
        .iter()
        .find(|(route, _)| *route == path)
        .map(|(_, method)| *method)
}

/// 方法 + 路径 → 路由；路径未登记或方法不符返 `None`。
fn route(method: HttpMethod, path: &str) -> Option<Route> {
    if allowed_method(path)? != method.as_str() {
        return None;
    }
    Some(match path {
        "/health" => Route::Health,
        "/v1/models" => Route::Models,
        "/v1/completions" => Route::External(Api::Completion),
        "/v1/chat/completions" => Route::External(Api::Chat),
        _ => Route::Generate,
    })
}

/// JSON 错误体：`{"error":{"type","message"}}`。
fn error_body(kind: &str, message: &str) -> String {
    let error = Json::Obj(HashMap::from([
        ("type".into(), Json::Str(kind.into())),
        ("message".into(), Json::Str(message.into())),
    ]));
    json::encode(&Json::Obj(HashMap::from([("error".into(), error)])))
}

fn json_response(status: u16, body: &str) -> HttpResponse {
    let reason = match status {
        200 => "OK",
        400 => "BAD REQUEST",
        404 => "NOT FOUND",
        _ => "INTERNAL SERVER ERROR",
    };
    HttpResponse {
        status,
        reason: reason.into(),
        headers: vec![("content-type".into(), "application/json".into())],
        body: body.as_bytes().to_vec(),
    }
}

fn error_response(status: u16, kind: &str, message: &str) -> HttpResponse {
    json_response(status, &error_body(kind, message))
}

/// SSE 分块流响应：各帧逐个 `encode_chunk`，末尾零长度终止块。
fn sse_response(frames: &[String]) -> HttpResponse {
    let mut body = Vec::new();
    for frame in frames {
        body.extend_from_slice(&encode_chunk(frame.as_bytes()));
    }
    body.extend_from_slice(chunked_terminator());
    HttpResponse {
        status: 200,
        reason: "OK".into(),
        headers: vec![
            ("content-type".into(), "text/event-stream".into()),
            ("transfer-encoding".into(), "chunked".into()),
        ],
        body,
    }
}

/// 取 HTTP `Authorization` 头值（大小写不敏感）。
fn authorization(request: &HttpRequest) -> Option<&str> {
    request
        .headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("authorization"))
        .map(|(_, value)| value.as_str())
}

/// peek 首行判别 HTTP/1.1：首段为 HTTP 方法词即走 HTTP 通道；前缀帧首段为大端长度，不匹配。
fn looks_http(stream: &TcpStream) -> bool {
    let mut buf = [0u8; 8];
    match stream.peek(&mut buf) {
        Ok(0) | Err(_) => false,
        Ok(_) => {
            let head = String::from_utf8_lossy(&buf);
            ["GET", "POST", "PUT", "DELETE"]
                .iter()
                .any(|method| head.starts_with(method))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::wire::read_chunked_body;
    use llm::dtype::DType;
    use llm::engine::model::Model;
    use llm::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use llm::engine::sampler::SamplingConfig;
    use llm::engine::tokenizer::{Tokenizer, TokenizerConfig};
    use llm::engine::Engine;
    use llm::identity::DeviceId;
    use llm::profile::EngineConfig;
    use llm::profile::ProfileConfig;
    use llm::shape::Shape;
    use llm::std::stream::read_head;
    use llm::std::toml::parse;
    use llm::storage::Storage;
    use llm::tensor::TensorView;
    use std::io::Read;

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    /// 测试夹具：port=0 起服务器并回环对接。`NET_LOCK` 守卫随返回值带出，测试体期间持有
    /// （防止端口扫描 / 并行冲突）；配置差异点由调用方先行构造 `ServeConfig`。
    fn loopback_server(
        config: ServeConfig,
    ) -> (
        std::sync::MutexGuard<'static, ()>,
        TcpStream,
        TcpStream,
        TcpServer<EngineService>,
    ) {
        let guard = NET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let engine = test_engine();
        let server = TcpServer::bind(config, EngineService::new(engine)).expect("server");
        let (client, server_stream) = loopback_pair();
        (guard, client, server_stream, server)
    }
    /// 鉴权回环服务器：`loopback_server` 的 api_key="secret" 变体，五处样板收敛。
    fn loopback_auth() -> (
        std::sync::MutexGuard<'static, ()>,
        TcpStream,
        TcpStream,
        TcpServer<EngineService>,
    ) {
        loopback_server(ServeConfig {
            stream: false,
            port: 0,
            api_key: Some("secret".into()),
            ..Default::default()
        })
    }

    /// 生成请求夹具：prompt "the dog" + 上限 2 token，五处样板收敛。
    fn dog_req() -> GenerateRequest {
        GenerateRequest {
            prompt: "the dog".into(),
            sampling: SamplingConfig {
                max_new_tokens: 2,
                ..Default::default()
            },
        }
    }

    /// 测试侧读一条 HTTP 响应：收头块 → `Content-Length` 定长体或 `chunked` 分块流 → 构造响应。
    fn read_http_response(read: &mut TcpStream) -> Result<HttpResponse> {
        let head = read_head(read, 16 * 1024, "resp")?;
        let first_line_end = head
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| FrameError::Format("resp: missing status line".into()))?;
        let status_line = head[..first_line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&head[..first_line_end]);
        let mut parts = status_line.split(|b| *b == b' ').filter(|p| !p.is_empty());
        let _version = parts.next();
        let status: u16 = String::from_utf8_lossy(parts.next().unwrap_or(&[]))
            .trim()
            .parse()
            .map_err(|_| FrameError::Format("resp: bad status code".into()))?;
        let reason = parts
            .map(|p| String::from_utf8_lossy(p).trim().to_string())
            .collect::<Vec<_>>()
            .join(" ");

        let mut headers: Vec<(String, String)> = Vec::new();
        for line in head[first_line_end + 1..].split(|b| *b == b'\n') {
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                continue;
            };
            let (k, v) = line.split_at(colon);
            headers.push((
                String::from_utf8_lossy(k).trim().to_string(),
                String::from_utf8_lossy(v[1..].trim_ascii())
                    .trim()
                    .to_string(),
            ));
        }
        let chunked = headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.trim().eq_ignore_ascii_case("chunked")
        });
        let body = if chunked {
            read_chunked_body(read)?
        } else {
            let body_len = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .map(|(_, v)| v.parse().unwrap_or(0))
                .unwrap_or(0);
            let mut body = vec![0u8; body_len];
            if body_len > 0 {
                Read::read_exact(read, &mut body)
                    .map_err(|e| FrameError::Internal(format!("resp read body {e}")))?;
            }
            body
        };
        Ok(HttpResponse {
            status,
            reason,
            headers,
            body,
        })
    }

    fn sample_chunk(request_id: u64, token: u32, text: &str, finished: bool) -> StreamChunk {
        StreamChunk {
            request_id,
            token,
            text: text.to_string(),
            finished,
        }
    }

    llm::rstest!(sse_roundtrip_preserves_chunk_fields, [] {
        let chunk = sample_chunk(7, 42, "the dog", false);
        let frame = chunk.encode_sse();
        let decoded = StreamChunk::decode_sse(&frame).expect("sse decodes");
        assert_eq!(decoded, chunk);
    });

    llm::rstest!(sse_roundtrip_keeps_escaped_newline_in_text, [] {
        let chunk = sample_chunk(3, 9, "line one\nline two", true);
        let decoded = StreamChunk::decode_sse(&chunk.encode_sse()).expect("sse decodes");
        assert_eq!(decoded.text, "line one\nline two");
        assert!(decoded.finished);
    });

    llm::rstest!(sse_rejects_frame_without_data_line, [] {
        let err = StreamChunk::decode_sse("event: chunk\r\nid: 1\r\n\r\n");
        assert!(err.is_err());
    });

    llm::rstest!(sse_decode_joins_multiple_data_lines_with_lf, [] {
        // 外部服务端把同一 JSON 片段拆到连续两行 `data:`，解码按规范以 LF 拼接还原。
        let frame = "event: chunk\r\nid: 5\r\ndata: {\"request_id\":5,\"token\":7,\r\ndata: \"text\":\"split\",\"finished\":false}\r\n\r\n";
        let decoded = StreamChunk::decode_sse(frame).expect("sse decodes multi-line");
        assert_eq!(decoded.request_id, 5);
        assert_eq!(decoded.token, 7);
        assert_eq!(decoded.text, "split");
        assert!(!decoded.finished);
    });

    llm::rstest!(sse_decode_accepts_data_colon_without_space, [] {
        let frame = "event: chunk\r\nid: 2\r\ndata:{\"request_id\":2,\"token\":3,\"text\":\"x\",\"finished\":true}\r\n\r\n";
        let decoded = StreamChunk::decode_sse(frame).expect("sse decodes no-space");
        assert_eq!(decoded.token, 3);
        assert!(decoded.finished);
    });

    llm::rstest!(state_transition_allows_declared_path_only, [] {
        let mut conn = PeerConnection::new(0);
        assert_eq!(conn.state(), ConnState::Disconnected);
        conn.attach(loopback_pair().0).expect("attach");
        assert_eq!(conn.state(), ConnState::Handshaking);
        conn.mark_connected().expect("connected");
        conn.half_close().expect("half");
        conn.close();
        assert_eq!(conn.state(), ConnState::Closed);

        let mut bad = PeerConnection::new(1);
        // Connected 不能回退到 Handshaking。
        bad.attach(loopback_pair().0).expect("attach");
        bad.mark_connected().expect("connected");
        assert!(bad.mark_connected().is_err());
    });

    llm::rstest!(table_rejects_unknown_peer_and_bad_coords, [] {
        let table = ConnectionTable::new(0, 2).expect("table");
        assert!(table.is_connected(2).is_err());
        assert!(ConnectionTable::new(2, 2).is_err());
        assert!(ConnectionTable::new(0, 0).is_err());
    });

    llm::rstest!(handshake_validates_world_and_rank_then_message_roundtrip, [] {
        let (a, b) = loopback_pair();
        let left = ConnectionTable::new(0, 2).expect("left");
        let right = ConnectionTable::new(1, 2).expect("right");
        left.establish(1, a).expect("left establish");
        right.establish(0, b).expect("right establish");

        // 世界坐标不一致的 Hello 被拒。
        let stale = Envelope {
            id: 0,
            src: 1,
            dst: 0,
            kind: MessageKind::Hello,
            payload: hello_payload(1, 3),
        };
        assert!(left.accept_hello(&stale).is_err());

        let hello = right.hello_envelope(0);
        left.accept_hello(&hello).expect("accept hello");
        left.complete_handshake(1).expect("left connected");
        right.complete_handshake(0).expect("right connected");

        let msg = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1, 2, 3],
        };
        let expected = msg.clone();
        let sc = std::thread::spawn(move || left.send(1, &msg).expect("send"));
        let received = right.recv(0).expect("recv");
        sc.join().expect("join");
        assert_eq!(received, expected);
    });

    llm::rstest!(send_rejected_before_handshake_and_after_disconnect, [] {
        let (a, b) = loopback_pair();
        let left = ConnectionTable::new(0, 2).expect("left");
        let right = ConnectionTable::new(1, 2).expect("right");
        left.establish(1, a).expect("left establish");
        right.establish(0, b).expect("right establish");

        let msg = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![],
        };
        // 未完成握手：拒绝收发。
        assert!(left.send(1, &msg).is_err());

        left.complete_handshake(1).expect("connected");
        right.complete_handshake(0).expect("connected");
        left.disconnect(1).expect("disconnect");
        assert!(left.send(1, &msg).is_err());
    });

    llm::rstest!(connection_slots_isolate_concurrent_peers, [] {
        let (a1, b1) = loopback_pair();
        let (a2, c2) = loopback_pair();
        let left = ConnectionTable::new(0, 3).expect("left");
        let peer1 = ConnectionTable::new(1, 3).expect("peer1");
        let peer2 = ConnectionTable::new(2, 3).expect("peer2");
        left.establish(1, a1).expect("est 1");
        peer1.establish(0, b1).expect("est p1");
        left.establish(2, a2).expect("est 2");
        peer2.establish(0, c2).expect("est p2");
        left.complete_handshake(1).expect("hs 1");
        peer1.complete_handshake(0).expect("hs p1");
        left.complete_handshake(2).expect("hs 2");
        peer2.complete_handshake(0).expect("hs p2");

        let m1 = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![11],
        };
        let m2 = Envelope {
            id: 2,
            src: 0,
            dst: 2,
            kind: MessageKind::Request,
            payload: vec![22],
        };

        // 同表两 peer 槽并发发送：每槽独立锁，互不阻塞；各自对端独立收帧。
        std::thread::scope(|s| {
            let h1 = s.spawn(|| left.send(1, &m1));
            let h2 = s.spawn(|| left.send(2, &m2));
            let r1 = peer1.recv(0).expect("recv p1");
            let r2 = peer2.recv(0).expect("recv p2");
            h1.join().expect("j1").expect("send1");
            h2.join().expect("j2").expect("send2");
            assert_eq!(r1, m1);
            assert_eq!(r2, m2);
        });
    });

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
            EngineConfig::default(),
            kv,
            Box::new(FixedModel { pick: 1 }),
            Box::new(tokenizer),
        )
    }

    llm::rstest!(tcp_stream_reports_sync_response_over_frame, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        });

        let req = dog_req();
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_prefixed(&mut client, &payload)?;
            let resp_payload = read_prefixed(&mut client)?;
            let (resp, consumed) = GenerateResponse::decode(&resp_payload)?;
            assert_eq!(consumed, resp_payload.len());
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.tokens, vec![1, 1]);
        assert!(resp.finished);
    });

    llm::rstest!(tcp_stream_rejects_missing_handshake_token, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_auth();

        let req = dog_req();
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<()> {
            write_prefixed(&mut client, &payload)?;
            Ok(())
        });
        assert!(server.handle_stream(&mut server_stream).is_err());
        let _ = handle.join();
    });

    llm::rstest!(tcp_stream_rejects_wrong_handshake_token, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_auth();

        let req = dog_req();
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<()> {
            write_prefixed(&mut client, b"wrong")?;
            write_prefixed(&mut client, &payload)?;
            Ok(())
        });
        assert!(server.handle_stream(&mut server_stream).is_err());
        let _ = handle.join();
    });

    llm::rstest!(tcp_stream_accepts_valid_handshake_token, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_auth();

        let req = dog_req();
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_prefixed(&mut client, b"secret")?;
            write_prefixed(&mut client, &payload)?;
            let resp_payload = read_prefixed(&mut client)?;
            let (resp, consumed) = GenerateResponse::decode(&resp_payload)?;
            assert_eq!(consumed, resp_payload.len());
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.tokens, vec![1, 1]);
        assert!(resp.finished);
    });

    llm::rstest!(serve_shipped_engine_responds_over_frame, [] {
        let _guard = NET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let profile = ProfileConfig::load_shipped().expect("profile");
        let engine = Engine::assemble_engine(&profile).expect("shipped engine assembles");
        let config = ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        };
        let server = TcpServer::bind(config, EngineService::new(engine)).expect("server");
        let (mut client, mut server_stream) = loopback_pair();

        let req = dog_req();
        let payload = req.encode();
        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_prefixed(&mut client, &payload)?;
            let resp_payload = read_prefixed(&mut client)?;
            let (resp, consumed) = GenerateResponse::decode(&resp_payload)?;
            assert_eq!(consumed, resp_payload.len());
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert!(resp.tokens.len() <= 2);
        assert!(resp.tokens.iter().all(|&t| t < 16));
    });

    llm::rstest!(tcp_http_responds_json_over_post, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        });

        let body = r#"{"prompt":"the dog","sampling":{"max_new_tokens":2}}"#;
        let head = format!("POST /generate HTTP/1.1\r\ncontent-length: {}\r\n\r\n", body.len());
        let mut request = head.into_bytes();
        request.extend_from_slice(body.as_bytes());

        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &request)?;
            read_http_response(&mut client)
        });
        server.handle_http(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.status, 200);
        assert_eq!(
            resp.header("content-type"),
            Some("application/json")
        );
        let value = json::parse(std::str::from_utf8(&resp.body).expect("utf8")).expect("json");
        let tokens: Vec<u32> = value
            .get("tokens")
            .and_then(Json::as_arr)
            .expect("tokens")
            .iter()
            .map(|t| t.as_usize().expect("token") as u32)
            .collect();
        assert_eq!(tokens, vec![1, 1]);
    });

    llm::rstest!(tcp_http_rejects_missing_bearer_with_401, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_auth();

        let body = r#"{"prompt":"the dog","sampling":{"max_new_tokens":2}}"#;
        let head = format!("POST /generate HTTP/1.1\r\ncontent-length: {}\r\n\r\n", body.len());
        let mut request = head.into_bytes();
        request.extend_from_slice(body.as_bytes());

        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &request)?;
            read_http_response(&mut client)
        });
        server.handle_http(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.status, 401);
    });

    llm::rstest!(tcp_http_accepts_valid_bearer_token, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_auth();

        let body = r#"{"prompt":"the dog","sampling":{"max_new_tokens":2}}"#;
        let head = format!(
            "POST /generate HTTP/1.1\r\nauthorization: Bearer secret\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let mut request = head.into_bytes();
        request.extend_from_slice(body.as_bytes());

        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &request)?;
            read_http_response(&mut client)
        });
        server.handle_http(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.status, 200);
    });

    /// 回环一发一收：客户端写请求读响应，服务端同步处理一条 HTTP 连接。
    fn http_roundtrip<S: InferenceService + 'static>(
        server: &TcpServer<S>,
        streams: (TcpStream, TcpStream),
        request: Vec<u8>,
    ) -> HttpResponse {
        let (mut client, mut server_stream) = streams;
        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &request)?;
            read_http_response(&mut client)
        });
        server.handle_http(&mut server_stream).expect("handle");
        handle.join().expect("join").expect("client")
    }

    /// 按 `method path` 与可选 bearer / 请求体拼一条 HTTP/1.1 请求。
    fn http_request(method: &str, path: &str, bearer: Option<&str>, body: &str) -> Vec<u8> {
        let mut head = format!("{method} {path} HTTP/1.1\r\n");
        if let Some(token) = bearer {
            head.push_str(&format!("authorization: Bearer {token}\r\n"));
        }
        head.push_str(&format!("content-length: {}\r\n\r\n", body.len()));
        let mut request = head.into_bytes();
        request.extend_from_slice(body.as_bytes());
        request
    }

    fn body_text(resp: &HttpResponse) -> String {
        String::from_utf8_lossy(&resp.body).into_owned()
    }

    llm::rstest!(http_routes_health_models_and_external_apis, [] {
        let (_guard, client, server_stream, server) = loopback_server(ServeConfig {
            stream: false,
            port: 0,
            model: "llm-test".into(),
            ..Default::default()
        });
        let health = http_roundtrip(&server, (client, server_stream), http_request("GET", "/health", None, ""));
        assert_eq!(health.status, 200);
        assert_eq!(body_text(&health), r#"{"status":"ok","weights":"reference"}"#);

        let models = http_roundtrip(
            &server,
            loopback_pair(),
            http_request("GET", "/v1/models?x=1", None, ""),
        );
        assert_eq!(models.status, 200);
        assert!(body_text(&models).contains(r#""id":"llm-test""#), "{}", body_text(&models));

        let completion = http_roundtrip(
            &server,
            loopback_pair(),
            http_request(
                "POST",
                "/v1/completions",
                None,
                r#"{"prompt":"the dog","max_tokens":2}"#,
            ),
        );
        assert_eq!(completion.status, 200);
        assert_eq!(completion.header("content-type"), Some("application/json"));
        let text = body_text(&completion);
        assert!(text.contains(r#""object":"text_completion""#), "{text}");
        assert!(text.contains(r#""model":"llm-test""#));
        assert!(text.contains(r#""finish_reason":"stop""#));

        let chat = http_roundtrip(
            &server,
            loopback_pair(),
            http_request(
                "POST",
                "/v1/chat/completions",
                None,
                r#"{"messages":[{"role":"user","content":"the dog"}],"max_tokens":2}"#,
            ),
        );
        assert_eq!(chat.status, 200);
        assert!(body_text(&chat).contains(r#""object":"chat.completion""#));
    });

    llm::rstest!(http_external_stream_emits_openai_chunks_and_done, [] {
        // 部署档缺省流式：请求级 `stream` 覆盖为同步则回 JSON 体。
        let (_guard, client, server_stream, server) = loopback_server(ServeConfig {
            port: 0,
            ..Default::default()
        });
        let streamed = http_roundtrip(
            &server,
            (client, server_stream),
            http_request(
                "POST",
                "/v1/chat/completions",
                None,
                r#"{"messages":[{"role":"user","content":"the dog"}],"max_tokens":2,"stream":true}"#,
            ),
        );
        assert_eq!(streamed.status, 200);
        assert_eq!(streamed.header("content-type"), Some("text/event-stream"));
        let frames = body_text(&streamed);
        assert!(frames.contains("data: {\"choices\""), "{frames}");
        assert!(frames.contains("\"id\":\"chatcmpl-"), "{frames}");
        assert!(frames.contains(r#""object":"chat.completion.chunk""#));
        assert!(frames.ends_with("data: [DONE]\n\n"), "{frames}");

        let synced = http_roundtrip(
            &server,
            loopback_pair(),
            http_request(
                "POST",
                "/v1/completions",
                None,
                r#"{"prompt":"the dog","max_tokens":2,"stream":false}"#,
            ),
        );
        assert_eq!(synced.header("content-type"), Some("application/json"));
        assert!(body_text(&synced).contains(r#""object":"text_completion""#));
    });

    llm::rstest!(http_route_errors_use_json_status_codes, [] {
        let (_guard, client, server_stream, server) = loopback_server(ServeConfig {
            port: 0,
            ..Default::default()
        });
        let unknown = http_roundtrip(&server, (client, server_stream), http_request("GET", "/nope", None, ""));
        assert_eq!(unknown.status, 404);
        assert!(body_text(&unknown).contains(r#""type":"not_found""#));

        let wrong_method = http_roundtrip(
            &server,
            loopback_pair(),
            http_request("GET", "/generate", None, ""),
        );
        assert_eq!(wrong_method.status, 405);
        assert_eq!(wrong_method.header("allow"), Some("POST"));

        let malformed = http_roundtrip(
            &server,
            loopback_pair(),
            http_request("POST", "/v1/completions", None, "{}"),
        );
        assert_eq!(malformed.status, 400);
        assert!(body_text(&malformed).contains(r#""type":"invalid_request_error""#));
    });

    llm::rstest!(http_health_bypasses_auth_but_models_requires_bearer, [] {
        let (_guard, client, server_stream, server) = loopback_auth();
        let health = http_roundtrip(&server, (client, server_stream), http_request("GET", "/health", None, ""));
        assert_eq!(health.status, 200);

        let denied = http_roundtrip(
            &server,
            loopback_pair(),
            http_request("GET", "/v1/models", None, ""),
        );
        assert_eq!(denied.status, 401);

        let granted = http_roundtrip(
            &server,
            loopback_pair(),
            http_request("GET", "/v1/models", Some("secret"), ""),
        );
        assert_eq!(granted.status, 200);
    });

    llm::rstest!(tcp_http_stream_emits_chunked_sse_frames, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: true,
            port: 0,
            ..Default::default()
        });

        let body = r#"{"prompt":"the","sampling":{"max_new_tokens":2}}"#;
        let head = format!("POST /generate HTTP/1.1\r\ncontent-length: {}\r\n\r\n", body.len());
        let mut request = head.into_bytes();
        request.extend_from_slice(body.as_bytes());

        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &request)?;
            read_http_response(&mut client)
        });
        server.handle_http(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.header("transfer-encoding"), Some("chunked"));
        // chunked 还原体为两帧 SSE 拼接，按空行拆帧逐帧回解。
        let text = std::str::from_utf8(&resp.body).expect("utf8");
        let frames: Vec<&str> = text.split("\r\n\r\n").filter(|f| !f.is_empty()).collect();
        assert_eq!(frames.len(), 2);
        let first = StreamChunk::decode_sse(frames[0]).expect("first sse");
        let last = StreamChunk::decode_sse(frames[1]).expect("last sse");
        assert!(!first.finished);
        assert!(last.finished);
    });

    llm::rstest!(tcp_stream_emits_one_frame_per_stream_chunk, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: true,
            port: 0,
            ..Default::default()
        });

        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: SamplingConfig {
                max_new_tokens: 2,
                ..Default::default()
            },
        };
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<Vec<StreamChunk>> {
            write_prefixed(&mut client, &payload)?;
            let mut chunks = Vec::new();
            for _ in 0..2 {
                let frame = read_prefixed(&mut client)?;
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

    llm::rstest!(server_clamps_request_to_config_max_tokens, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: false,
            max_tokens: 1,
            port: 0,
            ..Default::default()
        });

        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: SamplingConfig {
                max_new_tokens: 3,
                ..Default::default()
            },
        };
        let payload = req.encode();

        let handle = std::thread::spawn(move || -> Result<GenerateResponse> {
            write_prefixed(&mut client, &payload)?;
            let resp_payload = read_prefixed(&mut client)?;
            let (resp, _) = GenerateResponse::decode(&resp_payload)?;
            Ok(resp)
        });
        server.handle_stream(&mut server_stream).expect("handle");
        let resp = handle.join().expect("join").expect("client");
        assert!(resp.tokens.len() <= 1, "服务端 max_tokens 钳制生效");
    });

    llm::rstest!(tcp_rejects_request_frame_with_trailing_bytes, [] {
        let (_guard, mut client, mut server_stream, server) = loopback_server(ServeConfig {
            stream: false,
            port: 0,
            ..Default::default()
        });

        let req = GenerateRequest {
            prompt: "x".into(),
            sampling: Default::default(),
        };
        let mut payload = req.encode();
        payload.push(0u8); // 尾随字节：帧长度与载荷消费不一致

        let handle = std::thread::spawn(move || {
            write_prefixed(&mut client, &payload).expect("write");
            // 服务端格式错误直接拒绝、不回写；对端不阻塞在读上，线程随写结束收尾。
        });
        let result = server.handle_stream(&mut server_stream);
        handle.join().expect("join");
        assert!(result.is_err(), "trailing bytes rejected");
    });

    // ── 线帧 DTO 往返 ──────────────────────────────────────────────────────

    llm::rstest!(request_roundtrip_preserves_prompt_and_sampling, [] {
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
        let bytes = req.encode();
        let (decoded, consumed) = GenerateRequest::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, req);
    });

    llm::rstest!(request_json_decodes_prompt_and_sampling, [] {
        let body = r#"{"prompt":"the dog","sampling":{"temperature":0.7,"top_k":40,"top_p":0.95,"max_new_tokens":12,"stop":[1,2,3]}}"#;
        let decoded = GenerateRequest::from_json(body.as_bytes()).expect("json request");
        assert_eq!(decoded.prompt, "the dog");
        assert_eq!(decoded.sampling.temperature, 0.7f32);
        assert_eq!(decoded.sampling.top_k, 40);
        assert_eq!(decoded.sampling.top_p, 0.95f32);
        assert_eq!(decoded.sampling.max_new_tokens, 12);
        assert_eq!(decoded.sampling.stop, vec![1, 2, 3]);
    });

    llm::rstest!(request_json_defaults_sampling_when_absent, [] {
        let body = r#"{"prompt":"hi"}"#;
        let decoded = GenerateRequest::from_json(body.as_bytes()).expect("json request");
        assert_eq!(decoded.prompt, "hi");
        assert_eq!(decoded.sampling, SamplingConfig::default());
    });

    llm::rstest!(request_json_rejects_missing_prompt, [] {
        let body = r#"{"sampling":{"top_k":4}}"#;
        assert!(GenerateRequest::from_json(body.as_bytes()).is_err());
    });

    llm::rstest!(request_json_rejects_stop_out_of_u32, [] {
        let body = r#"{"prompt":"x","sampling":{"stop":[4294967296]}}"#;
        assert!(GenerateRequest::from_json(body.as_bytes()).is_err());
    });

    llm::rstest!(response_roundtrip_preserves_tokens_and_text, [] {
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

    llm::rstest!(response_json_roundtrip_preserves_fields, [] {
        let resp = GenerateResponse {
            request_id: 9,
            tokens: vec![4, 5, 6],
            text: "hello".into(),
            finished: true,
        };
        let value = json::parse(&resp.encode_json()).expect("json");
        assert_eq!(value.get("request_id").and_then(Json::as_usize), Some(9));
        let tokens: Vec<u32> = value
            .get("tokens")
            .and_then(Json::as_arr)
            .expect("tokens")
            .iter()
            .map(|t| t.as_usize().expect("token") as u32)
            .collect();
        assert_eq!(tokens, vec![4, 5, 6]);
        assert_eq!(value.get("text").and_then(Json::as_str), Some("hello"));
        assert!(matches!(value.get("finished"), Some(Json::Bool(true))));
    });

    llm::rstest!(chunk_roundtrip_preserves_token_and_finished, [] {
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

    llm::rstest!(decode_rejects_truncated_frame, [] {
        let req = GenerateRequest {
            prompt: "x".into(),
            sampling: SamplingConfig::default(),
        };
        let bytes = req.encode();
        assert!(GenerateRequest::decode(&bytes[..bytes.len() - 3]).is_err());
    });

    llm::rstest!(decode_rejects_non_utf8_text, [] {
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend([0xFFu8, 0xFE]);
        assert!(Cursor::le(&bytes, "serve").text_len_u64().is_err());
    });

    // ── 部署档装配与不变量 ───────────────────────────────────────────────────

    llm::rstest!(serve_config_parses_known_keys_and_defaults, [] {
        let table = parse(
            r#"
            port = 9090
            max_tokens = 256
            stream = false
            api_key = "secret"
            max_connections = 4
            "#,
        )
        .expect("toml");
        let config = ServeConfig::from_table(&table).expect("config");
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 9090);
        assert_eq!(config.max_tokens, 256);
        assert!(!config.stream);
        assert_eq!(config.api_key.as_deref(), Some("secret"));
        assert_eq!(config.max_connections, 4);
        assert_eq!(config.bind_addr(), "127.0.0.1:9090");
    });

    llm::rstest!(serve_config_rejects_unknown_key, [] {
        let table = parse(
            r#"
            port = 8080
            workers = 4
            "#,
        )
        .expect("toml");
        assert!(ServeConfig::from_table(&table).is_err());
    });

    llm::rstest!(serve_config_rejects_empty_host_and_zero_tokens, [] {
        let empty_host = ServeConfig {
            host: "   ".into(),
            ..Default::default()
        };
        assert!(empty_host.validate().is_err());
        let zero_tokens = ServeConfig {
            max_tokens: 0,
            ..Default::default()
        };
        assert!(zero_tokens.validate().is_err());
    });

    llm::rstest!(serve_config_rejects_port_out_of_range, [] {
        let table = parse(r#"port = 70000"#).expect("toml");
        assert!(ServeConfig::from_table(&table).is_err());
    });

    llm::rstest!(auth_open_when_no_key_configured, [] {
        let gate = AuthGate::from_config(&ServeConfig::default());
        assert!(gate.check(None).is_ok());
        assert!(gate.check(Some("Bearer x")).is_ok());
    });

    llm::rstest!(auth_accepts_bearer_and_raw_token, [] {
        let config = ServeConfig {
            api_key: Some("secret".into()),
            ..Default::default()
        };
        let gate = AuthGate::from_config(&config);
        assert!(gate.check(Some("Bearer secret")).is_ok());
        assert!(gate.check(Some("secret")).is_ok());
    });

    llm::rstest!(auth_rejects_missing_and_wrong_token, [] {
        let config = ServeConfig {
            api_key: Some("secret".into()),
            ..Default::default()
        };
        let gate = AuthGate::from_config(&config);
        assert!(gate.check(None).is_err());
        let err = gate.check(Some("Bearer wrong")).expect_err("mismatch");
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    llm::rstest!(limiter_rejects_when_full_and_releases_on_drop, [] {
        let limiter = ConnLimiter::new(1);
        let permit = limiter.acquire().expect("first slot");
        assert!(limiter.acquire().is_err());
        drop(permit);
        assert!(limiter.acquire().is_ok());
    });

    llm::rstest!(limiter_zero_is_unlimited, [] {
        let limiter = ConnLimiter::new(0);
        let a = limiter.acquire().expect("one");
        let _b = limiter.acquire().expect("two");
        drop(a);
    });

    // ── 引擎服务适配 ────────────────────────────────────────────────────────

    llm::rstest!(service_generate_aggregates_streamed_tokens, [] {
        let engine = test_engine();
        let mut service = EngineService::new(engine);
        let req = GenerateRequest {
            prompt: "the dog".into(),
            sampling: SamplingConfig {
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

    llm::rstest!(service_stream_emits_one_chunk_per_step, [] {
        let engine = test_engine();
        let mut service = EngineService::new(engine);
        let req = GenerateRequest {
            prompt: "the".into(),
            sampling: SamplingConfig {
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

    llm::rstest!(service_propagates_tokenizer_encode_error, [] {
        struct FailTokenizer;
        impl Tokenizer for FailTokenizer {
            fn encode(&self, _text: &str) -> Result<Vec<u32>> {
                Err(FrameError::InvalidState("encode boom".into()))
            }
            fn decode(&self, _tokens: &[u32]) -> Result<String> {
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
            EngineConfig::default(),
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

    llm::rstest!(service_is_send, [] {
        fn assert_send<T: Send>() {}
        let engine = test_engine();
        let service = EngineService::new(engine);
        assert_send::<EngineService>();
        let _ = service;
    });

    /// 慢服务夹具：固定延迟后产出一个 token，供请求超时与背压的可重复取证。
    struct SlowService {
        delay: std::time::Duration,
    }

    impl InferenceService for SlowService {
        fn generate(&mut self, _req: &GenerateRequest) -> Result<GenerateResponse> {
            std::thread::sleep(self.delay);
            Ok(GenerateResponse {
                request_id: 1,
                tokens: vec![1],
                text: "dog".into(),
                finished: true,
            })
        }

        fn stream(
            &mut self,
            _req: &GenerateRequest,
            on_chunk: &mut dyn FnMut(StreamChunk),
        ) -> Result<()> {
            std::thread::sleep(self.delay);
            on_chunk(StreamChunk {
                request_id: 1,
                token: 1,
                text: "dog".into(),
                finished: true,
            });
            Ok(())
        }
    }

    llm::rstest!(serve_timeout_keys_parse_and_zero_disables, [] {
        let table: Table = toml::from_str("read_timeout_ms = 0\nwrite_timeout_ms = 25\nrequest_timeout_ms = 1250\n")
            .expect("timeout table");
        let config = ServeConfig::from_table(&table).expect("timeout config");
        assert_eq!(
            (config.read_timeout_ms, config.write_timeout_ms, config.request_timeout_ms),
            (0, 25, 1250)
        );
        assert_eq!(
            config.socket_timeouts(),
            (None, Some(std::time::Duration::from_millis(25)))
        );
        assert_eq!(
            config.request_timeout(),
            Some(std::time::Duration::from_millis(1250))
        );
        // 随仓档案三键齐备且均为非零默认（超时不再是缺失能力）。
        let shipped = ServeConfig::load_shipped().expect("shipped serve");
        assert!(shipped.read_timeout_ms > 0 && shipped.write_timeout_ms > 0);
        assert!(shipped.request_timeout_ms > 0);
        let bogus: Table = toml::from_str("bogus_timeout = 1\n").expect("bogus table");
        assert!(ServeConfig::from_table(&bogus).is_err());
    });

    llm::rstest!(serve_read_timeout_closes_idle_connection, [] {
        // 客户端保持连接但不发任何字节：50ms 读超时必须在协议探测后的读取处触发，
        // 而不是让空转连接永久占用一个并发槽。
        let (_guard, _client, server_stream, server) = loopback_server(ServeConfig {
            port: 0,
            read_timeout_ms: 50,
            ..Default::default()
        });
        let start = std::time::Instant::now();
        let err = server.handle(server_stream).expect_err("idle read times out");
        let elapsed = start.elapsed();
        assert!(elapsed >= std::time::Duration::from_millis(40), "{elapsed:?}");
        assert!(elapsed < std::time::Duration::from_secs(5), "{elapsed:?}");
        assert!(!err.to_string().is_empty());
    });

    llm::rstest!(http_request_timeout_returns_504, [] {
        let _guard = NET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let server = TcpServer::bind(
            ServeConfig {
                stream: false,
                port: 0,
                request_timeout_ms: 50,
                ..Default::default()
            },
            SlowService {
                delay: std::time::Duration::from_millis(400),
            },
        )
        .expect("server");
        let resp = http_roundtrip(
            &server,
            loopback_pair(),
            http_request(
                "POST",
                "/v1/completions",
                None,
                r#"{"prompt":"the dog","max_tokens":1}"#,
            ),
        );
        assert_eq!(resp.status, 504);
        assert!(body_text(&resp).contains("timeout_error"), "{}", body_text(&resp));
    });

    llm::rstest!(connection_limit_backpressure_returns_503, [] {
        let (_guard, client, server_stream, server) = loopback_server(ServeConfig {
            port: 0,
            max_connections: 1,
            ..Default::default()
        });
        let permit = server.limiter.acquire().expect("first permit");
        assert!(server.limiter.acquire().is_err(), "second permit rejected");
        let mut client = client;
        let handle = std::thread::spawn(move || -> Result<HttpResponse> {
            write_all(&mut client, &http_request("GET", "/health", None, ""))?;
            read_http_response(&mut client)
        });
        server.reject_overloaded(server_stream);
        let resp = handle.join().expect("join").expect("client");
        assert_eq!(resp.status, 503);
        assert_eq!(resp.header("retry-after"), Some("1"));
        assert!(body_text(&resp).contains("rate_limit_error"));
        drop(permit);
        assert!(server.limiter.acquire().is_ok(), "permit returned on drop");
    });

    llm::rstest!(http_stress_latency_budget, [] {
        // 压测门禁：8 线程 × 16 同步补全（共 128 请求，真实引擎 + 互斥服务端口），
        // 全部 200 且 p99 < 1s；延迟分位数直接打印供台账归档。
        let _guard = NET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let engine = test_engine();
        let server = TcpServer::bind(
            ServeConfig {
                stream: false,
                port: 0,
                ..Default::default()
            },
            EngineService::new(engine),
        )
        .expect("server");
        let server = &server;
        const THREADS: usize = 8;
        const PER_THREAD: usize = 16;
        let mut latencies = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut local = Vec::with_capacity(PER_THREAD);
                        for _ in 0..PER_THREAD {
                            let start = std::time::Instant::now();
                            let resp = http_roundtrip(
                                server,
                                loopback_pair(),
                                http_request(
                                    "POST",
                                    "/v1/completions",
                                    None,
                                    r#"{"prompt":"the dog","max_tokens":2}"#,
                                ),
                            );
                            assert_eq!(resp.status, 200);
                            local.push(start.elapsed().as_micros());
                        }
                        local
                    })
                })
                .collect();
            let mut all = Vec::new();
            for handle in handles {
                all.extend(handle.join().expect("worker"));
            }
            all
        });
        latencies.sort_unstable();
        let p50 = latencies[latencies.len() / 2];
        let p99 = latencies[latencies.len() * 99 / 100];
        println!(
            "[serve-stress] requests={} threads={} p50_us={} p99_us={} max_us={}",
            latencies.len(),
            THREADS,
            p50,
            p99,
            latencies.last().copied().unwrap_or(0)
        );
        assert_eq!(latencies.len(), THREADS * PER_THREAD);
        assert!(p99 < 1_000_000, "p99 regression: {p99}us");
    });

    llm::rstest!(shipped_serve_honors_llm_overlay, [] {
        let shipped = ServeConfig::load_shipped().expect("shipped serve loads");
        let paths = llm::meta::archive_paths();
        let dir = std::env::temp_dir().join(format!("llm-serve-overlay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let user = dir.join("llm.toml");
        std::fs::write(&user, "[serve]\nport = 18080\nmax_tokens = 64\n").expect("user archive");
        let table = overlay_table(&paths.serve, &user, "serve").expect("overlay loads");
        let config = ServeConfig::from_table(&table).expect("serve config");
        assert_eq!(config.host, shipped.host);
        assert_eq!(config.port, 18080);
        assert_eq!(config.max_tokens, 64);
        let _ = std::fs::remove_dir_all(&dir);
    });
}
