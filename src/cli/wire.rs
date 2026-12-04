//! 传输线协议层：RPC 信封、张量帧与极简 HTTP/1.1 编解码。
//!
//! 本层只做自描述字节帧的序列化 / 反序列化，不绑定流类型、不持有连接状态；流阻塞读写与
//! 长度前缀帧复用 lib 基座 [`llm::std::stream`]，字节游标复用 [`llm::std::wire`]。无第三方
//! RPC / HTTP / FFI 依赖，全小端、逐项游标读取，非法输入显式回 [`FrameError`]。

// 线协议与后端先行对拍覆盖；CLI 生产入口装配接线后移除本豁免。
#![allow(dead_code)]

use llm::api::contract::Result;
use llm::dtype::DType;
use llm::identity::DeviceId;
use llm::shape::Shape;
use llm::std::error::FrameError;
use llm::std::stream::read_head;
use llm::std::wire::Cursor;
use llm::storage::Storage;
use llm::tensor::TensorView;
use std::io::Read;

// ── RPC 消息信封 ────────────────────────────────────────────────────────────

/// 线帧魔数（小端 `LLMB`）；收到不符的字节显式拒绝。
const WIRE_MAGIC: u32 = 0x4C4C4D42;
/// 协议版本号；不匹配显式拒绝，不在解析期做静默降级。
const WIRE_VERSION: u32 = 1;

/// 消息语义类型封闭轴。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum MessageKind {
    /// 普通请求。
    #[default]
    Request = 1,
    /// 请求应答。
    Response = 2,
    /// 错误应答（载荷为错误码 + 文案）。
    Error = 3,
    /// 建链握手。
    Hello = 4,
    /// 优雅关闭。
    Close = 5,
    /// 屏障同步。
    Barrier = 6,
    /// 全归约。
    AllReduce = 7,
    /// 全收集。
    AllGather = 8,
    /// 归约散列。
    ReduceScatter = 9,
    /// 广播。
    Broadcast = 10,
}

llm::name_enum!(MessageKind {
    Request => "request",
    Response => "response",
    Error => "error",
    Hello => "hello",
    Close => "close",
    Barrier => "barrier",
    AllReduce => "all_reduce",
    AllGather => "all_gather",
    ReduceScatter => "reduce_scatter",
    Broadcast => "broadcast",
});

impl MessageKind {
    fn tag(self) -> u32 {
        self as u32
    }

    fn from_tag(tag: u32) -> Option<Self> {
        Some(match tag {
            1 => Self::Request,
            2 => Self::Response,
            3 => Self::Error,
            4 => Self::Hello,
            5 => Self::Close,
            6 => Self::Barrier,
            7 => Self::AllReduce,
            8 => Self::AllGather,
            9 => Self::ReduceScatter,
            10 => Self::Broadcast,
            _ => return None,
        })
    }
}

/// 一条自描述 RPC 信封：路由坐标 + 序号 + 类型 + 裸载荷。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    /// 消息序号（请求 / 应答配对键）。
    pub id: u64,
    /// 发送方 rank。
    pub src: u32,
    /// 接收方 rank。
    pub dst: u32,
    pub kind: MessageKind,
    /// 裸载荷（张量帧或错误体等由上层约定）。
    pub payload: Vec<u8>,
}

impl Envelope {
    /// 构造错误应答：`resp_to` 复用请求序号，载荷 = 错误码(u32 LE) + UTF-8 文案。
    pub fn error(resp_to: u64, src: u32, dst: u32, code: u32, message: &str) -> Self {
        let mut payload = Vec::with_capacity(4 + message.len());
        payload.extend(code.to_le_bytes());
        payload.extend_from_slice(message.as_bytes());
        Self {
            id: resp_to,
            src,
            dst,
            kind: MessageKind::Error,
            payload,
        }
    }

    /// 解析错误体；非 [`MessageKind::Error`] 或载荷过短返回 `None`。
    pub fn error_body(&self) -> Option<(u32, String)> {
        if self.kind != MessageKind::Error || self.payload.len() < 4 {
            return None;
        }
        let code = u32::from_le_bytes(self.payload[..4].try_into().ok()?);
        let message = String::from_utf8_lossy(&self.payload[4..]).into_owned();
        Some((code, message))
    }

    /// 序列化为自描述字节帧。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(36 + self.payload.len());
        out.extend(WIRE_MAGIC.to_le_bytes());
        out.extend(WIRE_VERSION.to_le_bytes());
        out.extend(self.id.to_le_bytes());
        out.extend(self.src.to_le_bytes());
        out.extend(self.dst.to_le_bytes());
        out.extend(self.kind.tag().to_le_bytes());
        out.extend((self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// 从字节游标解码一帧；返回信封与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut cur = Cursor::le(bytes, "envelope");
        let magic = cur.u32()?;
        if magic != WIRE_MAGIC {
            return Err(FrameError::Format("envelope magic mismatch".into()));
        }
        let version = cur.u32()?;
        if version != WIRE_VERSION {
            return Err(FrameError::Format(format!(
                "envelope version {version} unsupported"
            )));
        }
        let id = cur.u64()?;
        let src = cur.u32()?;
        let dst = cur.u32()?;
        let kind = MessageKind::from_tag(cur.u32()?)
            .ok_or_else(|| FrameError::Format("envelope unknown kind".into()))?;
        let payload_len = cur.usize()?;
        let payload = cur.take(payload_len)?.to_vec();
        Ok((
            Self {
                id,
                src,
                dst,
                kind,
                payload,
            },
            cur.pos(),
        ))
    }
}

// ── 张量线帧 ─────────────────────────────────────────────────────────────────

/// 自描述张量帧：精度 + 形状 + 主机载荷字节。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorFrame {
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// 通信线支持的精度标签；量化块类型与未列窄类型在帧边界显式拒绝。
fn tag_of(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::F32 => 1,
        DType::F64 => 2,
        DType::F16 => 3,
        DType::BF16 => 4,
        DType::I8 => 5,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::U8 => 8,
        _ => return None,
    })
}

fn dtype_of(tag: u32) -> Result<DType> {
    Ok(match tag {
        1 => DType::F32,
        2 => DType::F64,
        3 => DType::F16,
        4 => DType::BF16,
        5 => DType::I8,
        6 => DType::I32,
        7 => DType::I64,
        8 => DType::U8,
        _ => return Err(FrameError::UnsupportedDtype("wire dtype tag")),
    })
}

impl TensorFrame {
    /// 由连续主机视图装配帧；非连续视图先物化，设备 / 惰性存储无主机字节时拒绝。
    pub fn from_view(view: &TensorView) -> Result<Self> {
        let dtype = view.dtype();
        if tag_of(dtype).is_none() {
            return Err(FrameError::UnsupportedDtype("wire dtype"));
        }
        let cont = view.to_contiguous()?;
        let bytes = cont
            .storage()
            .host_bytes()
            .ok_or_else(|| FrameError::InvalidState("frame: foreign device storage".into()))?
            .to_vec();
        Ok(Self {
            dtype,
            dims: cont.shape().dims().to_vec(),
            bytes,
        })
    }

    /// 序列化为自描述字节帧。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let tag = tag_of(self.dtype).ok_or(FrameError::UnsupportedDtype("wire dtype"))?;
        let mut out = Vec::with_capacity(16 + self.dims.len() * 4 + self.bytes.len());
        out.extend(tag.to_le_bytes());
        out.extend((self.dims.len() as u32).to_le_bytes());
        for &d in &self.dims {
            out.extend((d as u32).to_le_bytes());
        }
        out.extend((self.bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.bytes);
        Ok(out)
    }

    /// 从字节游标解码一帧；返回帧与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut cur = Cursor::le(bytes, "wire frame");
        let tag = cur.u32()?;
        let rank = cur.usize32()?;
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(cur.usize32()?);
        }
        let payload_len = cur.usize()?;
        let payload = cur.take(payload_len)?.to_vec();
        let frame = Self {
            dtype: dtype_of(tag)?,
            dims,
            bytes: payload,
        };
        Ok((frame, cur.pos()))
    }

    /// 在指定设备上还原连续视图。
    pub fn to_view(&self, device: &DeviceId) -> Result<TensorView> {
        let storage = Storage::from_host(self.bytes.clone(), self.dtype, device.clone());
        TensorView::contiguous(storage, Shape::new(&self.dims))
    }
}

// ── 极简 HTTP/1.1 请求 / 响应编解码 ───────────────────────────────────────────

/// 请求方法封闭轴（标准方法大写）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HttpMethod {
    #[default]
    Get,
    Post,
    Put,
    Delete,
}

llm::name_enum!(HttpMethod {
    Get => "GET",
    Post => "POST",
    Put => "PUT",
    Delete => "DELETE",
});

/// 一条 HTTP 请求。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: HttpMethod,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// 一条 HTTP 响应。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

fn append_headers(out: &mut String, headers: &[(String, String)], body_len: usize) {
    let has_cl = headers
        .iter()
        .any(|(key, _)| key.eq_ignore_ascii_case("content-length"));
    let chunked = headers
        .iter()
        .any(|(key, _)| key.eq_ignore_ascii_case("transfer-encoding"));
    // chunked 流无定长体：不补 Content-Length，长度由分块帧自描述。
    if !has_cl && !chunked {
        out.push_str(&format!("Content-Length: {body_len}\r\n"));
    }
    for (key, value) in headers {
        out.push_str(&format!("{key}: {value}\r\n"));
    }
}

/// 定位头块结束（`\r\n\r\n` 之后的字节下标）；缺失返回格式错误。
fn head_block_end(bytes: &[u8]) -> Result<usize> {
    bytes
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
        .ok_or_else(|| FrameError::Format("http: missing header block terminator".into()))
}

fn parse_header_lines(head: &[u8]) -> Result<Vec<(String, String)>> {
    let mut headers = Vec::new();
    for line in head.split(|b| *b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let colon = line
            .iter()
            .position(|&b| b == b':')
            .ok_or_else(|| FrameError::Format("http: malformed header line".into()))?;
        let (name, value) = line.split_at(colon);
        let value = &value[1..];
        let name = String::from_utf8_lossy(name).trim().to_string();
        let value = String::from_utf8_lossy(value).trim().to_string();
        if name.is_empty() {
            return Err(FrameError::Format("http: empty header name".into()));
        }
        headers.push((name, value));
    }
    Ok(headers)
}

fn body_for(headers: &[(String, String)], raw_body: &[u8]) -> Result<Vec<u8>> {
    match header_value(headers, "Content-Length") {
        Some(len) => {
            let len: usize = len
                .parse()
                .map_err(|_| FrameError::Format("http: bad content-length".into()))?;
            if len > raw_body.len() {
                return Err(FrameError::Format(
                    "http: body shorter than content-length".into(),
                ));
            }
            Ok(raw_body[..len].to_vec())
        }
        // 无 Content-Length：保守按空体处理，不臆测剩余字节为消息体。
        None => Ok(Vec::new()),
    }
}

/// chunked 响应判定：`Transfer-Encoding: chunked`（大小写不敏感）。
fn is_chunked(headers: &[(String, String)]) -> bool {
    header_value(headers, "Transfer-Encoding")
        .map(|v| v.trim().eq_ignore_ascii_case("chunked"))
        .unwrap_or(false)
}

/// 解析 chunk 长度行（十六进制；`;ext` 扩展项忽略）。
fn parse_chunk_size(line: &[u8]) -> Result<usize> {
    let head = line.split(|b| *b == b';').next().unwrap_or(&[]);
    let text = String::from_utf8_lossy(head).trim().to_string();
    usize::from_str_radix(&text, 16).map_err(|_| FrameError::Format("http: bad chunk size".into()))
}

/// 单块分块封装：十六进制长度行 + CRLF + 块 + CRLF（HTTP/1.1 chunked）。
pub fn encode_chunk(body: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", body.len()).into_bytes();
    out.extend_from_slice(body);
    out.extend_from_slice(b"\r\n");
    out
}

/// chunked 终止块：零长度块 + 空尾行。
pub fn chunked_terminator() -> &'static [u8] {
    b"0\r\n\r\n"
}

/// 内存游标解析 chunked 体：还原拼接体与消费字节数。
fn decode_chunked(body: &[u8]) -> Result<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let line_end = body[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| FrameError::Format("http: chunked missing size line".into()))?;
        let size = parse_chunk_size(&body[pos..pos + line_end])?;
        pos += line_end + 2;
        if size == 0 {
            // 终止块：零长度行后的空行（trailers 忽略）。
            if pos + 2 <= body.len() && body[pos..pos + 2].eq(b"\r\n") {
                pos += 2;
            }
            return Ok((out, pos));
        }
        if pos + size > body.len() {
            return Err(FrameError::Format("http: chunk body truncated".into()));
        }
        out.extend_from_slice(&body[pos..pos + size]);
        pos += size + 2;
        if pos > body.len() {
            return Err(FrameError::Format(
                "http: chunk trailing crlf missing".into(),
            ));
        }
    }
}

/// 读一行（`\r\n` 结束），剥离末尾 `\r`。
fn read_chunk_line(read: &mut dyn Read) -> Result<Vec<u8>> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        Read::read_exact(read, &mut byte)
            .map_err(|e| FrameError::Format(format!("http: read chunk line {e}")))?;
        if byte[0] == b'\n' {
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            break;
        }
        line.push(byte[0]);
    }
    Ok(line)
}

/// 从阻塞流读取 chunked 体：逐块读长度行 + 块体，零长度块结束。
pub fn read_chunked_body(read: &mut dyn Read) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line = read_chunk_line(read)?;
        let size = parse_chunk_size(&line)?;
        if size == 0 {
            return Ok(out);
        }
        let mut block = vec![0u8; size];
        Read::read_exact(read, &mut block)
            .map_err(|e| FrameError::Format(format!("http: read chunk {e}")))?;
        out.extend_from_slice(&block);
        let mut crlf = [0u8; 2];
        Read::read_exact(read, &mut crlf)
            .map_err(|e| FrameError::Format(format!("http: chunk crlf {e}")))?;
    }
}

/// 剥离传输派生的 `Content-Length` 头；业务头回显不含重建出的长度。
fn strip_content_length(headers: Vec<(String, String)>) -> Vec<(String, String)> {
    headers
        .into_iter()
        .filter(|(key, _)| !key.eq_ignore_ascii_case("content-length"))
        .collect()
}

/// 头块拆分结果：首行、首行之后的头行段、消息体与头块结束下标。
struct HeadParts<'a> {
    line: &'a [u8],
    rest: &'a [u8],
    body: &'a [u8],
    end: usize,
}

/// 拆出头块；请求 / 响应共用，仅首行解析在各自 `decode` 内分流。
fn split_head(bytes: &[u8]) -> Result<HeadParts<'_>> {
    let end = head_block_end(bytes)?;
    let head = &bytes[..end - 4];
    let line_end = head
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| FrameError::Format("http: missing start line".into()))?;
    let (line, rest) = head.split_at(line_end);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    Ok(HeadParts {
        line,
        rest: &rest[1..],
        body: &bytes[end..],
        end,
    })
}

/// 首行按空白切分；过滤空段。
fn line_tokens(line: &[u8]) -> Vec<&[u8]> {
    line.split(|b| *b == b' ')
        .filter(|p| !p.is_empty())
        .collect()
}

/// 请求 / 响应共用的解码结果：剥离长度头后的头表、消息体与消费字节数。
type HeadBody = (Vec<(String, String)>, Vec<u8>, usize);

/// 请求 / 响应共用的头行 + 消息体解码；返回剥离长度头后的头表、消息体与消费字节数。
fn decode_payload(rest: &[u8], body: &[u8]) -> Result<HeadBody> {
    let headers = parse_header_lines(rest)?;
    let (body, consumed) = if is_chunked(&headers) {
        let (decoded, consumed) = decode_chunked(body)?;
        (decoded, consumed)
    } else {
        let decoded = body_for(&headers, body)?;
        let consumed = decoded.len();
        (decoded, consumed)
    };
    Ok((strip_content_length(headers), body, consumed))
}

/// 拼装头块与消息体：首行由调用方给定，头行 / 空行 / 体拼接逻辑请求 / 响应共用。
fn encode_head(start_line: &str, headers: &[(String, String)], body: &[u8]) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(start_line);
    append_headers(&mut out, headers, body.len());
    out.push_str("\r\n");
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

impl HttpRequest {
    /// 序列化为 HTTP/1.1 请求字节；未给 `Content-Length` 时按体长自补。
    pub fn encode(&self) -> Vec<u8> {
        let start = format!("{} {} HTTP/1.1\r\n", self.method.as_str(), self.path);
        encode_head(&start, &self.headers, &self.body)
    }

    /// 从字节解码一条请求；返回请求与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let head = split_head(bytes)?;
        let parts = line_tokens(head.line);
        if parts.len() != 3 {
            return Err(FrameError::Format("http: malformed request line".into()));
        }
        if parts[2] != b"HTTP/1.1" {
            return Err(FrameError::Format("http: unsupported http version".into()));
        }
        let method = HttpMethod::from_name(String::from_utf8_lossy(parts[0]).trim())
            .ok_or_else(|| FrameError::Format("http: unknown method".into()))?;
        let path = String::from_utf8_lossy(parts[1]).trim().to_string();
        if path.is_empty() {
            return Err(FrameError::Format("http: empty request path".into()));
        }
        let (headers, body, body_len) = decode_payload(head.rest, head.body)?;
        Ok((
            Self {
                method,
                path,
                headers,
                body,
            },
            head.end + body_len,
        ))
    }

    /// 大小写不敏感取头值。
    pub fn header(&self, name: &str) -> Option<&str> {
        header_value(&self.headers, name)
    }
}

/// 从阻塞流读一条 HTTP 请求：先收头块，按 `Content-Length` 读满消息体，再交 [`HttpRequest::decode`]。
/// 无 `Content-Length` 按空体处理，不臆测剩余字节为消息体。
pub fn read_http_request(read: &mut dyn Read) -> Result<HttpRequest> {
    let head = read_head(read, 16 * 1024, "http")?;
    let head_parts = split_head(&head)?;
    let headers = parse_header_lines(head_parts.rest)?;
    let body_len = header_value(&headers, "content-length")
        .map(|len| len.parse::<usize>())
        .transpose()
        .map_err(|_| FrameError::Format("http: bad content-length".into()))?
        .unwrap_or(0);
    let mut body = vec![0u8; body_len];
    if body_len > 0 {
        Read::read_exact(read, &mut body)
            .map_err(|e| FrameError::Internal(format!("http: read body {e}")))?;
    }
    let mut bytes = head;
    bytes.extend_from_slice(&body);
    let (req, _) = HttpRequest::decode(&bytes)?;
    Ok(req)
}

impl HttpResponse {
    /// 序列化为 HTTP/1.1 响应字节；未给 `Content-Length` 时按体长自补。
    pub fn encode(&self) -> Vec<u8> {
        let start = format!("HTTP/1.1 {} {}\r\n", self.status, self.reason);
        encode_head(&start, &self.headers, &self.body)
    }

    /// 从字节解码一条响应；返回响应与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let head = split_head(bytes)?;
        let parts = line_tokens(head.line);
        if parts.len() < 3 {
            return Err(FrameError::Format("http: malformed status line".into()));
        }
        if parts[0] != b"HTTP/1.1" {
            return Err(FrameError::Format("http: unsupported http version".into()));
        }
        let status: u16 = String::from_utf8_lossy(parts[1])
            .parse()
            .map_err(|_| FrameError::Format("http: bad status code".into()))?;
        let reason = String::from_utf8_lossy(&parts[2..].join(&b' '))
            .trim()
            .to_string();
        let (headers, body, body_len) = decode_payload(head.rest, head.body)?;
        Ok((
            Self {
                status,
                reason,
                headers,
                body,
            },
            head.end + body_len,
        ))
    }

    /// 大小写不敏感取头值。
    pub fn header(&self, name: &str) -> Option<&str> {
        header_value(&self.headers, name)
    }
}

// ── 对拍共享夹具 ────────────────────────────────────────────────────────────

/// 主机连续 F32 视图构造与回读。lib 测试夹具挂 `#[cfg(test)]` 不进 rlib 产物，bin 测试
/// 无法复用，故在装配侧内聚一份同语义最小件，供传输 / 后端各测试引用。
#[cfg(test)]
pub(crate) mod fixtures {
    use llm::dtype::DType;
    use llm::identity::DeviceId;
    use llm::shape::Shape;
    use llm::storage::Storage;
    use llm::tensor::TensorView;

    pub fn fixture_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    pub fn read_f32(view: &TensorView) -> Vec<f32> {
        let bytes = view.storage().host_bytes().expect("host bytes");
        (0..view.numel_checked().expect("numel"))
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{fixture_f32, read_f32};
    use super::*;
    use std::io::{Read, Write};

    llm::rstest!(envelope_roundtrip_preserves_routing_and_payload, [] {
        let env = Envelope {
            id: 42,
            src: 1,
            dst: 2,
            kind: MessageKind::AllReduce,
            payload: vec![9, 8, 7],
        };
        let bytes = env.encode().expect("encode");
        let (decoded, consumed) = Envelope::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, env);
    });

    llm::rstest!(envelope_decodes_first_frame_from_concatenated_stream, [] {
        let a = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1],
        };
        let b = Envelope {
            id: 2,
            src: 1,
            dst: 0,
            kind: MessageKind::Response,
            payload: vec![2, 2],
        };
        let mut stream = a.encode().expect("a");
        stream.extend(b.encode().expect("b"));
        let (first, consumed) = Envelope::decode(&stream).expect("first");
        assert_eq!(first, a);
        let (second, _) = Envelope::decode(&stream[consumed..]).expect("second");
        assert_eq!(second, b);
    });

    llm::rstest!(envelope_rejects_bad_magic_and_version, [] {
        let mut bytes = Envelope {
            id: 0,
            src: 0,
            dst: 0,
            kind: MessageKind::Request,
            payload: Vec::new(),
        }
        .encode()
        .expect("encode");
        bytes[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert!(Envelope::decode(&bytes).is_err());

        let mut other = bytes;
        other[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Envelope::decode(&other).is_err());
    });

    llm::rstest!(envelope_rejects_unknown_kind_and_truncated_payload, [] {
        let mut bytes = Envelope {
            id: 0,
            src: 0,
            dst: 0,
            kind: MessageKind::Request,
            payload: vec![5, 6],
        }
        .encode()
        .expect("encode");
        bytes[24..28].copy_from_slice(&777u32.to_le_bytes());
        assert!(Envelope::decode(&bytes).is_err());

        let good = Envelope {
            id: 3,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1, 2, 3],
        }
        .encode()
        .expect("encode");
        assert!(Envelope::decode(&good[..good.len() - 1]).is_err());
    });

    llm::rstest!(envelope_error_body_roundtrip, [] {
        let env = Envelope::error(7, 2, 0, 13, "world mismatch");
        let bytes = env.encode().expect("encode");
        let (decoded, _) = Envelope::decode(&bytes).expect("decode");
        assert_eq!(decoded.error_body(), Some((13, "world mismatch".into())));
        let plain = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1],
        };
        assert!(plain.error_body().is_none());
    });

    llm::rstest!(message_kind_name_roundtrip, [] {
        for kind in [
            MessageKind::Request,
            MessageKind::Response,
            MessageKind::Error,
            MessageKind::Hello,
            MessageKind::Close,
            MessageKind::Barrier,
            MessageKind::AllReduce,
            MessageKind::AllGather,
            MessageKind::ReduceScatter,
            MessageKind::Broadcast,
        ] {
            assert_eq!(MessageKind::from_name(kind.as_str()), Some(kind));
        }
    });

    llm::rstest!(frame_roundtrip_preserves_shape_and_values, [] {
        let view = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let frame = TensorFrame::from_view(&view).expect("frame");
        let bytes = frame.encode().expect("encode");
        let (decoded, consumed) = TensorFrame::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded.dims, vec![2, 3]);
        assert_eq!(decoded.dtype, DType::F32);
        let out = decoded.to_view(&DeviceId::cpu()).expect("view");
        assert_eq!(read_f32(&out), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    });

    llm::rstest!(frame_decode_rejects_truncated_payload, [] {
        let view = fixture_f32(&[2], &[1.0, 2.0]);
        let bytes = TensorFrame::from_view(&view).expect("frame").encode().expect("encode");
        assert!(TensorFrame::decode(&bytes[..bytes.len() - 2]).is_err());
    });

    llm::rstest!(frame_rejects_unsupported_dtype_tag, [] {
        let mut bytes = Vec::new();
        bytes.extend(99u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        assert!(TensorFrame::decode(&bytes).is_err());
    });

    llm::rstest!(http_request_roundtrip_preserves_method_path_headers_body, [] {
        let req = HttpRequest {
            method: HttpMethod::Post,
            path: "/api/v1/matmul".into(),
            headers: vec![("X-Rank".into(), "0".into())],
            body: vec![1, 2, 3, 4],
        };
        let bytes = req.encode();
        let (decoded, consumed) = HttpRequest::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, req);
        assert_eq!(decoded.header("x-rank"), Some("0"));
        assert_eq!(decoded.body.len(), 4);
    });

    llm::rstest!(http_response_roundtrip_preserves_status_reason_body, [] {
        let resp = HttpResponse {
            status: 200,
            reason: "OK".into(),
            headers: Vec::new(),
            body: vec![9, 8, 7],
        };
        let bytes = resp.encode();
        let (decoded, consumed) = HttpResponse::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, resp);
    });

    llm::rstest!(http_rejects_unknown_method_bad_status_and_truncated_head, [] {
        let mut bytes = HttpRequest {
            method: HttpMethod::Get,
            path: "/".into(),
            headers: Vec::new(),
            body: Vec::new(),
        }
        .encode();
        bytes[..3].copy_from_slice(b"FOO");
        assert!(HttpRequest::decode(&bytes).is_err());

        let mut resp = HttpResponse {
            status: 200,
            reason: "OK".into(),
            headers: Vec::new(),
            body: Vec::new(),
        }
        .encode();
        resp[9..12].copy_from_slice(b"abc");
        assert!(HttpResponse::decode(&resp).is_err());

        assert!(HttpRequest::decode(b"GET / HTTP/1.1\r\n").is_err());
    });

    llm::rstest!(http_request_response_over_loopback, [] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        let (mut server, _) = listener.accept().expect("accept");

        let req = HttpRequest {
            method: HttpMethod::Put,
            path: "/comm/hello".into(),
            headers: vec![("Content-Type".into(), "application/octet-stream".into())],
            body: b"ping".to_vec(),
        };
        let out = req.encode();
        client.write_all(&out).expect("write");

        let mut buf = [0u8; 256];
        let n = server.read(&mut buf).expect("read");
        let (received, _) = HttpRequest::decode(&buf[..n]).expect("decode");
        assert_eq!(received, req);

        let resp = HttpResponse {
            status: 200,
            reason: "OK".into(),
            headers: Vec::new(),
            body: b"pong".to_vec(),
        };
        server.write_all(&resp.encode()).expect("write");
        let n = client.read(&mut buf).expect("read");
        let (reply, _) = HttpResponse::decode(&buf[..n]).expect("decode");
        assert_eq!(reply.body, b"pong");
    });

    llm::rstest!(chunked_encode_decode_roundtrips_concatenated_blocks, [] {
        let block_a = b"hello";
        let block_b = b"world-chunked";
        let mut wire = Vec::new();
        wire.extend_from_slice(&encode_chunk(block_a));
        wire.extend_from_slice(&encode_chunk(block_b));
        wire.extend_from_slice(chunked_terminator());
        let (body, consumed) = decode_chunked(&wire).expect("decode chunked");
        assert_eq!(body, [block_a.as_slice(), block_b.as_slice()].concat());
        assert_eq!(consumed, wire.len());
    });

    llm::rstest!(http_response_decode_chunked_body_via_transfer_encoding, [] {
        let frame = b"event: chunk\r\nid: 1\r\ndata: {\"token\":1}\r\n\r\n";
        let mut wire = Vec::new();
        wire.extend_from_slice(&encode_chunk(frame));
        wire.extend_from_slice(chunked_terminator());
        let head = "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n";
        let mut bytes = head.as_bytes().to_vec();
        bytes.extend_from_slice(&wire);
        let (resp, consumed) = HttpResponse::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert!(resp.header("transfer-encoding").is_some());
        assert!(resp.body.starts_with(b"event: chunk"));
    });

    llm::rstest!(read_chunked_body_decodes_from_cursor, [] {
        let mut wire = Vec::new();
        wire.extend_from_slice(&encode_chunk(b"alpha"));
        wire.extend_from_slice(&encode_chunk(b"beta"));
        wire.extend_from_slice(chunked_terminator());
        let mut cursor = std::io::Cursor::new(&wire);
        let body = read_chunked_body(&mut cursor).expect("read chunked");
        assert_eq!(body, b"alphabeta");
    });
}
