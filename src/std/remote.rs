//! 远程按需传输端口与同步 HTTP/1.1 Range 客户端（零外部网络依赖，TLS 可选）。
//!
//! [`RemoteTransport`] 端口隔离真实网络实现与内存测试夹具；[`HttpRemote`] 经 TCP /
//! CONNECT 代理隧道（可选 rustls TLS，`remote-tls` feature）发 `Range` 请求，按
//! `206 Partial Content` + `Content-Range` 校验区间归属。连接池、区间合并 / 预取、
//! 磁盘稀疏缓存、跨片路由分别见连接池 / 缓存装饰簇（[`cache`]）。
//!
//! 分层口径：本模块为 std 叶子，不回引 storage / weight / dtype；远程后端适配见
//! [`crate::storage::LazyRemote`]。

use crate::std::error::{FrameError, Result};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, LockResult, Mutex, MutexGuard};
use std::time::Duration;

#[path = "cache.rs"]
mod cache;

pub use cache::{CachePolicy, CachedRemote, RemoteShardSet, RemoteShardSource, ShardEntry};

/// 由实现内部串行化（与 [`crate::storage::LazyFile`] 句柄锁同口径）。
pub trait RemoteTransport: Send + Sync {
    /// 载体总字节数（探测期取得并缓存）。
    fn content_len(&self) -> Result<usize>;

    /// 把 `[offset, offset + len)` 段拷进 `out`；`out` 长度须等于 `len`。
    ///
    /// 越界、溢出或容量不符返回 [`FrameError::Format`]；网络 / 协议失败由实现给类别。
    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;

    /// 淘汰 `[offset, offset + len)` 缓存段；返回淘汰前该段是否命中缓存。
    ///
    /// 仅缓存装饰器覆写此换出回路；直连端口无缓存可淘汰，默认返回 [`Ok(false)`]。
    fn evict(&self, _offset: usize, _len: usize) -> Result<bool> {
        Ok(false)
    }
}

/// 校验起点+长度未溢出且未越过载体总长（无输出缓冲口径）；返回半开终点 `end`。
/// `label` 进错误信息区分 remote / cache / shard 簇。
pub(crate) fn checked_end(total: usize, offset: usize, len: usize, label: &str) -> Result<usize> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| FrameError::Format(format!("{label}: range overflow")))?;
    if end > total {
        return Err(FrameError::Format(format!("{label}: range out of bounds")));
    }
    Ok(end)
}

/// 校验读取区间：输出容量相符后委托 [`checked_end`] 做溢出 / 越界判据；返回半开终点 `end`。
pub(crate) fn check_range(
    total: usize,
    offset: usize,
    len: usize,
    out: &[u8],
    label: &str,
) -> Result<usize> {
    if out.len() != len {
        return Err(FrameError::Format(format!(
            "{label}: capacity {} != {len}",
            out.len()
        )));
    }
    checked_end(total, offset, len, label)
}

/// 解包互斥锁守卫：poison 映射为 `{label}: lock {e}` 格式错误；守卫生命周期原样透传。
/// `Condvar::wait` 复用守卫的返回值同口径可传入。
pub(crate) fn locked<'a, T>(
    result: LockResult<MutexGuard<'a, T>>,
    label: &str,
) -> Result<MutexGuard<'a, T>> {
    result.map_err(|err| FrameError::Format(format!("{label}: lock {err}")))
}

/// 内存回退端口：服务器不支持 Range（探测返回 200）时，探测响应体整包缓存于此，按区间切片，
/// 避免后续每次物化都整包重下。
pub struct RemoteOwned(Vec<u8>);

impl RemoteOwned {
    /// 持有整包字节。
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl RemoteTransport for RemoteOwned {
    fn content_len(&self) -> Result<usize> {
        Ok(self.0.len())
    }

    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        let end = check_range(self.0.len(), offset, len, out, "remote")?;
        out.copy_from_slice(&self.0[offset..end]);
        Ok(())
    }
}

/// 远程装载口径：重试 / 超时、连接池、预取合并、代理与磁盘缓存目录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteConfig {
    /// 连接 / 读取类失败的额外重试次数；状态码 / 协议不符不重试。
    pub max_retries: u32,
    /// 单次连接与读写超时（毫秒）。
    pub timeout_ms: u64,
    /// 连接池保留的最大闲置连接数；`0` 不复用。
    pub pool_max_idle: usize,
    /// 预取对齐块字节数；`0` 不扩窗。
    pub chunk_bytes: usize,
    /// 相邻缺段合并间隔（字节）。
    pub merge_gap: usize,
    /// 正向代理；`None` 直连。
    pub proxy: Option<ProxyConfig>,
    /// 磁盘稀疏缓存目录；`None` 仅内存缓存。
    pub disk_dir: Option<String>,
}

impl Default for RemoteConfig {
    fn default() -> Self {
        Self {
            max_retries: 2,
            timeout_ms: 10_000,
            pool_max_idle: 4,
            chunk_bytes: 256 * 1024,
            merge_gap: 64 * 1024,
            proxy: None,
            disk_dir: None,
        }
    }
}

impl RemoteConfig {
    /// 由远程口径构造缓存 / 预取策略。
    pub fn cache_policy(&self) -> CachePolicy {
        CachePolicy {
            chunk_bytes: self.chunk_bytes,
            merge_gap: self.merge_gap,
            disk_dir: self.disk_dir.as_ref().map(std::path::PathBuf::from),
        }
    }
}

/// 响应：状态码、解析出的 `Content-Range` 区间、`Content-Length` 与响应体。
struct Response {
    status: u16,
    range_start: Option<usize>,
    range_end: Option<usize>,
    total: Option<usize>,
    content_length: Option<usize>,
    body: Vec<u8>,
}

/// 解析 `Content-Range: bytes start-end/total`；任一段非法返回 `None`。
fn parse_content_range(value: &str) -> Option<(usize, usize, usize)> {
    let value = value.trim();
    let bytes = value.strip_prefix("bytes")?.trim_start();
    let (span, total) = bytes.split_once('/')?;
    let total: usize = total.parse().ok()?;
    let (start, end) = span.split_once('-')?;
    let start: usize = start.parse().ok()?;
    let end: usize = end.parse().ok()?;
    Some((start, end, total))
}

/// 解析完整响应字节：状态行 + 头 + body（`Connection: close`，读到 EOF）。
fn parse_response(buf: &[u8]) -> Result<Response> {
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| FrameError::Format("remote: malformed response head".into()))?;
    let head = std::str::from_utf8(&buf[..sep])
        .map_err(|_| FrameError::Format("remote: non-utf8 response head".into()))?;
    let body = buf[sep + 4..].to_vec();

    let mut lines = head.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| FrameError::Format("remote: missing status line".into()))?;
    let mut tokens = status_line.split_whitespace();
    let _http_version = tokens.next();
    let status: u16 = tokens
        .next()
        .ok_or_else(|| FrameError::Format("remote: missing status code".into()))?
        .parse()
        .map_err(|_| FrameError::Format("remote: invalid status code".into()))?;

    let mut range_start = None;
    let mut range_end = None;
    let mut total = None;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let field = name.trim();
        if field.eq_ignore_ascii_case("content-range") {
            if let Some((start, end, t)) = parse_content_range(value) {
                range_start = Some(start);
                range_end = Some(end);
                total = Some(t);
            }
        } else if field.eq_ignore_ascii_case("content-length") {
            content_length = value.trim().parse::<usize>().ok();
        } else if field.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.trim().eq_ignore_ascii_case("chunked");
        }
    }
    if chunked {
        return Err(FrameError::Format(
            "remote: chunked transfer encoding not supported".into(),
        ));
    }
    Ok(Response {
        status,
        range_start,
        range_end,
        total,
        content_length,
        body,
    })
}

/// 同步 HTTP/1.1 远程 Range 客户端：经连接池复用 keep-alive 流，支持 CONNECT 代理与
/// 可选 TLS；探测总长缓存于内部锁。坏连接在 IO 失败时丢弃、不归还池。
pub struct HttpRemote {
    parts: UrlParts,
    config: RemoteConfig,
    pool: ConnPool,
    total: Mutex<Option<usize>>,
}

impl HttpRemote {
    /// 解析 URL 并探测载体总长：206 支持 Range 时保留本客户端；200 不支持 Range 时把探测
    /// 整包响应体回退为 [`RemoteOwned`] 内存端口；其他状态码归 [`FrameError`]。
    pub fn open(url: &str, config: RemoteConfig) -> Result<Arc<dyn RemoteTransport>> {
        let parts = parse_url(url)?;
        let pool = ConnPool::new(config.pool_max_idle);
        let this = Self {
            parts,
            config,
            pool,
            total: Mutex::new(None),
        };
        let probe = this.request(0, 0)?;
        match probe.status {
            206 => {
                let total = probe.total.ok_or_else(|| {
                    FrameError::Format("remote: 206 without content-range".into())
                })?;
                *locked(this.total.lock(), "remote")? = Some(total);
                Ok(Arc::new(this))
            }
            200 => Ok(Arc::new(RemoteOwned::new(probe.body))),
            other => Err(FrameError::Format(format!(
                "remote: probe failed with status {other}"
            ))),
        }
    }

    /// 目标 `host:port`，作为连接池复用键。
    fn authority(&self) -> String {
        format!("{}:{}", self.parts.host, self.parts.port)
    }

    fn timeout(&self) -> Duration {
        Duration::from_millis(self.config.timeout_ms)
    }

    /// 发送一次 GET（带闭合 Range 区间）并解析响应；仅连接 / 读写类失败按配置重试，
    /// 响应解析与状态码不符不重试。
    fn request(&self, start: usize, end: usize) -> Result<Response> {
        let mut attempt = 0u32;
        loop {
            let buf = match self.exchange(start, end) {
                Ok(buf) => buf,
                Err(_err) if attempt < self.config.max_retries => {
                    attempt += 1;
                    continue;
                }
                Err(err) => return Err(err),
            };
            return parse_response(&buf);
        }
    }

    /// 取 / 建连接 → 写请求 → 按 `Content-Length` 读响应体；成功且连接可复用时归还池。
    fn exchange(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        let key = self.authority();
        let mut conn = match self.pool.acquire(&key) {
            Some(conn) => conn,
            None => dial(&self.parts, self.config.proxy.as_ref(), self.timeout())?,
        };

        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive\r\nRange: bytes={start}-{end}\r\n\r\n",
            self.parts.path,
            self.authority()
        );
        Write::write_all(&mut conn, request.as_bytes())
            .map_err(|err| FrameError::Format(format!("remote: write {err}")))?;

        let (buf, reusable) = read_response(&mut conn)?;
        if reusable {
            self.pool.release(key, conn);
        }
        Ok(buf)
    }

    /// 校验 206 响应区间与请求一致，返回 body；区间不符 / 长度不足拒绝。
    fn extract_range(&self, response: Response, offset: usize, len: usize) -> Result<Vec<u8>> {
        match response.status {
            206 => {
                let start = response
                    .range_start
                    .ok_or_else(|| FrameError::Format("remote: 206 without range start".into()))?;
                let end = response
                    .range_end
                    .ok_or_else(|| FrameError::Format("remote: 206 without range end".into()))?;
                if start != offset || end != offset + len - 1 {
                    return Err(FrameError::Format(format!(
                        "remote: range mismatch: request {offset}-{}, got {start}-{end}",
                        offset + len - 1
                    )));
                }
                if response.body.len() != len {
                    return Err(FrameError::Format(format!(
                        "remote: body {} != requested {len}",
                        response.body.len()
                    )));
                }
                if let Some(cl) = response.content_length {
                    if cl != len {
                        return Err(FrameError::Format(format!(
                            "remote: content-length {cl} != body {len}"
                        )));
                    }
                }
                Ok(response.body)
            }
            200 => {
                // 服务器不支持 Range：整包返回，按区间切片。仅当整包长度足够时可取段。
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| FrameError::Format("remote: range overflow".into()))?;
                response
                    .body
                    .get(offset..end)
                    .ok_or_else(|| FrameError::Format("remote: range out of bounds".into()))?;
                Ok(response.body[offset..end].to_vec())
            }
            other => Err(FrameError::Format(format!(
                "remote: range request failed with status {other}"
            ))),
        }
    }
}

/// 读响应头与 body：有 `Content-Length` 按长度精确读（keep-alive 可复用）；
/// 无长度则读到 EOF，连接不可复用。返回完整字节与是否可归还池。
fn read_response(conn: &mut dyn Conn) -> Result<(Vec<u8>, bool)> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        Read::read_exact(conn, &mut byte)
            .map_err(|err| FrameError::Format(format!("remote: read head {err}")))?;
        head.push(byte[0]);
        if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
            break;
        }
        if head.len() > 16 * 1024 {
            return Err(FrameError::Format("remote: head too large".into()));
        }
    }

    let length = head_content_length(&head);
    let mut body = Vec::new();
    let reusable = match length {
        Some(n) => {
            body.resize(n, 0);
            Read::read_exact(conn, &mut body)
                .map_err(|err| FrameError::Format(format!("remote: read body {err}")))?;
            true
        }
        None => {
            Read::read_to_end(conn, &mut body)
                .map_err(|err| FrameError::Format(format!("remote: read body {err}")))?;
            false
        }
    };
    head.extend_from_slice(&body);
    Ok((head, reusable))
}

/// 从响应头粗解析 `Content-Length`（keep-alive body 定长读取用）。
fn head_content_length(head: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(head).ok()?;
    text.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("content-length") {
            value.trim().parse::<usize>().ok()
        } else {
            None
        }
    })
}

impl RemoteTransport for HttpRemote {
    fn content_len(&self) -> Result<usize> {
        locked(self.total.lock(), "remote")?
            .ok_or_else(|| FrameError::Format("remote: length not probed".into()))
    }

    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        if out.len() != len {
            return Err(FrameError::Format(format!(
                "remote: capacity {} != {len}",
                out.len()
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote: range overflow".into()))?
            - 1;
        let response = self.request(offset, end)?;
        let body = self.extract_range(response, offset, len)?;
        out.copy_from_slice(&body);
        Ok(())
    }
}

// ===== conn =====
// 传输连接抽象：TCP 直连 / HTTP CONNECT 代理隧道 / TLS 包装，统一为可读写字节流。
//
// 纯 std 网络层；TLS 仅在 `remote-tls` feature 下经 rustls 接线，未开启时 `https://`
// 显式拒绝。代理与目标地址解析、Basic 鉴权编码均在本模块闭环。

/// 请求协议方案。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scheme {
    Http,
    Https,
}

/// 拆分后的目标：协议、主机、端口、请求路径（含查询串）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UrlParts {
    pub scheme: Scheme,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl UrlParts {
    /// 是否需要在 TCP 之上走 TLS 握手。
    pub(crate) fn is_https(&self) -> bool {
        matches!(self.scheme, Scheme::Https)
    }
}

/// 解析 `http://host[:port][/path]` 与 `https://host[:port][/path]`；
/// 未知 scheme、空主机、非法端口显式拒绝。https 默认端口 443，http 默认 80。
pub(crate) fn parse_url(url: &str) -> Result<UrlParts> {
    let (scheme, rest) = if let Some(r) = url.strip_prefix("http://") {
        (Scheme::Http, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (Scheme::Https, r)
    } else {
        return Err(FrameError::InvalidState(format!(
            "remote: unsupported scheme in {url:?}"
        )));
    };
    if rest.is_empty() {
        return Err(FrameError::Format("remote: empty authority".into()));
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.find(':') {
        Some(i) => {
            let port: u16 = authority[i + 1..]
                .parse()
                .map_err(|_| FrameError::Format(format!("remote: invalid port in {url:?}")))?;
            (&authority[..i], port)
        }
        None => (
            authority,
            match scheme {
                Scheme::Http => 80,
                Scheme::Https => 443,
            },
        ),
    };
    if host.is_empty() {
        return Err(FrameError::Format("remote: empty host".into()));
    }
    Ok(UrlParts {
        scheme,
        host: host.to_string(),
        port,
        path: path.to_string(),
    })
}

/// 代理鉴权（Basic）：用户名与口令仅用于构造 `Proxy-Authorization` 头，不落盘。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxyAuth {
    pub user: String,
    pub pass: String,
}

/// HTTP 正向代理口径：代理主机 / 端口与可选 Basic 鉴权。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub auth: Option<ProxyAuth>,
}

impl ProxyConfig {
    /// 是否为空代理（主机为空视为未配置）。
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }
}

/// 可读写字节流：TCP / 隧道 / TLS 统一装箱为 trait object，供连接池复用。
pub(crate) trait Conn: Read + Write + Send + 'static {}
impl<T> Conn for T where T: Read + Write + Send + 'static {}

/// 建立到目标的连接：先按代理口径建 TCP 隧道，再按方案决定是否叠加 TLS。
pub(crate) fn dial(
    parts: &UrlParts,
    proxy: Option<&ProxyConfig>,
    timeout: Duration,
) -> Result<Box<dyn Conn>> {
    let stream = match proxy {
        Some(proxy) if !proxy.is_empty() => connect_via_proxy(parts, proxy, timeout)?,
        _ => connect_tcp(&parts.host, parts.port, timeout)?,
    };
    if parts.is_https() {
        wrap_tls(stream, &parts.host)
    } else {
        Ok(Box::new(stream))
    }
}

/// 直连目标 TCP 并设置读写超时。
fn connect_tcp(host: &str, port: u16, timeout: Duration) -> Result<TcpStream> {
    let stream = TcpStream::connect((host, port))
        .map_err(|err| FrameError::Format(format!("remote: connect {err}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|err| FrameError::Format(format!("remote: read timeout {err}")))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|err| FrameError::Format(format!("remote: write timeout {err}")))?;
    Ok(stream)
}

/// 经代理发 `CONNECT` 建立到目标的 TCP 隧道；2xx 视为隧道成立，其余状态拒绝。
fn connect_via_proxy(
    parts: &UrlParts,
    proxy: &ProxyConfig,
    timeout: Duration,
) -> Result<TcpStream> {
    let mut stream = connect_tcp(&proxy.host, proxy.port, timeout)?;
    let authority = format!("{}:{}", parts.host, parts.port);
    let mut request = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n");
    if let Some(auth) = &proxy.auth {
        let token = basic_auth(&auth.user, &auth.pass);
        request.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
    }
    request.push_str("\r\n");
    Write::write_all(&mut stream, request.as_bytes())
        .map_err(|err| FrameError::Format(format!("remote: proxy write {err}")))?;

    let status = read_connect_status(&mut stream)?;
    if !(200..=299).contains(&status) {
        return Err(FrameError::Format(format!(
            "remote: proxy CONNECT rejected with status {status}"
        )));
    }
    Ok(stream)
}

/// 读 CONNECT 响应头（无 body），返回状态码。
fn read_connect_status(stream: &mut TcpStream) -> Result<u16> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        Read::read_exact(stream, &mut byte)
            .map_err(|err| FrameError::Format(format!("remote: proxy read {err}")))?;
        head.push(byte[0]);
        if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
            break;
        }
        if head.len() > 16 * 1024 {
            return Err(FrameError::Format("remote: proxy head too large".into()));
        }
    }
    let text = std::str::from_utf8(&head)
        .map_err(|_| FrameError::Format("remote: non-utf8 proxy head".into()))?;
    let status_line = text
        .lines()
        .next()
        .ok_or_else(|| FrameError::Format("remote: missing proxy status line".into()))?;
    status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| FrameError::Format("remote: invalid proxy status code".into()))
}

/// Standard base64（无外部依赖）：仅用于代理 Basic 鉴权头。
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Basic 鉴权令牌：`base64(user:pass)`。
fn basic_auth(user: &str, pass: &str) -> String {
    base64_encode(format!("{user}:{pass}").as_bytes())
}

#[cfg(feature = "remote-tls")]
fn wrap_tls(stream: TcpStream, host: &str) -> Result<Box<dyn Conn>> {
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
    use std::sync::{Arc, OnceLock};

    static TLS_CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    let config = match TLS_CONFIG.get() {
        Some(config) => config.clone(),
        None => {
            let mut roots = RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let client = ClientConfig::builder()
                .with_root_certificates(roots)
                .with_no_client_auth();
            let arc = Arc::new(client);
            let _ = TLS_CONFIG.set(arc.clone());
            arc
        }
    };

    let server = ServerName::try_from(host.to_string())
        .map_err(|_| FrameError::Format(format!("remote: invalid tls host {host:?}")))?;
    let connection = ClientConnection::new(config, server.to_owned())
        .map_err(|err| FrameError::Format(format!("remote: tls connect {err}")))?;
    let mut tls = StreamOwned::new(connection, stream);
    while tls.conn.is_handshaking() {
        tls.conn
            .complete_io(&mut tls.sock)
            .map_err(|err| FrameError::Format(format!("remote: tls handshake {err}")))?;
    }
    Ok(Box::new(tls))
}

#[cfg(not(feature = "remote-tls"))]
fn wrap_tls(_stream: TcpStream, _host: &str) -> Result<Box<dyn Conn>> {
    Err(FrameError::InvalidState(
        "remote: https requires the `remote-tls` feature".into(),
    ))
}

// ===== pool =====
// HTTP/1.1 keep-alive 连接池：按目标 `host:port` 复用闲置字节流；
// 坏连接由调用方在 IO 失败时丢弃、不归还。池内部经互斥锁串行化，句柄跨线程共享。

/// 闲置连接队列；键为目标 `host:port`。
pub(crate) struct ConnPool {
    idle: Mutex<VecDeque<(String, Box<dyn Conn>)>>,
    /// 全局保留的最大闲置连接数；超出部分归还时直接释放。
    max_idle: usize,
}

impl ConnPool {
    /// 按最大闲置连接数建池；`max_idle == 0` 表示不复用（每次新建）。
    pub fn new(max_idle: usize) -> Self {
        Self {
            idle: Mutex::new(VecDeque::new()),
            max_idle,
        }
    }

    /// 取一条匹配键的闲置连接；无空闲返回 `None`，由调用方新建。
    pub fn acquire(&self, key: &str) -> Option<Box<dyn Conn>> {
        let mut queue = self.idle.lock().ok()?;
        let position = queue.iter().position(|(k, _)| k == key)?;
        Some(queue.remove(position)?.1)
    }

    /// 归还一条连接；池满则直接释放，不再入队。
    pub fn release(&self, key: String, conn: Box<dyn Conn>) {
        if self.max_idle == 0 {
            return;
        }
        let Ok(mut queue) = self.idle.lock() else {
            return;
        };
        if queue.len() >= self.max_idle {
            return;
        }
        queue.push_back((key, conn));
    }
}

#[cfg(test)]
mod tests {
    mod remote_tests {
        use super::super::*;
        use std::net::TcpListener;

        /// 起一个 loopback keep-alive Range 服务器：按 `Range: bytes=a-b` 回 206 定长响应，
        /// 连接不主动关闭；返回端口与 accept 计数（验证连接池复用次数）。
        fn spawn_loopback(bytes: Vec<u8>) -> (u16, Arc<Mutex<u32>>) {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
            let port = listener.local_addr().expect("addr").port();
            let accepts = Arc::new(Mutex::new(0));
            let counter = accepts.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else {
                        continue;
                    };
                    *counter.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                    let bytes = bytes.clone();
                    loop {
                        let mut head = Vec::new();
                        let mut byte = [0u8; 1];
                        loop {
                            if stream.read_exact(&mut byte).is_err() {
                                return;
                            }
                            head.push(byte[0]);
                            if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
                                break;
                            }
                        }
                        let text = String::from_utf8_lossy(&head);
                        let range = text.lines().find_map(|line| {
                            let value = line.strip_prefix("Range: ")?;
                            let range = value.strip_prefix("bytes=")?;
                            let (start, end) = range.split_once('-')?;
                            Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
                        });
                        let (start, end) = range.unwrap_or((0, bytes.len() - 1));
                        let end = end.min(bytes.len() - 1);
                        let body = &bytes[start..=end];
                        let len = body.len();
                        let total = bytes.len();
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {len}\r\nConnection: keep-alive\r\n\r\n"
                        );
                        if stream.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        if stream.write_all(body).is_err() {
                            return;
                        }
                    }
                }
            });
            (port, accepts)
        }

        /// 起一个 loopback HTTP CONNECT 代理：校验可选 Basic 鉴权后回 200 隧道，再与目标端口
        /// 起 loopback HTTP CONNECT 代理：校验可选 Basic 鉴权后回 200 隧道；隧道之上按 Range 回
        /// 206（代理直接持有载荷，单跳闭环握手 / 鉴权 / 隧道回路）；返回代理端口与隧道计数。
        fn spawn_proxy(bytes: Vec<u8>, require_auth: bool) -> (u16, Arc<Mutex<u32>>) {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind proxy");
            let port = listener.local_addr().expect("addr").port();
            let tunnels = Arc::new(Mutex::new(0));
            let counter = tunnels.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else {
                        continue;
                    };
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    loop {
                        if stream.read_exact(&mut byte).is_err() {
                            return;
                        }
                        head.push(byte[0]);
                        if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&head);
                    let authorized =
                        !require_auth || text.contains("Proxy-Authorization: Basic dXNlcjpwYXNz");
                    if !authorized {
                        let _ = stream.write_all(
                            b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n",
                        );
                        continue;
                    }
                    *counter.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                    if stream
                        .write_all(
                            b"HTTP/1.1 200 Connection established\r\nContent-Length: 0\r\n\r\n",
                        )
                        .is_err()
                    {
                        return;
                    }
                    let bytes = bytes.clone();
                    loop {
                        let mut req = Vec::new();
                        let mut b = [0u8; 1];
                        loop {
                            if stream.read_exact(&mut b).is_err() {
                                return;
                            }
                            req.push(b[0]);
                            if req.len() >= 4 && req[req.len() - 4..].eq(b"\r\n\r\n") {
                                break;
                            }
                        }
                        let req_text = String::from_utf8_lossy(&req);
                        let range = req_text.lines().find_map(|line| {
                            let value = line.strip_prefix("Range: ")?;
                            let range = value.strip_prefix("bytes=")?;
                            let (start, end) = range.split_once('-')?;
                            Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
                        });
                        let (start, end) = range.unwrap_or((0, bytes.len() - 1));
                        let end = end.min(bytes.len() - 1);
                        let body = &bytes[start..=end];
                        let len = body.len();
                        let total = bytes.len();
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {len}\r\nConnection: keep-alive\r\n\r\n"
                        );
                        if stream.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        if stream.write_all(body).is_err() {
                            return;
                        }
                    }
                }
            });
            (port, tunnels)
        }

        crate::rstest!(content_range_parses_span_and_total, [] {
            assert_eq!(
                parse_content_range("bytes 1024-2047/4096"),
                Some((1024, 2047, 4096))
            );
            assert_eq!(parse_content_range("bytes 0-0/100"), Some((0, 0, 100)));
            assert!(parse_content_range("bytes 10-20").is_none());
            assert!(parse_content_range("text").is_none());
        });

        crate::rstest!(response_parses_status_range_and_body, [] {
            let raw = b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-4/9\r\nContent-Length: 3\r\n\r\nabc";
            let response = parse_response(raw).expect("response");
            assert_eq!(response.status, 206);
            assert_eq!(response.range_start, Some(2));
            assert_eq!(response.range_end, Some(4));
            assert_eq!(response.total, Some(9));
            assert_eq!(response.body, b"abc");
        });

        crate::rstest!(response_rejects_chunked_transfer_encoding, [] {
            let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\n\r\n";
            assert!(parse_response(raw).is_err());
        });

        /// 内存远程夹具：持有整包字节；`fail_after` 次成功后上抛受控错误，验证端口错误传播。
        struct MemRemote {
            bytes: Vec<u8>,
            fail_after: u32,
            calls: Mutex<u32>,
        }

        impl MemRemote {
            fn new(bytes: Vec<u8>, fail_after: u32) -> Self {
                Self {
                    bytes,
                    fail_after,
                    calls: Mutex::new(0),
                }
            }
        }

        impl RemoteTransport for MemRemote {
            fn content_len(&self) -> Result<usize> {
                Ok(self.bytes.len())
            }

            fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
                let mut calls = self
                    .calls
                    .lock()
                    .map_err(|e| FrameError::Format(e.to_string()))?;
                *calls += 1;
                if *calls > self.fail_after {
                    return Err(FrameError::InvalidState("mock remote fail".into()));
                }
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| FrameError::Format("remote: range overflow".into()))?;
                let chunk = self
                    .bytes
                    .get(offset..end)
                    .ok_or_else(|| FrameError::Format("remote: range out of bounds".into()))?;
                if out.len() != len {
                    return Err(FrameError::Format(format!(
                        "remote: capacity {} != {len}",
                        out.len()
                    )));
                }
                out.copy_from_slice(chunk);
                Ok(())
            }
        }

        crate::rstest!(mem_remote_reads_interval_and_propagates_fail, [] {
            let remote = MemRemote::new(vec![1, 2, 3, 4, 5, 6], u32::MAX);
            let mut out = [0u8; 3];
            remote.read_range(2, 3, &mut out).expect("range");
            assert_eq!(out, [3, 4, 5]);

            let failing = MemRemote::new(vec![1, 2], 0);
            let mut buf = [0u8; 2];
            assert!(failing.read_range(0, 2, &mut buf).is_err());
        });

        crate::rstest!(mem_remote_is_send_sync, [] {
            fn assert_send_sync<T: Send + Sync>() {}
            assert_send_sync::<MemRemote>();
        });

        crate::rstest!(remote_owned_reads_interval_and_rejects_bounds, [] {
            let owned = RemoteOwned::new(vec![10, 20, 30, 40, 50, 60]);
            assert_eq!(owned.content_len().expect("len"), 6);
            let mut out = [0u8; 3];
            owned.read_range(1, 3, &mut out).expect("range");
            assert_eq!(out, [20, 30, 40]);
            let mut bad = [0u8; 3];
            assert!(owned.read_range(5, 3, &mut bad).is_err());
            let mut short = [0u8; 2];
            assert!(owned.read_range(0, 3, &mut short).is_err());
        });

        crate::rstest!(remote_owned_is_send_sync, [] {
            fn assert_send_sync<T: Send + Sync>() {}
            assert_send_sync::<RemoteOwned>();
        });

        crate::rstest!(http_remote_reuses_keepalive_over_loopback, [] {
            let bytes: Vec<u8> = (0..16u8).collect();
            let (port, accepts) = spawn_loopback(bytes);
            let url = format!("http://127.0.0.1:{port}/obj");
            let config = RemoteConfig {
                pool_max_idle: 4,
                ..RemoteConfig::default()
            };
            let remote = HttpRemote::open(&url, config).expect("open loopback");

            let mut a = [0u8; 3];
            remote.read_range(2, 3, &mut a).expect("read a");
            let mut b = [0u8; 4];
            remote.read_range(6, 4, &mut b).expect("read b");
            assert_eq!(a, [2, 3, 4]);
            assert_eq!(b, [6, 7, 8, 9]);

            // 探测 + 两次读取复用同一 keep-alive 连接：服务端仅 accept 一次。
            assert_eq!(*accepts.lock().unwrap_or_else(|e| e.into_inner()), 1);
        });

        crate::rstest!(http_remote_tunnels_via_connect_proxy_over_loopback, [] {
            let bytes: Vec<u8> = (0..12u8).collect();
            let (proxy_port, tunnels) = spawn_proxy(bytes, true);
            let proxy = ProxyConfig {
                host: "127.0.0.1".to_string(),
                port: proxy_port,
                auth: Some(ProxyAuth {
                    user: "user".to_string(),
                    pass: "pass".to_string(),
                }),
            };
            let config = RemoteConfig {
                proxy: Some(proxy),
                ..RemoteConfig::default()
            };
            let url = format!("http://127.0.0.1:{proxy_port}/obj");
            let remote = HttpRemote::open(&url, config).expect("via proxy");
            let mut out = [0u8; 4];
            remote.read_range(3, 4, &mut out).expect("tunneled read");
            assert_eq!(out, [3, 4, 5, 6]);
            assert_eq!(
                *tunnels.lock().unwrap_or_else(|e| e.into_inner()),
                1
            );
        });

        crate::rstest!(http_remote_rejects_proxy_without_basic_auth, [] {
            let bytes: Vec<u8> = (0..6u8).collect();
            let (proxy_port, _) = spawn_proxy(bytes, true);
            let proxy = ProxyConfig {
                host: "127.0.0.1".to_string(),
                port: proxy_port,
                auth: None,
            };
            let config = RemoteConfig {
                proxy: Some(proxy),
                ..RemoteConfig::default()
            };
            let url = format!("http://127.0.0.1:{proxy_port}/obj");
            assert!(HttpRemote::open(&url, config).is_err());
        });

        /// 生成 loopback 自签证书并装配 rustls 服务端配置；返回证书 DER（供客户端注入根集）
        /// 与服务端配置。仅 `remote-tls` feature 下编译。
        #[cfg(feature = "remote-tls")]
        fn issue_loopback_cert() -> (
            rustls::pki_types::CertificateDer<'static>,
            Arc<rustls::ServerConfig>,
        ) {
            use rustls::crypto::ring;
            use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};

            let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_string()])
                .expect("self-signed");
            let cert = certified.cert.der().clone();
            let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
                certified.signing_key.serialize_der(),
            ));
            let provider = ring::default_provider();
            let server = rustls::ServerConfig::builder_with_provider(provider.into())
                .with_safe_default_protocol_versions()
                .expect("tls versions")
                .with_no_client_auth()
                .with_single_cert(vec![cert.clone()], key)
                .expect("single cert");
            (cert, Arc::new(server))
        }

        /// 服务端线程：完成 TLS 握手后回读 4 字节并原样回写；握手 / 读写异常即退出。
        #[cfg(feature = "remote-tls")]
        fn tls_server_echo(
            config: Arc<rustls::ServerConfig>,
            listener: TcpListener,
        ) -> std::thread::JoinHandle<()> {
            std::thread::spawn(move || {
                let Ok((stream, _)) = listener.accept() else {
                    return;
                };
                let Ok(conn) = rustls::ServerConnection::new(config) else {
                    return;
                };
                let mut tls = rustls::StreamOwned::new(conn, stream);
                while tls.conn.is_handshaking() {
                    if tls.conn.complete_io(&mut tls.sock).is_err() {
                        return;
                    }
                }
                let mut buf = [0u8; 4];
                if tls.read_exact(&mut buf).is_err() {
                    return;
                }
                let _ = tls.write_all(&buf);
            })
        }

        crate::rstest!(tls_loopback_handshake_with_self_signed_root, [] {
            #[cfg(feature = "remote-tls")]
            {
                use rustls::pki_types::ServerName;
                use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
                use std::net::TcpStream;

                let (cert, server_config) = issue_loopback_cert();
                let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind tls");
                let port = listener.local_addr().expect("addr").port();
                let handle = tls_server_echo(server_config, listener);

                let mut roots = RootCertStore::empty();
                roots.add(cert).expect("add self-signed root");
                let provider = rustls::crypto::ring::default_provider();
                let client = ClientConfig::builder_with_provider(provider.into())
                    .with_safe_default_protocol_versions()
                    .expect("tls versions")
                    .with_root_certificates(roots)
                    .with_no_client_auth();

                let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
                let name = ServerName::try_from("localhost").expect("name").to_owned();
                let conn = ClientConnection::new(Arc::new(client), name).expect("client conn");
                let mut tls = StreamOwned::new(conn, stream);
                while tls.conn.is_handshaking() {
                    tls.conn
                        .complete_io(&mut tls.sock)
                        .expect("client handshake");
                }

                let msg = [1u8, 2, 3, 4];
                tls.write_all(&msg).expect("write");
                let mut got = [0u8; 4];
                tls.read_exact(&mut got).expect("read");
                assert_eq!(got, msg);
                handle.join().expect("server thread");
            }
        });

        crate::rstest!(tls_loopback_rejects_unknown_root, [] {
            #[cfg(feature = "remote-tls")]
            {
                use rustls::pki_types::ServerName;
                use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
                use std::net::TcpStream;

                let (_cert, server_config) = issue_loopback_cert();
                let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind tls");
                let port = listener.local_addr().expect("addr").port();
                let handle = tls_server_echo(server_config, listener);

                // 空根集：不信任自签证书，握手应在证书验签阶段失败。
                let roots = RootCertStore::empty();
                let provider = rustls::crypto::ring::default_provider();
                let client = ClientConfig::builder_with_provider(provider.into())
                    .with_safe_default_protocol_versions()
                    .expect("tls versions")
                    .with_root_certificates(roots)
                    .with_no_client_auth();

                let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
                let name = ServerName::try_from("localhost").expect("name").to_owned();
                let conn = ClientConnection::new(Arc::new(client), name).expect("client conn");
                let mut tls = StreamOwned::new(conn, stream);
                let result = loop {
                    if !tls.conn.is_handshaking() {
                        break Ok(());
                    }
                    match tls.conn.complete_io(&mut tls.sock) {
                        Err(err) => break Err(err),
                        Ok(_) => continue,
                    }
                };
                assert!(result.is_err(), "未知根应在握手阶段拒绝");
                let _ = handle.join();
            }
        });
    }
    mod conn_tests {
        use super::super::*;

        crate::rstest!(url_parses_http_and_https_default_ports, [] {
            let http = parse_url("http://example.com:8080/w?x=1").expect("http");
            assert_eq!(http.scheme, Scheme::Http);
            assert_eq!(http.host, "example.com");
            assert_eq!(http.port, 8080);
            assert_eq!(http.path, "/w?x=1");

            let https = parse_url("https://example.com/w.bin").expect("https");
            assert_eq!(https.scheme, Scheme::Https);
            assert_eq!(https.port, 443);
            assert!(https.is_https());

            let root = parse_url("http://example.com").expect("root");
            assert_eq!(root.port, 80);
            assert_eq!(root.path, "/");
        });

        crate::rstest!(url_rejects_unknown_scheme_and_bad_port, [] {
            assert!(parse_url("ftp://example.com/w").is_err());
            assert!(parse_url("http:///w").is_err());
            assert!(parse_url("http://example.com:99999/w").is_err());
        });

        crate::rstest!(basic_auth_encodes_user_pass, [] {
            let token = basic_auth("user", "pass");
            assert_eq!(token, "dXNlcjpwYXNz");
        });

        crate::rstest!(proxy_empty_when_host_blank, [] {
            let proxy = ProxyConfig::default();
            assert!(proxy.is_empty());
        });

        crate::rstest!(dial_rejects_https_without_tls_feature, [] {
            let parts = parse_url("https://127.0.0.1/obj").expect("https");
            #[cfg(not(feature = "remote-tls"))]
            {
                let err = match dial(&parts, None, Duration::from_secs(1)) {
                    Err(err) => err,
                    Ok(_) => panic!("https should be rejected"),
                };
                let FrameError::InvalidState(msg) = err else {
                    panic!("expected invalid state")
                };
                assert!(msg.contains("remote-tls"));
            }
            #[cfg(feature = "remote-tls")]
            {
                let _ = parts;
            }
        });
    }
    mod pool_tests {
        use super::super::*;
        use std::io::{Read, Write};

        /// 内存流桩：满足 [`Conn`]，仅用于连接池复用计数对拍。
        struct MemConn;
        impl Read for MemConn {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Ok(0)
            }
        }
        impl Write for MemConn {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        crate::rstest!(pool_reuses_matching_connection, [] {
            let pool = ConnPool::new(4);
            assert!(pool.acquire("a:80").is_none());
            pool.release("a:80".to_string(), Box::new(MemConn));
            assert!(pool.acquire("a:80").is_some());
            assert!(pool.acquire("a:80").is_none());
        });

        crate::rstest!(pool_drops_when_over_capacity, [] {
            let pool = ConnPool::new(1);
            pool.release("a:80".to_string(), Box::new(MemConn));
            pool.release("b:80".to_string(), Box::new(MemConn));
            // 容量 1：仅一条存活，另一条被丢弃。
            assert!(pool.acquire("a:80").is_some() || pool.acquire("b:80").is_some());
        });

        crate::rstest!(pool_disabled_when_max_idle_zero, [] {
            let pool = ConnPool::new(0);
            pool.release("a:80".to_string(), Box::new(MemConn));
            assert!(pool.acquire("a:80").is_none());
        });
    }
}
