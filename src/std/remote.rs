//! 远程按需传输端口与同步 HTTP/1.1 Range 客户端（零外部网络依赖，TLS 可选）。
//!
//! [`RemoteTransport`] 端口隔离真实网络实现与内存测试夹具；[`HttpRemote`] 经 TCP /
//! CONNECT 代理隧道（可选 rustls TLS，`remote-tls` feature）发 `Range` 请求，按
//! `206 Partial Content` + `Content-Range` 校验区间归属。连接池、区间合并 / 预取、
//! 磁盘稀疏缓存、跨片路由分别见 [`pool`] / [`cache`] / [`disk`] / [`shard`] 子模块。
//!
//! 分层口径：本模块为 std 叶子，不回引 storage / weight / dtype；远程后端适配见
//! [`crate::storage::LazyRemote`]。

mod cache;
mod conn;
mod disk;
mod pool;
mod shard;
mod spans;

pub use cache::{CachePolicy, CachedRemote};
pub use conn::{ProxyAuth, ProxyConfig};
pub use shard::{RemoteShardSet, RemoteShardSource, ShardEntry};

use crate::std::error::{FrameError, Result};
use pool::ConnPool;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use conn::{dial, parse_url, UrlParts};

/// 远程字节来源端口：按区间取字节，支撑惰性条目首次访问物化。
///
/// 实现须满足 [`Send`] + [`Sync`]：远程句柄经 `Arc` 跨线程共享，并发物化同一条目时
/// 由实现内部串行化（与 [`crate::storage::LazyFile`] 句柄锁同口径）。
pub trait RemoteTransport: Send + Sync {
    /// 载体总字节数（探测期取得并缓存）。
    fn content_len(&self) -> Result<usize>;

    /// 把 `[offset, offset + len)` 段拷进 `out`；`out` 长度须等于 `len`。
    ///
    /// 越界、溢出或容量不符返回 [`FrameError::Format`]；网络 / 协议失败由实现给类别。
    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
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
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote: range overflow".into()))?;
        let chunk = self
            .0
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
                *this
                    .total
                    .lock()
                    .map_err(|e| FrameError::Format(format!("remote: lock {e}")))? = Some(total);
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
fn read_response(conn: &mut dyn conn::Conn) -> Result<(Vec<u8>, bool)> {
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
        self.total
            .lock()
            .map_err(|e| FrameError::Format(format!("remote: lock {e}")))?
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

#[cfg(test)]
mod tests {
    use super::*;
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
                    .write_all(b"HTTP/1.1 200 Connection established\r\nContent-Length: 0\r\n\r\n")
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

        let certified =
            rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).expect("self-signed");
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
