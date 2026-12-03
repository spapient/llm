//! 传输连接抽象：TCP 直连 / HTTP CONNECT 代理隧道 / TLS 包装，统一为可读写字节流。
//!
//! 纯 std 网络层；TLS 仅在 `remote-tls` feature 下经 rustls 接线，未开启时 `https://`
//! 显式拒绝。代理与目标地址解析、Basic 鉴权编码均在本模块闭环。

use crate::std::error::{FrameError, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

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

#[cfg(test)]
mod tests {
    use super::*;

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
