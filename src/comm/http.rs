//! 极简 HTTP/1.1 请求 / 响应字节编解码。
//!
//! 仅落地请求行 / 状态行 + 头块 + 消息体的自包含编解码，供 RPC 通道复用文本协议封装；
//! 不启服务端路由、不做 keep-alive 管道复用、不解析 chunked、不接 TLS（均为后续边界）。
//! 无第三方 HTTP 依赖，纯字节游标解析。

use crate::std::error::FrameError;

/// 请求方法封闭轴（标准方法大写）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HttpMethod {
    #[default]
    Get,
    Post,
    Put,
    Delete,
}

crate::name_enum!(HttpMethod {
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
    if !has_cl {
        out.push_str(&format!("Content-Length: {body_len}\r\n"));
    }
    for (key, value) in headers {
        out.push_str(&format!("{key}: {value}\r\n"));
    }
}

/// 定位头块结束（`\r\n\r\n` 之后的字节下标）；缺失返回格式错误。
fn head_block_end(bytes: &[u8]) -> Result<usize, FrameError> {
    bytes
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
        .ok_or_else(|| FrameError::Format("http: missing header block terminator".into()))
}

fn parse_header_lines(head: &[u8]) -> Result<Vec<(String, String)>, FrameError> {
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

fn body_for(headers: &[(String, String)], raw_body: &[u8]) -> Result<Vec<u8>, FrameError> {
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

/// 剥离传输派生的 `Content-Length` 头；业务头回显不含重建出的长度。
fn strip_content_length(headers: Vec<(String, String)>) -> Vec<(String, String)> {
    headers
        .into_iter()
        .filter(|(key, _)| !key.eq_ignore_ascii_case("content-length"))
        .collect()
}

impl HttpRequest {
    /// 序列化为 HTTP/1.1 请求字节；未给 `Content-Length` 时按体长自补。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = String::new();
        out.push_str(&format!(
            "{} {} HTTP/1.1\r\n",
            self.method.as_str(),
            self.path
        ));
        append_headers(&mut out, &self.headers, self.body.len());
        out.push_str("\r\n");
        let mut bytes = out.into_bytes();
        bytes.extend_from_slice(&self.body);
        bytes
    }

    /// 从字节解码一条请求；返回请求与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), FrameError> {
        let end = head_block_end(bytes)?;
        let head = &bytes[..end - 4];
        let mut lines = head.split(|b| *b == b'\n');
        let request_line = lines
            .next()
            .ok_or_else(|| FrameError::Format("http: missing request line".into()))?;
        let parts: Vec<&[u8]> = request_line
            .strip_suffix(b"\r")
            .unwrap_or(request_line)
            .split(|b| *b == b' ')
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() != 3 {
            return Err(FrameError::Format("http: malformed request line".into()));
        }
        let method = parts[0];
        let path = parts[1];
        let version = parts[2];
        if version != b"HTTP/1.1" {
            return Err(FrameError::Format("http: unsupported http version".into()));
        }
        let method_text = String::from_utf8_lossy(method);
        let method = HttpMethod::from_name(method_text.trim())
            .ok_or_else(|| FrameError::Format("http: unknown method".into()))?;
        let path = String::from_utf8_lossy(path).trim().to_string();
        if path.is_empty() {
            return Err(FrameError::Format("http: empty request path".into()));
        }
        let headers = parse_header_lines(&head[request_line.len() + 1..])?;
        let body = body_for(&headers, &bytes[end..])?;
        let body_len = body.len();
        let headers = strip_content_length(headers);
        Ok((
            Self {
                method,
                path,
                headers,
                body,
            },
            end + body_len,
        ))
    }

    /// 大小写不敏感取头值。
    pub fn header(&self, name: &str) -> Option<&str> {
        header_value(&self.headers, name)
    }
}

impl HttpResponse {
    /// 序列化为 HTTP/1.1 响应字节；未给 `Content-Length` 时按体长自补。
    pub fn encode(&self) -> Vec<u8> {
        let mut out = String::new();
        out.push_str(&format!("HTTP/1.1 {} {}\r\n", self.status, self.reason));
        append_headers(&mut out, &self.headers, self.body.len());
        out.push_str("\r\n");
        let mut bytes = out.into_bytes();
        bytes.extend_from_slice(&self.body);
        bytes
    }

    /// 从字节解码一条响应；返回响应与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), FrameError> {
        let end = head_block_end(bytes)?;
        let head = &bytes[..end - 4];
        let mut lines = head.split(|b| *b == b'\n');
        let status_line = lines
            .next()
            .ok_or_else(|| FrameError::Format("http: missing status line".into()))?;
        let parts: Vec<&[u8]> = status_line
            .strip_suffix(b"\r")
            .unwrap_or(status_line)
            .split(|b| *b == b' ')
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() < 3 {
            return Err(FrameError::Format("http: malformed status line".into()));
        }
        let version = parts[0];
        let status = parts[1];
        let reason = &parts[2..];
        if version != b"HTTP/1.1" {
            return Err(FrameError::Format("http: unsupported http version".into()));
        }
        let status_text = String::from_utf8_lossy(status);
        let status: u16 = status_text
            .parse()
            .map_err(|_| FrameError::Format("http: bad status code".into()))?;
        let reason = String::from_utf8_lossy(&reason.join(&b' '))
            .trim()
            .to_string();
        let headers = parse_header_lines(&head[status_line.len() + 1..])?;
        let body = body_for(&headers, &bytes[end..])?;
        let body_len = body.len();
        let headers = strip_content_length(headers);
        Ok((
            Self {
                status,
                reason,
                headers,
                body,
            },
            end + body_len,
        ))
    }

    /// 大小写不敏感取头值。
    pub fn header(&self, name: &str) -> Option<&str> {
        header_value(&self.headers, name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    crate::rstest!(http_request_roundtrip_preserves_method_path_headers_body, [] {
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

    crate::rstest!(http_response_roundtrip_preserves_status_reason_body, [] {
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

    crate::rstest!(http_rejects_unknown_method_bad_status_and_truncated_head, [] {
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
        resp[9..12].copy_from_slice(b"999");
        // 状态行 "HTTP/1.1 200 OK"，状态码段被改后仍应可解析为 999；坏码用非数字验证。
        resp[9..12].copy_from_slice(b"abc");
        assert!(HttpResponse::decode(&resp).is_err());

        assert!(HttpRequest::decode(b"GET / HTTP/1.1\r\n").is_err());
    });

    crate::rstest!(http_request_response_over_loopback, [] {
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
}
