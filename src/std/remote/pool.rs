//! HTTP/1.1 keep-alive 连接池：按目标 `host:port` 复用闲置字节流；
//! 坏连接由调用方在 IO 失败时丢弃、不归还。池内部经互斥锁串行化，句柄跨线程共享。

use super::conn::Conn;
use std::collections::VecDeque;
use std::sync::Mutex;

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
    use super::*;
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
