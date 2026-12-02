//! SHA-256 摘要：委托 RustCrypto [`sha2`] crate 的后端——x86 SHA-NI / ARMv8 `sha2` / WASM
//! simd 运行期检测，软件兜底；本模块只保留定长摘要类型与流式 / 一次性接口，不绑定名字或
//! 档案语义。名绑定叶子与 Merkle 树在档案层组装。
//!
//! 正确性由 NIST 锁定向量兜底（空串与 `abc` 摘要见模块测试）。

use sha2::{Digest as Sha2Digest, Sha256 as Inner};

/// 摘要长度（字节）。
pub const DIGEST_LEN: usize = 32;

/// 摘要字节定长数组。
pub type Digest = [u8; DIGEST_LEN];

/// 流式哈希上下文：委托内层实现，可增量吸收任意长度字节，最后取摘要。
#[derive(Clone)]
pub struct Sha256(Inner);

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// 新建哈希上下文。
    #[must_use]
    pub fn new() -> Self {
        Self(Inner::new())
    }

    /// 增量吸收一段字节。
    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// 结束并产出摘要（消耗 self）。
    #[must_use]
    pub fn finish(self) -> Digest {
        let out = self.0.finalize();
        let mut buf = [0u8; DIGEST_LEN];
        buf.copy_from_slice(out.as_slice());
        buf
    }
}

/// 一次性摘要：喂入整段字节直接产出摘要。
#[must_use]
pub fn digest(bytes: &[u8]) -> Digest {
    let out = Inner::digest(bytes);
    let mut buf = [0u8; DIGEST_LEN];
    buf.copy_from_slice(out.as_slice());
    buf
}

#[cfg(test)]
mod tests {
    use super::{digest, Sha256, DIGEST_LEN};

    fn hex(digest: &[u8]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    crate::rstest!(sha2_empty_nist_vector, [] {
        assert_eq!(
            hex(&digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    });

    crate::rstest!(sha2_abc_nist_vector, [] {
        assert_eq!(
            hex(&digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    });

    crate::rstest!(sha2_chunked_matches_one_shot, [] {
        let data = vec![0x5au8; 200];
        let whole = digest(&data);
        let mut ctx = Sha256::new();
        let (chunks, remainder) = data.as_chunks::<7>();
        for chunk in chunks {
            ctx.update(chunk);
        }
        ctx.update(remainder);
        assert_eq!(ctx.finish(), whole);
        assert_eq!(whole.len(), DIGEST_LEN);
    });

    crate::rstest!(sha2_distinct_inputs_distinct, [] {
        assert_ne!(digest(b"x"), digest(b"y"));
        assert_ne!(digest(b""), [0u8; DIGEST_LEN]);
    });
}
