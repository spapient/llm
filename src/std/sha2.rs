//! SHA-256（FIPS 180-4）摘要：纯 Rust、零三方依赖、无运行期随机状态。
//!
//! 流式上下文 [`Sha256`] 可分段喂字节；一次性入口 [`digest`]。正确性由 NIST 锁定向量
//! 兜底（空串与 `abc` 摘要见模块测试）。
//! 本模块只认原始字节、不绑定名字或档案语义；名绑定叶子与 Merkle 树在档案层组装。

/// 摘要长度（字节）。
pub const DIGEST_LEN: usize = 32;

/// 摘要字节定长数组。
pub type Digest = [u8; DIGEST_LEN];

/// 初始哈希值（FIPS 180-4 §5.3.3，前 8 个素数小数部分的平方根）。
const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// 轮常量（前 64 位素数小数部分的立方根）。
const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// 流式哈希上下文：可增量吸收任意长度字节，最后取摘要。
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    fill: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// 新建哈希上下文。
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: H0,
            buf: [0u8; 64],
            fill: 0,
            total: 0,
        }
    }

    /// 增量吸收一段字节。
    pub fn update(&mut self, bytes: &[u8]) {
        self.total = self.total.saturating_add(bytes.len() as u64);
        let mut input = bytes;

        if self.fill > 0 {
            let need = 64 - self.fill;
            let take = need.min(input.len());
            self.buf[self.fill..self.fill + take].copy_from_slice(&input[..take]);
            self.fill += take;
            if self.fill == 64 {
                let block = self.buf;
                compress(&mut self.state, &block);
                self.fill = 0;
            }
            input = &input[take..];
        }

        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            compress(&mut self.state, &block);
            input = &input[64..];
        }

        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.fill = input.len();
        }
    }

    /// 结束并产出摘要（消耗 self）。
    #[must_use]
    pub fn finish(mut self) -> Digest {
        let bit_len = self.total.wrapping_mul(8);
        self.buf[self.fill] = 0x80;
        self.fill += 1;
        if self.fill > 56 {
            for slot in &mut self.buf[self.fill..] {
                *slot = 0;
            }
            let block = self.buf;
            compress(&mut self.state, &block);
            self.fill = 0;
        }
        for slot in &mut self.buf[self.fill..56] {
            *slot = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        compress(&mut self.state, &block);

        let mut out = [0u8; DIGEST_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// 一次性摘要：喂入整段字节直接产出摘要。
#[must_use]
pub fn digest(bytes: &[u8]) -> Digest {
    let mut ctx = Sha256::new();
    ctx.update(bytes);
    ctx.finish()
}

/// 压缩一个 64 字节块，更新链变量。
fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, word) in w.iter_mut().enumerate().take(16) {
        let at = i * 4;
        *word = u32::from_be_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    for (i, &k) in K.iter().enumerate() {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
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
