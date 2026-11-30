//! CRC-32（IEEE 802.3 反射多项式 `0xEDB8_8320`，八路查表）。

const POLY: u32 = 0xEDB8_8320;
static TABLE: [[u32; 256]; 8] = crc_table();

const fn crc_table() -> [[u32; 256]; 8] {
    let mut slice = [[0u32; 256]; 8];
    let mut idx = 0;
    while idx < 256 {
        let mut value = idx as u32;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ (POLY & 0u32.wrapping_sub(value & 1));
            bit += 1;
        }
        slice[0][idx] = value;
        idx += 1;
    }
    let mut level = 1;
    while level < 8 {
        let mut idx = 0;
        while idx < 256 {
            let previous = slice[level - 1][idx];
            slice[level][idx] = (previous >> 8) ^ slice[0][(previous & 0xFF) as usize];
            idx += 1;
        }
        level += 1;
    }
    slice
}

/// 一次性摘要（初始与末态取反）。
#[must_use]
#[inline]
pub fn crc32(bytes: &[u8]) -> u32 {
    Crc32::new().update(bytes).finish()
}

/// 从已有内部状态续算分段字节；返回内部状态，取结果时再取反。
#[must_use]
#[inline]
pub fn update(mut crc: u32, bytes: &[u8]) -> u32 {
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        let head = crc ^ u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let tail = u32::from_le_bytes([word[4], word[5], word[6], word[7]]);
        crc = TABLE[7][(head & 0xFF) as usize]
            ^ TABLE[6][((head >> 8) & 0xFF) as usize]
            ^ TABLE[5][((head >> 16) & 0xFF) as usize]
            ^ TABLE[4][(head >> 24) as usize]
            ^ TABLE[3][(tail & 0xFF) as usize]
            ^ TABLE[2][((tail >> 8) & 0xFF) as usize]
            ^ TABLE[1][((tail >> 16) & 0xFF) as usize]
            ^ TABLE[0][(tail >> 24) as usize];
    }
    for byte in rest {
        crc = TABLE[0][((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// 流式 CRC 状态：跨多次追加续算。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: !0 }
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        self.state = update(self.state, bytes);
        self
    }

    #[must_use]
    #[inline]
    pub fn finish(self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(crc_frozen_vectors, [] {
        let vectors: [(&str, u32); 4] = [
            ("", 0x0000_0000),
            ("123456789", 0xCBF4_3926),
            ("a", 0xE8B7_BE43),
            ("abc", 0x3524_41C2),
        ];
        for (input, expected) in vectors {
            assert_eq!(crc32(input.as_bytes()), expected);
        }
    });

    crate::rstest!(crc_chunked_matches_one_shot, [] {
        let data: Vec<u8> = (0u8..=250).collect();
        let whole = crc32(&data);
        let mut state = !0u32;
        for chunk in data.chunks(7) {
            state = update(state, chunk);
        }
        assert_eq!(!state, whole);
        let mut streaming = Crc32::new();
        for chunk in data.chunks(7) {
            streaming.update(chunk);
        }
        assert_eq!(streaming.finish(), whole);
    });

    crate::rstest!(crc_default_matches_new, [] {
        assert_eq!(Crc32::default(), Crc32::new());
    });
}
