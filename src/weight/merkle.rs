//! Merkle 逐条目包含证明：名绑定叶子 + 定长 SHA-256 节点摘要 + 根 / 证明 / 验证。
//!
//! 摘要原语复用 [`crate::std::sha2`]；本模块只组装树结构与名绑定语义，不认识档案条目表、
//! 不接文件源。叶子顺序即记录表顺序；奇数层复制末节点补齐成对；证明与验证共用同一份补奇
//! 规则，避免两处各写一遍。
//!
//! 域前缀防第二原像与跨层互换：叶子 `0x00`、内部节点 `0x01`、纯字节 `0x02`（预留去重
//! 代表表哈希键）。证明本轮只在内存持有，字节序列化线序待归档消费方落地。

use crate::std::sha2::{Digest, Sha256, DIGEST_LEN};

/// 叶子域前缀：与内部节点区分，防止内部节点被伪造为叶子。
const LEAF_PREFIX: u8 = 0x00;
/// 内部节点域前缀：左右两个摘要折叠。
const NODE_PREFIX: u8 = 0x01;
/// 纯字节域前缀：不绑名字，预留去重代表表哈希键。
const BYTES_PREFIX: u8 = 0x02;

/// 叶子哈希：域前缀 + 名字长度（LE u64）+ 名字字节 + 载荷字节。
#[must_use]
pub fn leaf(name: &str, data: &[u8]) -> Digest {
    let mut ctx = Sha256::new();
    ctx.update(&[LEAF_PREFIX]);
    ctx.update(&(name.len() as u64).to_le_bytes());
    ctx.update(name.as_bytes());
    ctx.update(data);
    ctx.finish()
}

/// 纯字节摘要：域前缀 `0x02`，不绑名字；预留去重代表表哈希键。
#[must_use]
pub fn hash_bytes(data: &[u8]) -> Digest {
    let mut ctx = Sha256::new();
    ctx.update(&[BYTES_PREFIX]);
    ctx.update(data);
    ctx.finish()
}

/// 内部节点：域前缀 `0x01` + 左摘要 + 右摘要。
fn pair(left: &Digest, right: &Digest) -> Digest {
    let mut ctx = Sha256::new();
    ctx.update(&[NODE_PREFIX]);
    ctx.update(left);
    ctx.update(right);
    ctx.finish()
}

/// 奇数层复制末节点补齐成对；`root` 与 `prove` 共用这一份规则。
fn pad(level: &mut Vec<Digest>) {
    if !level.len().is_multiple_of(2) {
        if let Some(last) = level.last().copied() {
            level.push(last);
        }
    }
}

/// 补齐后的一层两两折叠，产出下一层。
fn fold(level: Vec<Digest>) -> Vec<Digest> {
    level
        .chunks(2)
        .map(|chunk| pair(&chunk[0], &chunk[1]))
        .collect()
}

/// 由叶子列表计算 Merkle 根；空列表返回全零数组，调用方应拒绝空账本。
#[must_use]
pub fn root(leaves: &[Digest]) -> Digest {
    if leaves.is_empty() {
        return [0u8; DIGEST_LEN];
    }
    let mut level = leaves.to_vec();
    while level.len() > 1 {
        pad(&mut level);
        level = fold(level);
    }
    level[0]
}

/// 单条目包含证明：叶子原位下标 + 自底向上的兄弟节点序列。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    /// 叶子在原列表的下标（折叠减半不回填此位）。
    index: usize,
    /// 兄弟节点，按从叶子到根的顺序。
    siblings: Vec<Digest>,
}

impl Proof {
    /// 叶子在原列表的下标。
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    /// 兄弟节点，按从叶子到根的顺序。
    #[must_use]
    pub fn siblings(&self) -> &[Digest] {
        &self.siblings
    }
}

/// 生成下标的包含证明；下标越界返回 `None`。
#[must_use]
pub fn prove(leaves: &[Digest], index: usize) -> Option<Proof> {
    if index >= leaves.len() {
        return None;
    }
    let mut level = leaves.to_vec();
    // 折叠游标与返回下标是两个东西：游标逐层减半，`Proof::index` 必须留着叶子原位。
    let mut at = index;
    let mut siblings = Vec::new();
    while level.len() > 1 {
        pad(&mut level);
        siblings.push(level[at ^ 1]);
        level = fold(level);
        at /= 2;
    }
    Some(Proof { index, siblings })
}

/// 仅用一个叶子摘要、包含证明和已签名根验证归属，不接触其他条目。
#[must_use]
pub fn verify_proof(leaf_hash: &Digest, proof: &Proof, merkle_root: &Digest) -> bool {
    let mut node = *leaf_hash;
    let mut index = proof.index;
    for sibling in proof.siblings() {
        node = if index.is_multiple_of(2) {
            pair(&node, sibling)
        } else {
            pair(sibling, &node)
        };
        index /= 2;
    }
    node == *merkle_root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaves(names: &[&str]) -> Vec<Digest> {
        names
            .iter()
            .enumerate()
            .map(|(index, name)| leaf(name, &[index as u8; 16]))
            .collect()
    }

    crate::rstest!(merkle_every_index_proves_against_root, [] {
        let names = ["a", "b", "c", "d", "e", "f", "g"];
        let tree = leaves(&names);
        let merkle_root = root(&tree);
        for (index, digest) in tree.iter().enumerate() {
            let proof = prove(&tree, index).expect("证明应存在");
            assert!(verify_proof(digest, &proof, &merkle_root), "下标 {index} 应验证通过");
            assert_eq!(proof.index(), index, "证明要记住叶子原位 {index}");
            assert_eq!(proof.siblings().len(), 3);
        }
    });

    crate::rstest!(merkle_rejects_tampered_leaf, [] {
        let tree = leaves(&["a", "b", "c", "d"]);
        let merkle_root = root(&tree);
        let proof = prove(&tree, 1).expect("证明应存在");
        let fake = leaf("b", &[0xFF; 16]);
        assert!(!verify_proof(&fake, &proof, &merkle_root));
    });

    crate::rstest!(merkle_rejects_wrong_root, [] {
        let tree = leaves(&["a", "b", "c"]);
        let other = leaves(&["x", "y", "z"]);
        let proof = prove(&tree, 0).expect("证明应存在");
        assert!(!verify_proof(&tree[0], &proof, &root(&other)));
    });

    crate::rstest!(merkle_out_of_range_proof_is_none, [] {
        let tree = leaves(&["a", "b"]);
        assert!(prove(&tree, 5).is_none());
    });

    crate::rstest!(merkle_empty_root_is_all_zero, [] {
        assert_eq!(root(&[]), [0u8; DIGEST_LEN]);
    });

    crate::rstest!(merkle_leaf_binds_name, [] {
        let data = [0x77u8; 16];
        assert_ne!(leaf("a", &data), leaf("b", &data));
    });
}
