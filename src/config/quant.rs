//! 量化方案配置。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

/// 量化方案。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum QuantScheme {
    #[default]
    None,
    Int8PerTensor,
    Int8PerChannel,
    GroupWiseQ4,
    GroupWiseQ6,
    Fp8E4M3,
    Fp8E5M2,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    pub group_size: usize,
}

impl QuantScheme {
    /// 方案允许的权重存储精度族；`None` 表示方案不限定存储精度。
    fn storage_family(self) -> Option<&'static [DType]> {
        match self {
            QuantScheme::None => None,
            QuantScheme::Int8PerTensor | QuantScheme::Int8PerChannel => {
                Some(&[DType::I8, DType::QInt8])
            }
            QuantScheme::GroupWiseQ4 => Some(&[DType::Q4_0, DType::Q4_K]),
            QuantScheme::GroupWiseQ6 => Some(&[DType::Q6_K]),
            QuantScheme::Fp8E4M3 => Some(&[DType::F8E4M3]),
            QuantScheme::Fp8E5M2 => Some(&[DType::F8E5M2]),
        }
    }

    /// 该方案是否依赖分组块大小（group-wise K-quant 路径）。
    const fn is_group_wise(self) -> bool {
        matches!(self, QuantScheme::GroupWiseQ4 | QuantScheme::GroupWiseQ6)
    }
}

impl QuantConfig {
    /// 权重存储精度与量化方案是否同族；方案不限定精度时恒为通过。
    pub fn storage_matches(&self, storage: DType) -> bool {
        match self.scheme.storage_family() {
            Some(family) => family.contains(&storage),
            None => true,
        }
    }
}

impl crate::config::Config for QuantConfig {
    fn validate(&self) -> Result<()> {
        if self.scheme.is_group_wise() && self.group_size == 0 {
            return Err(FrameError::InvalidState(
                "group-wise quantization requires group_size > 0".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    crate::rstest!(quant_groupwise_requires_group_size, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 0,
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(quant_groupwise_with_size_valid, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ6,
            group_size: 64,
        };
        cfg.validate().expect("groupwise with size valid");
    });

    crate::rstest!(quant_storage_family_match, [] {
        let int8 = QuantConfig {
            scheme: QuantScheme::Int8PerChannel,
            group_size: 0,
        };
        assert!(int8.storage_matches(DType::I8));
        assert!(!int8.storage_matches(DType::F32));

        let q4 = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 64,
        };
        assert!(q4.storage_matches(DType::Q4_K));

        let none = QuantConfig::default();
        assert!(none.storage_matches(DType::F32));
    });
}
