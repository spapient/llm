//! 量化方案配置。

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

impl crate::config::Config for QuantConfig {
    fn validate(&self) -> Result<()> {
        if self.scheme != QuantScheme::None && self.group_size == 0 {
            return Err(FrameError::InvalidState(
                "quant group_size must be > 0 when scheme is set".into(),
            ));
        }
        Ok(())
    }
}
