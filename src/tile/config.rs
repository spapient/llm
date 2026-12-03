//! tile 基线配置：块 / 网格维度、调度注解与可选路由 / 量化默认值。
//!
//! 本结构是代码侧的 typed 默认装配点；档案（`.cargo/tile/*.toml`）三层合并与
//! lowering 回退属 P2，本层不接文件装载。单 kernel 的绑定名、形参形状与数据流
//! 语句仍留在 IR 内，不进全局配置。

use super::desc::{ScheduleAnnot, TileDim};
use super::primitives::{QuantBlock, RouterConfig};
use crate::std::error::Result;

/// 算子族 / 设备族的 tile 基线默认；非 MoE / 非量化场景对应可选项置 `None`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileConfig {
    /// 单块 tile 维度（M/N/K）。
    pub block: TileDim,
    /// 启动网格维度（M/N/K）。
    pub grid: TileDim,
    /// 调度注解默认（流水级数 / 线程 / 展开 / 张量化）。
    pub schedule: ScheduleAnnot,
    /// MoE 路由默认参数。
    pub router: Option<RouterConfig>,
    /// 分组量化默认块。
    pub quant: Option<QuantBlock>,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            block: TileDim::new(16, 16, 16),
            grid: TileDim::new(1, 1, 1),
            schedule: ScheduleAnnot::default(),
            router: None,
            quant: None,
        }
    }
}

impl TileConfig {
    /// 校验并装配：块 / 网格维度为正，调度注解不变量成立，可选路由 / 量化按各自规则校验。
    pub fn checked(
        block: TileDim,
        grid: TileDim,
        schedule: ScheduleAnnot,
        router: Option<RouterConfig>,
        quant: Option<QuantBlock>,
    ) -> Result<Self> {
        let block = TileDim::checked(block.m, block.n, block.k)?;
        let grid = TileDim::checked(grid.m, grid.n, grid.k)?;
        schedule.validate()?;
        if let Some(router) = router {
            RouterConfig::checked(router.num_experts, router.top_k, router.group_size)?;
        }
        if let Some(quant) = quant {
            QuantBlock::checked(quant.dtype(), quant.group_size())?;
        }
        Ok(Self {
            block,
            grid,
            schedule,
            router,
            quant,
        })
    }

    /// 校验既有配置实例的不变量（供装配审计复用）。
    pub fn validate(&self) -> Result<()> {
        Self::checked(
            self.block,
            self.grid,
            self.schedule,
            self.router,
            self.quant,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;

    crate::rstest!(tile_config_default_is_valid, [] {
        let config = TileConfig::default();
        config.validate().expect("default tile config");
        assert_eq!(config.block, TileDim::new(16, 16, 16));
        assert!(config.router.is_none());
        assert!(config.quant.is_none());
    });

    crate::rstest!(tile_config_rejects_zero_block_axis, [] {
        let grid = TileDim::new(1, 1, 1);
        assert!(TileConfig::checked(
            TileDim::new(0, 16, 16),
            grid,
            ScheduleAnnot::default(),
            None,
            None,
        )
        .is_err());
        assert!(TileConfig::checked(
            TileDim::new(16, 0, 16),
            grid,
            ScheduleAnnot::default(),
            None,
            None,
        )
        .is_err());
    });

    crate::rstest!(tile_config_rejects_zero_grid_axis, [] {
        let block = TileDim::new(16, 16, 16);
        assert!(TileConfig::checked(
            block,
            TileDim::new(1, 0, 1),
            ScheduleAnnot::default(),
            None,
            None,
        )
        .is_err());
    });

    crate::rstest!(tile_config_accepts_valid_router_and_quant, [] {
        let router = RouterConfig::checked(8, 2, 32).expect("router");
        let quant = QuantBlock::checked(DType::F32, 32).expect("quant");
        let config = TileConfig::checked(
            TileDim::new(16, 16, 16),
            TileDim::new(4, 4, 1),
            ScheduleAnnot::default(),
            Some(router),
            Some(quant),
        )
        .expect("config");
        config.validate().expect("roundtrip");
    });

    crate::rstest!(tile_config_rejects_invalid_router, [] {
        let router = RouterConfig {
            num_experts: 4,
            top_k: 8,
            group_size: 32,
        };
        assert!(TileConfig::checked(
            TileDim::new(16, 16, 16),
            TileDim::new(1, 1, 1),
            ScheduleAnnot::default(),
            Some(router),
            None,
        )
        .is_err());
    });

    crate::rstest!(tile_config_rejects_invalid_schedule, [] {
        let invalid = ScheduleAnnot {
            num_stages: 0,
            threads: 128,
            unroll: false,
            tensorize: false,
        };
        assert!(TileConfig::checked(
            TileDim::new(16, 16, 16),
            TileDim::new(1, 1, 1),
            invalid,
            None,
            None,
        )
        .is_err());
    });
}
