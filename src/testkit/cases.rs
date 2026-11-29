//! 基准边界夹具：bench / iai 两个 harness 共用的纯逻辑待测入口与一次性装载。
//!
//! 结构体只承载状态与固有操作（标签、逐轮步骤、每轮工作量），不依赖任何 harness 契约；
//! 各 harness 在自身 cases 模块挂 trait 实现并装配报告，避免同一边界在两套 harness 各抄一份。
//! 夹具一律落在主机 CPU 参考路径，不触设备侧句柄。

use crate::config::archive::parse_operators;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use crate::format::detect;
use crate::pipeline::dispatch::Dispatcher;
use crate::std::shape::{MemoryLayout, Shape, Strides};
use crate::testkit::unit::{fixture_operators_text, fixture_profile, fixture_view};
use crate::weight::{FormatKind, WeightBag, WeightEntry};

const SHAPES: [&[usize]; 4] = [&[2, 3, 4], &[16, 32], &[1, 512, 7], &[8, 8, 8, 8]];

/// 形状元素数推算 + 行主序步长推导。
pub struct ShapeArithmetic;

impl ShapeArithmetic {
    /// 用例标签（报告行定位用）。
    pub const LABEL: &'static str = "shape_numel_strides";

    /// 跑一轮形状算术。
    pub fn step(&mut self, iter: u64) {
        let dims = SHAPES[iter as usize % SHAPES.len()];
        let shape = Shape::new(dims);
        let _ = shape.numel_checked();
        let _ = Strides::row_major_checked(&shape);
    }
}

/// 算子 TOML 档案解析（文本一次性载入，每轮解析）。
pub struct ArchiveParse {
    text: String,
}

impl ArchiveParse {
    pub const LABEL: &'static str = "operators_archive_parse";

    /// 装载随仓算子档案文本。
    pub fn load() -> Self {
        Self {
            text: fixture_operators_text(),
        }
    }

    /// 跑一轮档案解析。
    pub fn step(&mut self, _iter: u64) {
        let _ = parse_operators(&self.text);
    }

    /// 每轮解析的档案字节数（吞吐推算口径）。
    pub fn work(&self) -> usize {
        self.text.len()
    }
}

/// 按名选核：画像配置已灌入，每轮走偏好链匹配。
pub struct DispatchSelect {
    dispatcher: Dispatcher,
}

impl DispatchSelect {
    pub const LABEL: &'static str = "dispatch_select_by_name";

    /// 装载随仓档案并灌入调度器。
    pub fn load() -> Self {
        Self {
            dispatcher: Dispatcher::from_profile(&fixture_profile()),
        }
    }

    /// 跑一轮按名选核。
    pub fn step(&mut self, _iter: u64) {
        let _ = self.dispatcher.select_name(
            "matmul",
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        );
    }
}

/// 权重包首维二分片（零拷贝视图切片簿籍）。
pub struct WeightShard {
    bag: WeightBag,
}

impl WeightShard {
    pub const LABEL: &'static str = "weight_shard_split";

    /// 装载单条权重的权重包。
    pub fn load() -> Self {
        let view = fixture_view(&[8, 4]).expect("fixture view");
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w", WeightEntry::new(view));
        Self { bag }
    }

    /// 跑一轮分片簿籍。
    pub fn step(&mut self, iter: u64) {
        let rank = iter % 2;
        let _ = self.bag.slice_shard(0, rank as u32, 2);
    }
}

/// KV 块分配 → 释放簿籍循环。
pub struct PagedKvCycle {
    manager: PagedKvManager,
}

impl PagedKvCycle {
    pub const LABEL: &'static str = "paged_kv_alloc_free";

    /// 装载小块池 KV 管理器。
    pub fn load() -> Self {
        let config = PagedKvConfig {
            block_size: 4,
            num_blocks: 64,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        };
        Self {
            manager: PagedKvManager::new(config),
        }
    }

    /// 跑一轮分配 → 回收。
    pub fn step(&mut self, iter: u64) {
        let req = iter + 1;
        if self.manager.alloc(req, 4).is_ok() {
            self.manager.free(req);
        }
    }
}

/// 格式魔数 / 头识别。
pub struct FormatDetect {
    buffers: [Vec<u8>; 3],
}

impl FormatDetect {
    pub const LABEL: &'static str = "format_detect";

    /// 装载零缓冲与两种已知魔数缓冲。
    pub fn load() -> Self {
        let zeros = vec![0u8; 16];
        let mut gguf = zeros.clone();
        gguf[0..4].copy_from_slice(b"GGUF");
        let mut l2mf = zeros.clone();
        l2mf[0..4].copy_from_slice(b"L2MF");
        Self {
            buffers: [zeros, gguf, l2mf],
        }
    }

    /// 跑一轮格式识别。
    pub fn step(&mut self, iter: u64) {
        let buffer = &self.buffers[iter as usize % self.buffers.len()];
        let _ = detect(buffer);
    }
}
