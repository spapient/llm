//! 设备能力画像：选核资格谓词依赖的中立值类型。
//!
//! 本模块只承载“能做什么”的精度 / 加速单元标志与实测数值；档案条目到画像的派生
//! [`From<&DeviceEntry>`] 属设备层装配，留在 `device`，本模块不反向引用装配结构。

/// 候选内核必须具备的硬件能力标志；资格谓词据此过滤不匹配设备。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CapabilityFlag {
    Fp16,
    Bf16,
    Fp8,
    Int8,
    TensorCore,
}

crate::name_enum!(CapabilityFlag {
    Fp16 => "fp16",
    Bf16 => "bf16",
    Fp8 => "fp8",
    Int8 => "int8",
    TensorCore => "tensor_core",
});

/// 设备能力画像：dispatch 选核与量化路径选择依赖此表。精度 / 加速单元标志以位掩码承载，
/// 标志定义只在 [`CapabilityFlag`] 一处；实测数值（线程数 / 共享内存）仍按字段保存。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capability {
    /// 能力位掩码（[`CapabilityFlag::mask`] 合成）；无画像时为 0，资格谓词按不具备处理。
    pub flags: u8,
    pub shared_mem_bytes: usize,
    pub max_threads: u32,
}

impl Capability {
    /// 是否具备该能力标志；无画像（`flags == 0`）时恒为 `false`。
    pub const fn supports(&self, flag: CapabilityFlag) -> bool {
        self.flags & flag.mask() != 0
    }

    /// 置位一个能力标志；档案派生与运行时实测共用同一入口，不各写一套字段赋值。
    pub const fn with(mut self, flag: CapabilityFlag) -> Self {
        self.flags |= flag.mask();
        self
    }
}

impl CapabilityFlag {
    /// 该标志在 [`Capability::flags`] 中的位掩码；变体声明序即位号。
    pub const fn mask(self) -> u8 {
        1 << self as u8
    }
}
