//! 格式编解码共享原语：主机视图字节段、连续视图重建、小端读取、对齐、形状乘积、
//! 双向码位表查找。各线格式适配器复用本组原语，不在各自文件内重复实现。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::shape::Shape;
use crate::storage::Storage;
use crate::tensor::TensorView;
use crate::weight::{WeightBag, WeightEntry};

/// 数据段默认对齐字节数（自有格式清单与 GGUF 写入兜底共用）。
pub(crate) const DEFAULT_ALIGNMENT: usize = 32;

/// 取视图在主机存储上的连续字节段；非连续 / 设备侧 / 越界显式报错。
pub(crate) fn view_host_bytes(view: &TensorView) -> Result<&[u8]> {
    if !view.is_contiguous() {
        return Err(FrameError::InvalidState(
            "format: non-contiguous view cannot serialize".into(),
        ));
    }
    let bytes = view
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("format: foreign (device) storage".into()))?;
    let dtype = view.dtype();
    let numel = view.numel_checked()?;
    let width = dtype.scalar_bytes().max(1);
    // 子字节打包类型没有单元素字节宽，驻留长度按块布局推算；原生精度走元素宽度。
    let len = match dtype.quant_block() {
        Some(_) => dtype.byte_len(numel),
        None => numel
            .checked_mul(width)
            .ok_or_else(|| FrameError::InvalidState("format: byte length overflow".into()))?,
    };
    let offset = view
        .elem_offset()
        .checked_mul(width)
        .ok_or_else(|| FrameError::InvalidState("format: offset overflow".into()))?;
    bytes
        .get(offset..offset + len)
        .ok_or_else(|| FrameError::Format("format: view bytes truncated".into()))
}

/// 从主机字节段重建连续视图（CPU 路径；mmap 零拷贝为后续适配点）。
pub(crate) fn view_from_bytes(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> Result<TensorView> {
    let storage = Storage::from_host(bytes, dtype, crate::device::DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(shape))
}

/// 取出条目的主机连续字节、元素类型与形状维度；非连续 / 设备侧视图由 [`view_host_bytes`] 显式报错。
pub(crate) fn host_payload(entry: &WeightEntry) -> Result<(DType, Vec<usize>, Vec<u8>)> {
    let bytes = view_host_bytes(&entry.tensor)?.to_vec();
    let shape = entry.tensor.shape().dims().to_vec();
    Ok((entry.tensor.dtype(), shape, bytes))
}

/// 写出前的一条规划载荷：名字、精度、形状与主机连续字节段，供各适配器第一遍遍历共用。
#[derive(Clone, Debug)]
pub(crate) struct Planned<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}

/// 遍历权重包，逐条目抽取主机连续字节段；非连续 / 设备侧视图由 [`host_payload`] 报错。
pub(crate) fn plan(bag: &WeightBag) -> Result<Vec<Planned<'_>>> {
    bag.entries()
        .map(|(name, entry)| {
            let (dtype, shape, bytes) = host_payload(entry)?;
            Ok(Planned {
                name,
                dtype,
                shape,
                bytes,
            })
        })
        .collect()
}

/// 读侧装配：字节段重建连续视图并入包；精度 / 形状由线格式解析给出。需要回写量化元信息
/// 的格式（gguf / l2mf）自行构造条目，不走本助手。
pub(crate) fn insert_view(
    bag: &mut WeightBag,
    name: &str,
    dtype: DType,
    shape: &[usize],
    bytes: Vec<u8>,
) -> Result<()> {
    let view = view_from_bytes(dtype, shape, bytes)?;
    bag.insert(name.to_string(), WeightEntry::new(view))
}

/// 读取 `N` 字节小端正整数位；越界返回格式错误，不在切片上 `unwrap`。
fn le_array<const N: usize>(
    bytes: &[u8],
    at: usize,
    what: &str,
    truncated: &str,
) -> Result<[u8; N]> {
    let end = at
        .checked_add(N)
        .ok_or_else(|| FrameError::Format(format!("{what}: offset overflow")))?;
    if end > bytes.len() {
        return Err(FrameError::Format(format!("{what}: {truncated}")));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&bytes[at..end]);
    Ok(arr)
}

/// 小端 u16 读取，越界返回格式错误，不在切片上 `unwrap`。
pub(crate) fn le_u16(bytes: &[u8], at: usize, what: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(le_array::<2>(
        bytes,
        at,
        what,
        "truncated u16",
    )?))
}

/// 小端 u32 读取，越界返回格式错误，不在切片上 `unwrap`。对外暴露供 testkit fuzz 层回灌边界字节。
pub fn le_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(le_array::<4>(
        bytes,
        at,
        what,
        "truncated u32",
    )?))
}

/// 小端 u64 读取，越界返回格式错误，不在切片上 `unwrap`。对外暴露供 testkit fuzz 层回灌边界字节。
pub fn le_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(le_array::<8>(
        bytes,
        at,
        what,
        "truncated u64",
    )?))
}

/// 按对齐向上取整；`alignment <= 1` 时原样返回。
#[must_use]
pub(crate) fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return offset;
    }
    offset
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .unwrap_or(usize::MAX)
}

/// 形状各维乘积，溢出归格式错误；各格式写 / 读数据段长度校验共用同一判据。
pub(crate) fn shape_product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| FrameError::Format("format: shape product overflow".into()))
    })
}

/// 线格式码位 ↔ 仓内精度的单源对照表：写方向按精度查码位，读方向按码位反查精度，
/// 两张方向表由同一条目派生，避免双 match 各自维护漂移。
pub(crate) fn wire_by_dtype<K: PartialEq>(table: &[(DType, K)], dtype: DType) -> Option<&K> {
    table
        .iter()
        .find(|(known, _)| *known == dtype)
        .map(|(_, code)| code)
}

/// 线格式码位反查仓内精度；与 [`wire_by_dtype`] 共用同一张表。
pub(crate) fn wire_by_key<K: PartialEq>(table: &[(DType, K)], key: &K) -> Option<DType> {
    table
        .iter()
        .find(|(_, code)| code == key)
        .map(|(dtype, _)| *dtype)
}
