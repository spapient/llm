//! 标量数值能力分层：按算子需求逐层叠加，避免一个宽 trait 把整数 / 布尔 / 浮点的
//! 可用精度一次钉死。
//!
//! 分层边界（自底向上）：
//!
//! - [`Scalar`]：存储与复制基座（`Copy + Default + 'static`），只登记运行时精度规范名；
//! - [`Zero`] / [`One`]：加法 / 乘法单位元，显式声明，不靠 `Default` 隐式推零元；
//! - [`Numeric`]：加 + 乘，GEMV / GEMM 归约族的最小边界；
//! - [`Arithmetic`]：四则、取余、取负（继承 [`Numeric`]），逐元素算术族边界；
//! - [`Comparable`]：序比较，极值 / 符号 / ReLU 族边界；
//! - [`Float`]：算术 + 序比较 + 超越函数，浮点激活、归一化与一元数学族边界。
//!
//! 与参考内核层的口径一致：`f16`/`bf16` 与子字节量化类型没有可逐元素持有的原生标量，
//! 不 impl 本栈；它们走独立打包存储路径，在 `dtype` / `storage` 层表达。
//!
//! 泛型约定：所有能力 trait 均为 blanket impl——只要原语满足对应 `std::ops` 组合，
//! 自动获得能力；新增精度只在 [`scalar_impl`] 登记一行，不写重复 impl。

use core::ops::{Add, Div, Mul, Neg, Rem, Sub};

/// 元素标量基座：可逐元素持有为 `Copy` 值，运行时只取 [`Self::DTYPE`] 这一规范名常量。
/// 只持名字符串而不引用上层 `dtype` 枚举，保持 std 叶子单向分层；名字一致性由测试守卫。
/// `Send + Sync` 保证后端关联张量可跨线程注册进 dyn 注册表。
pub trait Scalar: Copy + Default + Send + Sync + 'static {
    /// 对应的运行时元素类型规范名（与 `DType::as_str()` 同口径）。
    const DTYPE: &'static str;
}

/// 加法单位元 `0`：归约初值边界。显式声明，不隐式依赖 `Default = 0`。
pub trait Zero: Scalar {
    /// 加法单位元。
    fn zero() -> Self;
}

/// 乘法单位元 `1`：求积归约与缩放初值边界。
pub trait One: Scalar {
    /// 乘法单位元。
    fn one() -> Self;
}

/// 可参与主机参考乘加的元素：基座之上叠加加法与乘法，结果同为自身。
pub trait Numeric: Scalar + Add<Output = Self> + Mul<Output = Self> {}

impl<T> Numeric for T where T: Scalar + Add<Output = T> + Mul<Output = T> {}

/// 完整四则、取余与取负能力：逐元素算术族的最小公共边界。
pub trait Arithmetic:
    Numeric + Sub<Output = Self> + Div<Output = Self> + Rem<Output = Self> + Neg<Output = Self>
{
}

impl<T> Arithmetic for T where
    T: Numeric + Sub<Output = T> + Div<Output = T> + Rem<Output = T> + Neg<Output = T>
{
}

/// 可序比较：极值、符号与 ReLU 族的最小公共边界。
pub trait Comparable: Scalar + PartialOrd {}

impl<T> Comparable for T where T: Scalar + PartialOrd {}

/// 浮点标量：算术、序比较与标准数学函数的适配边界。
///
/// stable Rust 没有内建 `Float` trait；这里只收容框架必需的标量方法，blanket 到
/// `f32` / `f64`。窄化截断由目标精度负责。
pub trait Float: Arithmetic + Comparable + Zero + One {
    /// 由 `f64` 构造目标精度。
    fn from_f64(value: f64) -> Self;

    /// 元素绝对值。
    fn abs(self) -> Self;

    /// 自然指数 `e^x`。
    fn exp(self) -> Self;

    /// 自然对数 `ln(x)`。
    fn ln(self) -> Self;

    /// `ln(1 + x)`。
    fn ln_1p(self) -> Self;

    /// `2^x`。
    fn exp2(self) -> Self;

    /// 平方根。
    fn sqrt(self) -> Self;

    /// 正弦。
    fn sin(self) -> Self;

    /// 余弦。
    fn cos(self) -> Self;

    /// 双曲正切 `tanh(x)`。
    fn tanh(self) -> Self;

    /// 向上取整。
    fn ceil(self) -> Self;

    /// 向下取整。
    fn floor(self) -> Self;

    /// 四舍五入，半值远离零。
    fn round(self) -> Self;

    /// 向零截断。
    fn trunc(self) -> Self;

    /// 误差函数 `erf(x)`（Abramowitz–Stegun 7.1.26 近似，`|误差| < 1.5e-7`）。
    fn erf(self) -> Self;
}

/// 误差函数共享实现：参考内核与 GELU 激活共用同一套标量近似，不写第二份。
fn erf_core<F: Float>(x: F) -> F {
    let sign = if x < F::zero() { -F::one() } else { F::one() };
    let x = x.abs();
    let p = F::from_f64(0.327_591_1);
    let a1 = F::from_f64(0.254_829_6);
    let a2 = F::from_f64(-0.284_496_72);
    let a3 = F::from_f64(1.421_413_8);
    let a4 = F::from_f64(-1.453_152_1);
    let a5 = F::from_f64(1.061_405_4);
    let t = F::one() / (F::one() + p * x);
    let series = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    let y = F::one() - series * (-x * x).exp();
    sign * y
}

/// 批量登记原生标量到 [`Scalar`] / [`Zero`] / [`One`]；新增标量只加一行。
macro_rules! scalar_impl {
    ($($ty:ty => $name:expr, zero: $zero:expr, one: $one:expr),+ $(,)?) => {
        $(
            impl Scalar for $ty {
                const DTYPE: &'static str = $name;
            }
            impl Zero for $ty {
                fn zero() -> Self { $zero }
            }
            impl One for $ty {
                fn one() -> Self { $one }
            }
        )+
    };
}

scalar_impl! {
    bool    => "bool",  zero: false,       one: true,
    u8      => "u8",    zero: 0,           one: 1,
    u16     => "u16",   zero: 0,           one: 1,
    u32     => "u32",   zero: 0,           one: 1,
    u64     => "u64",   zero: 0,           one: 1,
    i8      => "i8",    zero: 0,           one: 1,
    i16     => "i16",    zero: 0,           one: 1,
    i32     => "i32",    zero: 0,           one: 1,
    i64     => "i64",    zero: 0,           one: 1,
    f32     => "f32",   zero: 0.0,         one: 1.0,
    f64     => "f64",   zero: 0.0,         one: 1.0,
}

/// 浮点适配：把标准库标量方法接到 [`Float`] 边界；`erf` 走共享近似。
macro_rules! float_impl {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl Float for $ty {
                fn from_f64(value: f64) -> Self { value as $ty }
                fn abs(self) -> Self { <$ty>::abs(self) }
                fn exp(self) -> Self { <$ty>::exp(self) }
                fn ln(self) -> Self { <$ty>::ln(self) }
                fn ln_1p(self) -> Self { <$ty>::ln_1p(self) }
                fn exp2(self) -> Self { <$ty>::exp2(self) }
                fn sqrt(self) -> Self { <$ty>::sqrt(self) }
                fn sin(self) -> Self { <$ty>::sin(self) }
                fn cos(self) -> Self { <$ty>::cos(self) }
                fn tanh(self) -> Self { <$ty>::tanh(self) }
                fn ceil(self) -> Self { <$ty>::ceil(self) }
                fn floor(self) -> Self { <$ty>::floor(self) }
                fn round(self) -> Self { <$ty>::round(self) }
                fn trunc(self) -> Self { <$ty>::trunc(self) }
                fn erf(self) -> Self { erf_core(self) }
            }
        )+
    };
}

float_impl!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;
    // 测试期回引 dtype 枚举做名字一致性守卫；生产代码路径不认识 DType。
    use crate::dtype::DType;

    crate::rstest!(scalar_dtype_map, [] {
        assert_eq!(<f32 as Scalar>::DTYPE, DType::F32.as_str());
        assert_eq!(<i32 as Scalar>::DTYPE, DType::I32.as_str());
        assert_eq!(<u8 as Scalar>::DTYPE, DType::U8.as_str());
    });

    crate::rstest!(unit_elements, [] {
        assert_eq!(<i32 as Zero>::zero(), 0);
        assert_eq!(<f32 as One>::one(), 1.0);
        assert_eq!(<u64 as One>::one(), 1);
    });

    crate::rstest!(float_caps, [] {
        let x: f32 = 2.0;
        assert!((x.sqrt() - std::f32::consts::SQRT_2).abs() < 1e-5);
        assert!(x.exp2() == 4.0);
        assert!(Float::erf(x).abs() < 1.0);
    });
}
