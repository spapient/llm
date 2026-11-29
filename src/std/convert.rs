//! 中性类型转换契约：目标类型声明如何从某个源值安全抽取；源类型由实现侧绑定。
//!
//! 本模块不认识任何具体值模型（如 TOML 表值）；源值读取适配放在对应上层模块，依赖方向
//! 为上层 → 本模块，本模块不反向引用上层。

/// 从源值 `S` 抽取目标类型；类型不符或越界返回 `None`。
///
/// `'a` 绑定源值生命周期：借用视图随源值借用，自有类型忽略该参数。
pub(crate) trait FromSource<'a, S>: Sized {
    fn from_source(source: &'a S) -> Option<Self>;
}

/// 通用抽取入口：源值 `S` → 目标 `T`；类型由目标位置回推。单态化、静态分派，无对象开销。
pub(crate) fn from_source<'a, T: FromSource<'a, S>, S>(source: &'a S) -> Option<T> {
    T::from_source(source)
}

/// 批量抽取：源值切片 → 目标清单；不符条目跳过，缺省为空。
pub(crate) fn from_many<'a, T: FromSource<'a, S>, S>(entries: &'a [S]) -> Vec<T> {
    entries.iter().filter_map(from_source).collect()
}
