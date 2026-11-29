//! 测试工具：自研 `rstest!` 宏（仅登记本模块，禁止裸 `#[test]`）。
//!
//! `bench` / `fuzz` / `e2e` 属 P2 预留，暂不编入 lib；fuzz 契约使用本地
//! `Failure` / `RejectKind`，不绑定外部错误库。

pub mod test;
