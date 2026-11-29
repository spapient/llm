//! 测试工具：自研 `rstest!` 宏（仅登记本模块，禁止裸 `#[test]`）。
//!
//! `bench` / `fuzz` / `e2e` 依赖外部 `diagnostic` 或 criterion，属 P2 预留，暂不编入 lib。

pub mod test;
