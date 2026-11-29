//! 自研测试框架占位。
//!
//! 约定：所有测试只通过 `rstest!` 宏登记，禁止裸 `#[test]`。
//! 宏以“用例名 + 参数档案列表 + 断言体”生成测试函数；真实实现接 TOML 档案
//! 驱动参数组合（多维矩阵、边界值、厂商设备矩阵），此处先固定单例透传形态。
//!
//! 用法：
//! ```ignore
//! rstest!(shape_numel, [[2, 3, 4], 24] {
//!     let shape = Shape::new(&[2, 3, 4]);
//!     assert_eq!(shape.numel_checked().expect("numel"), 24);
//! });
//! ```

#[macro_export]
macro_rules! rstest {
    ($name:ident, [$( $arg:expr ),*] $body:block) => {
        #[test]
        fn $name() {
            let _ = ($( $arg ),*);
            $body
        }
    };
}
