//! 测试登记原语：所有用例只通过 `rstest!` 宏生成，测试源码里禁止裸写 `#[test]`。
//!
//! 宏以“用例名 + 参数档案列表 + 断言体”生成测试函数；参数组合矩阵、边界值与设备矩阵
//! 由 [`crate::testkit::prop`] 种子引擎承担，本宏只负责登记入口。四层分类见
//! [`crate::testkit`] 模块文档。
//!
//! 用法（示意，不参与编译）：
//! ```text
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
