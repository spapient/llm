//! 测试基座：测试分类与共享夹具。
//!
//! - [`test`]：`rstest!` 登记原语——唯一测试入口，禁止在测试源码里写裸 `#[test]`；
//! - [`unit`]：单元层共享夹具与断言（确定性小用例，挂在各业务模块的 `#[cfg(test)]` 内）；
//! - [`cases`]：基准边界夹具——两个 harness 共用的纯逻辑待测入口与一次性装载；
//! - [`measure`]：基准测量原语——轮次配置、逐轮时长样本与 min / median / mean / max 统计；
//! - [`prop`]：属性测试引擎——确定性种子、有界生成器，不变量批量抽查，失败可按种子复现；
//! - [`fuzz`]：任意字节 harness 契约 + 种子语料回灌与确定性变异，脏字节只允许返回 `Result`；
//! - [`e2e`]：跨层装配回路——档案 → 画像 → 上下文 → 调度器 → 图 → VM 执行；
//! - [`bench`]：wall-clock 基准——`#[ignore]` 用例在 release 下计时，报均值 / 最优时延与吞吐；
//! - [`iai`]：确定性基准——固定轮次无暖身，报 min / median / mean / max 纳秒分布档位；
//! - [`cov`]：覆盖率契约——边界场景登记 + 阈值裁决纯函数，行覆盖统计本体走外部 llvm-cov。
//!
//! 除 [`test`] 登记原语外，其余模块只在 `cfg(test)` 下编译，lib 常规构建不携带测试基座。
//! 真实 libfuzzer 进程与覆盖率反馈、统计显著性与回归基线、设备侧内核执行、权重加载与采样
//! 落地属 P2；本层只固化契约与可离线复跑的回路。

pub mod test;

#[cfg(test)]
pub mod bench;
#[cfg(test)]
pub mod cases;
#[cfg(test)]
pub mod cov;
#[cfg(test)]
pub mod e2e;
#[cfg(test)]
pub mod fuzz;
#[cfg(test)]
pub mod iai;
#[cfg(test)]
pub mod measure;
#[cfg(test)]
pub mod prop;
#[cfg(test)]
pub mod unit;
