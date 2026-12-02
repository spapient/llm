//! 测试基座工作区成员：跨层 harness、共享夹具、门禁配置与基线裁决原语，**单向**路径依赖主 crate [`llm`]。
//!
//! 依赖方向与 xtask 一致：本 crate 只消费 `llm` 公共 API，主 crate 不反向依赖本 crate，
//! 因此不存在 dev-dep 循环、也不会出现主 crate 副本重复。分层：
//!
//! - [`gate`]：配置单源——门禁口径（`.cargo/testkit/gate.toml`：轮次、归档目录、回归容差、覆盖下限）
//!   与用例编排档案（`.cargo/testkit/test.toml`：`[[cases]]` 声明四层用例，加一条配置即加一个测试）
//!   在此装配为 typed 结构，共用键白名单 / 缺省回退 / 不变量校验同一套解析纪律；
//! - [`baseline`]：基线归档——报告行解析、TSV 建档与按容差比例的回归裁决纯函数；
//! - [`unit`]：主机 CPU 夹具——存储 / 连续视图构造与随仓档案装载入口；
//! - [`cases`]：基准边界夹具——两个 harness 共用的纯逻辑待测入口与一次性装载；
//! - [`measure`]：基准测量原语——防优化采样、分位汇总、吞吐换算与 bootstrap 区间统计；
//! - [`rng`]：共享确定性 PRNG——属性抽查、模糊变异与 bootstrap 重采样共用同一可复现序列；
//! - [`prop`]：属性测试引擎——确定性种子、有界生成器，不变量批量抽查，失败可按种子复现；
//! - [`shrink`]：缩减原语——失败输入自动最小化为最小可复现 witness（对齐 proptest）；
//! - [`corpus`]：失败语料库——witness 落盘、下次运行优先回放，缺陷永久成为回归用例；
//! - [`fuzz`]：任意字节 harness 契约 + 种子语料回灌与确定性变异，脏字节只允许返回 `Result`；
//! - [`snapshot`]：文本快照建档/比对，零 llm 依赖的通用工具。
//!
//! 契约面在 [`cases`]；装配型模块 [`e2e`] 只在 `#[cfg(test)]` 下编入，不进 lib 公开面。
//! - [`bench`]：wall-clock 基准——`#[ignore]` 用例在 release 下计时，报分布档位与吞吐；
//! - [`iai`]：确定性基准——固定轮次无暖身，报 min / median / mean / max 纳秒分布档位；
//! - [`cov`]：覆盖率契约——覆盖计数与阈值裁决纯函数，行覆盖统计本体走外部 llvm-cov；
//! - [`mutate`]：变异测试汇总——cargo-mutants `mutants.out` 四清单解析、kill rate 与门槛裁决。
//!
//! 用例登记原语 `rstest!` 由主 crate `llm` 的测试基座导出（测试模块内 `use llm::rstest;`
//! 后调用 `rstest!`）；本 crate 只持有 `bench!` / `iai!` 两个基准登记宏。各文件内部的
//! `mod tests` 仍只在 `cfg(test)` 下编译。
//! 真实 libfuzzer 进程与覆盖率反馈、设备侧内核执行、权重加载与采样落地属 P2；本层只固化
//! 契约、统计口径与可离线复跑的回路。

pub mod baseline;
pub mod bench;
pub mod cases;
pub mod corpus;
pub mod cov;
#[cfg(test)]
mod cross;
#[cfg(test)]
mod e2e;
pub mod fuzz;
pub mod gate;
pub mod iai;
pub mod measure;
pub mod mutate;
pub mod numerics;
pub mod prop;
pub mod rng;
pub mod shrink;
#[cfg(test)]
mod snapshot;
pub mod unit;
pub mod verify;
