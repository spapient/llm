# 测试工具补齐 round16：数值正确性闸门 + 工程健壮性回路 + fuzz 扩面

> 范围：workspace 成员 `testkit`（单向依赖根包 `llm`）；生产 `src/` 零改动。
> 红线沿用骨架期：不引新依赖（`testkit/Cargo.toml` 仍只 `llm + toml`）；测试只走自研 `rstest!` 宏；生产路径无裸 `#[test]`；不加 `#[allow]` 压告警。
> 口径：行号为本仓快照锚点；落地状态以闸门实测为准。

## 1. 基线快照（本轮动工前取证）

| 项 | 实测 | 取证命令 |
| --- | --- | --- |
| testkit 单测 | 95 passed / 2 ignored / 0 failed | `cargo test -p testkit --lib` |
| 全 workspace | agent 18 · llm 495 · cli 23 · testkit 95 · xtask 34 | `cargo test --workspace` |
| 依赖面 | testkit 仅 `llm`(path) + `toml`；零 proptest/criterion/insta/loom/libfuzzer | `testkit/Cargo.toml` |

### 1.1 动工前缺口（对应前序分析 P0/P1/P2）

- **P0 数值正确性**：`autodiff` 测试只锁图结构计数与错误路径，无解析梯度 ↔ 有限差分对账；`verify.rs` 仅单算子八族自对，无多算子串联链路对拍；`sampler.rs` 10 条用例全为确定性选边 / 上界断言，无频率-概率统计校验。
- **P1 工程健壮性**：`CountingAlloc` 只出 alloc/free/bytes 计数，testkit 无自动泄漏裁决；关键类型无集中 `Send + Sync` 编译期钉死；`WeightBag`/`Patch`/压缩各自单测，无编解码→重建回路；无输出文本快照锁定。
- **P2 外部工具**：覆盖产物回挂与趋势、覆盖引导 libfuzzer、proptest 结构化生成、criterion 噪声裁决、llvm-cov 回挂、cargo-mutants 实跑、逐 feature 编译矩阵、跨后端对拍矩阵，均未接（多数前轮台账已登记）。

## 2. 本轮迭代记录

### 2.1 P0 数值正确性闸门（`testkit/src/`）

| 模块 | 能力 | 关键锚点 | 用例 |
| --- | --- | --- | --- |
| `grad.rs` | 梯度检验：中心差分 `(f(x+ε)−f(x−ε))/2ε` 逼近数值梯度，与内核 `Adjoint` 解析梯度按对称相对误差对账；大张量均匀抽查 `MAX_SAMPLED=8` 分量 | `relative_error` `grad.rs:37`；`check` `grad.rs:91` | 5（Add/Mul/Matmul/Silu adjoint + 误差纯函数） |
| `model.rs` | 串联 tiny MLP 前向对拍：`matmul→silu→matmul→softmax`，装配链逐层 vs 独立参考 oracle，两条链不共用中间视图 | `check_tiny_mlp` `model.rs:61` | 3（逐层对拍 / 形状传播 / dtype 锁定） |
| `dist.rs` | 采样分布统计：同一 sampler 跨轮推进状态，N 次抽样经验频率与 softmax 理论概率按二项区间 `p ± z·√(p(1−p)/N) + floor` 对账 | `softmax` `dist.rs:24`；`prob_within` `dist.rs:33`；`check` `dist.rs:64` | 4（softmax 归一 / 区间判据 / 分布对齐 / 贪心对照） |

口径对齐标准 gradcheck（CS231n / PyTorch `gradcheck`）：中心差分 O(ε²)、对称相对误差、双零通过、稀疏抽查。ε=1e-3（f32 量级），相对容差 1e-2。

> 夹具勘误：分布用例初版每轮重建 sampler，单次 xorshift 高位不随低位种子变化导致序列塌缩成同一取值（退化为贪心）；改为同一 sampler 跨轮推进内部状态后对齐。

### 2.2 P1 工程健壮性回路

| 模块 | 能力 | 关键锚点 | 用例 |
| --- | --- | --- | --- |
| `leak.rs` | 分配存活裁决纯函数：`live = alloc−free`（饱和）、`balanced` 配对、`no_growth` 轮次不超基线、`rounds_converge` 多轮不累积 | `leak.rs:16/22/28/34` | 4 |
| `thread.rs` | 编译期线程安全钉死：`assert_send_sync::<T: Send+Sync>()` 集中断言 Dispatcher/Context/Storage/TensorView/WeightBag/Patch/ParameterSet/Checkpoint/TopPSampler | `thread.rs:12` | 1 |
| `roundtrip.rs` | 持久化往返回路：格式 `write→read_as` 条目名 + f32 元素全等；补丁 `diff→encode→decode→apply` 还原对齐当前袋；压缩 `compress→decompress` 字节全等 | `format_roundtrip` `roundtrip.rs:52`；`patch_roundtrip` `roundtrip.rs:63`；`compress_roundtrip` `roundtrip.rs:82` | 4（L2m / SafeTensors / patch / 压缩多模式） |
| `snapshot.rs` | 最小文本快照：黄金样本建档 / 逐行首处失配定位；`check` 读环境变量开关，`check_with` 显式传参隔离并行用例的全局 env 竞争 | `check` `snapshot.rs:44`；`check_with` `snapshot.rs:49` | 4 |

### 2.3 P2 仓内可自研部分：fuzz 靶扩面

复用既有 `FuzzTarget` 契约与加权变异 / 语料回灌设施，新增三个脏字节靶（`fuzz.rs`）：

| 靶 | 入口 | 锚点 | 覆盖面 |
| --- | --- | --- | --- |
| `manifest_parse` | `weight::manifest::ShardManifest::parse` | `fuzz.rs:375` | 分片清单 JSON：UTF-8 / 文法 / 取值类型 / 名校验 |
| `format_read` | 遍历五种 `FormatKind::read_as` | `fuzz.rs:389` | 各线格式反序列化脏字节不 panic |
| `compress_decompress` | `compress::decompress` | `fuzz.rs:411` | 帧标记 / 截断 / 越界长度 / 坏校验路径 |

白名单登记于 `gate.rs:91-99`，档案三条追加于 `.cargo/testkit/test.toml`（`fuzz_manifest_parse` / `fuzz_format_read` / `fuzz_compress_decompress`）。拒绝属正常路径，panic 才算失败，口径与既有靶一致。

## 3. 标杆对照与取舍

| 能力 | 业界标杆 | 本轮取舍 | 理由 |
| --- | --- | --- | --- |
| 梯度检验 | CS231n 数值梯度、PyTorch `gradcheck`/`gradcheck_sparse` | 自研有限差分 + 稀疏抽查，落在 testkit 纯函数 | 口径标准可复刻；不引依赖；生产反向图接通后同一对账原语可复用到模型级 |
| 属性测试 | proptest（策略组合 + 自动 shrink + 结构化生成） | 复用仓内自研 prop/rng/shrink/corpus | 核心生成与缩减已在位；结构化策略生成留 P2 再评估引入 |
| 并发模型检验 | loom（手写无锁原语状态空间穷举） | 仅编译期 `Send+Sync` 断言 + 并行分片顺序 | 当前并行路径走 `std::thread::scope` + 不可变共享，不手写锁原语，loom 价值低 |
| 快照 | insta / expect-test | 自研最小文本快照（建档 / 逐行比对 / `--accept` 等价开关） | 输出面小；对齐 corpus 落盘模式；引 crate 留 P2 |
| 基准噪声 | criterion（方差 / 显著性回归） | 复用仓内 measure 分位 / bootstrap / IQR 异常值 | 统计原语已在位；噪声显著性裁决留 P2 |
| 覆盖引导 | libFuzzer 进程 + 反馈 corpus | 自研确定性变异 harness；进程级 fuzz 留 P2 | 骨架期无 fuzz target crate 与 Coverage 反馈接线 |

## 4. 闸门证据（本轮末实测）

| 闸门 | 结果 | 取证命令 |
| --- | --- | --- |
| 全 workspace 单测 | 18 + 495 + 23 + **120** + 34 = 690 passed / 0 failed / 8 ignored | `cargo test --workspace` |
| testkit 新增用例 | 25 rstest（grad 5 · dist 4 · model 3 · leak 4 · thread 1 · roundtrip 4 · snapshot 4）+ 3 fuzz 靶 | `cargo test -p testkit --lib` |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） | `cargo clippy --workspace --all-targets` |
| fmt | 干净，无 diff | `cargo fmt --all --check` |
| 依赖面 | 未变：testkit 仍 `llm + toml`，零新测试 crate | `testkit/Cargo.toml` |
| 新增规模 | 7 模块 889 行（含文档 / 测试），无生产 `src/` 改动 | `wc -l testkit/src/{grad,dist,model,leak,thread,roundtrip,snapshot}.rs` |

## 5. 证据化复评（10 分制）

| 维度 | 分 | 依据 |
| --- | --- | --- |
| 数值正确性 | 8.5 | 单算子 adjoint 梯度、串联链路、采样分布三类闸门就位；模型级 gradcheck 待生产反向图接通后升级 |
| 工程健壮性 | 8.0 | 泄漏裁决 / 线程安全 / 持久化往返 / 快照闭环；真实分配器夹具接线待 bin 阶段（lib 进程计数未装，沿用防空过语义） |
| 架构契合 | 9.0 | 复用 Layer/CaseSpec/rng/measure/verify/corpus 既有契约，无第二套 harness 样板；新模块单向依赖根包 |
| 精简度 | 8.5 | 零新依赖、纯函数与夹具分离；快照/分布/梯度判定均可独立单测 |
| 可回归性 | 8.0 | 档案驱动 fuzz 靶可回灌；快照可建档评审；梯度/分布口径确定性可复现 |

## 6. 距满分闭合清单（P2，外部工具 / 真机 / 阻塞前置）

> 下列各项骨架期不预埋（YAGNI）；前置到位后按批次接入，每项标注现状锚点与接线增量。

### 6.1 测试工具链（外部 crate / 二进制）

| # | 项 | 现状锚点 | 接线增量 | 前置阻塞 |
| --- | --- | --- | --- | --- |
| P2-1 | 覆盖引导 libFuzzer | `fuzz.rs` 确定性变异；`stage.rs:199` fuzz 阶段占位 `cargo fuzz` | 建 `fuzz/` target crate，接 Coverage 反馈 corpus；靶面复用现有 `FuzzTarget` | 工具链安装 + corpus 持久化策略 |
| P2-2 | proptest 结构化生成 | `prop.rs` 仅 dims/shape/dtype 有界生成；witness Debug 不可反序列化 | 评估引入 proptest：向量/结构/枚举策略 + 收缩回放；或补自研序列化 Witness | 生成面需求出现（复合输入夹具） |
| P2-3 | criterion 统计噪声裁决 | `measure.rs` 分位/bootstrap/IQR；`baseline.rs` 仅 20% 容差比例 | 引入 criterion 或在 measure 补方差显著性门槛；区分真实退化与调度抖动 | 基准基线稳定、真机批次 |
| P2-4 | llvm-cov 产物回挂 / 趋势 | `stage.rs:147` cov 阶段 `--summary-only`；`cov.rs` 仅阈值裁决纯函数 | 解析覆盖率 JSON，场景↔行回挂，跨提交趋势基线与退化告警 | CI 覆盖率 artifact 留存 |
| P2-5 | cargo-mutants 实跑 | `mutate.rs` 解析 `mutants.out` 四清单；`stage.rs:203` 阶段占位 | 实跑变异体，kill-rate 门槛接 `[mutants].kill_floor_pct`；重量级不进默认集 | 测试套件稳定、编译预算可接受 |
| P2-6 | miri 桥 unsafe 路径 | `stage.rs:198` miri 阶段占位，仅重型按需 | 针对 FFI 桥符号缺失 / 空句柄 / double-free 负向矩阵跑 miri | 桥 unsafe 边界定型 |

### 6.2 编译 / 平台 / 后端矩阵

| # | 项 | 现状锚点 | 接线增量 | 前置阻塞 |
| --- | --- | --- | --- | --- |
| P2-7 | 逐 feature 编译矩阵 | `stage.rs:96` `check-all` 仅 `--all-features` 聚合；聚合互相补齐挡不住窄化断裂 | xtask 非默认阶段枚举 12 条 feature 逐个 `cargo check`；CI `continue-on-error` job | feature 清单事实源定案（manifest vs `framework.toml`） |
| P2-8 | 跨平台 CI matrix | `ci.yml` 单 ubuntu 档 | 补 macos/windows 矩阵；按后端能力分流 | 跨平台路径差异澄清 |
| P2-9 | 跨后端数值对拍矩阵 | `verify.rs` oracle 双跑；`e2e.rs:152` GPU matmul 对拍 | 抽象形状 × 后端 × dtype 遍历矩阵，同输入数值一致性对账 | 各后端真机在位、参考 oracle 稳定 |
| P2-10 | 退化值数值矩阵 | `codec.rs:86` 非有限拒绝；`float.rs` Inf/NaN/次正规编解码覆盖 | 跨算子边界档：NaN/Inf/denormal/溢出/舍入；bf16/fp8 往返误差矩阵 | 参考算子数值语义冻结 |

### 6.3 待生产接口接通后升级

| # | 项 | 现状锚点 | 升级点 |
| --- | --- | --- | --- |
| P2-11 | 模型级 gradcheck | `grad.rs` 单算子 adjoint 对账 | 生产反向图（参数→前向→loss→反传）接通后，同一有限差分口径上移到模型参数级 |
| P2-12 | 检查点字节往返 | `roundtrip.rs` 覆盖权重/补丁/压缩；`checkpoint.rs` 仅内存字段结构 | `CheckpointIo` 生产实现落地后，接参数/元数据/optimizer state 序列化往返 |
| P2-13 | 泄漏门禁真实夹具 | `leak.rs` 纯裁决；`main.rs` 计数 bin 根部装 `CountingAlloc` | 边界夹具经 `measure::measure` 跑轮次，存活基线接 `gate.toml` 计数档位 |

## 7. 参考来源

- CS231n Gradient Checking：<http://cs231n.stanford.edu/>（中心差分、相对误差、稀疏核对）
- PyTorch Autograd `gradcheck`：<https://pytorch.org/docs/stable/autograd.html>
- proptest 书 / crate：<https://proptest-rs.github.io/proptest/>
- loom 并发模型检验：<https://github.com/tokio-rs/loom>
- insta 快照：<https://insta.rs/>
- criterion 统计基准：<https://criterion-rs.github.io/>
- LLVM libFuzzer：<https://llvm.org/docs/LibFuzzer.html>
