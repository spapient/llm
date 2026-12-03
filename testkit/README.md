# testkit — 测试与门禁基座

工作区成员 crate，**单向**路径依赖主 crate `llm`；主 crate 不反向依赖本层，故无 dev-dep 循环。
生产 lib 不含测试 / 门禁工具代码，跨层 harness 全部落在这里。

## 加配置即加测试

测试配置统一落 **`.cargo/testkit/`**，与代码（`testkit/src/`）严格分离：

| 档案 / 目录 | 消费它的模块 | 内容 | 清单锚点（`Cargo.toml [package.metadata.paths]`） |
|---|---|---|---|
| `gate.toml` | `gate.rs` | 门禁口径：bench/iai 轮次、归档目录、回归容差、覆盖下限 | `gate_archive` |
| `test.toml` | `gate.rs` | 用例编排：`[[cases]]` 声明四层用例 | `test_archive` |
| `verify.toml` | `verify.rs` | 梯度数值检验 `[gradcheck]` + 金标准前向 `[tiny_net]` 场景 | — |
| `corpus/<target>.txt` | `corpus.rs` | 失败 witness 按靶名落盘，优先回放 | — |
| `snapshot.toml` | `snapshot.rs` | 黄金样本建档 / 逐行比对，键为样本名 | — |

档案名与消费它的源模块同名；模块内多组场景以 TOML 段（`[gradcheck]` / `[tiny_net]`）分组。

用例编排的单一事实源是 **`test.toml`**：执行体（夹具 / 不变量 / 模糊靶）在 Rust 侧按名登记一次，
**形状、格式、算子名、轮次、暖身、种子、抽样数与工作量口径全部写在档案**。
新增一条 `[[cases]]` 就多一个测试，不改任何 Rust 代码；只有引入*新的待测边界*时才加执行体。

```toml
[[cases]]
name = "format_roundtrip_gguf"   # 报告行与基线记录主键，须唯一
area = "format"                  # 覆盖率场景与归档分组
layer = "bench"                  # bench | iai | prop | fuzz
executor = "format_roundtrip"    # 已登记的执行体名
format = "gguf"                  # 参数化：格式
rounds = 64                      # 参数化：采样轮次（缺省回退 [defaults]）
```

档案在**运行期**读取（改配置下一次运行即生效）；`LLM_TEST_ARCHIVE` / `LLM_GATE_ARCHIVE`
可指向外部档案。解析走键白名单：未知键、重复用例名、非法层名一律报错，不静默忽略；
**层 ↔ 执行体闭集校验**在解析期拒绝错配（杜绝「找不到执行体 → 空跑假绿」）。

轮次等口径的优先级链：**用例 > 档案 `[defaults]` > `gate.toml` > 内置缺省**；基准轮次仍允许
环境变量临时覆写（`LLM_BENCH_ITERS` / `LLM_BENCH_WARMUP` / `LLM_IAI_ITERS`），env 最优先。

| 层 | 入口 | 执行体登记处 | 触发方式 |
|---|---|---|---|
| `bench` | `bench::cases::bench_archive` | `cases::boundary(name, spec)` | `cargo test --release -- --ignored --nocapture bench` |
| `iai` | `iai::cases::iai_archive` | 同上 | `cargo test --release -- --ignored --nocapture iai` |
| `prop` | `prop::tests::prop_archive` | `prop::tests::property(name)` | 常规 `cargo test` |
| `fuzz` | `fuzz::tests::fuzz_archive` | `fuzz::tests::target(name)` | 常规 `cargo test` |

`bench` / `iai` 入口逐条产出标准报告行（`[name] n=… warmup=… min=… mean=… p50=…`），
由 `baseline` 解析建档、按预登记容差裁决回归，xtask `bench` / `iai` / `gate` 阶段复用同一套纯函数。

## 分层

| 模块 | 职责 |
|---|---|
| `gate` | **配置单源**：门禁口径（`.cargo/testkit/gate.toml`）与用例编排档案（`.cargo/testkit/test.toml`）在此装配为 typed 结构，共用键白名单 / 缺省回退 / 不变量校验同一套解析纪律 |
| `baseline` | 报告行解析、TSV 建档、容差比例回归裁决 |
| `unit` | 主机 CPU 夹具：存储 / 连续视图构造、随仓档案装载 |
| `cases` | 基准边界夹具（`Boundary` 契约）+ 执行体注册表 + 工作量口径覆写；`metered_boundary` 统一装配档案用例，bench / iai 共用 |
| `measure` | 防优化采样、分位汇总、**Tukey IQR 异常值分类与噪声标记**、bootstrap 置信区间与 A/B 裁决 |
| `rng` | 共享确定性 PRNG（属性 / 模糊 / bootstrap 同一可复现序列）；有界取值只取高位，规避 xorshift64* 低位零段 |
| `shrink` | 失败最小化：`Shrinkable` 契约、原语缩减（整数 / 浮点 / 布尔 / 向量 / 形状 / 字节）与通用贪心 `minimize` |
| `corpus` | 失败语料库：witness 按**靶名**落盘 `.cargo/testkit/corpus/<target>.txt`，去重记录、优先回放 |
| `prop` | 属性引擎：确定性种子、有界生成器、不变量批量抽查；失败自动缩减 + 种子 / witness 语料库优先回放 |
| `fuzz` | 任意字节靶契约 + 7 种**加权随机**变异算子（位翻 / 覆写 / 截断 / 追加 / 有趣值 / 字典 / 块复制）+ 语料库优先回放 + 崩溃自动缩减落盘；算子权重 / 种子 / 有趣值 / 字典夹具与变异轮数 / 随机种子 / 缩减预算 / 叠加算子数由 `fuzz.toml` 档案化，单次喂入归类接受 / 拒绝 / panic，不对靶重复执行 |
| `e2e` | 档案 → 画像 → 上下文 → 调度器 → 图 → VM 装配回路 |
| `verify` | 参考内核与候选内核双跑对拍；场景取 `verify.toml` |
| `bench` / `iai` | wall-clock / 确定性计时 harness 与报告模型 |
| `cov` | 覆盖计数与阈值裁决；llvm-cov JSON 解析、趋势基线 TSV 比对（行覆盖统计本体走外部 llvm-cov） |
| `numerics` | 数值退化值矩阵：零 / 次正规 / 正常 / 无穷 / NaN × 退化形状笛卡尔组合 |
| `mutate` | 变异测试汇总：cargo-mutants `mutants.out` 四清单解析、kill rate 与 `[mutants].kill_floor_pct` 门槛裁决（xtask `mutants` 阶段消费） |

## 约定

- 用例登记统一走 `rstest!`（主 crate 导出）/ `bench!` / `iai!` 宏，**不裸写 `#[test]`**；
  档案驱动入口本身是各层唯一的 harness 测试函数。
- 共享夹具一律落主机 CPU 参考路径，不触设备侧句柄；设备侧真实执行属 P2。
- 门禁口径与用例编排共用同一套解析纪律（`gate.rs`）：键白名单、缺省回退、启动期不变量校验，
  不为每份档案各写一套解析器。
- 随机层（prop / fuzz）失败必须**先缩减再落盘**：最小 witness 以 `value`/`hex` 行写入语料库，
  下次运行优先回放；回归用例入库版本控制，不随下一次抽样消失。
- 基准报告行末尾 `out=-m/s +m/s` 为 Tukey IQR 异常值计数（`-` 低侧 / `+` 高侧，`m` mild / `s` severe），
  `out=0` 表示无异常值；异常值占比超 10% 或 severe ≥ 2 时追加 `NOISY`，提示均值 / p999 不可信。
  A/B 比较优先看 `robust_median`（剔除异常值后的 P50），而非原始均值。