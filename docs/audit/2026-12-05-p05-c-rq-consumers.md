# P0.5-c · R_q 独立消费点分析器（M3 核心建尺）

日期：2026-12-05（R111）
状态：分析器落地 `xtask audit --json`，字段 `R.r_q_lines / r_q_ratio / r_q_items`。

## 1. 口径

§2 M3：R_q = **≥2 独立消费点共享行 / 总行**；独立消费点 = 不同模块且从不同公开入口/后端可达。

建尺近似（诚实边界，语义可达性留 P2 调用图分析）：

- **消费点** = 除定义文件外，生产段（`test_flags` 口径剔除测试）词边界引用该 pub 名的文件；
- **模块** = 文件首段目录（与 `module_of` 同口径，如 `src/weight/adapter.rs` → `weight`）；
- **独立消费点 ≥2** = 消费文件所属不同模块去重后 ≥ 2；
- **共享行** = 满足条件的 pub 项定义体行数（fn 括号配平，以 `;` 结尾的 fn 声明计 1 行；struct/enum/trait 同括号配平）；
- 分子 = Σ 共享行；分母 = `L.code`（总生产行）。

与既有 `R.ratio`（文件级 `shared_pub_lines/total_impl_lines`，0.526）的关系：R_q 是**行级占比**且要求**模块级独立消费点**，是 M3 的正式口径；R.ratio 保留为文件级复用率辅助指标，不冒充 R_q（survey 已标注此缺口）。

## 2. 实测（HEAD 5e15d2e）

- `R.r_q_lines = 13798`（968 个 pub 项具备 ≥2 个不同模块的独立消费点）
- `R.r_q_ratio = 0.3443`（= 13798 / L.code）
- 锚点样例：
  - `src/weight/adapter.rs:30:apply`（7 行，consumers = api/engine/format/fuzz/nn/prof/reference/train/weight ×9 模块）
  - `src/weight/ledger.rs:91:verify`（29 行，consumers = cross/e2e）
  - `src/weight/adapter.rs:126:segment`（8 行，consumers = format/nn/train/weight）

## 3. 一并迁入的 §2 小字段

- `L.by_layer[]`：各层生产行数（layer -1 未归类/0 基础/1 nn·reference·train/2 device·engine/3 cli）。
- `A.pub_per_crate[]`：各 crate pub 项数（src 1173 / testkit 225 / agent 25 / xtask 16）。

## 4. 验证

- `cargo test -p xtask` 76 passed；clippy 0；audit 默认路径秒级。
- 消费点判定与 `dead_pub`/`untested_pub` 共用 `test_flags` + `strip_comments_strings` + `idents` 词边界设施（R108 已与 Python 逐项对齐，无二次口径漂移）。

## 5. 已知近似（写入基线冻结前提）

1. 词法级引用近似可达性：宏展开/字符串构造的引用不计；跨模块但同一逻辑入口（如 feature 开关下的双路径）会高估独立度。
2. 模块 = 首段目录，不细分二级目录（`weight/adapter` 与 `weight/ledger` 同模块）——保守口径，低估独立消费点（安全方向）。
3. 体行数含签名与属性行（同 scan_structural 行数口径）。
