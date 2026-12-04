# P0.5-b-3 · 结构同构 + coverage 迁入 xtask audit

日期：2026-12-05（R110）
状态：结构同构已对齐 Python 全量差集为空；coverage 经 llvm-cov 慢路径 + HEAD 缓存入 audit。

## 1. 结构同构（scan_structural §2 → `D.structural_*`）

迁入口径与 `docs/audit/p0/scan_structural.py` §2 逐项一致：

| 步骤 | 口径 |
|---|---|
| 预处理 | 去注释/字符串：行注释删内容保留 `\n`，块注释含换行全删，字符串/raw/char 字面量等长空格（`strip_keep_len`） |
| 测试段剔除 | `split_prod_test`（`#[cfg(test)]` 后首个 `mod/fn {` 行开启，深度回落闭合；区别于 scan_gaps 的 `test_flags`） |
| fn 体提取 | `extract_fns` 正则前缀 + 括号配平；fn 行无 `{` 吞到文件尾（Python 同口径） |
| 归一化 | `norm_tokens`：标识符→关键字白名单保留/其他→`I`，数字→`N`，`::`/`->`/`=>` 与符号保留 |
| 相似度 | 5-gram shingle 集合 Jaccard ≥ 0.80；体 token ≥ 40；tok 比 ≥ 0.6；同文件相邻 < 3 行过滤；单 shingle 命中 > 40 个 fn 时跳过 |
| 聚类 | 并查集；预计可消行 = Σ (簇大小-1) × max(0, 最小体行数 - 6) |

**实测（当前 HEAD 5e15d2e）**：`D.structural_clusters = 51`、`D.structural_savable_lines = 151`。
与 Python 原版全量对拍：簇数 51=51、簇 size 多重集一致、成员并集一致、**差集为空**。
（survey 旧数字 52 簇/184 行是 12-05 晨旧 HEAD：R109 已消除 norm_grad 簇，并发 driver 改动挪移了行号。）

JSON 字段：`D.structural_clusters` / `D.structural_savable_lines` / `D.structural_sites[]`（含 size/min_lines/savable/members）。

## 2. coverage（llvm-cov → `Q.coverage_*`）

- 入口：`cargo xtask audit --json --cov`（默认不跑，不阻塞秒级审计路径；`--cov` 显式开启慢路径）。
- 采集：spawn `cargo llvm-cov --json --summary-only`（codecov.json），解析 `files[].summary` 的 lines/branches covered/count 加权聚合为百分比。
- 缓存：`target/audit/coverage-<HEAD短哈希>.json`，同 HEAD 二次调用免重跑。
- 失败（工具缺失/编译失败/工作树中间态）：字段返回 `null`，不伪造数字（F12）。
- **实测：首跑未产数**。llvm 插桩全仓测试 40+ 分钟卡在 `engine::model::tests::first_forward_binds_resident_once_and_rebind_entry_works`（并发线权重常驻活跃编辑的工作树中间态，疑似 resident Mutex 时序在插桩下放大），按 F12 留 `null`。采集器代码就绪（spawn/解析/缓存 + canary 覆盖 `covered_count` 与合成 codecov.json 全量聚合），待并发线提交、工作树稳定后重跑 `cargo xtask audit --json --cov` 填数。

## 3. 验证

- `cargo test -p xtask`：76 passed（新增 canary：norm_tokens 与 Python 输出逐 token 一致、strip 注释删除口径、split_prod_test 恢复生产、extract_fns 嵌套与声明吞尾、shingles 同构相交、covered_count 解析、item_span_lines 三类）。
- `cargo clippy -p xtask --all-targets`：0。
- 全仓 audit 耗时：默认路径秒级（未回归）。

## 4. 口径注记（诚实边界）

- 结构同构是**近似结构指纹**：标识符全部归一，同形状不同语义（如 upload/download 方向互逆）会被聚成同簇——簇清单是候选集，须人工判读（S2 清单既有约定）。
- 块注释删除会移行号：锚点行号是 stripped 文本行号，与源文件在含跨行块注释处可能偏移（与 Python 同口径，对拍已证当前 HEAD 全量一致）。
- coverage 依赖 `cargo-llvm-cov` + `llvm-tools`（本机已装 0.9.1）；并发线改工作树中途运行会失败并返回 null（诚实留空，不重试掩盖）。
