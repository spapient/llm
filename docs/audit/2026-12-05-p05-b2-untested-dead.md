# P0.5-b-2：untested_pub / dead_pub 迁入 xtask audit

日期：2026-12-05（接 P0.5-b-1 `70b55b1`）。范围：仅 `xtask/src/audit.rs`（建尺采集器），零业务代码改动。

## 1. 目标与口径（M5 / Q3 / Q5）

把 scan_gaps 的两个跨文件 pub 质量项迁入 `xtask audit --json`（§2 合规），与上轮 `undocumented_pub` 补齐 pub 质量三兄弟：

- `Q.untested_pub`：生产段 pub 项的名字在**测试语料**（所有测试段 raw 文本，含注释字符串）里无词边界出现——未被任何测试触达。
- `Q.dead_pub`：生产段 pub 项的名字在**全仓去注释字符串文本**里出现 **≤1** 次（仅定义处）——无引用的死公开项。

均输出计数 + 锚点（`path:line:name`）。

## 2. 实现（复用 + 新增）

- `pub_item_name`：由 `is_pub_item` 重构出提取名字的版本（`is_pub_item` 复用它，bool 接口与上轮测试不变）。
- `strip_comments_strings`：去行/块注释与字符串体，保留代码骨架（dead 引用计数用，对齐 scan_gaps 近似口径）。
- `idents`：分词 `\w+` 标识符流（与 `\b name \b` 等价）。
- `pub_quality`：两遍扫描——第一遍收集生产段 pub 项与名字集合并缓存 `(lines, flags, stripped)`；第二遍仅对 **pub 名集合**内的 token 做测试触达收集与全仓计数（避免为无关 token 分配，性能关键）。
- `flag_untested_dead`：纯函数判定（便于 canary）。

## 3. 实测与对拍（同 HEAD）

| 指标 | Rust xtask audit | Python scan_gaps（复现全量） | 差集 |
| --- | --- | --- | --- |
| untested_pub | **308** | 308 | **空（逐项一致）** |
| dead_pub | **13** | 13 | **空（逐项一致）** |

红队对比：复现 Python untested 全量与 Rust 差集为**空**（Rust 多报 `[]`、漏报 `[]`）。此前快照的 `untested=304` 是旧 HEAD（并发 perf/kernel 线新增 pub 项 +4），非口径差异。**untested/dead 与 Python 完全对齐，无误差、无漏报**。

## 4. dead_pub 13 处（Q5 复核候选，建尺轮只登记不删）

```
src/weight/merkle.rs:32:hash_bytes      src/weight/mod.rs:15:merkle
src/alloc/measure.rs:76:mark_active     src/registry.rs:140:bind_named_fallback
src/graph.rs:142:set_input_shapes       src/graph.rs:150:add_constant
src/profile.rs:155:ParallelDim          src/lib.rs:78:prelude
src/format/container.rs:559:Rebuilt     src/device/registry.rs:409:feature_of
src/reference.rs:1118:broadcast_align   testkit/src/cov.rs:165:latest_baseline
testkit/src/shrink.rs:78:shrink_bool
```

**复核提示**：dead 口径是"全仓去注释字符串后仅定义处"，对**宏拼接的名字、字符串里的引用、宏展开生成的调用**可能误报（分词不含宏展开）。删除前须按 Q5 证明工作区、外部、测试消费者均为 0（含宏/字符串引用），不能直接凭此数删代码。

## 5. 验证

- `cargo test -p xtask`：**69 passed / 0 failed**（新增 `strip_comments_strings_drops_comment_and_string_idents`、`untested_dead_flagging_logic` 含"测试触达但仍 dead"边界）。
- `cargo clippy -p xtask --all-targets -- -D warnings`：**0 error / 0 warning**。
- `cargo xtask audit --json`：约 **3.4s**（全仓两遍分词，可接受）。
- 证据：`/tmp/p40/audit_b2.json`。

## 6. 下一步

- P0.5-b-3：结构同构（5-gram Jaccard，M2 严口径）、coverage 迁入（coverage 慢，需独立命令或缓存，不阻塞 audit 默认路径）。
- P0.5-c：R_q（≥2 独立消费点）分析器。
- P0.5-f/g：guard bench harness、gate + 正式 baseline 冻结（用括号配平新口径）。
