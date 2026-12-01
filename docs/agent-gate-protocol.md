# 工程门禁协议（给外部模型的一段话）

> 目的：让"重构模型"不必理解本仓架构，也能被一条命令挡住糊弄。
> 落地物是 `agent` crate：任务在档案、状态在账本、门禁在 xtask，模型只负责改代码。

## 追加到提示词末尾的段落（可直接复制）

```text
本仓重构必须走 agent 闭环，禁止绕过：

1) cargo run -q -p agent -- plan                      # 看队列，按序做
2) cargo run -q -p agent -- brief <id>                # 取任务书，只做它列出的 touches 与验收
3) 改代码；除 touches 外的文件一律不许动
4) cargo run -q -p agent -- ship <id> --evidence "命令 + 关键输出摘要"

ship 是唯一的收工命令：越界文件、门禁不过、减量不够，三者任一命中都不会提交。
禁止手工 git commit 绕过，禁止 --no-verify，禁止改档案放宽 net_lines 或 touches。
一次只 ship 一条任务；提交信息由 ship 生成，格式为 `<id>: <标题>`。
```

## `ship` 做了什么（顺序固定）

| 步骤 | 判定 | 失败后果 |
|---|---|---|
| 1 越界检查 | 工作树 `.rs` 改动必须全部属于该任务的 `touches` | 列出越界文件，退出码 2，不提交 |
| 2 门禁 | 按任务 `gate` 调 `cargo run -p xtask -- <ids>` | 门禁失败退出码 1，不提交 |
| 3 实测 | 统计 `src/**/*.rs` 的 NCLOC 与文件数，写 `#measure` 行 | — |
| 4 减量对账 | `sink`/`clean` 任务取最近两次实测之差，必须达到 `net_lines` | 差额不足退出码 2，不提交 |
| 5 提交 | `git add` 这些文件 + `git commit -m "<id>: <标题>"` | 提交失败退出码 1 |
| 6 记账 | 账本追加 `id<TAB>时间戳<TAB>证据 · <commit>` | 记账失败退出码 1 |

`done` 是 `ship` 的只验证版本（不提交），用于你已经在别处提交、只想补记的场景。
`scope` 只做归属检查，适合每轮开头看"现在谁在越界"。

## 现状与口径

- 减量只认 `src` 的 NCLOC：拆文件不改变 NCLOC，等于零减量。
- 基线由 `agent measure` 决定；`ship` 会自己补一次收工实测。
- 档案是唯一事实源：想加任务、改预算、改 touches，先改 `.cargo/agent/agent.toml`。
