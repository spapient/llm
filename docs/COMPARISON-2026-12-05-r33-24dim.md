# 主仓 vs Burn 24 维源码级对比（r33，2026-12-05）

> 口径不变：24 维固定权重合计 100，每维 0–10，加权满分 1000；只认「定义 → 装配 → 选择 → 运行时激活」闭合链路，定义存在/目录名/测试桩/README/未提交 diff 不计分。本轮全部分数按 r33 新证据重算，未沿用任何历史分数。

## 一、冻结点与升级面

| 对象 | 快照 |
| --- | --- |
| 主仓 | `105428013fa5f3019c86bd8eb6c035a71bf38777` `feat(train): R124 优化器维——参数分组 + 状态回填续训闭环`（2026-12-05T18:51:38+08:00） |
| Burn | `c81a9042b984028a91e8a6befc772a1ef1bc1875`（自 r27 以来零变化） |

本轮四个提交（分析期间 R124 恰好提交，以最终 HEAD 出数）：

- **R121** `0bd8278`：采样/KV 热路径每线程暂存化——Greedy/TopP 与 paged_kv 逐 token 零堆分配；leak_active 集成目标新增零分配取证（四路径预热后 alloc/free/requested 全零）。
- **R122** `519d587`：八维差距体系化分析（NN/autodiff/优化器/调度/指标/数据集/图 IR/内核 DSL），全部回链源码锚点并附 R123–R130 规划。
- **R123** `d0d731a`：指标维补齐——precision/recall/f1（Binary/Macro 逐类混淆计数核，0/0 分母计 0）、auc（Mann-Whitney 秩和并列平均秩）、mse/mae 门面（复用 loss 数学零重复）；`MetricConfig` 接 `[train.metrics]` 档案（缺段回退、未知键拒绝）；6 个对拍用例 + profile 解析用例。
- **R124** `1054280`：优化器维——`ParamGroup{names,lr_mult,weight_decay}` 经 `[[train.param_groups]]` 装载（跨组重名拒绝、lr_mult 与调度乘子复合、wd 绝对覆盖）；`Optimizer` trait 增 `snapshot/restore`，`OptimizerConfig::hydrate` 双校验回填，`Trainer::resume` 与 `Checkpoint.optimizer` 槽拼成断点续训闭环。

工作树残留 3 个 fmt 级改动（model.rs/test.rs/autodiff.rs），无语义影响，不计分。

## 二、门禁（全部本轮实跑）

**主仓**（lib 1189/0/21ig + bin 121/0 = 1310 全绿）：

| 门禁 | 结果 |
| --- | --- |
| check / fmt / clippy | 0 / 0 / 0 |
| 默认 test | 1310 passed / 0 failed / 21 ignored |
| backends-all | **101**（1262 passed / 2 failed） |
| testkit | 178 / 0 / 22 ignored |
| xtask | 76 / 0 |

backends 两条失败仍是 `cuda/musa_mmq_resident_parity`（driver.rs:4293 `.expect("llm_mmq_idx resident path")` 缺 None 守卫）——**连续第四轮同一 P0，一行未修**；`VendorKernel::bind` 桥缺符号时按契约返 `Ok(None)`，同族 `resident_parity_core` 有 `let Some(bound) = … else { continue }` 正确处理，唯这两条旁路写死。本机无桥必然 panic→101，真机有符号时通过。测试门禁维继续压在 7。

**Burn**（与 r27–r32 连续六轮完全一致）：check 0 / fmt 0 / clippy 101 / 全工作区 101（7 远程 refused）/ exclude 101（799 passed / 2 failed / 2 ignored，两条 autodiff cast 失败）。

## 三、代码量（本轮重扫）

| 对象 | `.rs` | 物理总行 | unsafe 词频/块 | rstest | md |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主仓 | 169 | **82,062**（+923） | 49 / 18 | **1,607**（+15） | 108 |
| Burn | 1,989 | 490,469 | 270 | 0 | 135 |

audit 实测（`cargo run -q -p xtask -- audit --json`，口径不变：L.code 只计生产行、L.test 单列、勿相减）：

- `L.code`=**41,209**（+391）、`L.test`=**25,938**（+275），合计 ncloc 67,147；分层 8583/10921/12852/6063/2790。
- 质量面：`prod_unsafe`=14（不变）、`prod_unwrap_expect`=91（+1）、`prod_panic`=6、`dead_pub`=12、`untested_pub`=294、`undocumented_pub`=353、`string_dispatch`=1、`A.cycles`=0、重复率 0.12%、结构同构 50 簇/106 可消行、R_q 976 项/34.13%。

## 四、24 维评分（本轮全新重算）

| # | 维度 | 权重 | 主仓 | Burn | 主仓证据 | Burn 证据 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | 张量类型 | 3 | 7 | 9 | TensorView+Vector/Managed/Quant 存储 | TensorData 全 dtype 家族 |
| 2 | 后端广度 | 7 | 8 | 8 | CUDA/MUSA/CoreML/CPU/CLI + 七栈桥（背靠真机 D204–D216） | WGPU/Candle/NDArray/Tch 多后端 |
| 3 | 执行成熟度 | 12 | 9 | 8 | 四源 checkpoint 端到端 + 128 请求压测 p99<1s + R121 逐 token 零分配 | 成熟 but 远程测试 refused |
| 4 | 算子覆盖 | 6 | 8 | 8 | 七栈矩阵/量化/归一化/注意力算子 | 丰富算子库 |
| 5 | NN 层 | 4 | 7 | 9 | LayerKind 14 族 + 档案装配；SSM 递归状态通道仍未接 | 完整 nn 模块体系 |
| 6 | 自动微分 | 2 | 6 | 9 | GradFn 图+拓扑反向；层树自动挂 adjoint 仍未落地 | burn-autodiff 完整 |
| 7 | 优化器 | 2 | **7** | 8 | R124 参数分组+快照/回填续训闭环 | SGD/Adam/AdamW |
| 8 | 调度训练 | 2 | 6 | 8 | 步进/衰减调度器 | Learner 训练循环 |
| 9 | 损失 | 2 | 7 | 8 | CE/NLL + js_div（梯度 NotImplemented） | 全损失族 |
| 10 | 指标 | 1 | **6** | 9 | R123 F1/AUC/mse/mae + 档案；聚合导出管道仍缺 | 完整 metrics 模块 |
| 11 | 数据集 | 1 | 5 | 8 | 内存 Vec 数据集 | 流式/DataLoader |
| 12 | 序列化 | 3 | 9 | 9 | 权重五档来源+远程惰性物化 | 统一 serde |
| 13 | 推理服务 | 14 | 9 | 5 | OpenAI 兼容路由+SSE+超时/背压实测 | 无内置 |
| 14 | 分布式 | 3 | 7 | 8 | 进程内张量/流水线并行真机验证 | 分布式训练 |
| 15 | 量化精度 | 9 | 9 | 7 | 12 族 codec+厂商 mmq 对拍 max_abs≤1.9e-6 | int8 量化 |
| 16 | 随机数 | 3 | 5 | 8 | 种子/采样 | 完整随机 |
| 17 | 内核 DSL | 4 | 4 | 8 | Tile 测试桩，生产零 lowering | burn-ir codegen |
| 18 | 架构 | 4 | 9 | 9 | 档案+端口工厂分派表+单 FFI 网关 | 分层 crate |
| 19 | 测试门禁 | 3 | 7 | 6 | 全绿但 backends 被一条未修 P0 压住 | 本机 clippy/test 双 101 |
| 20 | 生态文档 | 2 | 9 | 8 | 109 条能力账+R122 差距体系化 | 官网+示例 |
| 21 | unsafe | 4 | 10 | 8 | 生产 unsafe 14、全经 FFI 网关 | 内嵌多处 |
| 22 | 依赖 | 4 | 8 | 6 | 运行时 15/可选 6 | 运行时 460 |
| 23 | 图 IR/形状 | 3 | 7 | 9 | 图 IR+符号形状；融合/内存规划 pass 缺 | 完整 IR |
| 24 | 自研测试框架 | 2 | 9 | 5 | rstest 1,607+testkit+leak 门禁 | 裸 #[test] 6,758 |

**加权总分（calculator Dot 验证）**：

- 主仓 `[7,8,9,8,7,6,7,6,7,6,5,9,9,7,9,5,4,9,7,9,10,8,7,9]` → **796 / 7.96**（+5）
- Burn `[9,8,8,8,9,9,8,8,8,9,8,9,5,8,7,8,8,9,6,8,8,6,9,5]` → **749 / 7.49**（不变）

## 五、本轮判断

1. **+5 全部来自训练侧两维真实闭合**：指标 3→6（R123：分类/回归/排序指标族 + 档案装配，实测对拍用例全绿）；优化器 6→7（R124：参数分组 + 状态快照回填 + 断点续训，与 Checkpoint.optimizer 槽闭环）。这两个维度此前连续五轮冻结，本轮是 r30 之后训练侧第一次得分跃迁。
2. **差距结构从推理侧彻底转训练侧**：两仓 47 分差距的净来源仍是 NN 层/autodiff/调度/数据集/图 IR/内核 DSL 六维（合计权重 16，主仓少 11 分）。R122 的八维差距文档首次把缺口体系化到「P0/P1/P2 + 源码锚点 + 规划轮」，但文档本身只进生态维度，能力维继续等落地——autodiff 层树自动挂 adjoint 与 SSM 递归状态通道是两个已点名的 P0，仍未动工。
3. **一个该羞愧的 P0 连续四轮未修**：`driver.rs:4293` 两条 mmq resident parity 缺 None 守卫，让本机 backends-all 永远是 101，把测试门禁维度钉在 7。修复是一行 `let Some(...) = ... else { continue }`，优先级高于任何新特性。
