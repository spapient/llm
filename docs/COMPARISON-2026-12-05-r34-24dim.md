# 主仓 vs Burn 24 维源码级对比（r34，2026-12-05）

> 口径不变：24 维固定权重合计 100，每维 0–10，加权满分 1000；只认「定义 → 装配 → 选择 → 运行时激活」闭合链路，定义存在/目录名/测试桩/README/未提交 diff 不计分。本轮全部按 r34 新证据重算。

## 一、冻结点与升级面

| 对象 | 快照 |
| --- | --- |
| 主仓 | `3f32bd24f925bd0a70e2dd1f1cf34ece81923c66` `feat(autodiff): R136 autodiff 维满分——js_div 梯度 + 损失自动挂图 + 无缝反向`（2026-12-05T22:11:14+08:00） |
| Burn | `c81a9042b984028a91e8a6befc772a1ef1bc1875`（连续八轮零变化） |

本轮 **12 个提交（R125–R136），+5,866/−164 行**，是 r33 之后最大的一波升级，八维差距基线里点名的 P0 全部开工：

- **R125–R129（性能主线）**：fp 权重常驻接线（容器递归断链修复、整树常驻对拍）→ 真实尺寸对照（win 解码 96.2×）→ 层间激活 host 往返取证 → **层间直连生产接线**（Storage 释放回调 + `forward_device` 端口 + 纯 Linear 链驻留快路径，win 1.64–3.42× / sha1 1.28–2.89×）→ 混合链分段驻留 + Linear bias 驻留（win 1.68–1.79×）。
- **R130**：数据集流式化——`StreamDataset`/`IterDataset`/`CursorDataset`/`LineDataset` + `StreamLoader`，八维之数据集 4.0→6.0。
- **R131**：内核 DSL 生产 lowering——`ReferenceTileLowering`（target=native）序列化自描述字节码 + `TileProgram` 宿主解释执行，describe→execute→parity 闭环。
- **R132/R134**：图 IR——`FusionPass`（逐元素链折叠为 DSL 复合内核）+ 生产优化流水线（DCE→CSE→Fusion）+ GEMM epilogue 深融 + 内存规划，接入 `DevicePipeline::bind_on`（pipeline.rs:825，默认开）。
- **R133/R135**：NN——`MimoBlock`/`MambaBlock` 均接 `zero_state`+`forward_step` 跨调用 carry（SSM 递归状态通道闭合，此前 r33 点名的 P0）；LayerKind 14→17（Conv1d/Dropout/Rope）；LayerNorm bias + 伴随梯度。
- **R136**：autodiff——js_div 解析梯度（数值微分对拍）+ `Trace::loss` 按四域 `LossTarget` 自动把损失挂成 GradFn 节点 + `Trainer::step_loss` 标量根反向，对标 `loss.backward()` 训练循环。

## 二、门禁（本轮实跑）

**主仓**：

| 门禁 | 结果 |
| --- | --- |
| check / fmt / clippy | 0 / 0 / 0 |
| 默认 test | **1365 / 0 / 22 ig**（lib 1244 + bin 121） |
| backends-all | **101 —— 1321 passed / 10 failed** |
| testkit | 178 / 0 / 22 ig |
| xtask | 76 / 0 |

backends 失败从 2 条涨到 **10 条**（5 族 × cuda/musa）：旧两条 mmq 守卫未修（driver.rs:4465，**第五轮**）；新增 8 条 fp resident 对拍（model/mixed/large/forward_resident 四族）在无桥主机上断言"常驻覆盖 0/6"而非按约定跳过。同一缺陷类别——测试旁路缺 None 守卫——本轮扩了 5 倍，测试门禁维度因此从 7 降到 6。真机台账（D222/D225）证明这些对拍在有桥时全绿（win 21/21），能力本身成立，坏的是主机侧跳过纪律。

**Burn**：check 0 / fmt 0 / clippy 101 / 全工作区 101（7 远程 refused）/ exclude 101（799 passed / 2 failed / 2 ignored）——与 r27–r33 完全一致。

## 三、代码量（本轮重扫 + audit 实测）

| 对象 | `.rs` | 物理总行 | unsafe 块 | rstest | md |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主仓 | 170 | **87,386**（+5,324） | 18 | **1,654**（+47） | 110 |
| Burn | 1,989 | 490,469 | — | 0 | 135 |

audit（`cargo run -q -p xtask -- audit --json`）：`L.code`=**43,639**（+2,430）、`L.test`=**28,185**（+2,247），合计 ncloc 71,824；分层 8583/12322/13730/6214/2790。质量面：`prod_unsafe`=14（不变）、`prod_unwrap_expect`=99（+8，与新增对拍断言同源）、`dead_pub`=11、`untested_pub`=290、`undocumented_pub`=362、`string_dispatch`=1、环 0、重复率 0.12%。

## 四、24 维评分（本轮全新重算，calculator 验证）

| # | 维度 | 权重 | 主仓 | Burn | 变化 | 依据 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | 张量类型 | 3 | 7 | 9 | — | 不变 |
| 2 | 后端广度 | 7 | 8 | 8 | — | 不变 |
| 3 | 执行成熟度 | 12 | 9 | 8 | — | 驻留直连进生产（basic.rs:915 前向即走 forward_resident），仍留 10 分空间 |
| 4 | 算子覆盖 | 6 | 8 | 8 | — | 不变 |
| 5 | NN 层 | 4 | **8** | 9 | +1 | LayerKind 17 族 + SISO/MIMO 流式状态通道 + Conv1d/Dropout/Rope + LN bias；仍缺 Conv2d/pool 广度 |
| 6 | 自动微分 | 2 | **8** | 9 | +2 | R136 损失自动挂图 + 标量根反向 + js_div 梯度；层前向自动挂 adjoint 仍按 trainer.rs:5 留 P1/P2 |
| 7 | 优化器 | 2 | 7 | 8 | — | 不变 |
| 8 | 调度训练 | 2 | 6 | 8 | — | 不变 |
| 9 | 损失 | 2 | 7 | 8 | — | 不变 |
| 10 | 指标 | 1 | 6 | 9 | — | 不变 |
| 11 | 数据集 | 1 | **7** | 8 | +2 | R130 流式四件套 + StreamLoader |
| 12 | 序列化 | 3 | 9 | 9 | — | 不变 |
| 13 | 推理服务 | 14 | 9 | 5 | — | 不变 |
| 14 | 分布式 | 3 | 7 | 8 | — | 不变 |
| 15 | 量化精度 | 9 | 9 | 7 | — | 不变 |
| 16 | 随机数 | 3 | 5 | 8 | — | 不变 |
| 17 | 内核 DSL | 4 | **7** | 8 | +3 | R131 生产 host lowering + TileProgram，FusionPass 真实消费；缺 GPU 端 codegen |
| 18 | 架构 | 4 | 9 | 9 | — | 不变 |
| 19 | 测试门禁 | 3 | **6** | 6 | −1 | 无桥跳过纪律失守：10 条失败（mmq 守卫第五轮 + 新增 8 条 fp resident 断言） |
| 20 | 生态文档 | 2 | 9 | 8 | — | 不变 |
| 21 | unsafe | 4 | 10 | 8 | — | 14 不变 |
| 22 | 依赖 | 4 | 8 | 6 | — | 不变 |
| 23 | 图 IR/形状 | 3 | **9** | 9 | +2 | R132/R134 生产优化流水线 + epilogue 深融 + 内存规划 |
| 24 | 自研测试框架 | 2 | 9 | 5 | — | 不变 |

**加权总分（calculator Dot 验证）**：

- 主仓 `[7,8,9,8,8,8,7,6,7,6,7,9,9,7,9,5,7,9,6,9,10,8,9,9]` → **821 / 8.21**（+25）
- Burn `[9,8,8,8,9,9,8,8,8,9,8,9,5,8,7,8,8,9,6,8,8,6,9,5]` → **749 / 7.49**（不变）

## 五、本轮判断

1. **+25 是八维差距基线首次系统性清偿**：+28 来自 NN/autodiff/数据集/内核 DSL/图 IR 五维的"定义→生产激活"闭环（尤其 DSL +3、IR +2——R131/R132/R134 让融合产物在 `DevicePipeline::bind_on` 里真实执行，不是测试桩）；−3 是测试门禁为无桥跳过纪律失守付出代价。
2. **唯一失分点是自己造出来的**：能力侧 5 维大涨的同时，新对拍测试违反了三轮前就定下的"桥缺符号必须跳过"纪律，8 条新失败 + 2 条旧失败把门禁钉在 101。一行守卫的 P0 从 1 处涨到 5 处——修法是给 fp resident 五族对拍补与 `resident_parity_core` 相同的 `let Some(bound)=… else { continue }` 分支。
3. **对 Burn 的领先扩大但维度结构变了**：821−749=+72。净失分集中在训练编排侧（调度训练 −2、随机数 −3、张量类型 −2）与 NN/autodiff 各 −1——这两维已从"断链"变成"差广度/差自动挂接"，是接下来 R137+ 的余量。推理服务、量化、unsafe、序列化、测试框架的碾压位保持不变。
