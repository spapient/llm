# 残余未挂 adjoint 深度分析与收口方案（2026-12-04）

> 范围：反传轨剩余未挂 adjoint 的算子族。前置事实：`Adjoint` trait 在
> `src/prof/operator.rs:308`，`apply(grad_out, saved) -> Vec<TensorView>`，返回梯度顺序与节点
> 入边一致；参考轨 adjoint 范式见 `src/reference.rs`（host 梯度函数下沉、kernels 薄下钻壳、
> F32/F64 下钻、其余 `UnsupportedDtype`、解析梯度直断言对拍）。
>
> 事实口径：仓内现状回链源码锚点；前向 oracle 未实现的族不挂反向（伪实现禁忌）。反向数学
> 规则对标公开 autograd / kernel 口径，链接见 §7。

---

## 0. 结论先行（TL;DR）

1. **残余 13 族分两层**：**5 族有前向 oracle**，可按数学清晰度排序补 adjoint；**8 族前向连
   oracle 都未实现**（`src/reference.rs:4235-4242` `unimplemented` 清单），此刻挂反向属伪实现，
   只能登记为「待前向落地后补反向」。
2. **可落地排序（三轮反思后定稿）**：
   - **P0 前馈无递归**：`Conv1dCausal` → `MimoGate`。标准卷积反传 / SiLU 导数 + 秩求和，依赖
     基础 `Mul/Add/Silu` 反向件均已挂。
   - **P1 正交变换 + 单步角度递推**：`RoPE`（Pairwise / Halved 两内核同 `OpKind::RoPE`，共用
     一个 adjoint）。逆旋转 = 旋转 −θ；角度状态三输入梯度解析可得。
   - **P2 递归反向 scan**：`SsmScan` → `MimoScan`。需 adjoint 反向时间递推 + 状态轨迹重放；
     槽位多、复合偏导复杂，最后做。
3. **待前向（不挂 adjoint）**：`Attention`、`RouteTopK`、`Quantize`、`Dequantize`、
   `AllReduce`、`AllGather`、`ReduceScatter`、`Broadcast`。各附反向对偶规则，待前向 oracle +
   选核 fallback 落地后按规则补。
4. **落地口径沿用既定范式**：梯度聚合写 host 函数（可访问私有 `row_major_index`/`mismatch`），
   kernels 侧只做精度下钻与视图回写；多槽解包 helper 按族扩展；对拍用解析分量直断言，不做
   有限差分。

---

## 1. 仓内现状盘点（源码锚点）

### 1.1 有前向 oracle —— 可补反向

| 族 | 前向函数 / 内核 | 输入槽 → 输出 | 递归性 | 数学清晰度 |
| --- | --- | --- | --- | --- |
| `Conv1dCausal` | `conv1d_causal` `reference.rs:1636` / `RefConv1dCausal:3308` | `[x, w, bias?]` → `out` | 无（前馈卷积） | 高：标准因果卷积反传 |
| `MimoGate` | `mimo_gate` `:565` / `RefMimoGate:3552` | `[out_r, z, zproj, oproj]` → `out` | 无（前馈门控） | 高：SiLU 导数 + 双路秩求和 |
| `RoPE` | `rope` `:1892` / `RefRopePairwise:3397`、`RefRopeHalved:3427` | `[q, k, angle_state, angle_proj, dt]` → `[q_out, k_out, angle_new]` | 单步角度递推（无时间递归链） | 中：正交逆旋转 + 三输入角度梯度 |
| `SsmScan` | `ssm_scan` `:1685` / `RefSsmScan:3332` | `[x, delta, a, b, c, d]` → `out` | 有：状态沿时间递归 | 中低：adjoint 反向 scan + 状态重放 |
| `MimoScan` | `mimo_scan` `:1788` / `RefMimoScan:3360` | `[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d]` → `[new_state, out_r]` | 有：双状态梯形三项更新 | 低：十一槽 + 双输出 + 复合偏导 |

### 1.2 无前向 oracle —— 不挂 adjoint

`src/reference.rs:4235-4242` `unimplemented`：选核返回 `Err`，无 native fallback。

| 族 | 现状 | 反向依赖 |
| --- | --- | --- |
| `Attention` | 无 oracle | q/k/v/o 四梯度 + softmax 导数（`SoftmaxAdjoint` 件可复用） |
| `RouteTopK` | 无 oracle | 路由分数梯度 + top-k 掩码，未选专家置零 |
| `Quantize` | 无 oracle | STE 恒等直通，饱和钳位区抑制梯度 |
| `Dequantize` | 无 oracle | 直通反传（反量化近似恒等） |
| `AllReduce` | 无 oracle | 反向仍是 AllReduce（梯度对称） |
| `AllGather` | 无 oracle | 反向对偶 ReduceScatter |
| `ReduceScatter` | 无 oracle | 反向对偶 AllGather |
| `Broadcast` | 无 oracle | 反向对偶 Reduce（归约到根） |

> 集合通信四族在单机参考轨无多 rank 环境；前向通信后端未落地，反向对偶仅登记口径，不实现。

---

## 2. 可落地族反向规则

### 2.1 P0-A `Conv1dCausal` 因果卷积反传

前向（`x[seq,cin]`, `w[cout,cin,k]`, `bias[cout]` → `out[seq,cout]`）：

```text
out[t,o] = bias[o] + Σ_c Σ_{kk: src=t-(k-1-kk)≥0} w[o,c,kk]·x[src,c]
```

反向（`gout[seq,cout]`）：

```text
dx[t,c]      = Σ_o Σ_{kk: src=t-(k-1-kk)≥0} gout[t,o]·w[o,c,kk]
dw[o,c,kk]   = Σ_{t: src=t-(k-1-kk)≥0} gout[t,o]·x[src,c]
db[o]        = Σ_t gout[t,o]
```

- 复用：`Mul/Add` 已挂；无新导数件。
- 边界：`src<0` 在 dx/dw 两侧一致跳过（对齐前向因果掩码）。
- 对拍：小几何手工取值，断言 dx/dw/db 解析分量。

### 2.2 P0-B `MimoGate` 门控秩压缩反传

前向（固定 `r,n,h`）：

```text
z_r = z[n,h]·zproj[r,n,h]；gate = silu(z_r)；gated = out_r[r,n,h]·gate
out[n,h] = Σ_r gated·oproj[r,n,h]
```

反向（`gout[n,h]`），`σ'` 为 SiLU 导数（复用 `silu_grad` 口径，`reference.rs:1123`）：

```text
dout_r[r,n,h] = gout[n,h]·gate·oproj[r,n,h]
doproj[r,n,h] = gout[n,h]·gated
dz_r[r,n,h]   = gout[n,h]·out_r[r,n,h]·oproj[r,n,h]·σ'(z_r)
dz[n,h]       = Σ_r dz_r·zproj[r,n,h]
dzproj[r,n,h] = dz_r·z[n,h]
```

- 四输入梯度齐备；无递归。
- 复用：`SiluAdjoint` 导数件、`Mul/Add/Gate` 反向。
- 风险：`z` 与 `zproj` 经 `z_r` 耦合，两路梯度别漏 `z` 的秩求和（`dz[n,h]` 沿 r 归约）。

### 2.3 P1 `RoPE` 旋转 + 角度递推反传

**旋转部分**：前向把 `q/k` 按角度 θ 旋转；旋转是正交变换，反向为旋转 −θ（正向旋转的转置 /
共轭），cos 不变、sin 取反——与 cuDNN RoPE bwd 口径一致：同一旋转内核 `sin_sign = −1`。

```text
dq   = R(−θ)·dq_out
dk   = R(−θ)·dk_out
```

Pairwise 与 Halved 仅半段配对方式不同，逆旋转同构，**共用一个 adjoint**；配对标志由内核
（`rope(..., pairwise, conjugate)`）在前向固定，反向只按已存角度回解。

**角度递推部分**（`ang = state + tanh(ap)·dt·π`，输出 `angle_new`）：

```text
dstate[n,s]  = dangle_new[n,s]                     // 直通
dap[n,s]     = dangle_new[n,s]·(1−tanh²(ap))·dt[n]·π
ddt[n]       = Σ_s dangle_new[n,s]·tanh(ap)·π
```

- 三输出（`q_out, k_out, angle_new`）上游梯度按槽序取 `grad_out[0..2]`。
- 风险：角度状态是跨时间步递归的，本 adjoint 只对**单步**角度递推回传；跨步状态链闭合属
  SSM/扫描轨范畴，不在本算子内臆造。

### 2.4 P2-A `SsmScan` 选择性扫描反向（adjoint scan）

正向（固定 `t,h,n`）：

```text
decay = exp(dt·a)
h_t   = decay·h_{t-1} + dt·b_t·x_t
y_t   = Σ_n c_t·h_t + d·x_t
```

反向对标 adjoint scan（D2L / Mamba 口径）：状态梯度沿**时间反向**做一次线性递归

```text
g_{t,h,n} = direct(t,h,n) + decay_{t,h,n}·g_{t+1,h,n}
direct    = c_{t,h,n}·gout_{t,h}
```

参数 / 输入梯度：

```text
dc_{t,h,n}  = g_{t,h,n}·h_{t,h,n}
db_{t,h,n}  = g_{t,h,n}·dt_t·x_t
dd_h        = Σ_t gout_t·x_t
dx_t        = d_h·gout_t + Σ_n g_t·dt_t·b_t          // 跳连通道 + 状态通道
da_{h,n}    = Σ_t g_t·decay_t·dt_t·h_{t-1,h,n}
ddt_t       = 经 decay 通道(a·h_{t-1}) 与 b 通道(b·x) 复合累加
```

- **状态轨迹重放**：参考轨主机态不存中间扫描轮次，反向时由输入重算各步 `h_t`（对齐 Mamba
  recomputation 口径）；只依赖前向 decay 与状态轨迹，不落 HBM 中间量。
- 复杂度：六槽梯度 + 反向时间递推；`delta/a/b/c/d/x` 通道耦合，需逐项对账。
- 前置：递归状态通道闭合（台账 §28.6 遗留）后，扫描轨反传才接得上层树。

### 2.5 P2-B `MimoScan` 梯形三项扫描反向

- 十一槽输入、双输出（`new_state, out_r`）；状态更新为梯形三项（`alpha·state + γ·x_v·b +
  β·xs_v·b_prev`），含 `x_prev/b_prev` 上一 token 槽。
- 反向需同时回传 `out_r` 与 `new_state` 两路上游梯度，沿状态反向递推，并对 `state/x/xproj/
  b/b_prev/x_prev/c/a/dt/trap/d` 十一槽求复合偏导。
- 复杂度最高，依赖 `SsmScan` adjoint scan 口径先就位；排在递归族末位。

---

## 3. 待前向族反向口径（登记，不实现）

| 族 | 反向规则 | 落地前置 |
| --- | --- | --- |
| `Attention` | `dq/dk/dv/do` 经分数矩阵；softmax 导数复用 `SoftmaxAdjoint`；RoPE 段接 §2.3 逆旋转 | 注意力前向 oracle + 因果掩码 + 选核 fallback |
| `RouteTopK` | 专家输出梯度 = 路由分数·输出梯度；权重梯度 = 专家输出·输出梯度累加；路由 logits 经 softmax/sigmoid + top-k 掩码，未选置零 | 路由前向 oracle（分数、选中索引、权重归一化） |
| `Quantize` | STE：有效范围内梯度恒等直通；饱和钳位区（`x≤qmin` / `x≥qmax`）抑制梯度；可学习步长有分段闭式梯度 | 量化前向 oracle + 步长/零点规格 |
| `Dequantize` | 反量化近似恒等，梯度直通回输入 | 随 Quantize 成对落地 |
| `AllReduce` | 反向仍是 AllReduce（各 rank 梯度对称求和） | 多 rank 通信后端 |
| `AllGather` | 反向对偶 ReduceScatter | 通信后端 + 分片口径 |
| `ReduceScatter` | 反向对偶 AllGather | 通信后端 + 分片口径 |
| `Broadcast` | 反向对偶 Reduce（梯度归约到根 rank） | 通信后端 |

> MoE 专家并行口径：前向 all-to-all / reducescatter 派发，反向 allgather 聚合梯度；该对偶随
> EP 通信后端一并落地，不单列算子反向。

---

## 4. 三轮自主反思记录

**反思 1 — 可行性边界**：挂 adjoint 的前提是前向 oracle 在位。八类 `unimplemented` 族此刻无
前向可反，硬挂反向会返回空梯度或臆造形状，属伪实现。结论：这八族只登记反向对偶规则，等前向
落地；本轮只在五类有前向族内排期。

**反思 2 — 数学清晰度与依赖排序**：先剥递归与耦合。Conv1d/MimoGate 是前馈，导数依赖
`Mul/Add/Silu` 均已挂，风险最低；RoPE 是正交变换 + 单步角度递推，无时间递归链，次之；
SsmScan/MimoScan 需反向时间 scan 与状态重放，槽位多、复合偏导易漏通道，最后。依赖上，
`MimoGate` 的 SiLU 导数件已存在，`RoPE` 逆旋转同构可共用，`SsmScan` 是 `MimoScan` 的简化
前置——顺序同时是依赖顺序。

**反思 3 — 复用与减码**：梯度聚合下沉 host（私有索引件可见），kernels 保持薄下钻壳，不复制
坐标循环；多槽解包（四 / 六 / 十一槽）在既有 `saved_one/two/three` 旁按需要扩展同形 helper，
不为单族写定制解包；对拍统一解析分量直断言，不引入有限差分框架。不新增第二套梯度抽象，不
为未落地族预留空 adjoint 壳。

---

## 5. 落地切口与优先级

### P0（前馈，本轮可直接推进）

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| `Conv1dCausal` adjoint | `Mul/Add`、`read/write_view`、`row_major_index` | host `conv1d_grad_typed`、adjoint 结构、dx/dw/db 对拍 | 不破坏因果边界；bias 缺省槽位对账 |
| `MimoGate` adjoint | `SiluAdjoint` 导数件、`Mul/Add/Gate` | host `mimo_gate_grad_typed`、四槽解包 helper、对拍 | 不漏 `z` 秩求和；不把 `z_r` 当独立输入槽 |

### P1（正交 + 角度递推）

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| `RoPE` adjoint | 逆旋转内核复用 `rope` 配对逻辑、`read/write_view` | 共用 adjoint、角度三输入梯度函数、pairwise/halved 对拍 | 不臆造跨步状态链；角度状态递归归扫描轨 |

### P2（递归 scan，依赖状态通道闭合）

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| `SsmScan` adjoint | adjoint scan 反向递归范式、状态重放 | 六槽梯度函数、反向时间递推、状态轨迹重放件、对拍 | 不存全部中间扫描轮次；不遗漏跳连通道 dx |
| `MimoScan` adjoint | `SsmScan` 口径、梯形三项前向 | 十一槽梯度、双输出上游回传、对拍 | 不等 `SsmScan` 就位不单独启动 |

### 后置（待前向）

Attention / RouteTopK / Quantize / Dequantize / 四类集合通信：前向 oracle + fallback 落地后，
按 §3 规则补反向。

---

## 6. 多维评分自检（10 分制，附依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 边界清晰 | 10 | 严格区分有前向 / 无前向；未实现族不挂伪 adjoint，禁忌明确。 |
| 数学正确性 | 9 | 卷积 / 门控 / 逆旋转 / adjoint scan / STE / 通信对偶规则均对标公开口径；递归复合偏导留待落地逐项对账。 |
| 排序合理性 | 9 | 按前馈→正交→递归、清晰度与依赖双维度排序；P2 依赖 P1 与状态通道闭合。 |
| 复用 / 减码 | 9 | 复用既有导数件、视图件、解包 helper 范式与 adjoint 壳；梯度下沉 host，无第二套梯度抽象。 |
| 可演进 | 9 | 待前向族反向规则已登记，前向落地即可按表补；新族沿用同一 apply/saved 契约。 |
| 风险克制 | 9 | 跨步状态链、EP 通信、可学习量化步长等未定型项标注归属，不在单算子内臆造。 |

---

## 7. 参考资料

- D2L 12.5 Selective State Space Models — Adjoint Scan 反向递归：https://d2l.ai/chapter_recurrent-modern/mamba.html
- Mamba: Linear-Time Sequence Modeling with Selective State Spaces（重算中间状态口径）：https://arxiv.org/pdf/2312.00752
- A Survey of Mamba（SSD / 重算 / 并行扫描）：https://arxiv.org/html/2408.01129v6
- NVIDIA cuDNN RoPE — backward 为旋转 −θ（转置）：https://docs.nvidia.com/cudnn/latest/operations/RoPE/
- Gated Delta Networks（门控 / 遗忘参考）：https://arxiv.org/html/2412.06464v3
- NVIDIA Megatron Core MoE — Top-K 路由 / 负载均衡 / 路由精度：https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe.html
- FastSparseMoE — 专家输出反向权重累加、EP 反向 allgather：https://arxiv.org/html/2604.00785
- PyTorch — Training MoEs at Scale（路由 / 专家并行 / 反向散布收集）：https://pytorch.org/blog/training-moes/
- StableQAT — STE 直通估计与饱和梯度抑制：https://arxiv.org/html/2601.19320v2
- A Target-Centric Survey of QAT — STE 分段闭式梯度：https://arxiv.org/html/2608.29667
