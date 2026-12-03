# 六类序列架构第三轮四轮深挖（R9–R12，2026-12-04）

> 承接 R1–R4（事实/工程/风险/复用）与 R5–R8（矩阵/稳定性/后端/schema）。前两轮把**设计层**
> 收敛到可承诺满分；本轮 R9–R12 把设计推向**落地契约**：接口几何、训练图反传闭环、档案实例化、
> 验证度量计划。仍守「不编伪实现」：未落地族只定义契约与槽位，不生成空实现或无消费方解析键。
>
> 仓内锚点：`LayerSpec{kind,name,inputs,outputs,attrs,params,children,op_chain}`（`spec.rs:86`）；
> `ParamSpec{name,rank,dims,dtype,trainable}`（`spec.rs:17`）；`OpStep{op,inputs,output}`
> （`spec.rs:61`）；形状对账 `check_param_shape`（`assembly.rs:120`）；训练图
> `Trace`/`GradGraph`（`train/trace.rs`、`train/autodiff.rs`）。

---

## 0. 第三轮迭代轨迹

| 轮次 | 主题 | 上轮遗留缺陷 | 优化动作 | 验证口径 |
| --- | --- | --- | --- | --- |
| R9 | 接口几何契约 | 契约只到 trait 签名，未定义每族输入/输出/状态槽几何与校验点 | 六族几何表 + dtype 约束 + 装配期不变量 | 几何与既有前向锚点一致；复用 `check_param_shape` |
| R10 | 训练图反传闭环 | saved 只存输入视图；递归/双路/注意力/MoE 梯度流未逐族对账；中间量快照缺口未标注 | 逐族梯度流 + 中间量快照槽定义；回链既有 tape 机制 | 不新增第二套 tape；缺口显式标注 |
| R11 | 档案配置实例化 | schema 列了键但无 TOML 蓝图样例与装配对账口径 | 混合块/MoE/双路/delta 档案条目样例；区分可解析键与后置槽位 | 字段对齐 `from_table`；无消费方键不进生产装配 |
| R12 | 验证度量计划 | 数学正确性/实测性能/规模泛化留空，未定义用例、形状集与门槛 | 对拍用例清单 + benchmark 形状集 + 回归基线 + 验收门槛 | 回链 testkit 模块与既有基线；数值结论落地后填 |

---

## 1. R9 — 接口几何契约

### 1.1 几何总表（`B` 批，`L` 序列，`d` 模型维）

| 族 | 输入 | 参数 / 权重 | 状态槽 | 输出 | 形状不变量 |
| --- | --- | --- | --- | --- | --- |
| Attention | `x[B,L,d]`；因果 + padding 掩码 | `w_q/w_k/w_v[h·dh,d]`、`w_o[d,h·dh]`；可选 GQA/MLA 低秩投影 | KV `[B,h,L,dh]`（推理增量缓存） | `[B,L,d]` | `h·dh=d`；d 偶维配 RoPE；掩码形状对齐 `[B,L,L]` 或广播 |
| SSM（SISO/MIMO 既有） | `x[B,L,d]` | `dt/A/B/C/D`、卷积核、MIMO 秩投影 | 递归状态 `[B,H,N]` | `[B,L,d]` | 状态通道回写（§28.6 待闭合）；非负 `dt`；MIMO 秩 `R` 对账 |
| DeltaLinear | `x[B,L,d]` | `q/k/v/α/β` 投影 | 矩阵状态 `[B,d_v,d_φ]` | `[B,L,d_v]` | `β∈(0,1)`；`α` 遗忘有界；状态 `d_v×d_φ` 几何前置声明 |
| DualMixer | 共享 `x[B,L,d]`（同步馈入两路） | 共享 `q/k/v` 投影；两路各自状态；融合门参数 | KV 槽 + 矩阵状态槽 | `[B,L,d]` | 两路隐维对齐；共享投影只注册一次；门控输出维 `d` |
| MoE | `x[B,L,d]` | 路由 `w_g[d,N_exp]`；n 个专家 MLP（复用 `GatedMlp`） | 无序列状态；路由统计量（负载） | `[B,L,d]` | top-k ≤ N_exp；专家容量折减对账；路由 softmax/sigmoid 口径固定 |
| SNN（后置） | `x[B,L,C]` | 膜电位阈值/衰减/增益（后端算子内部） | 膜电位 `[B,L,C]` | 二/三值脉冲 + 稀疏累加 | 仅边缘后端槽；替代梯度不进主训练轨 |

### 1.2 dtype 与精度不变量

- 参考轨下钻 F32/F64；其余 dtype 返回 `UnsupportedDtype`（沿用既有 adjoint 范式）。
- 递归 / 矩阵状态 fp32；主权重 fp32；激活 / 梯度可配 bf16（R6 §2.2）。
- 参数 `dtype` 进 `ParamSpec.dtype`，装配期与权重袋实测对账；未指定走参考轨默认。

### 1.3 装配期校验复用既有件

- 参数形状：`check_param_shape`（`assembly.rs:120`）——`dims` 空跳过、`0` 轴任意、其余严格相等。
- 参数 rank：`ParamSpec::validate` 要求 `rank == dims.len()`。
- 层不变量：名非空且同级唯一、IO 弧数 ≥1、`eps>0`、子蓝图递归通过、算子链定义-使用连通
  （`spec.rs` 既有校验）。
- 新族只补本族几何对账（如 `h·dh=d`、top-k 上界、状态槽几何），不重写通用校验链。

---

## 2. R10 — 训练图与反传闭环

### 2.1 既有 tape 机制（回链，不另造）

- `Trace::leaf`：可训练参数登记 `AccumulateGrad` 叶子；冻结参数登记 `NoopGrad` 占位
  （`trace.rs:55-70`）。
- `Trace::forward_op`：选核 → `kernel.forward` → 取 `kernel.adjoint()` → 登记节点，
  `saved = inputs.to_vec()`（`trace.rs:82-101`）。
- `GradGraph::backward`：拓扑逆序 `node.func.apply(&grad_out, &node.saved)`，叶子累积梯度
  （`autodiff.rs:83-131`）。
- 损失根：`Trace::set_root` 登记输出边，根梯度按登记顺序喂入。

### 2.2 逐族梯度流（落地时按此挂 adjoint）

| 族 | 上游梯度回传口径 | 复用既有件 |
| --- | --- | --- |
| Attention | `dO → dW_o`；注意力权重经 softmax 导数 → `dQ/dK/dV`；RoPE 段逆旋转 `R(−θ)`；掩码区梯度置零 | `SoftmaxAdjoint`、`RoPE` 逆旋转、`Matmul/Gemv` |
| SSM | adjoint scan：状态梯度时间反向线性递归；`dc/db/dx/da/dd/ddt` 逐通道；状态轨迹重放 | `Mul/Add/Gate`、既有 scan oracle |
| DeltaLinear | 矩阵状态对 `q/k/v/α/β` 偏导；擦除项 `(I−βkkᵀ)` 耦合跨通道；写入项 `v kᵀ` 定向梯度 | `Mul/Add/Gate` |
| DualMixer | 两路梯度分别回传各自状态；融合门梯度 = 两路输出加权和；共享投影梯度 = 两路梯度累加 | `Gate`、两路 adjoint |
| MoE | 专家输出梯度 = 路由权重·上游梯度；专家权重梯度 = 专家输出·上游梯度累加；路由 logits 经 softmax/sigmoid + top-k 掩码，未选专家置零；bias 不进梯度路径 | `RouteTopK`（待前向）、专家 `GatedMlp` |
| SNN | 替代梯度只在脉冲累加算子内部；不进主反传轨 | 后置后端算子 |

### 2.3 中间量快照缺口（必须随前向同步扩展）

现状 `saved` 仅前向输入视图（`trace.rs:97`）。下列族反传需要**中间量**，落地时扩展 saved 快照
口径，仍走同一 `GradNode.saved` 槽，不新建磁带：

- **Attention**：注意力权重（softmax 前 logits / 后权重）、Q/K/V 投影结果。
- **SSM**：各步状态轨迹 `h_t` 与 decay `a_t`（参考轨可重算，重算口径见 adjoint 方案文档）。
- **DeltaLinear**：各步矩阵状态 `S_t` 或块末状态 + 块内 q/k/v/α/β。
- **DualMixer**：两路各自中间状态与融合门激活。
- **MoE**：top-k 索引、路由权重（softmax 后）、专家选中映射。

> 缺口标注：`GradNode.saved` 当前类型 `Vec<TensorView>`，扩展中间量快照需在录制器侧区分
> 「输入快照 / 中间量快照」槽位；递归状态通道闭合（§28.6）是 SSM/双路状态反传的前置。

---

## 3. R11 — 档案配置实例化

### 3.1 档案双轨（既有）

- `nn.toml`：`[model]` 栈超参段（`stack_spec` 按超参生成整树）+ 可选 `[[layer]]` 手写蓝图段。
- `module.toml`：`[[family]]` 族登记（`kind/enabled/attrs/prefix`），族默认 attrs 装配期回填，
  条目同键优先。

### 3.2 `[model]` 栈超参扩展键（混合骨干）

```toml
[model]
d_model = 8
vocab = 16
layers = 12
mixer_ratio = "1:7"          # 注意力 : SSM/线性（参考 0.08 注意力占比）
block_position = "middle"    # middle / interleaved；禁 first
integration = "sequential"   # sequential | parallel
attention_layers = [4, 9]     # 中段散布的注意力层下标（样例，非首版固化）
```

> 首版可解析键：`d_model/vocab/layers/intermediate/d_state/expand/headdim/ngroups/rank/
> rope_fraction`（既有）；`mixer_ratio/block_position/integration/attention_layers` 为蓝图编排
> 槽位，待混合块容器族落地后接入解析。

### 3.3 `[[layer]]` 蓝图条目样例（字段对齐 `LayerSpec::from_table`）

注意力族（P0，首版落地）：

```toml
[[layer]]
kind = "attention"
name = "attn_4"
inputs = 1
outputs = 1
attrs = { nheads = 2, headdim = 4, rope_fraction = 0.5, causal = true }
params = [
  { name = "w_q", dims = [8, 8], trainable = true },
  { name = "w_k", dims = [8, 8], trainable = true },
  { name = "w_v", dims = [8, 8], trainable = true },
  { name = "w_o", dims = [8, 8], trainable = true },
]
op_chain = [
  { op = "linear", inputs = ["x"], output = "q" },
  { op = "rope", inputs = ["q"], output = "q_r" },
  { op = "softmax", inputs = ["scores"], output = "attn" },
]
```

MoE 族（P1）：

```toml
[[layer]]
kind = "moe"
name = "moe_7"
inputs = 1
outputs = 1
attrs = { experts = 8, top_k = 2, shared_experts = 1, expert_cap = 0.25, bias_load_balance = true }
children = [
  { kind = "gated_mlp", name = "expert_0", inputs = 1, outputs = 1 },
  # expert_1..n-1 同构子层集合
]
```

双路 / delta（P2）：

```toml
[[layer]]
kind = "dual"
name = "dual_3"
attrs = { gate = "vector", share_projection = true, sync = true }
children = [
  { kind = "attention", name = "kv_path", inputs = 1, outputs = 1 },
  { kind = "delta_linear", name = "fast_path", inputs = 1, outputs = 1 },
]
```

### 3.4 族登记（`module.toml`）

```toml
[[family]]
kind = "attention"
enabled = false               # P0 落地后转 true
[family.attrs]
causal = true

[[family]]
kind = "moe"
enabled = false
[family.attrs]
top_k = 2
bias_load_balance = true
```

> 未落地族 `enabled = false`，不进生产装配；工厂经 `LayerRegistry` 按名登记，档案不绑后端设备。
> 不写无消费方解析键：条目引用的 `op` 必须在 `OpKind` 名表内或 `Custom` 开放名。

---

## 4. R12 — 验证矩阵与度量计划

### 4.1 参考轨对拍用例（每族落地必过）

| 族 | 对拍几何（小几何解析值） | 对账项 | 复用件 |
| --- | --- | --- | --- |
| Attention | `B=1,L=4,d=8,h=2,dh=4` | 前向输出数值；q/k/v/o 四梯度；掩码区零梯度 | `read_view/write_view`、`view_f32/read_f32` |
| SSM | `L=4,H=2,N=4` | 状态轨迹；scan 前向；六槽梯度 | 既有 scan oracle、adjoint 对拍范式 |
| DeltaLinear | `L=4,d_v=2,d_φ=2` | 矩阵状态擦写；q/k/v/α/β 梯度 | 矩阵状态主机态对账 |
| DualMixer | 两路各小几何 | 两路输出；融合门梯度；共享投影累加 | 两路 adjoint + `Gate` |
| MoE | `N_exp=4,k=2,B=1,L=3` | 路由选择；专家输出/权重梯度；未选置零 | `RouteTopK` oracle 落地后 |
| SNN | 后置，不进主对拍 | 脉冲发放率；替代梯度峰值有界 | 边缘后端算子 |

### 4.2 后端 benchmark 形状集（release 计时，`#[ignore]`）

- 矩阵乘档位沿用既有实测档：16 / 64 / 256 / 512 / 1024 / 2048 / 4096。
- 序列长度档位：64 / 256 / 1K / 4K / 16K（召回与吞吐分段观测）。
- 报告：prefill 吞吐、decode 每步延迟、KV/状态显存占用；按后端族分列，CPU 参考为基线。

### 4.3 回归基线（`cargo clean` 后六口径重跑，不信增量缓存）

| 目标 | 既有基线 | 门槛 |
| --- | --- | --- |
| lib default | 1098 passed / 0 failed / 7 ignored | 0 failed |
| lib `remote-tls,remote-hole` | 1098 / 0 / 7 | 0 failed |
| bin `llm` | 81 / 0 | 0 failed |
| testkit | 164 / 0 / 17 | 0 failed |
| agent | 18 / 0 | 0 failed |
| xtask | 40 / 0 | 0 failed |
| clippy | 0 error（既有 1 条 locale `explicit_auto_deref` warning 非反传轨引入） | 0 error |
| fmt | clean | `--check` 过 |

### 4.4 度量门槛与留空项

- **数值正确性**：参考轨 f32 容差内一致；adjoint 解析梯度直断言（不做有限差分）。
- **召回 / 吞吐 / 显存**：属规模实验结论，落地后由 benchmark 与召回任务（passkey、复制、
  长上下文）填数；设计层不预设数值满分。
- **回归保护**：新族对拍用例进 testkit；未覆盖后端回退 native 参考；unimplemented 族选核必须
  返回 err（`reference.rs:4244-4250`）。

---

## 5. R9–R12 收敛视图

- **契约层**：六族几何 / dtype / 不变量明确，装配期校验复用既有链。
- **反传层**：逐族梯度流对账；中间量快照缺口定位到 `GradNode.saved`；不另造 tape。
- **配置层**：TOML 双轨实例样例就位；未落地族 `enabled=false`，无消费方键不进装配。
- **验证层**：对拍用例、形状集、回归基线、门槛齐备；数值结论落地后度量。

### 落地顺序（不变）

P0 注意力层族（oracle + 四梯度 adjoint + 档案条目）→ P1 MoE + 层间编排 + 统一状态 →
P2 delta 线性 + 层内双路；SNN / EP / 融合内核 / Flash 融合后置。每切口先 CPU 参考轨对拍，
再接 GPU 桥。

---

## 6. 诚实边界

- 本轮所有族几何与梯度流为**落地契约**，仓内注意力 / MoE / 线性 / 双路 / SNN 源码未体现；
  `enabled=false` 条目不产生生产调用。
- 中间量快照扩展、递归状态通道闭合（§28.6）是反传闭环前置，未闭合前不挂对应伪反向。
- 召回 / 吞吐 / 规模泛化不在设计层打分；benchmark 与召回任务结果以后续实测为准。
