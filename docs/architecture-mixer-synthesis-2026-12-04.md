# 六类序列建模架构对标与超越性混合架构设计（2026-12-04）

> 适用范围：`src/nn` 层族、`src/prof` 算子契约、`src/reference.rs` 参考 oracle、七后端适配。
> 目标：对纯注意力、层间混合+MoE、层内混合、纯 SSM、纯线性注意力、脉冲 SNN 六类范式做
> 深度对标，吸收各自优点、规避已被实证的短板，在本仓既有契约（`Layer`/`Module`/`LayerSpec`/
> `KernelRegistry`/adjoint 反传轨）之上给出可配置、可替换、泛型抽象优先的超越性混流骨架。
>
> 事实口径：本仓现状结论回链源码锚点；未落地能力一律标注「源码未体现」，不把提案写成既有事实。
> 对标证据来自公开论文 / 综述，链接见 §7。

---

## 0. 结论先行（TL;DR）

1. **六类范式没有单一全胜解**。softmax 注意力赢在精确成对检索与归纳头 / 上下文学习，输在
   二次方复杂度与 KV 缓存；SSM / 线性注意力赢在线性复杂度与恒定状态，输在固定状态召回、记忆
   碰撞与状态追踪表达力；MoE 赢在总容量不提激活算力；SNN 赢在事件驱动稀疏能效，输在大规模
   可训练性与非线性逼近。正确目标不是再选一类，而是一套**可配置混流骨架**：单类 mixer 作可
   替换插件，层间编排与层内双路按蓝图组合。
2. **本仓地基已复用到位**：参数树走 `prof::Module`，算子族走 `prof::operator`，层蓝图走
   `LayerSpec`/`NnArchive`，装配走 `LayerRegistry` 工厂派发，反传走 adjoint 磁带。缺口集中在
   「注意力层族未成型、MoE 专家集合缺失、线性 / delta 混流器缺失、层内双路混合缺失、SNN 仅可
   预留为边缘后端算子」。
3. **落地优先级**：
   - **P0**：注意力层族落地（Q/K/V/O 投影 + RoPE + 因果掩码），先支持 MHA，抽象槽位预留 GQA/MLA
     低秩压缩；补齐参考 oracle 与 adjoint。
   - **P1**：MoE 专家集合层（路由 + 多专家 MLP + 无辅助损失负载均衡）；层间混合蓝图编排
     （attn / ssm / linear / moe 配比配置化）；统一记忆状态抽象（KV / 递归 / 矩阵状态同一槽位）。
   - **P2**：线性 / delta 规则混流器（Gated DeltaNet 式门控 + 可控遗忘 + 层次递归）；层内双路
     混合（共享投影 + 同步双路 + 门控融合）。
   - **SNN 定位**：仅作为边缘后端可选算子（二值 / 三值稀疏累加神经元 + 替代梯度），不进主训练轨、
     不承诺大规模等价物能力。

---

## 1. 六类范式逐一对标

### 1.1 纯全注意力 Transformer

**代表**：GPT / LLaMA / PaLM / Mistral 系；注意力压缩演进 MHA → MQA → GQA → MLA。

**机制与复杂度**：Q/K/V 投影后逐对点积，softmax 归一化加权 V；训练 O(L²·d)，解码每步对全部
历史做 GEMV，KV 缓存 O(L·n_h·d_h) 增长。

**优点（吸收点）**

- **精确成对检索**：每个 token 可显式检索整个上文，归纳头（induction head）与上下文学习成熟，
  检索密集任务上显著强于固定状态模型。
- **并行训练**：注意力矩阵可沿序列维并行，GPU 算力利用率高。
- **可解释性**：注意力头 / 神经元表征显式，便于审计与干预。
- **压缩手段成熟**：MLA 把 K/V 联合低秩压到潜在向量 `c^KV`，只缓存 `c^KV` 与解耦 RoPE 键 `k^R`，
  缓存约等于 2.25 组 GQA，而评测不弱于甚至强于 MHA；GQA 在质量与缓存间可调；FlashAttention 融合
  tiling + 重算压低访存。

**已实证短板（规避点）**

- **二次方成本 + KV 膨胀**：长上下文下 KV 缓存成为内存带宽瓶颈，解码从 GEMM 退化为低算效 GEMV。
- **MQA 牺牲表达力**：单组 K/V 削弱头专精，规模上去后困惑度变差；GQA 仍是全维 K/V，没有真正压缩。
- **滑窗 / 稀疏是折损换效率**：窗口外信息被丢弃，长程推理受损。

**本仓映射**

- 算子 `OpKind::Attention` / `OpKind::RoPE` 已登记（`src/prof/operator.rs:370-371`），但参考轨
  列入 `unimplemented`（`src/reference.rs:4235` 附近），**无 oracle 实现、无 native fallback**；
  层族清单（`src/nn/kind.rs`）无 `Attention` 层。RoPE 有参考实现但 adjoint 未挂（见台账反传轨）。

### 1.2 层间混合（注意力 + SSM / 线性注意力）+ MoE

**代表**：Jamba（Transformer-Mamba-MoE）、Zamba（Mamba 骨干 + 共享注意力）、Samba（选择性
SSM + 滑窗注意力）、Hymba（MoE 更密集）。

**机制与复杂度**：按块堆叠，每块内注意力层与 SSM 层按比例 `a:m` 交替；部分 MLP 槽位替换为
MoE（n 专家 top-k）。注意力段保留二次成本，SSM 段线性；总复杂度亚二次。

**优点（吸收点）**

- **优点互补**：注意力补召回 / ICL，SSM 段压 KV 与吞吐；Jamba 在 256K 上下文 KV 缓存较纯
  Transformer 降约 8–10×，吞吐约 3× 于同激活参 Mixtral。
- **配比可调**：`a:m`、MoE 间隔 `e`、专家数 `n`、top-k 均为可扫的设计自由度，可按内存 / 吞吐 /
  质量目标选工作点。Jamba 实测 1:7（1 注意力 : 7 Mamba）为优区间；线性注意力混合综述建议每
  3–6 个线性层配 1 个 softmax 注意力。
- **MoE 扩容量不提激活算力**：总参数可大，每 token 只激活 top-k 专家；配合无辅助损失负载均衡
  （DeepSeekMoE 路线）稳定训练。

**已实证短板（规避点）**

- **双内核调度复杂**：FA 与 SSD 两类内核，<128K 段延迟被众多 Mamba-2 层主导，>128K 段注意力
  二次方接管；需要统一的流水 / 编排口径，避免两套缓存 / 两套状态各写一套。
- **MoE 偏斜**：路由易塌缩到少数专家，需负载均衡；辅助损失本身会干扰主目标。
- **混合比例是经验先验**，缺理论保证；召回密度（而非困惑度）才决定最优线性:全注意力配比。

**本仓映射**

- 有 `Sequential` / `Residual` 容器可堆叠任意子层，但**无显式混合块蓝图**（attn/ssm/moe 槽位
  与配比配置）；`RouteTopK` 算子已登记但同样在 `unimplemented` 清单；**无专家集合层**。

### 1.3 层内混合（单层内并行两路）

**代表**：HQLT（层内滑窗注意力 + DeltaNet，同步双路共享 Q/K/V）、BASED、Infini-attention。

**机制**：同一层内两路并行——一路 KV 记忆（softmax / 滑窗注意力）做精确检索，一路快速权重记忆
（线性注意力 / delta 规则）做外积关联存储；两路共享投影，输出经上下文相关门控融合。

**优点（吸收点）**

- **两类记忆同层分工**：KV 记忆管精确检索，快速权重管高表达力（delta 规则 GH 转移可带出
  TC⁰ 之外的表达力）；共享 Q/K/V 投影省参数。
- **时序同步是关键**：证据显示 Q/K/V 必须**同时**馈入两路（synchronous），延迟流 / 延迟块变体
  会丢失快速权重的表达力优势；融合用上下文相关标量 / 向量门控，简单求和不够。

**已实证短板（规避点）**

- 双路状态与门控融合设计复杂；两路记忆空间必须对齐，跨层路由残差会出现 basis mismatch。

**本仓映射**：**无层内双路混合层**；`MimoMixer` 是秩维（rank）多路，非同层两类 mixer 并行，
语义不同，不可混用。

### 1.4 纯 SSM（Mamba 系）

**代表**：S4 / S5 → Mamba（S6 选择性扫描）→ Mamba-2（SSD 状态空间对偶）→ Mamba-3（MIMO
矩阵状态 + 复数参数化 + B/C 归一化）。

**机制与复杂度**：递归状态 `h_t = A_t h_{t-1} + B_t x_t`，输出 `C_t h_t`；选择性参数
`Δ/B/C` 输入相关；并行扫描 / SSD 把递归拆成可并行 tile。训练 O(L)，解码恒定状态 O(1)、无 KV。

**优点（吸收点）**

- **线性复杂度 + 恒定记忆**：长上下文无 KV 膨胀，解码吞吐高（报告 4–5× 于同规模 Transformer），
  批大小可更大；硬件感知并行扫描压访存。
- **选择性记忆**：输入相关门控过滤无关信息、保留相关信息；MIMO 用矩阵-矩阵更新提升解码算术强度。

**已实证短板（规避点，本仓必须直面）**

- **固定状态召回受限**：状态容量有限，序列超长后出现记忆碰撞；Mamba-2 在 16K 以上 passkey
  检索趋零，根因是**不会遗忘**无关历史而非记不住；检索精度随信息密度 / 分散度下降。
- **状态追踪表达力同 TC⁰**：线性 / Mamba 式 SSM 与 Transformer 同属 TC⁰，固定层数下学不会排列
  组合等 NC¹ 难状态追踪任务（位串奇偶、棋谱、代码、实体跟踪）；「递归形态 ≠ 真有状态」。
- **ICL / 复制弱**：8B 规模纯 Mamba / Mamba-2 五-shot MMLU 较 Transformer 低约 15 分，缺口集中
  在复制与上下文学习。
- **选择性机制副作用**：输入相关选择过于激进，易过快丢弃长期信息；长序列训练稳定性差；SSD
  内存绑定、算力利用率低（报告约 26.9%），逐元素操作多、数据复用差。
- **MIMO 代价**：固定状态下解码 FLOPs 最高 +4×，wall-clock 延迟才持平。

**本仓映射**：SISO `MambaMixer/MambaBlock/MambaLayer` 与 MIMO `MimoMixer/MimoBlock` 层族在册；
`SsmScan`/`MimoScan`/`MimoRankProj`/`MimoGate` 算子有参考轨道；**递归状态通道未接**（台账
§28.6），序列状态返回未接。属六类中本仓落地最深的一类。

### 1.5 纯线性注意力

**三代演进**：
1. RNN 式向量隐状态；
2. 外积矩阵状态（GLA / RetNet / RWKV-6 / HGRN-2 / Mamba-2）：`S_t = α_t S_{t-1} + v_t k_tᵀ`；
3. delta 规则可控遗忘（DeltaNet / Gated DeltaNet / Kimi Delta Attention）：
   `S_t = α_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`，先擦除与当前键对齐的旧关联再写入。

**机制与复杂度**：特征映射 φ 代替 softmax，状态为矩阵 `W ∈ R^{d_v×d_φ}`，读 `y = W φ(q)`；
O(L) 时间与内存，恒定矩阵状态。

**优点（吸收点）**

- **线性 + 恒定状态**：同 SSM 的长上下文效率；chunkwise WY 表示支持并行训练。
- **delta 规则表达力**：GH 转移（含负特征值）的累积积可表示任意范数 <1 矩阵，表达力超出
  TC⁰，严格强于对角转移 SSM；每步 rank-1 校正注入二次特征交互。
- **门控 + 层次递归 + 可控遗忘三要素齐备时**，可逼近 Transformer 召回。

**已实证短板（规避点）**

- **固定矩阵状态召回弱**：可存正交键值对数受维度限制，超长必碰撞；早期核近似线性注意力语言
  建模明显差。
- **缺任一门控 / 层次 / 遗忘要素，检索显著退化**；纯线性栈迭代时长缩放最好，但召回仍需少量
  softmax 注意力补。

**本仓映射**：**无线性注意力 / delta 规则算子与层族**；`Mul`/`Add`/`Gate` 等基础件可复用。

### 1.6 脉冲 SNN（类脑）

**代表**：LIF / Izhikevich / HH 神经元；SpikeGPT（RWKV + SNN 时间维）、SpikeLLM（显著通道多
bit、非显著单步脉冲）、SpikingMamba（Mamba 蒸馏 + TI-LIF 三值整数神经元）、A2OS²A（纯加性
脉冲自注意力）、LAS（离群感知双阈值 + 分层门控神经元）。

**机制**：膜电位积分泄漏，过阈值发放离散尖峰；信息由发放率 / 首峰时延 / 群体编码承载；事件
驱动，仅事件发生时计算。

**优点（吸收点）**

- **时间 / 通道双稀疏**：尖峰率可低至约 20%，>80% 稀疏；二值 / 三值激活把 dense GEMM 换稀疏
  累加，降计算与 I/O 带宽，边缘 / 神经形态硬件能效优势显著（报告注意力段能耗降 64.71–85.28%）。
- **时间维编码**：天然适配序列时间维，可与递归 / SSM 时间步对齐。

**已实证短板（规避点）**

- **不可导**：离散尖峰无法直接反传；SpikeProp / 替代梯度在大规模复杂任务上仍受限，训练低效。
- **规模天花板**：转换型 SNN 在 >300M 参数后性能跌破可接受阈值；恢复精度常需全量预训练或多
  时间步（步长多则延迟高）。
- **非线性逼近难**：Softmax / GELU / LayerNorm 需分层子神经元逼近；激活离群值压到窄区间会
  信息损失；抗对抗攻击弱。
- **现状**：多为蒸馏 / 转换的中小模型，**无成熟大规模 LLM 等价物**。

**本仓映射**：**无 SNN 神经元算子 / 层族**；量化族 `Quantize/Dequantize` 在册但未实现；七后端
适配轨可预留脉冲累加后端槽位。

---

## 2. 本仓现状映射与缺口表

| 能力域 | 本仓现状（源码锚点） | 缺口 | 对标借鉴 |
| --- | --- | --- | --- |
| 注意力 | `OpKind::Attention`/`RoPE` 在册；参考轨 `unimplemented`；无注意力层族 | Q/K/V/O 投影、因果掩码、GQA/MLA 压缩槽位、oracle、adjoint | MHA/GQA/MLA、FlashAttention 融合 |
| SSM | SISO/MIMO 层族在册；`SsmScan/MimoScan/MimoRankProj/MimoGate` 有 oracle；递归状态通道未接 | 状态通道回写、可控遗忘、块选择 / 通道偏置稳训练 | Mamba-2 SSD、Mamba-3 MIMO、B₂S₆ |
| 线性注意力 | 无；基础 `Mul/Add/Gate` 可复用 | 矩阵状态、delta 擦写、门控、chunkwise 并行 | Gated DeltaNet、Kimi Delta |
| 层间混合 | `Sequential/Residual` 可堆叠；无混合块蓝图 | attn/ssm/linear/moe 配比编排、统一状态缓存 | Jamba 1:7、混合综述 3–6:1 |
| 层内双路 | 无（MIMO 是秩维多路，非同层双 mixer） | 共享投影、同步双路、门控融合 | HQLT 同步双路 |
| MoE | `RouteTopK` 在册未实现；无专家集合 | 专家 MLP 集合、top-k 路由、负载均衡、偏置损失口径 | DeepSeekMoE 无辅助损失均衡 |
| 记忆状态 | 递归状态未接；无 KV 缓存抽象 | KV / 递归 / 矩阵状态统一槽位与回写口径 | 混合缓存（注意力 KV + SSM 状态） |
| SNN | 无；`Quantize/Dequantize` 未实现 | 边缘后端脉冲累加算子预留 | TI-LIF、离群感知双阈值神经元 |
| 反传 | adjoint 轨 20 族已挂；Attention/RouteTopK/线性/SNN 未挂 | 新 mixer 随前向同步补 adjoint 对偶对拍 | 既有 mul/gemv/split 范式 |

---

## 3. 超越性目标架构

### 3.1 设计立场（沿用 `nn-design.md`，不另造轮子）

- **不另造参数树 / 算子契约**：参数注册、state dict、按名回填沿用 `prof::Module`；算子族与签名
  沿用 `prof::operator`；nn 只做「层 / 混流器」这一层抽象。
- **配置与实现分离**：混流器类型、配比、专家数、top-k、状态维度、压缩比进档案 attrs / 子蓝图；
  内核按名登记进 `KernelRegistry`，档案不绑实现。
- **开闭原则**：新增一种 mixer = 新增一个工厂实现 + 一条档案条目；核心 trait / 注册表 / 解析器
  不写按具体类型的 `match`。
- **静态 / 动态分工**：装配边界 `dyn Layer` 擦除；后端 / 精度单态计算留泛型轨，不进 vtable。
- **样板只写一次**：参数 / 子模块遍历、state dict 递归、校验由通用机制派生，叶子只声明字段、
  超参与前向本体。

### 3.2 统一序列混流器契约 `Mixer`

把六类序列建模归约为同一抽象：**输入 token 流 → 输出 token 流 + 记忆状态**。契约作为 `Layer`
内的序列混流器子端口，不替代 `Layer` 的参数树 / 装配职责。

```text
trait Mixer: Module + Send + Sync + 'static {
    fn mixer_kind(&self) -> MixerKind;          // attention / ssm / delta_linear / dual / moe
    fn state_slots(&self) -> &[StateSlot];      // KV / 递归 / 矩阵状态几何声明
    fn forward_tracked(                         // 可微前向，挂 adjoint 磁带
        &self, ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView, state: &mut MixerState,
    ) -> Result<TensorView>;
}
```

要点：

- **`MixerKind` 与 `LayerKind` 同构开放枚举**（封闭稳定变体 + `Custom(Box<str>)`），名表双向
  同源；新族只加一行枚举 + 一条名表。
- **状态槽位几何前置声明**：KV 缓存头数 / 头维、递归状态 `[N,H,S]`、矩阵状态 `[d_v,d_φ]` 都进
  `StateSlot`，由统一状态容器分配 / 回写，避免每类 mixer 自造缓存结构（规避 §1.2 双内核双缓存
  问题）。
- **前向双轨**：推理轨 `forward_one`，可微轨 `forward_tracked` 登记叶子与算子节点；与既有
  `Layer::forward_one` / `forward_one_tracked` 语义一致。

### 3.3 层间编排蓝图（混合块配置化）

- 蓝图条目声明一个混合块内的层序列与配比：每层引用一个 mixer 族 + 子蓝图；`a:m` 比例、MoE
  间隔、专家数、top-k、注意力位置（均布 / 首尾稠密）都是 attrs，不改核心代码。
- 复用既有 `assemble` / `assemble_archive` / `stack_spec` 装配链与族默认合并
  （`src/nn/assembly.rs:24-66`）；新增「混合块」容器族，子层递归遍历由 `container_store!` 宏
  回收委托样板。
- **工作点先验（可调，不硬编码）**：注意力 : SSM/线性 区间参考 1:3 ~ 1:7；每 3–6 线性层配 1
  softmax 注意力；召回密集任务上调注意力比例。

### 3.4 层内双路混合（同步双路 + 门控融合）

- 一个 `DualMixer` 持两路子 mixer（KV 检索路 + 快速权重路），**共享 Q/K/V 投影**；两路输入在
  同一时刻同步馈入（规避 HQLT 延迟流变体丢表达力的教训）。
- 输出融合为上下文相关门控（标量 / 向量门，复用既有 `Gate` 算子族），不用简单求和。
- 两路状态分别进各自 `StateSlot`；门控参数进参数树。

### 3.5 MoE 专家集合

- `MoELayer` 持路由（`RouteTopK` 算子落地）+ n 个专家 MLP（复用 `GatedMlp` 子层）+ 输出合并。
- 每 token 选 top-k；专家为子层集合，参数递归遍历走 blanket `Module`。
- **负载均衡走无辅助损失路线**（DeepSeekMoE 式：偏置 / 统计量进路由，不向主损失加均衡项）；
  专家偏置、细粒度分片作为后续可选项，不在首版臆造。
- 路由 logits 可暴露给训练侧统计，但不强制接辅助损失。

### 3.6 统一记忆状态抽象

- `MixerState` 枚举槽：`Kv { heads, head_dim, cache }`、`Recurrent { dims, state }`、
  `Matrix { dv, dphi, memory }`；混合模型一次前向只维护一个状态容器，注意力段写 KV 槽、SSM /
  线性段写递归 / 矩阵槽。
- 状态的分配、复制、回写、跨后端搬运由状态容器统一收口；参考轨 oracle 先在 CPU 主机态对账，
  后端适配轨后续接。

### 3.7 SNN 边缘后端定位

- 仅预留脉冲累加算子槽位（二值 / 三值输入的稀疏累加），替代梯度只在该算子内部；不把 SNN 层族
  放进主预训练 / 反传轨。
- 离群感知双阈值、分层门控神经元作为后端算子的可选形态，待边缘后端落地再评估；当前不编
  伪实现、不承诺大规模 SNN-LLM 能力。

---

## 4. 切口落地优先级

### P0 — 注意力层族 + 压缩槽位

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| 注意力层（Q/K/V/O + RoPE + 因果掩码） | `Linear` 投影、`RoPE` 算子、`Softmax`、`Residual`、`RmsNorm` | `Attention` 层族、参考 oracle、GQA/MLA 低秩压缩 attrs 槽位、adjoint 对偶对拍 | 首版不臆造 FlashAttention 融合内核；不编无对照的 MLA 实现 |
| 注意力参考轨对账 | `read_view/write_view`、`view_f32/read_f32` 测试件 | oracle 前向 + 反向（q/k/v/o 四梯度） | 不挂未验证的近似掩码 |

### P1 — MoE + 层间编排 + 统一状态

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| MoE 专家集合 | `RouteTopK` 算子槽、`GatedMlp` 子层、`Sequential` | 专家集合层、top-k 路由落地、无辅助损失均衡统计 | 不臆造辅助损失项；不首版做细粒度专家分片 |
| 混合块蓝图 | `LayerSpec`/`NnArchive`/`stack_spec`、`container_store!` | 混合块容器族、配比 attrs、装配对账 | 核心不写按 mixer 类型的 `match` |
| 统一状态容器 | 既有张量视图 / 参数树 | `StateSlot`/`MixerState` 枚举与回写口径 | 不让每类 mixer 自造缓存结构 |

### P2 — 线性 delta 混流器 + 层内双路

| 切口 | 复用件 | 新增件 | 禁忌 |
| --- | --- | --- | --- |
| Gated DeltaNet 混流器 | `Mul/Add/Gate`、矩阵状态槽 | delta 擦写规则、门控 α/β、chunkwise 并行参考轨 | 不先做无门控 / 无遗忘的朴素线性注意力 |
| 层内双路混合 | 两路子 mixer、`Gate` 融合门 | `DualMixer`、共享投影、同步馈入口径 | 不用延迟流接线；不用无门控求和 |

### 后置 — SNN 边缘后端

- 仅在七后端适配轨预留脉冲累加算子名与 dtype 槽；待边缘 / 神经形态后端落地再评估神经元模型。

---

## 5. 多维评分自检（10 分制，附依据）

| 维度 | 分 | 依据 |
| --- | ---: | --- |
| 功能覆盖 | 9 | 六类范式均落到统一 Mixer 契约的可选族；注意力 / MoE / 线性 / 双路 / SNN 各有明确位置与优先级；未落地项标注缺口而非谎称完成。 |
| 优点吸收 | 9 | 注意力精确检索、SSM/线性线性复杂度与恒定状态、MoE 容量扩容、双路记忆分工、SNN 稀疏能效均有对应吸收点；压缩与门控等成熟手段入槽位。 |
| 短板规避 | 9 | 逐条对标实证短板（召回碰撞、TC⁰ 表达力、ICL 弱、双缓存调度、MoE 偏斜、SNN 不可导 / 规模天花板）给出架构层规避口径；不回避 SSM 状态追踪局限。 |
| 复用 / 减码 | 9 | 复用 `Module`/`Layer`/`LayerSpec`/`KernelRegistry`/adjoint 轨与既有基础算子；混流器新族走工厂 + 档案，委托样板由既有宏回收；不新增第二套参数树或解析逻辑。 |
| 抽象 / 泛型 | 8 | `MixerKind` 开放枚举 + `Mixer` 子契约 + 状态槽前置声明；装配边界擦除、计算留泛型轨；未引入无消费方的泛型参数。 |
| 配置化 | 9 | 配比、专家数、top-k、状态维度、压缩比、双路门控均进档案 attrs；核心代码无按类型分支。 |
| 可演进 | 9 | 新 mixer = 新工厂 + 新档案条目；MLA/GQA、delta 变体、SNN 后端留槽位不阻塞首版；反传轨随新算子同步补 adjoint。 |
| 风险克制 | 9 | 明确区分已落地 / 缺口 / 提案；P0 先做有对照的注意力 oracle，伪实现、无消费方薄壳、未定型命名拼接列入禁忌。 |

---

## 6. 诚实边界与残余触发条件

- **现状未实现**：注意力 oracle、RouteTopK 路由、MoE 专家集合、线性 / delta 混流器、层内双路、
  SNN 神经元在本仓源码中均未体现；本文 §3–§4 为目标设计，落地顺序以 P0→P2 切口为准，每切口
  需先补参考轨对偶对拍再进装配。
- **SSM 状态通道未接**：MIMO/SISO 递归状态回写仍是既有遗留（台账 §28.6）；统一状态容器
  （§3.6）落地时需先闭合该通道，否则混合块无法携带 SSM 状态。
- **表达力边界不夸大**：delta 规则 GH 转移的超 TC⁰ 表达力是理论结论，本仓首版只落地可对账的
  矩阵状态擦写规则，不在缺规模实验时声称超越 Transformer 召回。
- **触发条件**：第二类注意力压缩后端需求出现时再落地 MLA 低秩压缩；边缘 / 神经形态后端落地时
  再启 SNN 算子；第二套序列蓝图样例出现后再固化混合块默认配比。

---

## 7. 参考资料

- Jamba: A Hybrid Transformer-Mamba Language Model — https://arxiv.org/pdf/2403.19887
- Jamba-1.5: Hybrid Transformer-Mamba Models at Scale — https://arxiv.org/pdf/2408.12570
- From S4 to Mamba: A Comprehensive Survey on Structured State Space Models — https://arxiv.org/pdf/2503.18970
- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model — https://arxiv.org/pdf/2405.04434v1
- DeepSeek-V3 Technical Report — https://arxiv.org/pdf/2412.19437
- Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware — https://arxiv.org/html/2505.09343v1
- A Systematic Analysis of Hybrid Linear Attention — https://arxiv.org/html/2507.06457
- Gated Delta Networks: Improving Mamba2 with Delta Rule — https://arxiv.org/html/2412.06464v3
- Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing — https://arxiv.org/html/2607.07953
- The Illusion of State in State-Space Models — https://web3.arxiv.org/pdf/2404.08819
- Mamba-3: Improved Sequence Modeling using State Space Principles (OpenReview) — https://openreview.net/forum?id=HwCvaJOiCj
- Block-Biased Mamba for Long-Range Sequence Processing (B₂S₆) — https://papers.nips.cc/paper_files/paper/2025/file/ae795b0f26b9967f2239199b1243dd53-Paper-Conference.pdf
- HLX: A Unified Pipelined Architecture for Hybrid Transformer-Mamba LLMs — https://dl.acm.org/doi/full/10.1145/3725843.3756115
- SpikingMamba: Towards Energy-Efficient LLMs via Knowledge Distillation from Mamba — https://arxiv.org/html/2510.04595v1
- Large Language Models Inference Engines based on SNNs (NeuTransformer) — https://arxiv.org/html/2510.00133
- LAS: Loss-less ANN-SNN Conversion for Fully Spike-Driven LLMs — https://arxiv.org/pdf/2505.09659v1.pdf
- A Unified Review of Advanced Paradigms in Spiking Neural Networks — https://pdfs.semanticscholar.org/e85f/4fec566f8a45044e77bd1950c244debb01c4.pdf
