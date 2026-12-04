# 量化精度深度闭环审计（2026-12-04）

- 仓根：`/Users/fei/Documents/llm`（MBP，default 零后端）
- 归档起点：`e7f1d73`；巡检时 HEAD `12c3ec6`（期间 30 个并发提交，未删除任何测试名 / 公开项 / 函数名，见第 11 节）。量化闭环文件已限定路径提交；`driver.rs` 的并发在途重构未入提交。锚点以磁盘为准，`python3 docs/audit/quant/drift_scan.py` 可复核。
- 目标：codec 编解码回环与参考档量化乘加对拍 oracle 逐级闭合；本轮补齐仅剩 decode-only 的 Q4_K / Q6_K 块内打包编码，使 12 个 codec 族全部具备打包回环并纳入参考档 GEMM 对拍矩阵。

## 1. 回归基线

| 套件 | 结果 | 备注 |
| --- | --- | --- |
| `cargo test --lib` | 1147 passed / 0 failed / 7 ignored | codec 回环 +4 纳入两族；精度底线 +1 |
| `cargo test -p testkit` | 173 passed / 0 failed / 22 ignored | 跨后端矩阵量化行复原 +1，全绿 |
| 编译警告 | lib / testkit 均 0 warning | 未引入 `unsafe` |

## 2. 已闭合项（逐文件锚点，行号以磁盘为准）

### 2.1 codec 注册表 — `src/dtype/codec.rs`

12 个量化族全部注册 `quantize_block` 槽位（无 decode-only 族）：

`Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K`。

注册表 `CODECS` 见 1230–1264；块元数据测试 `codec_block_metadata_registered` @1288。

### 2.2 本轮 Q4_K / Q6_K 打包闭环

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `qu_q4_k` | 1075 | Q4_K 打包：8 组×32 联合尺度/零点搜索，12B 6-bit 尺度零点 + 128B nibble 写回；复用 `make_qkx2_quants` @564（nmax=15, rmin=-0.5, rdelta=0.1, nstep=15, use_mad=false） |
| `make_q6_quants` | 1107 | Q6_K 对称 6-bit 码域 [-32,31]；ggml `make_qx_quants` 同构加权 LS 尺度搜索（见第 8 节） |
| `qu_q6_k` | 1130 | Q6_K 打包：16 组×16 量化 → 超块尺度 d（f16[208]）+ 16 i8 组尺度（[192,208)）→ 码位偏移 +32 → ql/qh 位平面写回 |
| 注册槽位 | 1240 / 1241 | `de_q4_k`+`Some(qu_q4_k)`；`de_q6_k`+`Some(qu_q6_k)` |

块布局：

- Q4_K：144B/256；`d`/`dmin` f16 [0,4)；12B 6-bit 尺度零点 [4,16)；128B nibble [16,144)。
- Q6_K：210B/256；`ql` [0,128) 低 4 位；`qh` [128,192) 高 2 位；`scales` [192,208) 16 i8；`d` f16 [208,210)。

**既有解码缺陷修复（非打包引入）**：`de_q6_k` @763 中 q1/q2 低位原直接取整字节、漏 `& 0xF` 屏蔽，高 nibble 串入码域；既有全零块手填夹具未暴露。补两处掩码 @776–778 后前四元素精确还原，codec 27 用例全绿。

回环测试清单（三处方族数组均已纳入两族）：

- `kquant_roundtrip_zero_block` @1518（全零块回零 <1e-6）
- `kquant_roundtrip_reconstructs_pattern` @1529（`((i%17)-8)*0.25` 模式重建）
- `quantize_dequant_batch_roundtrip_packable_families` @1616（两块 512 值批量打包→解码闭环）

### 2.3 参考档量化对拍 — `src/reference.rs`

当前工作树参考档量化内核**仅 `RefQuantMatmul`**；`RefQuantGemv` / `ref-qgemv` 已不在工作树（gemv 侧仅 f32 `ref-gemv` 兜底）。

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `RefQuantMatmul` | 3005 | 槽序 `[activation f32 M×K, weight quant K×N]`；激活非 f32 / 权重无 codec 注册显式拒绝 |
| 权重解包 | 3036 | `codec::dequant` 整块物化解包为 f32，再走主机 `matmul` |
| `read_view` | 943 | 行主序连续快速路径 + 通用坐标路径；按存储 dtype 解码窄化 |
| 工厂登记 | 4888 | `("ref-qmatmul", RefQuantMatmul)` |

对拍用例：

- `reference_quant_matmul_numeric` @5459：逐元素绝对误差 <0.25 @5477。
- `reference_quant_matmul_packable_families_roundtrip` @5481：12 族打包权重解码回环值与 f32 参考 matmul 逐元素差 <1.0 @5515。
- `reference_quant_matmul_rejects_non_quant_weight` @5520。

### 2.4 容差口径 — `src/profile.rs`

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `ToleranceSpec` | 315 | `atol` / `rtol`；`resolve` 档案显式条目优先，未声明回退 `for_dtype` |
| `for_dtype` | 334 | codec 注册族统一回退档 `atol=1e-2, rtol=1e-3`（356–359）；整数/布尔逐位精确 |

> 早期紧(0.25)/中(0.5)/松(1.0)三档分档在当前磁盘已被并发回流统一为 codec 基线档；测试侧仍按用例局部收紧（numeric 0.25、packable 1.0）。

### 2.5 档案登记

- `.cargo/device/registry.toml:36`：`ref-qmatmul` dtypes 12 族（含 `q4_k`, `q6_k`）。
- `.cargo/device/operators.toml:47`：`matmul` 精度集合 12 族。
- `src/device/registry.rs`：`ref-qmatmul` dtypes 断言 vec @1840–1852；档案计数断言 @1825–1835：**kernels 40 / native 33 / native fallback 30 / native exact 3**。

### 2.6 跨后端矩阵量化权重行 — `testkit/src/cross.rs`

并发重构一度移除量化行（矩阵退化为 f32-only）；第 10 节按现行 `verify::dual_run` 结构复原。

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `ShapeCase` | 116 | 矩阵行 M×K×N + `weight: Option<DType>`（`None` f32 / `Some(族)` 量化） |
| `load_cases` | 125 | 装载 `[cross.shapes]` 与 `[cross.quant]`（`dtypes` 列表按族展开）；K 非块长整数倍显式报错 |
| `row_inputs` | 183 | sin 激活 `[M,K]` + cos 权重 `[K,N]`（f32 或 codec 打包） |
| `check_stack` | 207 | 选核键取权重槽精度；容差 `ToleranceSpec::for_dtype(族)` 注入 `dual_run`；厂商桥缺失记 `Skipped` |
| `CrossRow` | 45 | 行记录附 `weight` 族标签，`summary` 输出 `[shape 族]` |
| `quant_weight_on` | `unit.rs:53` | f32 权重经 `codec::quantize` 打包 → `Storage::from_host` 量化视图 |
| `cross_quant_rows_cover_families_on_reference` | 391 | 12 族逐族进矩阵且基线 Matched；硬断言量化键命中 `reference_quant_matmul` |

`verify.toml [[cross.quant]]` @51：legacy 六族（k=32）+ K 六族（k=256）两条 `dtypes` 列表，覆盖全部 12 个可打包族。

## 3. 逐族对拍覆盖

12 个可打包族均经参考档解码融合乘加对拍 oracle：

`Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K`。

codec 打包→解码回环 + 参考档 GEMM 权重解码对拍两条链路均闭合；无残留 decode-only 族。

## 4. 残余风险与 P2 清单

| 优先级 | 项 | 现状 | 前置依赖 |
| --- | --- | --- | --- |
| P2 | 真机 mmq/mmvq 融合内核 | 工作树 `driver.rs` 当前无 mmq/mmvq 槽位契约段；`reference.rs:3004` 注释保留“后端 mmq/mmvq 留 P2” | 远端桥源码回填 `llm_mmq` / `llm_mmvq`，再补槽位契约与真机双跑对账 |
| P2 | cross 矩阵真机对账 | 12 族量化行已进矩阵（第 10 节）；零后端下仅参考档自洽 + 缺桥 `Skipped` | 真机栈在位后厂商 mmq 自动进入双跑，无需改矩阵代码 |
| P2 | Q4_K/Q6_K 进一步精度 | Q6_K 组尺度已升级加权 LS 搜索（+1.80 dB）；Q4_K 已走 `make_qkx2_quants` nstep 搜索 | 真机精度复测后视误差分布再定 |
| P1-后续 | 厂商工厂量化档分支 | 厂商 matmul 工厂仅接 f32/f16，量化精确键不命中自然回落 | mmq 内核在位后补厂商量化键登记与能力画像 |
| P2 | gemv 量化 mmvq 档案 | 参考档 gemv 量化内核已不在工作树 | mmvq 内核回填后重建 gemv 量化 dtype 登记 |

## 5. 复现命令

```bash
cargo test --lib
cargo test -p testkit
cargo build --lib && cargo build -p testkit   # 0 warning
```

## 6. 打包精度与实现说明

- Q4_K 与仓内 `qu_q5_k` 同构（d/dmin f16 + 12B 6-bit 尺度零点 + nibble 权重），复用 `make_qkx2_quants` / `clamp_code` / `scale_min_k4` / `write_f16`，未新增重复尺度搜索主体。
- Q6_K 为独立有符 6-bit 双平面交织，位映射与 `de_q6_k` 严格对称；参考实现对照 llama.cpp `ggml-quants.c::quantize_row_q6_K_impl` 与 `block_q6_K` 结构。
- 本轮改动为 codec 打包函数、注册表槽位、档案清单与注释，非后端热路径内核；本机零后端无法闭环真机性能。
- 未引入 `unsafe`，错误语义沿框架 `Result` 别名。

## 7. 工作树漂移说明

早期归档记录的下列内容在当前磁盘已不成立，本审计以 2026-12-04 磁盘现状为准：`RefQuantGemv` / `ref-qgemv`；`driver.rs` mmq/mmvq 槽位契约段；`reference.rs` `dequant_view` / `f32_activation` / `dequant_weight` 抽象（已内联）；profile 紧/中/松三档容差；41/34/30/4 旧计数；`cross.rs` 量化行（已于第 10 节复原）。差异来自并发回流重构，后续如提交需以本文件锚点重新核对。第 11 节清单对比确认：归档起点之后的并发提交未再删除任何测试名、公开项或函数名。

## 8. 四轮：Q6_K 组尺度加权 LS 搜索 + 12 族精度底线

### 8.1 改动

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `q6_ls_fit` | 1089 | 单次加权 LS 拟合：按 `iscale` 取整夹到 `[-32,31]`，权重 `x²`；返回能量 `(Σw·x·l)²/Σw·l²` 与 LS 尺度 |
| `make_q6_quants` | 1107 | 以 `-32/max` 为基准，`±0.9` 步内（步长 0.1）搜索能量最优组尺度，对齐 ggml `make_qx_quants`（rmse_type=1）；基准取绝对值最大有符元素，全负组不被整体置零 |
| `kquant_precision_floor_per_family` | 1674 | 12 族逐族 SQNR 底线（实测 −1 dB 余量），信号 `precision_signal` @1652：伪高弦混合 × 慢变包络，压测超块/组尺度量化 |

### 8.2 实测（同一确定性信号，8 超块）

| 族 | Q8_0 | Q8_1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q2_K | Q3_K | Q4_K | Q5_K | **Q6_K** | Q8_K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SQNR dB | 48.56 | 48.56 | 23.45 | 24.28 | 29.30 | 30.57 | 12.50 | 18.06 | 25.10 | 31.17 | **35.79 → 37.59** | 44.59 |
| 底线 dB | 47.5 | 47.5 | 22.5 | 23.5 | 28.5 | 29.5 | 11.5 | 17.0 | 24.0 | 30.0 | **36.5** | 43.5 |

Q6_K 提升 **+1.80 dB**；其余族未改动、数值不变。底线 36.5 dB 高于改动前 35.79 dB，可拦截尺度搜索退化。

### 8.3 回归

`cargo test --lib` 1147 passed / 0 failed / 7 ignored；`cargo test -p testkit` 172 passed / 0 failed / 22 ignored；lib / testkit 0 warning；未引入 `unsafe`。

## 9. 五轮：K-quant 打包器骨架抽取（减码 / 架构）

### 9.1 抽象边界

测绘 6 个 K-quant 打包器：Q4_K / Q5_K 共享同一"K4 仿射超块"流水线（8 组×32 联合尺度/零点搜索 → 12B 6-bit 尺度/零点 → f16 `d`/`dmin` → 反量化重算码位），仅 `nmax`（15/31）与末段落盘不同；Q2_K / Q3_K / Q6_K / Q8_K 布局各异（nibble 尺度 / hmask / 双平面 / i8），不合并。

| 符号 | 行号 | 职责 |
| --- | --- | --- |
| `pack_k4_affine<NMAX>` | 1010 | K4 仿射超块骨架：const 泛型码域上界 + `FnOnce` 落盘闭包注入唯一变化点 |
| `qu_q4_k` | 1075 | 薄封装：`<15>` + 单 nibble 落盘 `[16,144)` |
| `qu_q5_k` | 1182 | 薄封装：`<31>` + 第 5 位平面（无分支位运算）+ nibble 落盘 `[48,176)` |
| `make_q3_quants` | 641 | 删除 `do_rmse=false` 死分支（唯一调用点恒传 `true`），签名去掉布尔参数 |

### 9.2 零漂移验证

重构前后对同一确定性信号（8 超块）打包 Q3_K / Q4_K / Q5_K，落盘字节 `cmp` **逐字节一致**（880 / 1152 / 1408 B）；SQNR 底线、回环三测试、参考档 matmul 对拍全部不变。

### 9.3 减码对账

| 文件 | 重构前 | 重构后 | 差值 |
| --- | --- | --- | --- |
| `src/dtype/codec.rs` | 1765 | 1695 | **−70** |

来源：Q4_K 66 行 + Q5_K 81 行 → 骨架 60 行 + 封装 13 + 20 行（−54）；`make_q3_quants` 死分支 −9；注释/空行 −7。回归：lib 1147 / testkit 172，0 failed，0 warning，未引入 `unsafe`。巡检时磁盘 1706 行（较本节记录 +11；12 族 SQNR 复测与 8.2 节逐值一致，见第 11 节）。

## 10. 六轮：跨后端矩阵量化权重行复原（P0 回归修复）

### 10.1 问题

第 7 节记录的并发回流把 `cross.rs` 的量化行一并移除（对 quant 零引用、`unit.rs` 无打包夹具、`verify.toml` 仅 3 条 f32 形状）：矩阵退化为 f32-only，真机 mmq 落地时没有量化对拍入口——这正是"低比特 GEMM / 后端内核生产路径对拍"的基础设施，定级 P0。

### 10.2 复原（贴合现行 `verify::dual_run` 结构）

- 行模型：`ShapeCase.weight: Option<DType>`，同一 `check_stack` 跑 f32 与量化行，不复制对账链路。
- 配置：`verify.toml [[cross.quant]]` 以 `dtypes` 列表登记，两条覆盖 12 族（legacy k=32 / K k=256）；加载时校验块长整数倍。
- 路由：选核键取权重槽精度；容差按族 `ToleranceSpec::for_dtype` 注入；`summary` 行附族标签。
- 夹具：`unit::quant_weight_on` 复原（codec 打包 → `Storage::from_host`）。

### 10.3 验证

- `cross_quant_rows_cover_families_on_reference`：12 族逐族进矩阵、基线全 Matched。
- **路由硬断言**：基线为 oracle 对 oracle 双跑，同核天然 Matched 不能自证路由；测试另以 Q6_K 键选核，断言命中内核名 `reference_quant_matmul`，排除 f32 兜底假阳性。
- 回归：lib 1147 / testkit 173，0 failed，0 warning。

### 10.4 增量

`cross.rs` 338 → 430（+92，含测试 +40），`unit.rs` +8，`verify.toml` +14。增量换回真机对拍入口，属必要基础设施，不计入减码目标。

## 11. 七轮：全仓漂移巡检与量化成果固化

### 11.1 动机

前两轮各撞上一次量化工作被并发改写覆盖（参考档量化 gemv 内核与 mmq/mmvq 槽位契约；cross 量化权重行）。本轮不再逐个撞，改为一次性回答"还有哪些能力被静默移除"。

### 11.2 方法

`python3 docs/audit/quant/drift_scan.py`（只读）：校验本归档全部锚点；并把测试名 / 公开项 / 函数名三张清单在「归档起点 `e7f1d73` → HEAD `12c3ec6`（30 个并发提交）→ 工作树」三点间对比。`driver.rs` 电池宏生成的测试名按 `names = (...)` 传入名计入。

### 11.3 结果

| 清单 | 起点 / HEAD / 工作树 | 被删 | 归因 |
| --- | --- | --- | --- |
| 测试名 | 1551/1568/1568 | 2 | codec.rs 两项 decode-only 断言，被"12 族全部可打包"取代 |
| 公开项 | 1877/1880/1881 | 0 | — |
| 函数名 | 2447/2457/2460 | 7 | 5 个 `run_*` 测试辅助被电池宏吸收；`load_shapes` / `matmul_inputs` 被 `load_cases` / `row_inputs` 取代 |

**并发提交删除数为 0**。唯一的大块变动是 `driver.rs` 的在途宏化重构，逐项复核如下。

### 11.4 `driver.rs` 宏化重构复核（并发在途，未提交）

- 形态：`native_l3!` / `native_l4!` / `dl_ctx!` / `native_battery!`，六栈真机电池收成一份；4396 → 3622 行。
- 测试名：36 个（六栈 × 配置事实源 / 缓冲回环 / 索引 GEMM / f32 矩阵乘 / fp16 矩阵乘 / 生产装配）逐栈同名保留。
- 参数：容差（metal 1e-4，其余 1e-3）、形状档、输入生成器、hgemm 形状、符号映射、opencl 装配门控，与原测试体逐项一致。
- 编译闭合：`cargo check --lib --tests` 在 cuda / musa / opencl / vulkan / sycl / metal / rocm / backends-all 八种配置下全部通过，0 warning。
- 唯一语义差：MUSA hgemm 输入信号系数由 0.3 / 0.5 统一为 0.371 / 0.523（形状 3×4×2 与容差不变），真机通过与否待 sha1 复测。

### 11.5 codec 数值复核

归档记录 `codec.rs` 1695 行，磁盘 1706 行，锚点整体后移 +3 / +7 / +13。临时探针复测 12 族 SQNR：48.56 / 48.56 / 23.45 / 24.28 / 29.30 / 30.57 / 12.50 / 18.06 / 25.10 / 31.17 / 37.59 / 44.59 dB，与 8.2 节逐值一致，数值路径未变（探针已删除）。全文锚点已按磁盘重排。

### 11.6 固化

`RefQuantGemv`、`llm_mmq`、`ref-qgemv` 在 git 历史中从未出现——此前两次丢失的都是未提交工作被覆盖。本轮将量化闭环文件与本归档限定路径提交（`quant:` 前缀），`driver.rs` 的并发在途重构不入本次提交。

回归：lib 1147 / testkit 173，0 failed，0 warning。

## 12. 八轮：三机真机回归与量化行断言栈无关化

### 12.1 目标与快照

把已提交的 HEAD（`9723b73`，并发方六栈电池宏化）同步到三台真机，按栈跑 lib 与 testkit 全量回归，让跨后端矩阵的量化行在真实厂商栈上执行。快照由 `git archive 9723b73` 导出，三机 sha256 前 16 位一致（`16e53266f6666023`），各自解压到独立目录（`/root/llm-9723b73`、`C:\Users\fei\llm-9723b73`），不触碰并发方的 `llm-sync-20261204`。

### 12.2 机器与环境

| 机器 | 栈 | 设备（运行时实测） | 环境 |
| --- | --- | --- | --- |
| sha1 | MUSA | 2 × MTT S4000 48GB（总线 `16:00.0` 与 `30:00.0`；本表初稿误记为 1 张，见 12.10 更正） | rustc 1.100.0 既有 |
| Win | CUDA / OpenCL / SYCL / Vulkan | RTX A3000 12GB，驱动 621.14 | rustc 1.100.0-nightly 既有 |
| bjb1 | CUDA | 1 × A800-SXM4-80GB，驱动 580.126.09，nvcc 13.0.88 | 原无 Rust：经 rsproxy.cn 镜像安装 rustup 1.100.0 minimal 到 `~/.cargo`（官方源实测 35 KB/s，镜像 1.17 MB/s），并在 `~/.cargo/config.toml` 配置 crates.io 镜像源替换（`Cargo.lock` 校验和不变） |

### 12.3 结果（`9723b73` + 修正提交 `54fd327`）

| 机器 | lib | testkit | 厂商真机行为用例 | 量化行取证（matched / skipped / failed） |
| --- | --- | --- | --- | --- |
| sha1 | 1166 / 0 / 7 ignored | 173 / 0 / 22 | MUSA 8 项 | 参考档 12 / 0 / 0；MUSA 栈 0 / 12 / 0 |
| Win | 1183 / 0 / 7 | 173 / 0 / 22 | CUDA 8、OpenCL 9、SYCL 8、Vulkan 6，共 31 项 | 参考档 12 / 0 / 0；四栈合计 0 / 48 / 0 |
| bjb1 | 1166 / 0 / 7 | 173 / 0 / 22 | CUDA 8 项 | 参考档 12 / 0 / 0；CUDA 栈 0 / 12 / 0 |

厂商用例覆盖 probe、驱动句柄、固件、缓冲回环、索引 GEMM、f32 矩阵乘、fp16 矩阵乘与生产装配，全部执行并通过（非 ignored）。

### 12.4 发现与修正

1. 断言缺陷（上一轮自己写的测试）：`cross_quant_rows_cover_families_on_reference` 把"量化行数"当成"族数"。矩阵按「栈 × 形状」展开，真实后端在场时行数 = 12 × 栈数（sha1 24、Win 48），三台机器都在该断言处误报；同时它要求全部量化行 Matched，会把"厂商栈无量化内核而回退参考档"的合法跳过判成失败。修正为：参考档按族去重须恰为 12 且全部 Matched；厂商栈量化行允许桥缺失跳过，但不得 Failed；打印各栈 matched / skipped / failed。三机复跑通过。
2. Windows 专属告警：`storage.rs` 的 `mmap_block` 在非 unix 分支未使用 `path`，四栈构建报 `unused variable`。改为把路径带入错误信息，Win 四栈 `cargo check --lib --tests` 中该告警消失。
3. 减码对账：`cross.rs` 431 → 464（+33，全部为断言与取证输出），`storage.rs` +4 / −3。

### 12.5 结论：低比特 GEMM 生产路径的量化缺口

六个真实厂商栈（MUSA、CUDA × 2、OpenCL、SYCL、Vulkan）上，12 个可打包族的量化 matmul 行合计**厂商侧匹配 0、跳过 72（6 栈 × 12 族）、失败 0**：所有厂商栈都没有量化权重 matmul 内核，选核一律回退主机参考档。参考档的 12 族精度闭环成立，但"低比特 GEMM 在厂商内核上运行并与 oracle 对账"尚未开始，这是当前精度权重下唯一未闭合的生产路径。下一步的最小闭环：先在一个 CUDA 栈上接通单族量化 matmul 桥，让真机矩阵的量化行由 skipped 转为 matched，再横向铺开。

### 12.6 漂移巡检与遗留

- `python3 docs/audit/quant/drift_scan.py`：锚点 43 项，报失效 6 项，全部在 `reference.rs`，原因是并发方未提交的在途重构（工作树 +213 / −377）。用脚本同一定位逻辑对已提交 HEAD 复核，`reference.rs` 的 7 个锚点全部精确命中，锚点不改。测试名被删仍为已知的 2 项；公开项与函数名的未提交变动均在并发方的 `reference.rs`。
- 遗留告警（非本轮引入）：stable cargo 读取 `[lints.cargo]` 时报 `unused manifest key`（三台 stable 工具链均出现）；并发方在途的 `reference.rs` 工作树当前有 3 条 dead_code 告警。
- 提交：`54fd327`（仅 `src/storage.rs`、`testkit/src/cross.rs`）与本次归档提交；并发方的在途文件不入提交。撤销：`git reset --soft 54fd327^`。

回归（MBP，默认零后端，工作树含并发方在途改动）：lib 1147 / testkit 173，0 failed。

### 12.7 补充：nmb2 双卡与 v100

受测代码为 `6abec01`（与 12.3 相同，只多出归档文档）。

| 机器 | 栈 | 设备 | lib | testkit | 厂商真机用例 | 量化行（matched / skipped / failed） |
| --- | --- | --- | --- | --- | --- | --- |
| nmb2 卡 0 | CUDA | RTX 3080 Ti 12GB（sm86），总线 `3F:00.0` | 1166 / 0 / 7 | 173 / 0 / 22 | 8 项全过 | 0 / 12 / 0 |
| nmb2 卡 1 | CUDA | RTX 3080 Ti 12GB（sm86），总线 `40:00.0` | 1166 / 0 / 7 | 173 / 0 / 22 | 8 项全过 | 0 / 12 / 0 |
| v100 | CUDA | Tesla V100-PCIE-32GB（sm70） | 1162 / 4 / 7 | 171 / 2 / 22 | 8 项中 4 项失败 | 0 / 12 / 0 |

- **双卡验证方式**：驱动固定使用 0 号设备，因此用 `CUDA_VISIBLE_DEVICES=0` 与 `=1` 让两张物理卡各自成为进程内的 0 号设备，分两遍运行。每遍运行期间按 100 ms 间隔采样 `nvidia-smi` 的计算进程列表，测试进程分别只出现在 `3F:00.0` 与 `40:00.0`，证实两遍落在不同的物理卡上。nmb2 原无 Rust，经 rsproxy.cn 镜像安装 rustup 1.100.0 minimal，并在 `~/.cargo/config.toml` 写入镜像源替换。
- **v100 的 4 项失败属环境不兼容**：失败的是 `cuda_sgemm_idx_matches_reference`、`cuda_hgemm_matches_reference`、`cuda_matmul_matches_reference`、`cuda_production_assembly_wires_gpu_and_cpu`，返回码均为 `-3008`。该码是桥的 `-(3000 + cublasCreate 状态)` 编码，状态 8 即 `CUBLAS_STATUS_NOT_SUPPORTED`。该机工具链为 CUDA 13.0（libcublas 13.1.1.3），而 CUDA 13.0 起已移除对 Volta 及更早架构的库支持，`nvcc --list-gpu-arch` 的可编译目标也从 `compute_75` 起。不依赖 cuBLAS 的 4 项（枚举、句柄、固件、缓冲回环）通过。testkit 的 2 项失败（`shipped_archive_assembly_loop`、`cross_backend_matrix_matches_oracle`）是同一原因在 f32 行上的表现：矩阵把厂商栈的真实失败记为 Failed，没有当成跳过。
- **改进（`fe6d875`）**：新增 `VendorKernel::rc_note`，把 `-(3000 + s)` 区间解码为可读原因并接入两处报错，附自检用例。v100 复跑后失败信息为 `native sgemm_idx rc=-3008（cuBLAS 句柄创建 status 8：cuBLAS 不支持该设备架构）`；nmb2 与 bjb1 复跑 lib cuda 均为 1167 通过 / 0 失败（含新增用例）。
- **量化缺口累计**：九个厂商栈实例（MUSA；CUDA × 5：bjb1、nmb2 卡 0、nmb2 卡 1、Win、v100；OpenCL、SYCL、Vulkan）上，量化行厂商侧匹配 0、跳过 108、失败 0。
- **未做**：v100 上要跑通 cuBLAS 路径需改用 CUDA 12.x 工具链，本次未改动该机工具链。

### 12.8 补充：nmb2 双卡并行验证

12.7 的双卡验证是两张卡先后各跑一遍。本节改为两张卡同时工作。受测对象不变：`6abec01` 快照加 `fe6d875` 的 `driver.rs`，直接运行 12.7 留下的已编译测试程序。

| 项目 | 卡 0（`3F:00.0`） | 卡 1（`40:00.0`） |
| --- | --- | --- |
| 进程环境 | `CUDA_VISIBLE_DEVICES=0` | `CUDA_VISIBLE_DEVICES=1` |
| lib 回归（连跑 5 遍） | 5 遍均 1167 / 0 / 7 | 5 遍均 1167 / 0 / 7 |
| testkit | 173 / 0 / 22 | 173 / 0 / 22 |
| 起止时间戳（秒） | 1796398555.767 → 1796398560.034 | 1796398555.767 → 1796398560.112 |

- **并行取证**：两个进程不经 cargo 直接运行测试程序（cargo 的构建目录锁会把两个任务排成先后）。两个进程的启动时间相差 0.2 ms，并行约 4.3 s。运行期间持续采样 `nvidia-smi --query-compute-apps`，每条采样带时间戳，共 20 条：12 条看到卡 0，10 条看到卡 1，其中 **10 条在同一时刻看到两张卡上各有一个测试进程**（首次为 1796398556.251，卡 0 是 pid 9259，卡 1 是 pid 9260）。
- **验证范围**：这是进程级并行，即两个进程各占一张卡同时工作。**一个进程同时使用两张卡目前不受支持，不在本节验证之内**：`src/pipeline.rs` 的 `backend_factories()` 对每个后端只登记 `DeviceId::gpu(vendor, 0)`，桥只按 0 号设备创建上下文，没有选择设备的接口（`llm_dev_count` / `llm_dev_name` 只用于枚举）。张量并行、流水线并行这类进程内多卡尚未实现。
- **sha1 的双卡**：本节初稿写作“该容器内 `mthreads-gmi` 只枚举 1 张 S4000，MUSA 双卡并行无法验证”，该记录有误。`mthreads-gmi` 实测列出 2 张 S4000，sha1 的双卡并行验证与更正见 12.10。

### 12.9 补充：v100 用 CUDA 12.6 用户态工具链跑通

12.7 中 v100 的 4 项 cuBLAS 用例失败，原因是 CUDA 13.0 不支持 Volta。本节不改动系统工具链，在用户目录下另备一套 CUDA 12.6，只通过环境变量让桥改用它。

- **工具链组成**（目录 `/root/cuda12`；系统 `/usr/local/cuda` 仍为 13.0）：
  1. nvcc 前端 12.6.85：`cuda-nvcc-tools`、`cuda-nvcc-impl`、`cuda-crt-tools`、`cuda-nvvm-tools`，取自 NVIDIA 的 conda 渠道 `conda.anaconda.org/nvidia`。pip 的 `nvidia-cuda-nvcc-cu12` 只有 `ptxas` 和 nvvm，没有 `nvcc` 主程序，不能单独使用。
  2. 运行库 12.6.77、CCCL 12.6.77、cuBLAS 12.6.4.1：pip 包 `nvidia-cuda-runtime-cu12`、`nvidia-cuda-cccl-cu12`、`nvidia-cublas-cu12`。
  3. `libcudadevrt.a` 等静态库：NVIDIA 官方 redistrib 的 cudart 组件 `cuda_cudart-linux-x86_64-12.6.77-archive.tar.xz`。
- **两处必须的适配**：
  1. nvcc 默认静态链接运行库并要求 `libcudadevrt`，而 pip 包只带动态版运行库，因此设置 `NVCC_PREPEND_FLAGS=-cudart shared`。
  2. 桥的编译缓存目录只按桥源码的哈希命名，同一份源码在 CUDA 13.0 下已有缓存；因此设置私有的 `TMPDIR=/root/cuda12-tmp`，让桥重新编译。

  其余是 `PATH`、`LIBRARY_PATH`、`LD_LIBRARY_PATH` 三个常规变量。仓库代码、`.cargo/device/cuda.toml` 与已编译的 Rust 测试程序都没有改动。
- **结果**：

| 桥的编译目标 | lib | testkit | 说明 |
| --- | --- | --- | --- |
| 仓库默认参数 | 1167 / 0 / 7 | 173 / 0 / 22 | 桥内嵌 sm_52 机器码与 sm_52 PTX，在 V100 上由驱动即时编译 |
| `-arch=sm_70` | 1167 / 0 / 7 | 173 / 0 / 22 | 桥内嵌 Volta 原生机器码 |

  `device::driver::cuda::tests` 下 9 项非忽略用例全部通过，其中包括 CUDA 13.0 下失败的 4 项；testkit 此前失败的 `shipped_archive_assembly_loop` 与 `cross_backend_matrix_matches_oracle` 也通过。桥产物的动态依赖是 `libcublas.so.12` 与 `libcudart.so.12`，可以确认运行的是 12.6 的库。
- **结论**：v100 的 CUDA 栈验证通过。12.7 的 4 项失败确定是 CUDA 13.0 工具链与 Volta 架构不兼容，不是算子数值问题。量化行状态本轮没有单独取证；受测代码未变，厂商栈仍然没有量化 matmul 内核，12.5 的量化缺口结论不变。
- **现场文件**：v100 上 `/root/cuda12`（工具链）、`/root/run-v100-cuda12.sh`（运行脚本）、`/root/llm-6abec01-r8-v100-cuda12{,-lib,-testkit,-summary}.log` 与 `/root/llm-6abec01-r8-v100-cuda12-sm70-{lib,testkit}.log`；nmb2 上 `/root/run-par-nmb2.sh` 与 `/root/llm-6abec01-nmb2-par{,-card0,-card1,-samples}.log`。

### 12.10 补充：sha1 双卡并行验证、卡数更正与测试样本文件竞争修复

- **卡数更正**：12.2 表格与 12.8 初稿把 sha1 记录为“只有 1 张 S4000”，这是记录错误。`mthreads-gmi` 实测列出 2 张 MTT S4000 48GB，总线地址分别为 `00000000:16:00.0` 与 `00000000:30:00.0`。12.2 中 sha1 的回归只在默认的 0 号卡上运行过，那部分结果不受影响。
- **首次并行运行暴露的问题**：在旧快照（`9723b73`）上按 12.8 的方式并行运行时，卡 0 的 5 遍 lib 回归中有 1 遍失败（1165 通过 / 1 失败），卡 1 的 5 遍全部通过。失败项是主机侧测试 `format::tests::read_lazy_file_assembles_deferred_then_materializes`，报错为读取 `/tmp/llm-lazy-gguf.bin` 时文件不存在，与显卡无关。
- **根因**：`src/format/mod.rs` 与 `src/storage.rs` 共 12 处测试用固定的文件名在系统临时目录写样本文件，文件名不含进程号。同一台机器上两个测试进程并发时，会互相覆盖或删除对方的样本文件。在 MBP 上复现：4 个进程各跑 12 遍 `format::tests::` 与 `storage::tests::`，共 48 次，失败 35 次。
- **修复（`5800ad7`）**：这 12 处文件名统一加上 `std::process::id()`，与仓内其他测试的既有写法一致（`src/format/mod.rs` 5 处、`src/storage.rs` 7 处，+12 / −12 行，没有新增代码行）。修复后同样的 48 次全部通过；MBP 默认特性回归 lib 1147 / 0 / 7、testkit 173 / 0 / 22。
- **修复后的双卡并行验证**（快照 `5800ad7`，sha256 前 16 位 `1440cabfc04dc166`）：

| 机器 | 栈 | 每张卡的进程环境 | 每张卡运行内容 | 两张卡同时工作的证据 |
| --- | --- | --- | --- | --- |
| sha1 | MUSA，2 × MTT S4000 | `MUSA_VISIBLE_DEVICES=0` / `=1` | lib 20 遍 + testkit 10 遍，全部通过 | 251 条采样中 92 条同时看到两张卡上各有测试程序；两个进程读到的物理卡总线地址分别为 `0x16` 与 `0x30` |
| nmb2 | CUDA，2 × RTX 3080 Ti | `CUDA_VISIBLE_DEVICES=0` / `=1` | lib 5 遍 + testkit 5 遍，全部通过 | 30 条采样中 11 条同时看到两张卡上各有测试程序 |

  两台机器上每张卡的 lib 回归都是 1167 通过 / 0 失败 / 7 忽略，testkit 都是 173 通过 / 0 失败 / 22 忽略。修复前失败的那项测试位于 lib 回归中，在 sha1 的两张卡上各运行了 20 遍，全部通过。两台机器各自的单遍串行回归同样全部通过。
- **验证范围不变**：仍是进程级并行。一个进程同时使用两张卡尚未实现，见 12.8。
- **现场文件**：两台机器上 `/root/llm-5800ad7`（快照目录）与 `/root/llm-5800ad7-{musa,cuda}.log`（单遍回归）。sha1 上另有 `/root/run-par-sha1.sh`、`/root/llm-5800ad7-sha1-par{,-card0,-card1,-samples}.log` 与 `/root/musa_dev_probe.c`；nmb2 上另有 `/root/run-par-nmb2.sh` 与 `/root/llm-5800ad7-nmb2-par{,-card0,-card1,-samples}.log`。

### 12.11 补充：进程内多卡（张量并行、流水线并行）实现与验证

12.8 与 12.10 验证的都是两个进程各占一张卡。本节让一个进程同时使用两张卡。实现提交为 `a94087f`，随后的两处修正为 `17f7aaf` 与 `d8648a4`。

- **实现内容**：
  1. 桥（cuda、musa）：新增 `llm_dev_select`，每个线程绑定自己要用的卡。BLAS 句柄、复用缓冲、缓冲登记表都按卡分开；同一张卡上的多个线程排队使用，不同卡之间互不阻塞。
  2. 驱动：按桥枚举到的全部显卡逐卡登记内核（此前只登记 0 号卡）；厂商内核每次执行前绑定到所在卡。
  3. 张量并行：`ShardedKernel` 把 f32 矩阵乘按列切到各卡并发计算，主机侧拼接。画像的 `tensor_world` 不小于 2 且显卡足够时自动装配。按列切分不切归约维，数值与单卡一致。
  4. 流水线并行：`DevicePipeline::bind_on` 把每个阶段的图绑到指定的卡，多个微批沿阶段接力；相邻阶段在不同卡上时搬运中间结果。
- **真机首次运行暴露的两个问题**。本机的 Metal 栈不编译 cuda 与 musa 桥，所以本机测试没有发现：
  1. **桥源码编译失败，测试却显示通过**（`a94087f`，由 `17f7aaf` 修正）。补丁脚本被重复应用，桥源码里选卡函数等定义各出现两次；新增的句柄变量名又与函数参数同名。nmb2 的 nvcc 和 sha1 的 mcc 首次编译桥都失败。桥编译失败时驱动只得到“没有设备”，新加的双卡测试按“单卡机跳过”处理并显示通过，当时日志里的 `ok` 不代表测试运行过。修正之后做了两件事：在桥契约测试里加一条文本检查，要求每个导出函数和结构体只定义一次，本机就能拦截这类错误；真机取证脚本同时统计编译器的报错条数。
  2. **张量并行装配与单卡登记的门控不一致**（由 `d8648a4` 修正）。单卡登记会检查画像是否放行了该后端，张量并行装配不检查。真机上两条双卡测试因此报“没有登记内核”：张量并行的 3000 轮对拍已通过，最后用卡 1 单卡内核复核时失败；流水测试在绑定第一个阶段时失败。修正后两条路径使用同一道门控，测试的画像也按既有厂商测试的写法放行本栈。
- **验证结果**（快照 `d8648a4`，sha256 前 16 位 `3ac3f72b0b449fc6`）：

| 机器 | 栈与显卡 | 张量并行（3000 轮） | 流水（3000 轮） | lib | testkit | 桥编译器报错 |
| --- | --- | --- | --- | --- | --- | --- |
| nmb2 | CUDA 13.0，2 × RTX 3080 Ti | 通过，70.75 s | 通过，6.19 s | 1177 / 0 / 7 | 173 / 0 / 22 | 0 |
| sha1 | MUSA，2 × MTT S4000 | 通过，73.30 s | 通过，9.68 s | 1177 / 0 / 7 | 173 / 0 / 22 | 0 |
| v100 | CUDA 12.6 用户态工具链，单卡 | 单卡跳过 | 单卡跳过 | 1177 / 0 / 7 | 173 / 0 / 22 | 0 |
| Win | CUDA、OpenCL、SYCL、Vulkan，RTX A3000 单卡 | 单卡跳过 | 单卡跳过 | 1194 / 0 / 7 | 173 / 0 / 22 | 0 |

  张量并行测试的矩阵形状是 257×513 乘 513×1023，两卡分片的结果逐轮与参考实现对比，最后用卡 1 上的单卡内核复核绑卡对非 0 号卡有效。流水测试把两段线性层（129×257 乘 257×511，再乘 511×65）分别绑到卡 0 和卡 1，逐轮对比两段的参考结果，并确认中间结果落在卡 1。Win 一行是四个后端特性同时开启时的结果，用例数因此多于单栈机器。v100 上 10 条非忽略的 CUDA 用例全部通过。本轮运行的都是调试构建，表中耗时不代表性能。

- **同一进程同时使用两张卡的证据**。运行双卡测试期间持续采样两台机器的进程列表：
  - nmb2：共 305 条采样，其中 293 条在两张卡上看到的是同一个测试进程；这 293 条里有 289 条两张卡的利用率同时大于 0。
  - sha1：共 664 条采样，其中 637 条在两张卡上看到同一个测试进程，且两张卡上都有该进程的显存占用。MUSA 的采样没有记录利用率。
- **本机回归**：MBP 默认特性 lib 1155 / 0 / 7、testkit 173 / 0 / 22，全特性编译检查零错误零告警。工作树当时含有并发会话未提交的改动，用例数因此包含对方新增的测试。
- **尚未覆盖的范围**：
  - 权重每次调用都在主机侧重新切分，没有常驻显存的权重分片。
  - 只并行 f32 的二维矩阵乘；F16 与非二维输入不并行。
  - 行并行的部分积求和顺序与单卡不同，本次真机只验证了列并行。
  - 流水线的阶段图要由调用方提供，没有自动切分；中间结果经主机搬运。
  - 没有引入 NCCL 或 MCCL 的设备间通信。
  - bjb1 本轮没有复验。它只有一张卡，走的是与 nmb2 相同的 CUDA 桥源码和 nvcc 13.0。
- **现场文件**：nmb2 上 `/root/llm-d8648a4`（快照目录）、`/root/run-inproc.sh`（取证脚本）、`/root/inproc-d8648a4-nmb2{,-battery,-samples}.log`；sha1 上为同名的 `-sha1` 文件；v100 上 `/root/llm-d8648a4`、`/root/run-v100-d8648a4.sh` 与 `/root/llm-d8648a4-v100-cuda12{,-lib,-testkit,-summary}.log`；Win 上 `C:\Users\fei\llm-d8648a4`、`run-d8648a4.cmd` 与 `llm-d8648a4-win.log`。

### 12.12 补充：体系化真机矩阵、深度验证发现与张量并行性能实测

- **矩阵入口**：`cargo xtask machines`，机器清单在 `.cargo/machines.toml`（本机、nmb2、sha1、v100、bjb1、Win，共六台；每台声明系统、特性栈、环境变量与就绪命令，不含凭据）。`LLM_MACHINES=nmb2,sha1` 可以只跑子集。每次运行用 `git archive HEAD` 取快照并分发，远端按固定标记回传各段结果，本机汇总成表格，同时写出 `target/machines/<Unix 秒>/summary.json`。
- **通过判定**：各段退出码为 0、失败用例数为 0、错误行数为 0。声明了特性栈的机器还要同时满足两条：该栈的用例有真实通过；桥缓存目录里有已链接的桥产物（`*.so*`）。第二条用来识别“桥编译失败、用例按无设备跳过却显示 ok”。
- **结果**（Windows 用 `cmd` 脚本，输出不筛选）：

| 机器 | 特性栈 | 快照 | lib 通过 / 失败 / 忽略 | testkit 通过 / 失败 / 忽略 | 设备用例 | 桥产物数 | 结论 |
|---|---|---|---|---|---|---|---|
| nmb2 | cuda | `dbd63c7` | 1184 / 0 / 9 | 173 / 0 / 22 | 12 | 2 | 通过 |
| sha1 | musa | `dbd63c7` | 1184 / 0 / 9 | 173 / 0 / 22 | 12 | 3 | 通过 |
| Win | cuda, opencl, sycl, vulkan | `dbd63c7` | 1201 / 0 / 9 | 173 / 0 / 22 | 39 | 未采集 | 通过 |
| v100 | cuda | `cc55f8b` | 1184 / 0 / 9 | 173 / 0 / 22 | 12 | 1 | 通过 |
| bjb1 | cuda | `cc55f8b` | 1184 / 0 / 9 | 173 / 0 / 22 | 12 | 2 | 通过 |
| 本机 | 无 | `cc55f8b` | 1163 / 0 / 9 | 173 / 0 / 22 | 不适用 | 不适用 | 通过 |

  - v100 与 bjb1 的结果来自 `cc55f8b`。此后云主机入口拒绝连接，后续两个提交（`7c827ee`、`dbd63c7`）没有在它们上面复验。
  - 本机那一段运行的是工作树，不是快照。
  - Windows 的设备用例数来自逐条通过行，没有桥产物这项证据。
- **矩阵调试中修正的问题**：
  - 远端脚本缺少基础工具路径，`grep`、`tail` 找不到（`70ca5ef` 修正）。
  - 环境变量用单引号导出，`$PATH` 没有展开，整条 PATH 被覆盖成两个目录（`74d64f7` 改为双引号）。
  - Linux 脚本只保留汇总行与错误行，设备用例无法计数，也没有桥确实编译的证据（`cc55f8b` 修正）。
- **并发压测**：6 线程双卡压测用例在 nmb2 与 sha1 上带输出各运行一次，分别打印 `[parallel] vendor=nvidia stress workers=6 rounds=4 tp+pp` 与 `[parallel] vendor=mthreads stress workers=6 rounds=4 tp+pp`。这行只在检测到两张卡时输出。v100 与 bjb1 是单卡，该用例按设计在内部跳过。
- **Miri**：
  - 全量运行没有完成。默认隔离模式下，`agent` 的一条用例要删除文件，Miri 不支持；关闭隔离后，26 分钟通过了 119 条、失败 3 条，随后停在 `context::tests::execution_context_forwards_capability`。单独运行这条用例，100 秒内没有结束，可以复现。它要加载完整画像并探测设备能力，属于 Miri 的能力限制，不是代码缺陷。
  - 失败的 3 条都在 `dtype::float`：`e4m3_to_f32(0x7E)` 得到 447.99988，期望 448.0；E5M2 满档得到 57343.98，期望 57344.0；0.5 编码再解码得到 0.49999988。原因是 `2f32.powi(n)` 的结果取决于运行环境的数学库实现。已改为按位构造的精确 `2^n`（`7c827ee`）。修复后 Miri 下 `dtype::` 的 41 条全部通过。
- **张量并行性能实测**（发布模式，同形状下单卡与双卡张量并行对比，每次调用都包含权重上传与结果下载）：

| 机器 | 形状（M × K × N） | 单卡 | 双卡张量并行 | 并行相对单卡 |
|---|---|---|---|---|
| nmb2 | 1024 × 1024 × 1024 | 5.1 ms | 12.7 ms | 慢 2.5 倍 |
| nmb2 | 2048 × 2048 × 2048 | 26.8 ms | 52.7 ms | 慢 2.0 倍 |
| nmb2 | 4096 × 4096 × 4096 | 183 ms | 409 ms | 慢 2.2 倍 |
| nmb2 | 1 × 4096 × 4096 | 53.2 ms | 160 ms | 慢 3.0 倍 |
| nmb2 | 16 × 4096 × 4096 | 51.7 ms | 141 ms | 慢 2.7 倍 |
| sha1 | 1024 × 1024 × 1024 | 7.5 ms | 13.3 ms | 慢 1.8 倍 |
| sha1 | 2048 × 2048 × 2048 | 40.8 ms | 54.0 ms | 慢 1.3 倍 |
| sha1 | 4096 × 4096 × 4096 | 177 ms | 314 ms | 慢 1.8 倍 |

  - 每个数字来自一次运行。nmb2 的三个方阵在同一快照上跑了两次，两次相差最多约三成，但两次都是并行更慢。
  - 单卡在 4096³ 下只有约 750 GFLOPS。M=1 时计算量只有 0.03 GFLOP，53 ms 不可能花在计算上，而 64 MB 的权重每次调用都要重新上传。
  - 并行路径还要在主机上切分权重、拼接结果，并把激活上传两遍，所以比单卡更慢。
  - `tensor_world` 的字段说明已写明这一点（`dbd63c7`）。默认配置是 0，不受影响。
- **下一步的方向**：桥已经提供设备缓冲的分配、上传、下载，矩阵乘也按缓冲编号进行。缺少的是内核接口上的权重绑定，以及加载器在装载时为各层权重绑定显存缓冲。有了这两项，解码时每次调用只需要上传激活，张量并行也才可能快于单卡。这部分尚未实现。
- **代码量**：`src/train/trace.rs` 从 500 行减到 335 行。本轮复查了测试代码的重复情况：`src/reference.rs` 的测试模块有 2110 行、102 条用例，按函数名没有找到重复的测试辅助函数，也没有找到可以在不减少用例的前提下继续大幅压缩的重复代码。`src` 当前 63,955 行，本轮开始时是 63,813 行。“代码大量下降”这一项没有达成。
- **未覆盖的范围**：
  - v100 与 bjb1 在 `7c827ee` 之后的提交上没有复验。
  - Miri 只完整覆盖了 `dtype::`，其余模块按当前速度需要数小时。
  - 行并行在真机上没有验证，流水线的自动切分与设备间通信也没有做（与 12.11 相同）。
  - 真机压测用例没有逐轮计时，只确认了它执行并通过。
- **现场文件**：矩阵报告在 `target/machines/1796405738`（`cc55f8b`，四台 Linux 机）、`target/machines/1796406144`（本机与 Win）、`target/machines/1796406826`（`dbd63c7`，nmb2、sha1、Win）。基准日志在 nmb2 的 `/root/tp-cc55f8b-nmb2.log` 与 sha1 的 `/root/tp-cc55f8b-sha1.log`。Miri 日志在 `/tmp/miri-lib.log`、`/tmp/miri-float.log`、`/tmp/miri-dtype.log`。

### 12.13 补充：权重常驻显存（内核层绑定契约）落地与真机测数

12.12 的「下一步方向」落地。设计 `docs/weight-resident-kernel-design.md`（`fce4df7`），代码分两步：`942f7a9`（W-1 端口 + VendorKernel f32 实现 + 基准/对拍）+ `73ab561`（修正 `write_view` 字节缓冲物化）。

- **接口**：`Kernel` 增默认 `Ok(None)` 的 `bind(&TensorView) -> Result<Option<Arc<dyn BoundOperator>>>`，`BoundOperator: Port` 只暴露 `forward(ctx, x)`；`Dispatcher::select` / `Operator::forward` 契约零改动。
  - 否决独立 `ResidentKernel` trait：从 `Arc<dyn Kernel>` 下转需引入 `Any` 对象边界，与仓库回避 `Any` 下转（`src/nn/ssm.rs`）相悖。
- **实现**：`VendorKernel::bind`（f32 MatMul）`DevBuf::alloc` + `upload(b)` 一次，把 B 的登记表索引收进 `BoundVendorKernel`，`Drop` 幂等 `release`；其 `forward` 每轮只 upload A / download C，B 常驻不动。
- **数值一致性**：nmb2 / sha1 各跑 `resident_matmul_parity`（`3×5×7` 与 `1×4096×4096`，8 轮），与主机参考矩阵乘逐元素一致。

**真机测数（release，无状态 vs 常驻，同机同形状）**：

| 机器 | 形状（M × K × N） | 无状态 | 常驻 | 加速比 |
|---|---|---|---|---|
| nmb2 | 1 × 4096 × 4096 | 60.7 ms | 0.12 ms | **503×** |
| nmb2 | 16 × 4096 × 4096 | 61.6 ms | 0.28 ms | **221×** |
| nmb2 | 64 × 4096 × 4096 | 62.0 ms | 1.05 ms | 59× |
| nmb2 | 1024 × 1024 × 1024 | 5.35 ms | 3.19 ms | 1.7× |
| sha1 | 1 × 4096 × 4096 | 78.8 ms | 1.09 ms | **73×** |
| sha1 | 16 × 4096 × 4096 | 77.7 ms | 1.20 ms | 65× |
| sha1 | 64 × 4096 × 4096 | 80.4 ms | 1.51 ms | 53× |
| sha1 | 1024 × 1024 × 1024 | 3.34 ms | 2.21 ms | 1.5× |

  - 解码形状（M 小、权重 64 MB）收益巨大：单卡 M=1 从 60.7 ms 降到 0.12 ms，远超设计验收「≤3 ms」。方阵（1024³）收益只有 1.5–1.7×，因为计算主导、权重上传占比低，符合预期。
  - sha1（MTT S4000）绝对延迟高于 nmb2（RTX 3080 Ti），但相对收益同样显著（73×）。
- **落地剩余**：W-3 线性层消费点（`src/nn/basic.rs` 装载 bind + 替换 rebind）、W-4 `ShardedKernel::bind`（列并行常驻）、W-5 f16 `llm_hgemm_idx`（桥侧）。张量并行常驻（W-4）落地后才能复测双卡并行是否反超单卡。

### 12.14 补充：常驻端口接入生产消费点（W-3/W-4）与张量并行深度分析

提交 `baf7a81`（feat(nn/pipeline)）。深度报告 `docs/audit/2026-12-05-tensor-parallel-deep-dive.md`。

- **W-3 线性层消费点**：`Linear` 增 `resident: Mutex<Option<ResidentMatmul>>` 槽与 `bind_resident(ctx, registry, x)`（装载期按首个批次视图选核、`Kernel::bind` 缓存句柄）；`forward_one` 命中同设备句柄走常驻前向，训练轨 `forward_one_tracked` 不碰常驻；权重替换显式 rebind（ADR-W-002）。
- **W-4 列并行常驻**：`ShardedKernel::bind`（Column + f32）bind 时把各卡权重列段一次性驻卡，`BoundShardedKernel::forward` 每轮并发搬 A/C 主机拼接；行并行首版不常驻。
- **绑卡修复**：`VendorKernel::bind` 上传前先 `bridge.bind` 本内核卡号（分片 1 权重不得落卡 0；单卡基准不暴露，被 `sharded_resident_parity` 拦下）。
- **数值对拍**：`sharded_resident_parity`（3×5×7、1×4096×4096、16×4096×4096）与 `linear_resident_parity`（4×4096×4096+bias）两机各 8 轮逐元素一致。

**真机测数（release，2026-12-05，单卡常驻 vs TP2 常驻，同进程对照）**：

| 机器 | 形状 | 单卡常驻 | TP2 常驻 | 比值 |
|---|---|---|---|---|
| nmb2 | 1×4096×4096 | 0.12 ms | 0.29 ms | 2.4× 慢 |
| nmb2 | 16×4096×4096 | 0.31 ms | 0.50 ms | 1.6× 慢 |
| nmb2 | 64×4096×4096 | 1.09 ms | 1.18 ms | 1.08×（打平） |
| nmb2 | 1024³ | 3.46 ms | 6.16 ms | 1.8× 慢 |
| sha1 | 1×4096×4096 | 1.09 ms | 1.30 ms | 1.19× 慢 |
| sha1 | 16×4096×4096 | 1.20 ms | 1.45 ms | 1.21× 慢 |
| sha1 | 64×4096×4096 | 1.52 ms | 2.41 ms | 1.58× 慢 |
| sha1 | 1024³ | 3.45 ms | 4.99 ms | 1.45× 慢 |

线性层生产路径（W-3）：nmb2 M=1 63.3 ms → 0.13 ms（479×）、M=64 0.96 ms（57×）；sha1 M=1 92.6 ms → 1.09 ms（85×）。

- **根因闭环**：权重搬运（每轮 192 MB 主机拷贝 + 64 MB PCIe 上行）已由 W-4 消灭；TP2 相对 TP2 无状态 M=1 560×、M=16 280×、1024³ 2.1×。
- **第二层根因（残余差距定量）**：单卡常驻 1024³ 有效算力仅 0.66 TFLOPS（理论 34），单卡路径本身由逐调用固定开销（每卡每轮 DevBuf alloc/free + launch + 上下行）主导；TP2 每张卡再付一遍 + 线程/拼接，故多数形状仍不反超。胜负边界模型与 P1 路线（缓冲复用池 + 常驻线程 + 桥侧时间戳取证）见深度报告 §6b/§8。
- **下一步**：P1-a 常驻线程池、P1-b DevBuf 复用池（TP2 反超的必要条件）；W-5 f16 常驻（桥补 `llm_hgemm_idx`）；PCIe-only 单 token 解码按 vLLM 指引优先流水并行装配。
