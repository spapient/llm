# shape

形状 / 步长 / 内存布局几何域模块，与 `storage`、`dtype` 平级。

- `Shape`：维度序列（空即标量），元素总数与轴访问均带溢出 / 越界校验；支持尾部轴广播对齐、标量 / 零维判定。
- `rank.rs`：秩（轴数）几何——一等 `Rank` 值承载标量 / 向量 / 矩阵 / 高维分类（`RankClass`）与相等校验；`Shape` 的 `rank` / `rank_value` / `is_scalar` / `rank_checked` 均委托 `Rank`。
- `Strides`：每维跨步（元素单位），行主 / 列主序推导、坐标偏移（维数对齐校验）、连续性与秩校验。
- `MemoryLayout`：行主序 / 列主序 / 分块（`BlockTile`），规范名与档案解析。

依赖方向：`std::error` ← `shape` ← `tensor` / `registry` 等上层。本模块不回引上层。
