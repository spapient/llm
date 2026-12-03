//! 主机参考后端：朴素 CPU 参考内核，作为跨后端对拍的数值基准（oracle）。
//!
//! 内联子模块：
//! - `host`：主机标量编解码、物化视图 / 索引与后端无关的纯数学 helper；
//! - `kernels`：参考内核私有契约与各族 oracle 实现、同族 adjoint；
//! - `bridge`：装配桥把单态参考内核接到擦除态 [`Kernel`](crate::api::Kernel) 注册表，
//!   并登记回退实现；
//! - `compare`：oracle 与候选内核同输入双跑后的逐张量一致性核对。
//!
//! 上层调度只见擦除 [`Kernel`](crate::api::Kernel) 抽象，不接触主机字节 / 标量细节。
//! 范围：当前覆盖线性层 / 逐元素 / 激活 / 归一化 / 查表族的 F32、F64 主机路径；
//! 窄化精度、量化打包类型与设备侧存储在此边界显式拒绝，不静默降级。

pub(crate) mod host {
    //! 主机边界：标量编解码、物化视图 / 索引与后端无关的纯数学 helper。
    //!
    //! 参考内核在 [`HostScalar`] 边界上单态化；视图解码为连续 [`Slice`]，数学 helper 只吃
    //! 物化向量，计算后再编码回 [`TensorView`]。设备侧不透明存储在此边界显式拒绝。

    /// MIMO 投影八段计数；对齐 `nn::ssm::MIMO_BLOCK_SEGS`（reference 不反向依赖 nn，
    /// 段序约定在 [`mimo_block_seq`] 注释固化）。
    pub(crate) const MIMO_BLOCK_SEG_COUNT: usize = 8;

    use crate::dtype::DType;
    use crate::identity::DeviceId;
    use crate::shape::Shape;
    use crate::std::error::{FrameError, Result};
    use crate::std::scalar::Float;
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    /// 主机可逐元素持有的标量能力：在 [`Float`] 数值边界上叠加小端编解码。
    ///
    /// 参考内核按精度在此 trait 上单态化；新增原生精度只需补一行编解码实现，数学 helper
    /// 与内核接线不重复写第二份。
    pub(crate) trait HostScalar: Float {
        /// 对应运行时精度（与 `Scalar::DTYPE` 对齐）。
        const HOST_DTYPE: DType;

        /// 单元素字节数。
        fn scalar_bytes() -> usize;

        /// 从小端字节块按元素偏移解码；越界 / 宽度不符返回格式错误。
        fn decode(bytes: &[u8], elem_at: usize) -> Result<Self>;

        /// 以小端序追加到输出字节块。
        fn encode(self, out: &mut Vec<u8>);

        /// 连续批量解码（连续视图快速路径）：默认逐元素 `decode`，具体类型可覆盖为块拷贝，
        /// 跳过逐元素坐标展开 / 步长换算 / 单元素边界检查。
        fn decode_run(bytes: &[u8], offset: usize, numel: usize) -> Result<Vec<Self>>
        where
            Self: Sized,
        {
            let mut v = Vec::with_capacity(numel);
            for i in 0..numel {
                v.push(Self::decode(bytes, offset + i)?);
            }
            Ok(v)
        }

        /// 连续批量编码：默认逐元素 `encode`。
        fn encode_run(elems: &[Self], out: &mut Vec<u8>) {
            out.reserve(elems.len() * Self::scalar_bytes());
            for e in elems {
                e.encode(out);
            }
        }
    }

    /// 取元素 `elem_at` 对应的 `N` 字节小端块；越界返回格式错误，不在切片上 `unwrap`。
    fn le_bytes<const N: usize>(bytes: &[u8], elem_at: usize) -> Result<[u8; N]> {
        let start = elem_at
            .checked_mul(N)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        let end = start
            .checked_add(N)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        bytes
            .get(start..end)
            .ok_or_else(|| FrameError::Format("host bytes truncated".into()))?
            .try_into()
            .map_err(|_| FrameError::Format("host bytes width mismatch".into()))
    }

    #[cfg(target_endian = "little")]
    mod le_fast {
        /// 小端主机：把校验过长度的字节块整块 memcpy 进新建 `Vec<T>`，跳过逐元素坐标展开。
        /// 调用方保证：`block` 含 `numel * size_of::<T>()` 有效字节；`T: Copy` 且位模式无
        /// padding 敏感布局（f32 / f64）。
        pub(super) fn decode_block<T: Copy>(block: &[u8], numel: usize) -> Vec<T> {
            let stride = std::mem::size_of::<T>();
            let mut out = Vec::<T>::with_capacity(numel);
            // SAFETY: 容量已按 numel 预留；memcpy 覆写全部 numel 个 T 后再 set_len；
            // T: Copy 可比特复制，源 `block` 与新分配的 `out` 不重叠。
            unsafe {
                std::ptr::copy_nonoverlapping(
                    block.as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    numel * stride,
                );
                out.set_len(numel);
            }
            out
        }

        /// 小端主机：把连续 `&[T]` 视图成字节切片，一次批量 memcpy 替代逐元素写入。
        /// `T: Copy` 且位模式无 padding 敏感布局（f32 / f64）。
        pub(super) fn as_bytes<T: Copy>(elems: &[T]) -> &[u8] {
            // SAFETY: elems 为有效连续切片；T: Copy 可比特复制；字节长度即 size_of_val；u8 对齐要求更低。
            unsafe {
                std::slice::from_raw_parts(
                    elems.as_ptr() as *const u8,
                    std::mem::size_of_val(elems),
                )
            }
        }
    }

    impl HostScalar for f32 {
        const HOST_DTYPE: DType = DType::F32;

        fn scalar_bytes() -> usize {
            4
        }

        fn decode(bytes: &[u8], elem_at: usize) -> Result<Self> {
            Ok(f32::from_le_bytes(le_bytes::<4>(bytes, elem_at)?))
        }

        fn encode(self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.to_le_bytes());
        }

        fn decode_run(bytes: &[u8], offset: usize, numel: usize) -> Result<Vec<Self>> {
            let start = offset
                .checked_mul(4)
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            let end = numel
                .checked_mul(4)
                .and_then(|n| start.checked_add(n))
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            let block = bytes
                .get(start..end)
                .ok_or_else(|| FrameError::Format("host bytes truncated".into()))?;
            #[cfg(target_endian = "little")]
            {
                Ok(le_fast::decode_block(block, numel))
            }
            #[cfg(not(target_endian = "little"))]
            {
                Ok(block
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
        }

        fn encode_run(elems: &[Self], out: &mut Vec<u8>) {
            #[cfg(target_endian = "little")]
            {
                out.extend_from_slice(le_fast::as_bytes(elems));
            }
            #[cfg(not(target_endian = "little"))]
            {
                out.reserve(elems.len() * 4);
                for e in elems {
                    out.extend_from_slice(&e.to_le_bytes());
                }
            }
        }
    }

    impl HostScalar for f64 {
        const HOST_DTYPE: DType = DType::F64;

        fn scalar_bytes() -> usize {
            8
        }

        fn decode(bytes: &[u8], elem_at: usize) -> Result<Self> {
            Ok(f64::from_le_bytes(le_bytes::<8>(bytes, elem_at)?))
        }

        fn encode(self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.to_le_bytes());
        }

        fn decode_run(bytes: &[u8], offset: usize, numel: usize) -> Result<Vec<Self>> {
            let start = offset
                .checked_mul(8)
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            let end = numel
                .checked_mul(8)
                .and_then(|n| start.checked_add(n))
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            let block = bytes
                .get(start..end)
                .ok_or_else(|| FrameError::Format("host bytes truncated".into()))?;
            #[cfg(target_endian = "little")]
            {
                Ok(le_fast::decode_block(block, numel))
            }
            #[cfg(not(target_endian = "little"))]
            {
                Ok(block
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect())
            }
        }

        fn encode_run(elems: &[Self], out: &mut Vec<u8>) {
            #[cfg(target_endian = "little")]
            {
                out.extend_from_slice(le_fast::as_bytes(elems));
            }
            #[cfg(not(target_endian = "little"))]
            {
                out.reserve(elems.len() * 8);
                for e in elems {
                    out.extend_from_slice(&e.to_le_bytes());
                }
            }
        }
    }

    /// 行主序物化向量：参考内核把视图展开成连续元素序列，计算后再编码回视图。
    pub(crate) struct Slice<E> {
        pub(crate) dims: Vec<usize>,
        pub(crate) elems: Vec<E>,
    }

    impl<E> Slice<E> {
        pub(crate) fn numel(&self) -> usize {
            self.elems.len()
        }
    }

    /// 坐标 → 行主序扁平下标。
    fn row_major_index(dims: &[usize], coord: &[usize]) -> usize {
        let mut flat = 0;
        let mut stride = 1;
        for (d, c) in dims.iter().zip(coord).rev() {
            flat += c * stride;
            stride *= d;
        }
        flat
    }

    /// 扁平下标 → 行主序坐标，写入复用的坐标缓冲；避免逐元素新建 `Vec`。
    fn unroll_into(dims: &[usize], flat: usize, coord: &mut [usize]) {
        let mut rest = flat;
        for (i, d) in dims.iter().enumerate().rev() {
            coord[i] = rest % d;
            rest /= d;
        }
    }

    /// 沿 `axis` 取 `[lo, hi)` 段，物化连续行主序副本；输出维度仅该轴变为 `hi − lo`。
    pub(crate) fn split_slice<E: HostScalar>(
        src: &Slice<E>,
        axis: usize,
        lo: usize,
        hi: usize,
    ) -> Result<Slice<E>> {
        if axis >= src.dims.len() {
            return Err(FrameError::InvalidState(format!(
                "split: axis {axis} out of rank {}",
                src.dims.len()
            )));
        }
        if lo > hi || hi > src.dims[axis] {
            return Err(FrameError::shape_mismatch(&[src.dims[axis]], &[hi - lo]));
        }
        let mut out_dims = src.dims.clone();
        out_dims[axis] = hi - lo;
        let out_numel = out_dims.iter().product();
        let mut coord = vec![0usize; src.dims.len()];
        let mut elems = Vec::with_capacity(out_numel);
        for flat in 0..out_numel {
            unroll_into(&out_dims, flat, &mut coord);
            coord[axis] += lo;
            let src_flat = row_major_index(&src.dims, &coord);
            elems.push(src.elems[src_flat]);
            coord[axis] -= lo;
        }
        Ok(Slice {
            dims: out_dims,
            elems,
        })
    }

    /// Split 反传：把段梯度 `gout` 回填到原形状 `src_dims` 的 `[lo, hi)` 区间，轴外其余位置填零。
    /// `gout` 形状除轴维为 `hi − lo` 外与原张量对齐；返回与原张量同形的梯度。
    pub(crate) fn split_grad_put<E: HostScalar>(
        gout: &Slice<E>,
        src_dims: &[usize],
        axis: usize,
        lo: usize,
        hi: usize,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if axis >= src_dims.len() {
            return Err(FrameError::InvalidState(format!(
                "split grad: axis {axis} out of rank {}",
                src_dims.len()
            )));
        }
        if gout.dims[axis] != hi - lo {
            return Err(mismatch(&[gout.dims[axis]], &[hi - lo]));
        }
        for (i, (g, s)) in gout.dims.iter().zip(src_dims.iter()).enumerate() {
            if i != axis && g != s {
                return Err(mismatch(&gout.dims, src_dims));
            }
        }
        let numel: usize = src_dims.iter().product();
        let mut out = vec![E::zero(); numel];
        let mut coord = vec![0usize; src_dims.len()];
        for flat in 0..gout.elems.len() {
            unroll_into(&gout.dims, flat, &mut coord);
            coord[axis] += lo;
            let src_flat = row_major_index(src_dims, &coord);
            out[src_flat] = gout.elems[flat];
            coord[axis] -= lo;
        }
        Ok((src_dims.to_vec(), out))
    }

    /// 段表驱动列切：二维宽向量 `[rows, width]` 按八段 `(lo, hi)` 列区间逐段物化。
    ///
    /// 输出顺序对齐段表（`MIMO_BLOCK_SEGS`）；各段保持 `[rows, hi − lo]` 展平形态，
    /// 段内 head / rank / state 维 reshape 与头维广播由编排层重排（D3b 口径见台账）。
    #[allow(dead_code)] // D3a 八段列切前置件；P1-D4 序列前向编排接线时调用。
    pub(crate) fn split_projections<E: HostScalar>(
        src: &Slice<E>,
        segs: &[(usize, usize)],
    ) -> Result<Vec<Slice<E>>> {
        if src.dims.len() != 2 {
            return Err(mismatch(&[2], &src.dims));
        }
        segs.iter()
            .map(|&(lo, hi)| split_slice(src, 1, lo, hi))
            .collect()
    }

    /// 元素守恒重排：行主序元素顺序不变，仅重设维度；元素总数不符拒绝。
    ///
    /// 支撑 x/z `[L, d_inner] → [L, N, H]`、B/C `[L, R·G·S] → [L, R, G, S]` 等段内 reshape。
    #[allow(dead_code)] // D3c 段内重排前置件；P1-D4 序列前向编排接线时调用。
    pub(crate) fn reshape<E: HostScalar>(src: &Slice<E>, dims: &[usize]) -> Result<Slice<E>> {
        Shape::new(&src.dims).reshape(dims)?;
        Ok(Slice {
            dims: dims.to_vec(),
            elems: src.elems.clone(),
        })
    }

    /// 沿 `axis` 把头维（源维 = 1）复制到 `size`；源维已等于 `size` 直通，其余不符拒绝。
    ///
    /// 对齐上游 `expand(-1, -1, nheads, -1)`：B/C 的 group 维、angles 的 head 维按头数广播。
    #[allow(dead_code)] // D3c 头维广播前置件；P1-D4 序列前向编排接线时调用。
    pub(crate) fn expand_axis<E: HostScalar>(
        src: &Slice<E>,
        axis: usize,
        size: usize,
    ) -> Result<Slice<E>> {
        if axis >= src.dims.len() {
            return Err(FrameError::InvalidState(format!(
                "expand: axis {axis} out of rank {}",
                src.dims.len()
            )));
        }
        let cur = src.dims[axis];
        if cur != 1 && cur != size {
            return Err(FrameError::shape_mismatch(&[size], &[cur]));
        }
        if cur == size {
            return Ok(Slice {
                dims: src.dims.clone(),
                elems: src.elems.clone(),
            });
        }
        let mut out_dims = src.dims.clone();
        out_dims[axis] = size;
        let out_numel = out_dims.iter().product::<usize>();
        let mut coord = vec![0usize; src.dims.len()];
        let mut elems = Vec::with_capacity(out_numel);
        for flat in 0..out_numel {
            unroll_into(&out_dims, flat, &mut coord);
            let mut src_coord = coord.clone();
            src_coord[axis] = 0;
            let src_flat = row_major_index(&src.dims, &src_coord);
            elems.push(src.elems[src_flat]);
        }
        Ok(Slice {
            dims: out_dims,
            elems,
        })
    }

    /// MIMO 秩投影（权重 `w [H,R,P]`，对应 `mimo_x / mimo_z / mimo_o`）。
    ///
    /// - 展开：`x [L,H,P] → out [L,R,H,P]`，`out[l,r,h,p] = x[l,h,p]·w[h,r,p]`（秩维外积乘）。
    /// - 压缩：`x [L,R,H,P] → out [L,H,P]`，`out[l,h,p] = Σ_r x[l,r,h,p]·w[h,r,p]`（沿秩维乘加）。
    ///
    /// 输入秩决定方向；形状不符返回对账错误，不静默广播。
    pub(crate) fn mimo_rank_proj<E: HostScalar>(x: &Slice<E>, w: &Slice<E>) -> Result<Slice<E>> {
        if w.dims.len() != 3 {
            return Err(mismatch(&[3], &w.dims));
        }
        let (h, r, p) = (w.dims[0], w.dims[1], w.dims[2]);
        match x.dims.len() {
            3 => {
                let (l, xh, xp) = (x.dims[0], x.dims[1], x.dims[2]);
                if (xh, xp) != (h, p) {
                    return Err(mismatch(&[l, h, p], &x.dims));
                }
                let out_dims = vec![l, r, h, p];
                let mut coord = vec![0usize; 4];
                let mut elems = Vec::with_capacity(out_dims.iter().product());
                for flat in 0..elems.capacity() {
                    unroll_into(&out_dims, flat, &mut coord);
                    let [ll, rr, hh, pp] = coord[..] else {
                        unreachable!()
                    };
                    let xv = x.elems[row_major_index(&x.dims, &[ll, hh, pp])];
                    let wv = w.elems[row_major_index(&w.dims, &[hh, rr, pp])];
                    elems.push(xv * wv);
                }
                Ok(Slice {
                    dims: out_dims,
                    elems,
                })
            }
            4 => {
                let (l, xr, xh, xp) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                if (xr, xh, xp) != (r, h, p) {
                    return Err(mismatch(&[l, r, h, p], &x.dims));
                }
                let out_dims = vec![l, h, p];
                let mut coord = vec![0usize; 3];
                let mut elems = Vec::with_capacity(out_dims.iter().product());
                for flat in 0..elems.capacity() {
                    unroll_into(&out_dims, flat, &mut coord);
                    let [ll, hh, pp] = coord[..] else {
                        unreachable!()
                    };
                    let mut acc = E::zero();
                    for rr in 0..r {
                        let xv = x.elems[row_major_index(&x.dims, &[ll, rr, hh, pp])];
                        let wv = w.elems[row_major_index(&w.dims, &[hh, rr, pp])];
                        acc = acc + xv * wv;
                    }
                    elems.push(acc);
                }
                Ok(Slice {
                    dims: out_dims,
                    elems,
                })
            }
            rank => Err(FrameError::shape_mismatch(&[3, 4], &[rank])),
        }
    }

    /// MIMO 秩投影反向：返回 `(grad_x, grad_w)`，几何口径对齐 [`mimo_rank_proj`]。
    ///
    /// - 展开态 `x[L,H,P]`：`grad_x` 沿秩 `R` 归约，`grad_w` 沿序列 `L` 归约；
    /// - 压缩态 `x[L,R,H,P]`：`grad_x` 逐元素乘权重，`grad_w` 沿序列 `L` 归约。
    pub(crate) fn mimo_rank_proj_grad<E: HostScalar>(
        gout: &Slice<E>,
        x: &Slice<E>,
        w: &Slice<E>,
    ) -> Result<(Slice<E>, Slice<E>)> {
        if w.dims.len() != 3 {
            return Err(mismatch(&[3], &w.dims));
        }
        let (h, r, p) = (w.dims[0], w.dims[1], w.dims[2]);
        match x.dims.len() {
            3 => {
                let (l, xh, xp) = (x.dims[0], x.dims[1], x.dims[2]);
                if (xh, xp) != (h, p) {
                    return Err(mismatch(&[l, h, p], &x.dims));
                }
                if gout.dims != vec![l, r, h, p] {
                    return Err(mismatch(&gout.dims, &[l, r, h, p]));
                }
                let mut gx = vec![E::zero(); l * h * p];
                let mut gw = vec![E::zero(); h * r * p];
                for ll in 0..l {
                    for rr in 0..r {
                        for hh in 0..h {
                            for pp in 0..p {
                                let gv = gout.elems[row_major_index(&gout.dims, &[ll, rr, hh, pp])];
                                let wv = w.elems[row_major_index(&w.dims, &[hh, rr, pp])];
                                let xv = x.elems[row_major_index(&x.dims, &[ll, hh, pp])];
                                let gi = row_major_index(&x.dims, &[ll, hh, pp]);
                                let wi = row_major_index(&w.dims, &[hh, rr, pp]);
                                gx[gi] = gx[gi] + gv * wv;
                                gw[wi] = gw[wi] + gv * xv;
                            }
                        }
                    }
                }
                Ok((
                    Slice {
                        dims: x.dims.clone(),
                        elems: gx,
                    },
                    Slice {
                        dims: w.dims.clone(),
                        elems: gw,
                    },
                ))
            }
            4 => {
                let (l, xr, xh, xp) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                if (xr, xh, xp) != (r, h, p) {
                    return Err(mismatch(&[l, r, h, p], &x.dims));
                }
                if gout.dims != vec![l, h, p] {
                    return Err(mismatch(&gout.dims, &[l, h, p]));
                }
                let mut gx = vec![E::zero(); l * r * h * p];
                let mut gw = vec![E::zero(); h * r * p];
                for ll in 0..l {
                    for rr in 0..r {
                        for hh in 0..h {
                            for pp in 0..p {
                                let gv = gout.elems[row_major_index(&gout.dims, &[ll, hh, pp])];
                                let wv = w.elems[row_major_index(&w.dims, &[hh, rr, pp])];
                                let xv = x.elems[row_major_index(&x.dims, &[ll, rr, hh, pp])];
                                let gi = row_major_index(&x.dims, &[ll, rr, hh, pp]);
                                let wi = row_major_index(&w.dims, &[hh, rr, pp]);
                                gx[gi] = gv * wv;
                                gw[wi] = gw[wi] + gv * xv;
                            }
                        }
                    }
                }
                Ok((
                    Slice {
                        dims: x.dims.clone(),
                        elems: gx,
                    },
                    Slice {
                        dims: w.dims.clone(),
                        elems: gw,
                    },
                ))
            }
            rank => Err(FrameError::shape_mismatch(&[3, 4], &[rank])),
        }
    }

    /// MIMO 门控压缩组合（单 token 步进，对齐上游非 outproj_norm fused 路径）。
    ///
    /// - 输入：`out_r [R,N,H]`（扫描未门控输出）、`z [N,H]`、`zproj [R,N,H]`（`mimo_z`）、
    ///   `oproj [R,N,H]`（`mimo_o`）。
    /// - 逐分量（固定 `r,n,h`）：`z_r = z[n,h]·zproj[r,n,h]`；`gate = silu(z_r)`；
    ///   `gated = out_r[r,n,h]·gate`；`out[n,h] = Σ_r gated[r,n,h]·oproj[r,n,h]`。
    ///
    /// z 的秩展开、SiLU 门控与 `mimo_o` 沿秩压缩在此固化为一个参考 oracle；形状不符返回
    /// 对账错误，不静默广播。outproj_norm 路径下的 gated RMSNorm 门控不在本槽。
    pub(crate) fn mimo_gate<E: HostScalar>(
        out_r: &Slice<E>,
        z: &Slice<E>,
        zproj: &Slice<E>,
        oproj: &Slice<E>,
    ) -> Result<Slice<E>> {
        if out_r.dims.len() != 3 {
            return Err(mismatch(&[3], &out_r.dims));
        }
        let (r, n, h) = (out_r.dims[0], out_r.dims[1], out_r.dims[2]);
        if z.dims != vec![n, h] {
            return Err(mismatch(&[n, h], &z.dims));
        }
        for (name, tens) in [("zproj", zproj), ("oproj", oproj)] {
            if tens.dims != vec![r, n, h] {
                return Err(mismatch(&[r, n, h], &tens.dims));
            }
            let _ = name;
        }
        let idx3 = |rr: usize, nn: usize, hh: usize| (rr * n + nn) * h + hh;
        let idx2 = |nn: usize, hh: usize| nn * h + hh;
        let mut elems = vec![E::zero(); n * h];
        for nn in 0..n {
            for hh in 0..h {
                let mut acc = E::zero();
                for rr in 0..r {
                    let z_r = z.elems[idx2(nn, hh)] * zproj.elems[idx3(rr, nn, hh)];
                    let gate = silu_value(z_r);
                    let gated = out_r.elems[idx3(rr, nn, hh)] * gate;
                    acc = acc + gated * oproj.elems[idx3(rr, nn, hh)];
                }
                elems[idx2(nn, hh)] = acc;
            }
        }
        Ok(Slice {
            dims: vec![n, h],
            elems,
        })
    }

    /// MimoGate 反向四槽梯度：`[dout_r, dz, dzproj, doproj]`，与入边同序。
    pub(crate) type MimoGateGrads<E> = (Vec<E>, Vec<E>, Vec<E>, Vec<E>);

    /// 门控秩压缩反传：`z_r=z·zproj`，`gate=σ(z_r)`，`gated=out_r·gate`。
    /// `dout_r=gout·gate·oproj`；`doproj=gout·gated`；
    /// `dz_r=gout·out_r·oproj·σ'(z_r)`；`dz=Σ_r dz_r·zproj`；`dzproj=dz_r·z`。
    /// `dz` 沿秩维归约（与前向 Σ_r 压缩对称）。
    pub(crate) fn mimo_gate_grad<E: HostScalar>(
        gout: &Slice<E>,
        out_r: &Slice<E>,
        z: &Slice<E>,
        zproj: &Slice<E>,
        oproj: &Slice<E>,
    ) -> Result<MimoGateGrads<E>> {
        let (r, n, h) = (out_r.dims[0], out_r.dims[1], out_r.dims[2]);
        if gout.dims != vec![n, h] {
            return Err(mismatch(&[n, h], &gout.dims));
        }
        if z.dims != vec![n, h] {
            return Err(mismatch(&[n, h], &z.dims));
        }
        for tens in [zproj, oproj] {
            if tens.dims != vec![r, n, h] {
                return Err(mismatch(&[r, n, h], &tens.dims));
            }
        }
        let idx3 = |rr: usize, nn: usize, hh: usize| (rr * n + nn) * h + hh;
        let idx2 = |nn: usize, hh: usize| nn * h + hh;
        let zero = E::zero();
        let one = E::one();
        let mut dout_r = vec![zero; r * n * h];
        let mut dz = vec![zero; n * h];
        let mut dzproj = vec![zero; r * n * h];
        let mut doproj = vec![zero; r * n * h];
        for nn in 0..n {
            for hh in 0..h {
                let g = gout.elems[idx2(nn, hh)];
                let z_v = z.elems[idx2(nn, hh)];
                for rr in 0..r {
                    let i = idx3(rr, nn, hh);
                    let z_r = z_v * zproj.elems[i];
                    let gate = silu_value(z_r);
                    let gated = out_r.elems[i] * gate;
                    dout_r[i] = g * gate * oproj.elems[i];
                    doproj[i] = g * gated;
                    let sig = one / (one + (-z_r).exp());
                    let deriv = sig * (one + z_r * (one - sig));
                    let dz_r = g * out_r.elems[i] * oproj.elems[i] * deriv;
                    dzproj[i] = dz_r * z_v;
                    dz[idx2(nn, hh)] = dz[idx2(nn, hh)] + dz_r * zproj.elems[i];
                }
            }
        }
        Ok((dout_r, dz, dzproj, doproj))
    }

    /// MIMO 单 token 步进权重槽（物理轴序 `[N,R,*]` 由编排内置换到内核槽位 `[R,N,*]`）。
    #[allow(dead_code)] // P1-B host 编排聚合槽；P1-C 层内逐 token 循环接线时由 nn 层实例装配。
    pub(crate) struct MimoWeights<E> {
        pub dt_bias: Slice<E>,
        pub d: Slice<E>,
        pub b_norm_w: Slice<E>,
        pub c_norm_w: Slice<E>,
        pub mimo_x: Slice<E>,
        pub mimo_z: Slice<E>,
        pub mimo_o: Slice<E>,
    }

    /// MIMO 递归状态四件（读入 / 产出），形状见台账 §28.16。
    #[allow(dead_code)] // P1-B host 编排状态槽；P1-C 层内逐 token 循环栈上流转时装配。
    pub(crate) struct MimoStateHost<E> {
        pub angle: Slice<E>,
        pub ssm: Slice<E>,
        pub k: Slice<E>,
        pub v: Slice<E>,
    }

    /// 三维 `[N,R,H] → [R,N,H]` 秩维轴置换：物理参数秩维在第 1 轴，喂 scan / gate 内核前
    /// 秩维提到第 0 轴（对齐上游 `rearrange "h r p -> r h p"`）。元素落新连续行主序。
    fn transpose_01_3d<E: HostScalar>(src: &Slice<E>) -> Result<Slice<E>> {
        if src.dims.len() != 3 {
            return Err(mismatch(&[3], &src.dims));
        }
        let (n, r, h) = (src.dims[0], src.dims[1], src.dims[2]);
        let mut elems = vec![E::zero(); n * r * h];
        for ni in 0..n {
            for ri in 0..r {
                for hi in 0..h {
                    let from = (ni * r + ri) * h + hi;
                    let to = (ri * n + ni) * h + hi;
                    elems[to] = src.elems[from];
                }
            }
        }
        Ok(Slice {
            dims: vec![r, n, h],
            elems,
        })
    }

    /// P1-B 单 token 全链 host 编排（台账 §28.17）：预处理三槽 → B/C RMSNorm → RoPE halved
    /// → 秩维轴序置换 → [`mimo_scan`] 步进 → [`mimo_gate`] 门控压缩；状态经 `st` 读入并回写。
    ///
    /// 输入段（单 token）：`x [N,H]`、`z [N,H]`、`b_raw [R,N,S]`、`c_raw [R,N,S]`、
    /// `dd_dt [N]`、`dd_a [N]`、`trap_raw [N]`、`angles [N,Rd]`。
    /// 输出：`y [N,H]` 与新四件状态。`bias_q/bias_k` 未入 RoPE 槽（P2），本编排按无 bias 口径。
    #[allow(dead_code)] // P1-B 单 token host 编排原型；P1-C 接层内逐 token 循环前仅夹具引用。
    #[allow(clippy::too_many_arguments)] // 八段输入 + 权重槽 + 状态槽按上游 step() 契约固定拆槽。
    pub(crate) fn mimo_step<E: HostScalar>(
        x: &Slice<E>,
        z: &Slice<E>,
        b_raw: &Slice<E>,
        c_raw: &Slice<E>,
        dd_dt: &Slice<E>,
        dd_a: &Slice<E>,
        trap_raw: &Slice<E>,
        angles: &Slice<E>,
        w: &MimoWeights<E>,
        st: &MimoStateHost<E>,
        a_floor: E,
    ) -> Result<(Slice<E>, MimoStateHost<E>)> {
        let n = x.dims[0];

        // 预处理：A = clamp_max(−heavy_tail(dd_a), −a_floor)；DT = softplus(dd_dt + dt_bias)；
        // trap = sigmoid(dd_trap)。
        let heavy = heavy_tail(dd_a);
        let neg_floor = -a_floor;
        let a: Vec<E> = heavy
            .iter()
            .map(|&ht| {
                let neg = -ht;
                if neg > neg_floor {
                    neg_floor
                } else {
                    neg
                }
            })
            .collect();
        let dt_pre: Vec<E> = dd_dt
            .elems
            .iter()
            .zip(w.dt_bias.elems.iter())
            .map(|(&dv, &bias)| dv + bias)
            .collect();
        let dt_pre = Slice {
            dims: dd_dt.dims.clone(),
            elems: dt_pre,
        };
        let dt = softplus(&dt_pre);
        let trap = sigmoid(trap_raw);

        // B/C RMSNorm（归一化末维 = d_state）。
        let eps = E::from_f64(1e-5);
        let b_e = rms_norm(b_raw, &w.b_norm_w, eps)?;
        let c_e = rms_norm(c_raw, &w.c_norm_w, eps)?;
        let b_norm = Slice {
            dims: b_raw.dims.clone(),
            elems: b_e,
        };
        let c_norm = Slice {
            dims: c_raw.dims.clone(),
            elems: c_e,
        };

        // RoPE halved：q=C、k=B；MIMO 不走 pairwise，K 侧无 conjugate（P2 待属性通道透传）。
        let dt_s = Slice {
            dims: vec![n],
            elems: dt,
        };
        let (c_rot, b_rot, angle_new) =
            rope(&c_norm, &b_norm, &st.angle, angles, &dt_s, false, false)?;

        // 秩维轴序置换：mimo_x/z/o `[N,R,H] → [R,N,H]`。
        let xproj = transpose_01_3d(&w.mimo_x)?;
        let zproj = transpose_01_3d(&w.mimo_z)?;
        let oproj = transpose_01_3d(&w.mimo_o)?;

        // scan 梯形三项步进。
        let a_s = Slice {
            dims: vec![n],
            elems: a,
        };
        let trap_s = Slice {
            dims: vec![n],
            elems: trap,
        };
        let ((ssm_dims, ssm_e), (out_dims, out_r_e)) = mimo_scan(
            &st.ssm, x, &xproj, &b_rot, &st.k, &st.v, &c_rot, &a_s, &dt_s, &trap_s, &w.d,
        )?;
        let out_r = Slice {
            dims: out_dims,
            elems: out_r_e,
        };
        let y = mimo_gate(&out_r, z, &zproj, &oproj)?;

        // 状态回写：angle←angle_new、ssm←new_ssm、k←b_rot、v←x。
        let new_st = MimoStateHost {
            angle: angle_new,
            ssm: Slice {
                dims: ssm_dims,
                elems: ssm_e,
            },
            k: b_rot,
            v: Slice {
                dims: x.dims.clone(),
                elems: x.elems.clone(),
            },
        };
        Ok((y, new_st))
    }

    /// 取序列张量 `[L, ...]` 第 `ti` 个 token 的连续子块，去掉首轴；行主序下该行元素连续。
    fn token<E: HostScalar>(src: &Slice<E>, ti: usize) -> Result<Slice<E>> {
        if src.dims.is_empty() {
            return Err(mismatch(&[1], &[]));
        }
        let row: usize = src.dims[1..].iter().product();
        if ti >= src.dims[0] {
            return Err(FrameError::InvalidState("token slice out of range".into()));
        }
        let start = ti * row;
        let elems = src.elems[start..start + row].to_vec();
        Ok(Slice {
            dims: src.dims[1..].to_vec(),
            elems,
        })
    }

    /// P1-C 序列循环编排（台账 §28.17 P1-C）：对整段序列 `[L, ...]` 逐 token 切片，栈上流转
    /// [`MimoStateHost`] 调 [`mimo_step`]，收集 `y [L,N,H]` 并返回末态。状态在函数内 owned
    /// 流转，不改 `Layer` 契约；增量推理跨调用缓存入出参仍属 P2。
    ///
    /// 序列段形状：`x/z [L,N,H]`、`b_raw/c_raw [L,R,N,S]`、`dd_dt/dd_a/trap_raw [L,N]`、
    /// `angles [L,N,Rd]`；权重槽与初始状态同 [`mimo_step`]。
    #[allow(dead_code)] // P1-C 序列循环原型；层前向接线随 MIMO Block 八段切段路径落地。
    #[allow(clippy::too_many_arguments)] // 八段序列 + 权重槽 + 初始状态按上游 step() 序列契约固定拆槽。
    pub(crate) fn mimo_step_seq<E: HostScalar>(
        x: &Slice<E>,
        z: &Slice<E>,
        b_raw: &Slice<E>,
        c_raw: &Slice<E>,
        dd_dt: &Slice<E>,
        dd_a: &Slice<E>,
        trap_raw: &Slice<E>,
        angles: &Slice<E>,
        w: &MimoWeights<E>,
        init: MimoStateHost<E>,
        a_floor: E,
    ) -> Result<(Slice<E>, MimoStateHost<E>)> {
        let l = x.dims[0];
        let n = x.dims[1];
        let h = x.dims[2];
        let mut y_elems = Vec::with_capacity(l * n * h);
        let mut state = init;
        for ti in 0..l {
            let xt = token(x, ti)?;
            let zt = token(z, ti)?;
            let bt = token(b_raw, ti)?;
            let ct = token(c_raw, ti)?;
            let ddt = token(dd_dt, ti)?;
            let dda = token(dd_a, ti)?;
            let trt = token(trap_raw, ti)?;
            let ang = token(angles, ti)?;
            let (yt, nxt) = mimo_step(
                &xt, &zt, &bt, &ct, &ddt, &dda, &trt, &ang, w, &state, a_floor,
            )?;
            y_elems.extend_from_slice(&yt.elems);
            state = nxt;
        }
        Ok((
            Slice {
                dims: vec![l, n, h],
                elems: y_elems,
            },
            state,
        ))
    }

    /// D4 序列前向装配（台账 §28.21 D4）：把八段展平 `[L, width]` 投影段按上游口径重排到
    /// [`mimo_step_seq`] 契约形状，跑完整段递归扫描与门控压缩。
    ///
    /// 段序对齐 `MIMO_BLOCK_SEGS`：`z, x, B, C, dd_dt, dd_A, trap, angles`。重排口径
    /// （ngroups = 1）：
    /// - z/x `[L, N·H] → [L, N, H]`；
    /// - B/C `[L, R·S] → [L, R, 1, S]` 再 group 维复制到 N → `[L, R, N, S]`；
    /// - dd_dt/dd_A/trap `[L, N]` 直通；
    /// - angles `[L, Rd] → [L, 1, Rd]` 再头维复制到 N → `[L, N, Rd]`。
    ///
    /// `w` 权重槽与初始状态同 [`mimo_step`]；返回 `y [L, N, H]` 与末态。ngroups > 1 的
    /// group-head 对齐、`bias_q/bias_k` 前置加法仍属 P2 残余，不在本装配内展开。
    #[allow(dead_code)] // D4 序列前向装配；层 forward_one stateful 通道（D5）落地后接线。
    #[allow(clippy::too_many_arguments)] // 八段 + 几何 + 权重 + 状态按上游 step() 序列契约固定拆槽。
    pub(crate) fn mimo_block_seq<E: HostScalar>(
        parts: &[Slice<E>],
        head: usize,
        rank: usize,
        state: usize,
        headdim: usize,
        rope_angles: usize,
        w: &MimoWeights<E>,
        init: MimoStateHost<E>,
        a_floor: E,
    ) -> Result<(Slice<E>, MimoStateHost<E>)> {
        if parts.len() != MIMO_BLOCK_SEG_COUNT {
            return Err(FrameError::shape_mismatch(
                &[MIMO_BLOCK_SEG_COUNT],
                &[parts.len()],
            ));
        }
        let l = parts[0].dims[0];
        let widths = [
            head * headdim,
            head * headdim,
            rank * state,
            rank * state,
            head,
            head,
            head,
            rope_angles,
        ];
        for (part, &want) in parts.iter().zip(widths.iter()) {
            if part.dims.len() != 2 || part.dims[1] != want {
                return Err(FrameError::shape_mismatch(&[want], &part.dims));
            }
        }

        let z = reshape(&parts[0], &[l, head, headdim])?;
        let x = reshape(&parts[1], &[l, head, headdim])?;
        let b = expand_axis(&reshape(&parts[2], &[l, rank, 1, state])?, 2, head)?;
        let c = expand_axis(&reshape(&parts[3], &[l, rank, 1, state])?, 2, head)?;
        let angles = expand_axis(&reshape(&parts[7], &[l, 1, rope_angles])?, 1, head)?;

        mimo_step_seq(
            &x, &z, &b, &c, &parts[4], &parts[5], &parts[6], &angles, w, init, a_floor,
        )
    }

    /// 从视图解码为物化向量；尊重步长与元素偏移。设备侧不透明存储在此显式拒绝。
    pub(crate) fn read_view<E: HostScalar>(view: &TensorView) -> Result<Slice<E>> {
        let bytes = view.storage().host_bytes().ok_or_else(|| {
            FrameError::InvalidState("reference kernel cannot read foreign (device) storage".into())
        })?;
        let numel = view.numel_checked()?;
        let dims = view.shape().dims().to_vec();
        let offset = view.elem_offset();
        let vdtype = view.dtype();
        // 行主序连续快速路径：批量解码，跳过逐元素坐标展开 / 步长换算 / 单元素边界检查。
        // 仅限行主序：列主序连续的物理顺序不同，须走下方通用坐标路径以保持行主序物化。
        if view.layout() == crate::shape::MemoryLayout::RowMajor && view.is_contiguous() {
            let elems = if vdtype == E::HOST_DTYPE {
                E::decode_run(bytes, offset, numel)?
            } else {
                // 窄化存储（F16 / BF16 等）解码进同精度计算轨：按存储 dtype 经
                // [`DType::decode_host_f64`] 解到 f64 再窄化到 `E`，不按 `E` 宽度误读字节。
                (0..numel)
                    .map(|i| decode_elem(vdtype, bytes, offset + i))
                    .collect::<Result<Vec<_>>>()?
            };
            return Ok(Slice { dims, elems });
        }
        let strides = view.strides();
        let mut coord = vec![0usize; dims.len()];
        let mut elems = Vec::with_capacity(numel);
        for flat in 0..numel {
            unroll_into(&dims, flat, &mut coord);
            let elem_at = offset
                .checked_add(strides.offset_checked(&coord)?)
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            elems.push(decode_elem(vdtype, bytes, elem_at)?);
        }
        Ok(Slice { dims, elems })
    }

    /// 按存储 dtype 解单元素到计算轨标量；存储精度与计算精度不同时经 f64 中转窄化。
    fn decode_elem<E: HostScalar>(dtype: DType, bytes: &[u8], elem_at: usize) -> Result<E> {
        let value = dtype.decode_host_f64(bytes, elem_at)?;
        Ok(E::from_f64(value))
    }

    /// 物化向量编码为连续行主序视图，归属给定设备。
    pub(crate) fn write_view<E: HostScalar>(
        dims: &[usize],
        elems: &[E],
        device: DeviceId,
    ) -> Result<TensorView> {
        let mut bytes = Vec::with_capacity(elems.len() * E::scalar_bytes());
        E::encode_run(elems, &mut bytes);
        let storage = Storage::from_host(bytes, E::HOST_DTYPE, device);
        TensorView::contiguous(storage, Shape::new(dims))
    }

    fn mismatch(expected: &[usize], actual: &[usize]) -> FrameError {
        FrameError::shape_mismatch(expected, actual)
    }

    pub(crate) fn arity(op: &str, expected: usize, actual: usize) -> FrameError {
        FrameError::InvalidState(format!("{op}: expected {expected} inputs, got {actual}"))
    }

    /// 二维矩阵乘 `[M, K] × [K, N] → [M, N]`（行主序）。
    ///
    /// 循环序 `i-p-j`：内沿 `j` 连续访问 B 行与输出行，避免 B 列跨步 gather 与下标重算。
    pub(crate) fn matmul<E: HostScalar>(a: &Slice<E>, b: &Slice<E>) -> Result<Vec<E>> {
        if a.dims.len() != 2 || b.dims.len() != 2 {
            return Err(mismatch(&[2, 2], &[a.dims.len(), b.dims.len()]));
        }
        let (m, k) = (a.dims[0], a.dims[1]);
        let (k2, n) = (b.dims[0], b.dims[1]);
        if k != k2 {
            return Err(mismatch(&[k, n], &[k2, n]));
        }
        let zero = E::zero();
        let mut out = vec![zero; m * n];
        for i in 0..m {
            let a_row = &a.elems[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for p in 0..k {
                let ap = a_row[p];
                let b_row = &b.elems[p * n..(p + 1) * n];
                for (o, &bp) in out_row.iter_mut().zip(b_row.iter()) {
                    *o = *o + ap * bp;
                }
            }
        }
        Ok(out)
    }

    /// 矩阵向量乘 `[M, K] × [K] → [M]`（行主序）；向量按一维读取，不做二维 N=1 展开。
    pub(crate) fn gemv<E: HostScalar>(a: &Slice<E>, x: &Slice<E>) -> Result<(Vec<usize>, Vec<E>)> {
        if a.dims.len() != 2 || x.dims.len() != 1 {
            return Err(mismatch(&[2, 1], &[a.dims.len(), x.dims.len()]));
        }
        let (m, k) = (a.dims[0], a.dims[1]);
        if x.dims[0] != k {
            return Err(mismatch(&[k], &[x.dims[0]]));
        }
        let zero = E::zero();
        let mut out = vec![zero; m];
        for i in 0..m {
            let row = &a.elems[i * k..(i + 1) * k];
            let mut sum = zero;
            for p in 0..k {
                sum = sum + row[p] * x.elems[p];
            }
            out[i] = sum;
        }
        Ok((vec![m], out))
    }

    /// Gemv 反传 A 路：`out = A·x`，`grad_A[i,p] = gout[i]·x[p]`；gout `[M]`，x `[K]`，输出 `[M,K]`。
    pub(crate) fn gemv_grad_a<E: HostScalar>(
        gout: &Slice<E>,
        x: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if gout.dims.len() != 1 || x.dims.len() != 1 {
            return Err(mismatch(&[1], &[gout.dims.len(), x.dims.len()]));
        }
        let (m, k) = (gout.dims[0], x.dims[0]);
        let mut out = vec![E::zero(); m * k];
        for i in 0..m {
            for p in 0..k {
                out[i * k + p] = gout.elems[i] * x.elems[p];
            }
        }
        Ok((vec![m, k], out))
    }

    /// Gemv 反传 x 路：`grad_x[p] = Σ_i A[i,p]·gout[i]`；A `[M,K]`，gout `[M]`，输出 `[K]`。
    pub(crate) fn gemv_grad_x<E: HostScalar>(
        a: &Slice<E>,
        gout: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if a.dims.len() != 2 || gout.dims.len() != 1 {
            return Err(mismatch(&[2, 1], &[a.dims.len(), gout.dims.len()]));
        }
        let (m, k) = (a.dims[0], a.dims[1]);
        if gout.dims[0] != m {
            return Err(mismatch(&[m], &[gout.dims[0]]));
        }
        let mut out = vec![E::zero(); k];
        for p in 0..k {
            let mut acc = E::zero();
            for i in 0..m {
                acc = acc + a.elems[i * k + p] * gout.elems[i];
            }
            out[p] = acc;
        }
        Ok((vec![k], out))
    }

    /// 广播二元逐元素：尾部维度对齐，维度为 1 的一侧广播到另一侧。
    pub(crate) fn binary<E: HostScalar>(
        a: &Slice<E>,
        b: &Slice<E>,
        op: fn(E, E) -> E,
    ) -> Result<Slice<E>> {
        let out_dims = broadcast_dims(&a.dims, &b.dims)?;
        let out_numel = out_dims.iter().product();
        let mut out = Vec::with_capacity(out_numel);
        let mut coord = vec![0usize; out_dims.len()];
        for flat in 0..out_numel {
            unroll_into(&out_dims, flat, &mut coord);
            let x = index_broadcast(a, &coord)?;
            let y = index_broadcast(b, &coord)?;
            out.push(op(x, y));
        }
        Ok(Slice {
            dims: out_dims,
            elems: out,
        })
    }

    /// 一元逐元素：`x → op(x)`，形状不变。
    pub(crate) fn unary<E: HostScalar>(x: &Slice<E>, op: fn(E) -> E) -> Slice<E> {
        Slice {
            dims: x.dims.clone(),
            elems: x.elems.iter().map(|&v| op(v)).collect(),
        }
    }

    fn broadcast_dims(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
        Ok(Shape::new(a).broadcast(&Shape::new(b))?.dims().to_vec())
    }

    fn index_broadcast<E: Copy>(s: &Slice<E>, out_coord: &[usize]) -> Result<E> {
        let offset = out_coord.len() - s.dims.len();
        let coord: Vec<usize> = (0..s.dims.len())
            .map(|i| {
                if s.dims[i] == 1 {
                    0
                } else {
                    out_coord[offset + i]
                }
            })
            .collect();
        s.elems
            .get(row_major_index(&s.dims, &coord))
            .copied()
            .ok_or_else(|| FrameError::InvalidState("broadcast index out of range".into()))
    }

    /// 广播对齐：把两输入按尾部维度广播到同一输出形状，物化为等长连续向量（不算算子）。
    /// GPU 后端复用此对齐做逐元素派发；形状规则与 [`binary`] 完全一致。
    #[allow(dead_code)] // GPU 后端 marshalling 调用（metal feature 门控）
    pub(crate) fn broadcast_align<E: HostScalar>(
        a: &Slice<E>,
        b: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>, Vec<E>)> {
        let out_dims = broadcast_dims(&a.dims, &b.dims)?;
        let numel = out_dims.iter().product();
        let mut av = Vec::with_capacity(numel);
        let mut bv = Vec::with_capacity(numel);
        let mut coord = vec![0usize; out_dims.len()];
        for flat in 0..numel {
            unroll_into(&out_dims, flat, &mut coord);
            av.push(index_broadcast(a, &coord)?);
            bv.push(index_broadcast(b, &coord)?);
        }
        Ok((out_dims, av, bv))
    }

    /// SiLU 标量闭式：`x · sigmoid(x) = x / (1 + exp(−x))`。逐元素 helper 与组合内核共用，
    /// 避免在门控编排里拼第二份激活实现。
    pub(crate) fn silu_value<E: Float>(v: E) -> E {
        let one = E::one();
        v / (one + (-v).exp())
    }

    /// SiLU：`x · sigmoid(x)`。
    pub(crate) fn silu<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
        x.elems.iter().map(|&v| silu_value(v)).collect()
    }

    /// SiLU 反传：`∂out/∂x = σ(x)·(1 + x·(1 − σ(x)))`；`grad_x = grad_out · 该导数`。
    pub(crate) fn silu_grad<E: HostScalar>(x: &Slice<E>, grad_out: &Slice<E>) -> Vec<E> {
        let one = E::one();
        x.elems
            .iter()
            .zip(grad_out.elems.iter())
            .map(|(&v, &g)| {
                let sig = one / (one + (-v).exp());
                let deriv = sig * (one + v * (one - sig));
                g * deriv
            })
            .collect()
    }

    /// Softplus：`ln(1 + e^x)`，用于 `DT = softplus(dd_dt + dt_bias)`。
    pub(crate) fn softplus<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
        x.elems.iter().map(|&v| v.exp().ln_1p()).collect()
    }

    /// Sigmoid：`1 / (1 + e^{-x})`，用于 Mamba-3 `trap` 两端点门。
    pub(crate) fn sigmoid<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
        x.elems.iter().map(|&v| sigmoid_value(v)).collect()
    }

    /// 单元素 sigmoid；一元导数族复用同一闭式。
    fn sigmoid_value<E: HostScalar>(v: E) -> E {
        let one = E::one();
        one / (one + (-v).exp())
    }

    /// Sqrt 反传：`∂√x/∂x = 1/(2√x)`；`grad_x = gout/(2·√x)`。
    pub(crate) fn sqrt_grad<E: HostScalar>(x: &Slice<E>, gout: &Slice<E>) -> Vec<E> {
        let two = E::from_f64(2.0);
        x.elems
            .iter()
            .zip(gout.elems.iter())
            .map(|(&v, &g)| g / (two * v.sqrt()))
            .collect()
    }

    /// Recip 反传：`∂(1/x)/∂x = −1/x²`。
    pub(crate) fn recip_grad<E: HostScalar>(x: &Slice<E>, gout: &Slice<E>) -> Vec<E> {
        let one = E::one();
        x.elems
            .iter()
            .zip(gout.elems.iter())
            .map(|(&v, &g)| -g * one / (v * v))
            .collect()
    }

    /// Softplus 反传：`∂ln(1+eˣ)/∂x = σ(x)`。
    pub(crate) fn softplus_grad<E: HostScalar>(x: &Slice<E>, gout: &Slice<E>) -> Vec<E> {
        x.elems
            .iter()
            .zip(gout.elems.iter())
            .map(|(&v, &g)| g * sigmoid_value(v))
            .collect()
    }

    /// Sigmoid 反传：`σ'(x) = σ(x)(1 − σ(x))`。
    pub(crate) fn sigmoid_grad<E: HostScalar>(x: &Slice<E>, gout: &Slice<E>) -> Vec<E> {
        let one = E::one();
        x.elems
            .iter()
            .zip(gout.elems.iter())
            .map(|(&v, &g)| {
                let s = sigmoid_value(v);
                g * s * (one - s)
            })
            .collect()
    }

    /// Heavy-tail 反传：`x ≥ 0 → f' = 1`；`x < 0 → f' = 1/(1 − x)²`。
    pub(crate) fn heavy_tail_grad<E: HostScalar>(x: &Slice<E>, gout: &Slice<E>) -> Vec<E> {
        let one = E::one();
        x.elems
            .iter()
            .zip(gout.elems.iter())
            .map(|(&v, &g)| {
                if v >= E::zero() {
                    g
                } else {
                    g * one / (one - v) / (one - v)
                }
            })
            .collect()
    }

    /// Heavy-tail 激活（Mamba-3 数据依赖 `A`）：`x ≥ 0 → 1 + x`；`x < 0 → 1 / (1 − x)`。
    pub(crate) fn heavy_tail<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
        let one = E::one();
        x.elems
            .iter()
            .map(|&v| {
                if v >= E::zero() {
                    one + v
                } else {
                    one / (one - v)
                }
            })
            .collect()
    }

    /// 两端点线性混合（Mamba-3 trapezoidal 双端点）：`out = trap·cur + (1−trap)·prev`。
    /// 三输入按尾部维度广播对齐；`trap ∈ [0,1]`（上游经 sigmoid 产出）。与上游 TileLang
    /// kernel 的配对次序以参考档标准双端点插值为准，内核对账见台账边界登记。
    pub(crate) fn trap_mix<E: HostScalar>(
        trap: &Slice<E>,
        cur: &Slice<E>,
        prev: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        let out_dims = broadcast_dims(&trap.dims, &cur.dims)?;
        let out_dims = broadcast_dims(&out_dims, &prev.dims)?;
        let numel = out_dims.iter().product();
        let one = E::one();
        let mut out = Vec::with_capacity(numel);
        let mut coord = vec![0usize; out_dims.len()];
        for flat in 0..numel {
            unroll_into(&out_dims, flat, &mut coord);
            let t = index_broadcast(trap, &coord)?;
            let c = index_broadcast(cur, &coord)?;
            let p = index_broadcast(prev, &coord)?;
            out.push(t * c + (one - t) * p);
        }
        Ok((out_dims, out))
    }

    /// 归一化缺省 ε：层结构可在属性表配 eps，但擦除态内核接缝尚未透传属性（P2 类型化缓冲
    /// / 属性通道）；在此收口单一缺省值，删除散落的 `1e-5` 字面量。配置 eps 落地后改从算子
    /// 属性取本值作回退。
    pub(crate) const DEFAULT_NORM_EPS: f64 = 1e-5;

    /// RMS 归一化：`y = x / sqrt(mean(x²) + ε) · w`，按最后一维归约。
    pub(crate) fn rms_norm<E: HostScalar>(
        x: &Slice<E>,
        weight: &Slice<E>,
        eps: E,
    ) -> Result<Vec<E>> {
        if x.dims.is_empty() {
            return Err(mismatch(&[1], &[]));
        }
        let last = x.dims.len() - 1;
        let d = x.dims[last];
        if weight.dims.len() != 1 || weight.dims[0] != d {
            return Err(mismatch(&[d], &weight.dims));
        }
        let rows = x.numel() / d;
        let mut out = Vec::with_capacity(x.numel());
        let d_inv = E::one() / E::from_f64(d as f64);
        for row in 0..rows {
            let mut mean_sq = E::zero();
            let chunk = &x.elems[row * d..(row + 1) * d];
            for v in chunk {
                mean_sq = mean_sq + *v * *v;
            }
            let rms = (mean_sq * d_inv + eps).sqrt();
            for (j, v) in chunk.iter().enumerate() {
                out.push(*v / rms * weight.elems[j]);
            }
        }
        Ok(out)
    }

    /// 层归一化：`y = (x − mean) / sqrt(var + ε) · w`，按最后一维归约；无 bias（bias 留 P2）。
    pub(crate) fn layer_norm<E: HostScalar>(
        x: &Slice<E>,
        weight: &Slice<E>,
        eps: E,
    ) -> Result<Vec<E>> {
        if x.dims.is_empty() {
            return Err(mismatch(&[1], &[]));
        }
        let last = x.dims.len() - 1;
        let d = x.dims[last];
        if weight.dims.len() != 1 || weight.dims[0] != d {
            return Err(mismatch(&[d], &weight.dims));
        }
        let rows = x.numel() / d;
        let mut out = Vec::with_capacity(x.numel());
        let d_inv = E::one() / E::from_f64(d as f64);
        for row in 0..rows {
            let chunk = &x.elems[row * d..(row + 1) * d];
            let mut mean = E::zero();
            for &v in chunk {
                mean = mean + v;
            }
            mean = mean * d_inv;
            let mut var = E::zero();
            for &v in chunk {
                let diff = v - mean;
                var = var + diff * diff;
            }
            var = var * d_inv;
            let inv_std = E::one() / (var + eps).sqrt();
            for (j, &v) in chunk.iter().enumerate() {
                out.push((v - mean) * inv_std * weight.elems[j]);
            }
        }
        Ok(out)
    }

    /// Softmax：沿最后一维数值稳定归约（减行内最大值后 `exp / Σexp`）。
    pub(crate) fn softmax<E: HostScalar>(x: &Slice<E>) -> Result<Vec<E>> {
        if x.dims.is_empty() {
            return Err(mismatch(&[1], &[]));
        }
        let last = x.dims.len() - 1;
        let d = x.dims[last];
        let rows = x.numel() / d;
        let mut out = Vec::with_capacity(x.numel());
        let zero = E::zero();
        for row in 0..rows {
            let chunk = &x.elems[row * d..(row + 1) * d];
            let mut max = chunk[0];
            for &v in chunk {
                if v > max {
                    max = v;
                }
            }
            let base = out.len();
            let mut sum = zero;
            for &v in chunk {
                let e = (v - max).exp();
                out.push(e);
                sum = sum + e;
            }
            for e in &mut out[base..] {
                *e = *e / sum;
            }
        }
        Ok(out)
    }

    /// 注意力三输入几何对账：`q/k/v` 同形 `[L,H,Dh]`，2 维退化为单头 `[L,Dh]`。
    fn attn_geometry<E: HostScalar>(
        q: &Slice<E>,
        k: &Slice<E>,
        v: &Slice<E>,
    ) -> Result<(usize, usize, usize)> {
        if q.dims != k.dims || q.dims != v.dims {
            return Err(mismatch(&q.dims, &k.dims));
        }
        match q.dims.len() {
            2 => Ok((q.dims[0], 1, q.dims[1])),
            3 => Ok((q.dims[0], q.dims[1], q.dims[2])),
            other => Err(mismatch(&[2, 3], &[other])),
        }
    }

    /// 多头因果注意力参考前向：`q/k/v` 同形 `[L,H,Dh]`（2 维退化为单头 `[L,Dh]`）。
    ///
    /// `scores[t,i,h] = inv_sqrt_dh · Σ_d q[t,h,d]·k[i,h,d]`；`i>t` 因果屏蔽；沿键维 `i`
    /// softmax；`out[t,h,d] = Σ_i a[t,i,h]·v[i,h,d]`。投影权重梯度由上层 Matmul 反传覆盖，
    /// 本算子只产出注意力融合结果。
    pub(crate) fn attention<E: HostScalar>(
        q: &Slice<E>,
        k: &Slice<E>,
        v: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        let (seq, head, dh) = attn_geometry(q, k, v)?;
        let zero = E::zero();
        let neg = E::from_f64(-1e9);
        let inv_sqrt = E::from_f64(1.0 / (dh as f64).sqrt());
        let flat = |t: usize, h: usize, d: usize| (t * head + h) * dh + d;
        let mut out = vec![zero; seq * head * dh];
        for hh in 0..head {
            for t in 0..seq {
                let mut logits = vec![neg; seq];
                let mut max = neg;
                for i in 0..=t {
                    let mut s = zero;
                    for d in 0..dh {
                        s = s + q.elems[flat(t, hh, d)] * k.elems[flat(i, hh, d)];
                    }
                    s = s * inv_sqrt;
                    logits[i] = s;
                    if s > max {
                        max = s;
                    }
                }
                let mut sum = zero;
                let mut attn = vec![zero; seq];
                for i in 0..=t {
                    let e = (logits[i] - max).exp();
                    attn[i] = e;
                    sum = sum + e;
                }
                for a in attn[..=t].iter_mut() {
                    *a = *a / sum;
                }
                for d in 0..dh {
                    let mut o = zero;
                    for i in 0..=t {
                        o = o + attn[i] * v.elems[flat(i, hh, d)];
                    }
                    out[flat(t, hh, d)] = o;
                }
            }
        }
        Ok((q.dims.clone(), out))
    }

    /// 注意力反向：由 saved `q/k/v` 确定性重放注意力权重，回 `dq/dk/dv` 三槽。
    ///
    /// `dv[i,h,d] = Σ_{t≥i} a[t,i,h]·gout[t,h,d]`；`da[t,i,h] = Σ_d gout[t,h,d]·v[i,h,d]`；
    /// softmax 残差 `ds = a·(da − Σ_j a·da)`；`dq[t,h,d] = inv_sqrt Σ_i ds·k[i,h,d]`；
    /// `dk[i,h,d] = inv_sqrt Σ_{t≥i} ds·q[t,h,d]`。因果位 `i>t` 梯度置零。
    pub(crate) fn attention_grad<E: HostScalar>(
        q: &Slice<E>,
        k: &Slice<E>,
        v: &Slice<E>,
        gout: &Slice<E>,
    ) -> Result<(Vec<E>, Vec<E>, Vec<E>)> {
        let (seq, head, dh) = attn_geometry(q, k, v)?;
        if gout.dims != q.dims {
            return Err(mismatch(&q.dims, &gout.dims));
        }
        let zero = E::zero();
        let neg = E::from_f64(-1e9);
        let inv_sqrt = E::from_f64(1.0 / (dh as f64).sqrt());
        let flat = |t: usize, h: usize, d: usize| (t * head + h) * dh + d;
        let mut dq = vec![zero; seq * head * dh];
        let mut dk = vec![zero; seq * head * dh];
        let mut dv = vec![zero; seq * head * dh];
        for hh in 0..head {
            let mut attn = vec![vec![zero; seq]; seq];
            for t in 0..seq {
                let mut logits = vec![neg; seq];
                let mut max = neg;
                for i in 0..=t {
                    let mut s = zero;
                    for d in 0..dh {
                        s = s + q.elems[flat(t, hh, d)] * k.elems[flat(i, hh, d)];
                    }
                    s = s * inv_sqrt;
                    logits[i] = s;
                    if s > max {
                        max = s;
                    }
                }
                let mut sum = zero;
                for i in 0..=t {
                    let e = (logits[i] - max).exp();
                    attn[t][i] = e;
                    sum = sum + e;
                }
                for a in attn[t][..=t].iter_mut() {
                    *a = *a / sum;
                }
            }
            for t in 0..seq {
                let mut da = vec![zero; seq];
                let mut row_sum = zero;
                for i in 0..=t {
                    let mut a_d = zero;
                    for d in 0..dh {
                        a_d = a_d + gout.elems[flat(t, hh, d)] * v.elems[flat(i, hh, d)];
                    }
                    da[i] = a_d;
                    row_sum = row_sum + attn[t][i] * a_d;
                }
                for i in 0..=t {
                    let ds = attn[t][i] * (da[i] - row_sum);
                    for d in 0..dh {
                        dq[flat(t, hh, d)] =
                            dq[flat(t, hh, d)] + ds * k.elems[flat(i, hh, d)] * inv_sqrt;
                        dk[flat(i, hh, d)] =
                            dk[flat(i, hh, d)] + ds * q.elems[flat(t, hh, d)] * inv_sqrt;
                        dv[flat(i, hh, d)] =
                            dv[flat(i, hh, d)] + attn[t][i] * gout.elems[flat(t, hh, d)];
                    }
                }
            }
        }
        Ok((dq, dk, dv))
    }

    /// 单行 top-k 路由：返回 `(softmax 权重, 选中掩码)`；并列按索引小者优先。
    fn route_row<E: HostScalar>(row: &[E], k: usize) -> (Vec<E>, Vec<bool>) {
        let e = row.len();
        let zero = E::zero();
        let mut max = row[0];
        for &v in &row[1..] {
            if v > max {
                max = v;
            }
        }
        let mut sum = zero;
        let mut w = vec![zero; e];
        for (j, &v) in row.iter().enumerate() {
            let ex = (v - max).exp();
            w[j] = ex;
            sum = sum + ex;
        }
        for wj in &mut w {
            *wj = *wj / sum;
        }
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| match row[b].partial_cmp(&row[a]) {
            Some(std::cmp::Ordering::Equal) | None => a.cmp(&b),
            Some(other) => other,
        });
        let mut mask = vec![false; e];
        for &j in order.iter().take(k) {
            mask[j] = true;
        }
        (w, mask)
    }

    /// top-k 路由参考前向：`logits [N,E]`，`k` 为每行选中专家数。
    ///
    /// 每行沿专家维数值稳定 softmax，保留分数最高的 `k` 个专家权重，其余置零。路由只做
    /// 选择与归一；专家 FFN 与路由线性层梯度归上层 `Matmul`，本算子只回 `dlogits`。
    pub(crate) fn route_topk<E: HostScalar>(
        logits: &Slice<E>,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if logits.dims.len() != 2 {
            return Err(mismatch(&[2], &logits.dims));
        }
        let (n, e) = (logits.dims[0], logits.dims[1]);
        if k == 0 || k > e {
            return Err(FrameError::InvalidState(format!(
                "route_topk: k={k} out of 1..={e}"
            )));
        }
        let zero = E::zero();
        let mut weights = vec![zero; n * e];
        for t in 0..n {
            let base = t * e;
            let (w, mask) = route_row(&logits.elems[base..base + e], k);
            for j in 0..e {
                weights[base + j] = if mask[j] { w[j] } else { zero };
            }
        }
        Ok((logits.dims.clone(), weights))
    }

    /// 路由反向：重放行 softmax 与 top-k 掩码；softmax 残差 `dw = w⊙(gout − Σ w⊙gout)`，
    /// 未选位权重为 0、梯度自然为 0；返回 `dlogits [N,E]`。
    pub(crate) fn route_topk_grad<E: HostScalar>(
        logits: &Slice<E>,
        k: usize,
        gout: &Slice<E>,
    ) -> Result<Vec<E>> {
        let (n, e) = (logits.dims[0], logits.dims[1]);
        if gout.dims != logits.dims {
            return Err(mismatch(&logits.dims, &gout.dims));
        }
        let zero = E::zero();
        let mut dlogits = vec![zero; n * e];
        for t in 0..n {
            let base = t * e;
            let (mut w, mask) = route_row(&logits.elems[base..base + e], k);
            for j in 0..e {
                if !mask[j] {
                    w[j] = zero;
                }
            }
            let mut row_sum = zero;
            for j in 0..e {
                row_sum = row_sum + w[j] * gout.elems[base + j];
            }
            for j in 0..e {
                dlogits[base + j] = w[j] * (gout.elems[base + j] - row_sum);
            }
        }
        Ok(dlogits)
    }

    /// GELU（erf 精确口径）：`0.5 · x · (1 + erf(x / √2))`。
    pub(crate) fn gelu<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
        let half = E::from_f64(0.5);
        let inv_sqrt2 = E::from_f64(1.0 / 2.0_f64.sqrt());
        x.elems
            .iter()
            .map(|&v| half * v * (E::one() + (v * inv_sqrt2).erf()))
            .collect()
    }

    /// GELU 反传：`∂out/∂x = 0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π)`；`grad_x = grad_out · 该导数`。
    pub(crate) fn gelu_grad<E: HostScalar>(x: &Slice<E>, grad_out: &Slice<E>) -> Vec<E> {
        let half = E::from_f64(0.5);
        let inv_sqrt2 = E::from_f64(1.0 / 2.0_f64.sqrt());
        let inv_sqrt_2pi = E::from_f64(1.0 / (2.0 * std::f64::consts::PI).sqrt());
        x.elems
            .iter()
            .zip(grad_out.elems.iter())
            .map(|(&v, &g)| {
                let cdf = half * (E::one() + (v * inv_sqrt2).erf());
                let pdf = v * (-half * v * v).exp() * inv_sqrt_2pi;
                g * (cdf + pdf)
            })
            .collect()
    }

    /// 查表：`ids`（I32 行号）索引权重 `[V, D]`，输出 `[L, D]`。
    pub(crate) fn embedding<E: HostScalar>(
        ids: &[usize],
        weight: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if weight.dims.len() != 2 {
            return Err(mismatch(&[2, 2], &[weight.dims.len(), 0]));
        }
        let (vocab, d) = (weight.dims[0], weight.dims[1]);
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            if id >= vocab {
                return Err(FrameError::InvalidState(format!(
                    "embedding id {id} out of range (vocab {vocab})"
                )));
            }
            out.extend_from_slice(&weight.elems[id * d..(id + 1) * d]);
        }
        Ok((vec![ids.len(), d], out))
    }

    /// 把广播梯度归约到目标形状：被广播维度（目标为 1）按分量求和，同形维度直通。
    pub(crate) fn reduce_to<E: HostScalar>(grad: &Slice<E>, target: &[usize]) -> Result<Slice<E>> {
        if grad.dims.len() < target.len() {
            return Err(mismatch(target, &grad.dims));
        }
        let offset = grad.dims.len() - target.len();
        for (i, &t) in target.iter().enumerate() {
            if t != 1 && t != grad.dims[offset + i] {
                return Err(mismatch(&[t], &[grad.dims[offset + i]]));
            }
        }
        let out_numel: usize = target.iter().product();
        let mut out = vec![E::zero(); out_numel];
        let mut coord = vec![0usize; grad.dims.len()];
        let mut tcoord = vec![0usize; target.len()];
        for flat in 0..grad.elems.len() {
            unroll_into(&grad.dims, flat, &mut coord);
            for (i, &t) in target.iter().enumerate() {
                tcoord[i] = if t == 1 { 0 } else { coord[offset + i] };
            }
            let idx = row_major_index(target, &tcoord);
            out[idx] = out[idx] + grad.elems[flat];
        }
        Ok(Slice {
            dims: target.to_vec(),
            elems: out,
        })
    }

    /// 矩阵乘反传 A 路：`∂C/∂A = gout·Bᵀ`；gout `[M,N]`，B `[K,N]`，输出 `[M,K]`。
    pub(crate) fn matmul_grad_a<E: HostScalar>(
        gout: &Slice<E>,
        b: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        let (m, n) = (gout.dims[0], gout.dims[1]);
        let (k, n2) = (b.dims[0], b.dims[1]);
        if n != n2 {
            return Err(mismatch(&[k, n], &[k, n2]));
        }
        let mut out = vec![E::zero(); m * k];
        for i in 0..m {
            for p in 0..k {
                let mut acc = E::zero();
                for j in 0..n {
                    acc = acc + gout.elems[i * n + j] * b.elems[p * n + j];
                }
                out[i * k + p] = acc;
            }
        }
        Ok((vec![m, k], out))
    }

    /// 矩阵乘反传 B 路：`∂C/∂B = Aᵀ·gout`；A `[M,K]`，gout `[M,N]`，输出 `[K,N]`。
    pub(crate) fn matmul_grad_b<E: HostScalar>(
        a: &Slice<E>,
        gout: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        let (m, k) = (a.dims[0], a.dims[1]);
        let (m2, n) = (gout.dims[0], gout.dims[1]);
        if m != m2 {
            return Err(mismatch(&[m, k], &[m2, n]));
        }
        let mut out = vec![E::zero(); k * n];
        for p in 0..k {
            for j in 0..n {
                let mut acc = E::zero();
                for i in 0..m {
                    acc = acc + a.elems[i * k + p] * gout.elems[i * n + j];
                }
                out[p * n + j] = acc;
            }
        }
        Ok((vec![k, n], out))
    }

    /// Softmax 反传：`grad_x = y ⊙ (gout − Σ(y⊙gout))`，按最后一维归约。
    pub(crate) fn softmax_grad<E: HostScalar>(y: &Slice<E>, gout: &Slice<E>) -> Result<Vec<E>> {
        if y.dims != gout.dims {
            return Err(mismatch(&y.dims, &gout.dims));
        }
        let d = *y.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
        let rows = y.numel() / d;
        let mut out = Vec::with_capacity(y.numel());
        for row in 0..rows {
            let mut dot = E::zero();
            for j in 0..d {
                let idx = row * d + j;
                dot = dot + y.elems[idx] * gout.elems[idx];
            }
            for j in 0..d {
                let idx = row * d + j;
                let residual = gout.elems[idx] - dot;
                out.push(y.elems[idx] * residual);
            }
        }
        Ok(out)
    }

    /// RMSNorm 反传：返回 `(grad_x, grad_w)`。先归约到归一化空间，再按 `inv_rms` 回映。
    pub(crate) fn rms_norm_grad<E: HostScalar>(
        x: &Slice<E>,
        w: &Slice<E>,
        gout: &Slice<E>,
        eps: E,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let d = *x.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
        if w.dims.len() != 1 || w.dims[0] != d {
            return Err(mismatch(&[d], &w.dims));
        }
        let rows = x.numel() / d;
        let d_inv = E::one() / E::from_f64(d as f64);
        let mut grad_x = vec![E::zero(); x.numel()];
        let mut grad_w = vec![E::zero(); d];
        for row in 0..rows {
            let mut mean_sq = E::zero();
            for j in 0..d {
                let v = x.elems[row * d + j];
                mean_sq = mean_sq + v * v;
            }
            let inv = E::one() / (mean_sq * d_inv + eps).sqrt();
            let mut dot = E::zero();
            let mut xhat = vec![E::zero(); d];
            let mut gxhat = vec![E::zero(); d];
            for j in 0..d {
                let idx = row * d + j;
                xhat[j] = x.elems[idx] * inv;
                gxhat[j] = w.elems[j] * gout.elems[idx];
                dot = dot + gxhat[j] * xhat[j];
            }
            for j in 0..d {
                let idx = row * d + j;
                grad_x[idx] = inv * (gxhat[j] - xhat[j] * dot * d_inv);
                grad_w[j] = grad_w[j] + gout.elems[idx] * xhat[j];
            }
        }
        Ok((grad_x, grad_w))
    }

    /// LayerNorm 反传：返回 `(grad_x, grad_w)`。
    pub(crate) fn layer_norm_grad<E: HostScalar>(
        x: &Slice<E>,
        w: &Slice<E>,
        gout: &Slice<E>,
        eps: E,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let d = *x.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
        if w.dims.len() != 1 || w.dims[0] != d {
            return Err(mismatch(&[d], &w.dims));
        }
        let rows = x.numel() / d;
        let d_inv = E::one() / E::from_f64(d as f64);
        let mut grad_x = vec![E::zero(); x.numel()];
        let mut grad_w = vec![E::zero(); d];
        for row in 0..rows {
            let mut mean = E::zero();
            for j in 0..d {
                mean = mean + x.elems[row * d + j];
            }
            mean = mean * d_inv;
            let mut var = E::zero();
            for j in 0..d {
                let diff = x.elems[row * d + j] - mean;
                var = var + diff * diff;
            }
            let inv_std = E::one() / (var * d_inv + eps).sqrt();
            let mut xhat = vec![E::zero(); d];
            let mut gxhat = vec![E::zero(); d];
            let mut dot = E::zero();
            let mut sum_gxhat = E::zero();
            for j in 0..d {
                let idx = row * d + j;
                xhat[j] = (x.elems[idx] - mean) * inv_std;
                gxhat[j] = w.elems[j] * gout.elems[idx];
                dot = dot + gxhat[j] * xhat[j];
                sum_gxhat = sum_gxhat + gxhat[j];
            }
            for j in 0..d {
                let idx = row * d + j;
                grad_x[idx] = inv_std
                    * d_inv
                    * (gxhat[j] * E::from_f64(d as f64) - sum_gxhat - xhat[j] * dot);
                grad_w[j] = grad_w[j] + gout.elems[idx] * xhat[j];
            }
        }
        Ok((grad_x, grad_w))
    }

    /// Embedding 反传：按 `ids` 把输出梯度累回权重行；ids 无梯度。
    pub(crate) fn embedding_grad<E: HostScalar>(
        ids: &[usize],
        gout: &Slice<E>,
        vocab: usize,
        d: usize,
    ) -> Vec<E> {
        let mut grad_w = vec![E::zero(); vocab * d];
        for (row, &id) in ids.iter().enumerate() {
            for j in 0..d {
                grad_w[id * d + j] = grad_w[id * d + j] + gout.elems[row * d + j];
            }
        }
        grad_w
    }

    /// 读取 I32 索引视图；精度不符返回不支持精度错误。
    pub(crate) fn read_ids(view: &TensorView) -> Result<Vec<usize>> {
        if view.dtype() != DType::I32 {
            return Err(FrameError::UnsupportedDtype(view.dtype().as_str()));
        }
        let bytes = view.storage().host_bytes().ok_or_else(|| {
            FrameError::InvalidState("reference kernel cannot read foreign (device) storage".into())
        })?;
        let numel = view.numel_checked()?;
        let strides = view.strides();
        let offset = view.elem_offset();
        let dims = view.shape().dims();
        let mut coord = vec![0usize; dims.len()];
        let mut ids = Vec::with_capacity(numel);
        for flat in 0..numel {
            unroll_into(dims, flat, &mut coord);
            let elem_at = offset
                .checked_add(strides.offset_checked(&coord)?)
                .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
            let raw = i32::from_le_bytes(le_bytes::<4>(bytes, elem_at)?);
            ids.push(usize::try_from(raw).map_err(|_| {
                FrameError::InvalidState(format!("embedding id {raw} is negative"))
            })?);
        }
        Ok(ids)
    }

    /// 因果一维卷积参考档：`x [L, Cin] × w [Cout, Cin, K] (+ bias [Cout]) → [L, Cout]`。
    ///
    /// 左 pad `K-1` 个零；核位 `kk`（`0` 最旧）只回看到 `t - (K-1-kk)`，过去越界按零计，
    /// 不触碰未来时刻。行主序朴素实现，作对拍基准；后端向量化卷积留 P2。
    pub(crate) fn conv1d_causal<E: HostScalar>(
        x: &Slice<E>,
        w: &Slice<E>,
        bias: Option<&Slice<E>>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        if x.dims.len() != 2 || w.dims.len() != 3 {
            return Err(mismatch(&[2, 3], &[x.dims.len(), w.dims.len()]));
        }
        let (seq, cin) = (x.dims[0], x.dims[1]);
        let (cout, cin_w, k) = (w.dims[0], w.dims[1], w.dims[2]);
        if cin != cin_w {
            return Err(mismatch(&[cin], &[cin_w]));
        }
        if let Some(b) = bias {
            if b.dims.len() != 1 || b.dims[0] != cout {
                return Err(mismatch(&[cout], &b.dims));
            }
        }
        let zero = E::zero();
        let mut out = vec![zero; seq * cout];
        for t in 0..seq {
            for o in 0..cout {
                let mut acc = bias.map(|b| b.elems[o]).unwrap_or(zero);
                for c in 0..cin {
                    for kk in 0..k {
                        let src = t as isize - (k as isize - 1 - kk as isize);
                        if src < 0 {
                            continue;
                        }
                        let xi = x.elems[src as usize * cin + c];
                        let wi = w.elems[(o * cin + c) * k + kk];
                        acc = acc + wi * xi;
                    }
                }
                out[t * cout + o] = acc;
            }
        }
        Ok((vec![seq, cout], out))
    }

    /// Conv1dCausal 反向三槽梯度：`[dx, dw, db?]`，形状沿用各入边视图。
    /// `db` 仅前向带 bias 时返回（`has_bias` 判定）。
    pub(crate) type ConvGrads<E> = (Vec<E>, Vec<E>, Option<Vec<E>>);

    /// 因果卷积反传：`dx[src,c] += gout[t,o]·w[o,c,kk]`；
    /// `dw[o,c,kk] += gout[t,o]·x[src,c]`；`db[o] = Σ_t gout[t,o]`。
    /// `src=t−(k−1−kk)≥0` 在 dx/dw 两侧一致跳过，对齐前向因果掩码。
    pub(crate) fn conv1d_causal_grad<E: HostScalar>(
        gout: &Slice<E>,
        x: &Slice<E>,
        w: &Slice<E>,
        has_bias: bool,
    ) -> Result<ConvGrads<E>> {
        let (seq, cin) = (x.dims[0], x.dims[1]);
        let (cout, cin_w, k) = (w.dims[0], w.dims[1], w.dims[2]);
        if cin != cin_w {
            return Err(mismatch(&[cin], &[cin_w]));
        }
        if gout.dims != vec![seq, cout] {
            return Err(mismatch(&[seq, cout], &gout.dims));
        }
        let mut dx = vec![E::zero(); seq * cin];
        let mut dw = vec![E::zero(); cout * cin * k];
        let mut db = has_bias.then(|| vec![E::zero(); cout]);
        for t in 0..seq {
            for o in 0..cout {
                let g = gout.elems[t * cout + o];
                if let Some(db) = db.as_mut() {
                    db[o] = db[o] + g;
                }
                for c in 0..cin {
                    for kk in 0..k {
                        let src = t as isize - (k as isize - 1 - kk as isize);
                        if src < 0 {
                            continue;
                        }
                        let s = src as usize;
                        let wi = w.elems[(o * cin + c) * k + kk];
                        dx[s * cin + c] = dx[s * cin + c] + g * wi;
                        dw[(o * cin + c) * k + kk] =
                            dw[(o * cin + c) * k + kk] + g * x.elems[s * cin + c];
                    }
                }
            }
        }
        Ok((dx, dw, db))
    }

    /// 选择性状态空间扫描参考档（Mamba 递归，秩可分解子集）：
    /// `x/delta [L, H, D]`（或二维 `[L, D]` 单头退化）、`a/d [H, D]`、
    /// `b/c [L, H, D, R]`（秩维 `R`；缺末维视为 `R=1`）→ `[L, H, D]`。
    ///
    /// 状态 `h[H, D]` 初值零，逐时刻递归：
    /// `h ← exp(delta·a)·h + delta·(Σ_r B_r)·x`；`y ← (Σ_r C_r)·h + d·x`。
    /// `a` 须已是取负后的状态系数（`A_log → A = -exp(A_log)` 在层外完成），
    /// `delta` 须已是 `softplus(dt + dt_bias)` 后的步长。状态维 `d_state` 与 MIMO
    /// 五维混合结构留 P1。
    pub(crate) fn ssm_scan<E: HostScalar>(
        x: &Slice<E>,
        delta: &Slice<E>,
        a: &Slice<E>,
        b: &Slice<E>,
        c: &Slice<E>,
        d: &Slice<E>,
    ) -> Result<(Vec<usize>, Vec<E>)> {
        let seq = x.dims[0];
        let (head, dim, out_dims): (usize, usize, Vec<usize>) = match x.dims.len() {
            2 => (1, x.dims[1], vec![seq, x.dims[1]]),
            3 => (x.dims[1], x.dims[2], vec![seq, x.dims[1], x.dims[2]]),
            other => return Err(mismatch(&[2, 3], &[other])),
        };
        if delta.dims != x.dims {
            return Err(mismatch(&x.dims, &delta.dims));
        }
        // `a [H, N]` 状态衰减（N=d_state），`d [H, D]` 跳连增益（按通道）。
        if a.dims.len() != 2 || d.dims.len() != 2 {
            return Err(mismatch(&[2, 2], &[a.dims.len(), d.dims.len()]));
        }
        let nstate = a.dims[1];
        if a.dims[0] != head {
            return Err(mismatch(&[head, nstate], &a.dims));
        }
        if d.dims[0] != head || d.dims[1] != dim {
            return Err(mismatch(&[head, dim], &d.dims));
        }
        // B/C：`[L,H,R,N]` 完整态；`[L,H,R]` 退化为 N=1；`[L,C]` 退化为 H=1,R=1,N=1。
        let (rank, n_b): (usize, usize) = match b.dims.len() {
            2 => (1, 1),
            3 => (b.dims[2], 1),
            4 => (b.dims[2], b.dims[3]),
            other => return Err(mismatch(&[2, 3, 4], &[other])),
        };
        if n_b != nstate {
            return Err(mismatch(&[nstate], &[n_b]));
        }
        let b_prefix = &b.dims[..x.dims.len()];
        let c_prefix = &c.dims[..x.dims.len()];
        if b_prefix != x.dims.as_slice() || c_prefix != x.dims.as_slice() {
            return Err(mismatch(&x.dims, b_prefix));
        }
        if c.dims != b.dims {
            return Err(mismatch(&b.dims, &c.dims));
        }
        let zero = E::zero();
        let mut state = vec![zero; head * nstate];
        let mut out = vec![zero; seq * head * dim];
        for t in 0..seq {
            for hh in 0..head {
                for dd in 0..dim {
                    let flat = (t * head + hh) * dim + dd;
                    let xi = x.elems[flat];
                    let dt = delta.elems[flat];
                    let gain = d.elems[hh * dim + dd];
                    let mut y_acc = zero;
                    for nn in 0..nstate {
                        let mut b_sum = zero;
                        let mut c_sum = zero;
                        for r in 0..rank {
                            let bidx = ((t * head + hh) * rank + r) * nstate + nn;
                            b_sum = b_sum + b.elems[bidx];
                            c_sum = c_sum + c.elems[bidx];
                        }
                        let decay = (dt * a.elems[hh * nstate + nn]).exp();
                        let slot = &mut state[hh * nstate + nn];
                        *slot = decay * *slot + dt * b_sum * xi;
                        y_acc = y_acc + c_sum * *slot;
                    }
                    out[flat] = y_acc + gain * xi;
                }
            }
        }
        Ok((out_dims, out))
    }

    /// SsmScan 反向一步轨迹：前向重放保存衰减 / 秩和 / 进出状态，供逆序递推重放。
    struct ScanStep<E> {
        t: usize,
        hh: usize,
        dd: usize,
        xi: E,
        dti: E,
        gain: E,
        b_sum: Vec<E>,
        c_sum: Vec<E>,
        decay: Vec<E>,
        s_old: Vec<E>,
        s_new: Vec<E>,
    }

    /// SsmScan 反向：adjoint scan 状态梯度沿时间（及 dim 通道）逆序线性递归。
    ///
    /// 重放前向保存每步 `decay/b_sum/c_sum/s_old/s_new`（recomputation 口径，不落 HBM）；
    /// `gstate[h,n] = c_sum·gout + decay·gstate_next`。回写六槽 `[dx, ddelta, da, db, dc, dd]`，
    /// SsmScan 反向六槽梯度：`[dx, ddelta, da, db, dc, dd]`，与入边同序。
    pub(crate) type SsmGrads<E> = (Vec<E>, Vec<E>, Vec<E>, Vec<E>, Vec<E>, Vec<E>);

    /// 与入边同序；rank 秩和梯度沿各秩均分。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ssm_scan_grad<E: HostScalar>(
        x: &Slice<E>,
        delta: &Slice<E>,
        a: &Slice<E>,
        b: &Slice<E>,
        c: &Slice<E>,
        d: &Slice<E>,
        gout: &Slice<E>,
    ) -> Result<SsmGrads<E>> {
        let seq = x.dims[0];
        let (head, dim) = match x.dims.len() {
            2 => (1, x.dims[1]),
            3 => (x.dims[1], x.dims[2]),
            other => return Err(mismatch(&[2, 3], &[other])),
        };
        if delta.dims != x.dims || gout.dims != x.dims {
            return Err(mismatch(&x.dims, &delta.dims));
        }
        if a.dims.len() != 2 || d.dims.len() != 2 {
            return Err(mismatch(&[2, 2], &[a.dims.len(), d.dims.len()]));
        }
        let nstate = a.dims[1];
        if a.dims[0] != head {
            return Err(mismatch(&[head, nstate], &a.dims));
        }
        if d.dims[0] != head || d.dims[1] != dim {
            return Err(mismatch(&[head, dim], &d.dims));
        }
        let rank = match b.dims.len() {
            2 => 1,
            3 => b.dims[2],
            4 => b.dims[2],
            other => return Err(mismatch(&[2, 3, 4], &[other])),
        };
        if c.dims != b.dims {
            return Err(mismatch(&b.dims, &c.dims));
        }

        let zero = E::zero();
        let mut dx = vec![zero; x.elems.len()];
        let mut ddelta = vec![zero; delta.elems.len()];
        let mut da = vec![zero; a.elems.len()];
        let mut db = vec![zero; b.elems.len()];
        let mut dc = vec![zero; c.elems.len()];
        let mut dd = vec![zero; d.elems.len()];

        // 前向重放：状态轨迹落本地步条目，不回写设备存储。
        let mut state = vec![zero; head * nstate];
        let mut steps: Vec<ScanStep<E>> = Vec::new();
        for t in 0..seq {
            for hh in 0..head {
                for dd in 0..dim {
                    let flat = (t * head + hh) * dim + dd;
                    let xi = x.elems[flat];
                    let dti = delta.elems[flat];
                    let gain = d.elems[hh * dim + dd];
                    let mut b_sum = vec![zero; nstate];
                    let mut c_sum = vec![zero; nstate];
                    let mut decay = vec![zero; nstate];
                    let mut s_old = vec![zero; nstate];
                    let mut s_new = vec![zero; nstate];
                    for nn in 0..nstate {
                        let mut bs = zero;
                        let mut cs = zero;
                        for r in 0..rank {
                            let bidx = ((t * head + hh) * rank + r) * nstate + nn;
                            bs = bs + b.elems[bidx];
                            cs = cs + c.elems[bidx];
                        }
                        b_sum[nn] = bs;
                        c_sum[nn] = cs;
                        decay[nn] = (dti * a.elems[hh * nstate + nn]).exp();
                        s_old[nn] = state[hh * nstate + nn];
                        s_new[nn] = decay[nn] * s_old[nn] + dti * bs * xi;
                        state[hh * nstate + nn] = s_new[nn];
                    }
                    steps.push(ScanStep {
                        t,
                        hh,
                        dd,
                        xi,
                        dti,
                        gain,
                        b_sum,
                        c_sum,
                        decay,
                        s_old,
                        s_new,
                    });
                }
            }
        }

        // 反向逆序：状态梯度 direct(c_sum·gout) + decay 回传下一（时间 / 通道）步。
        let mut gstate = vec![zero; head * nstate];
        for step in steps.iter().rev() {
            let flat = (step.t * head + step.hh) * dim + step.dd;
            let gout_v = gout.elems[flat];
            for nn in 0..nstate {
                let idx = step.hh * nstate + nn;
                gstate[idx] = gstate[idx] + step.c_sum[nn] * gout_v;
            }
            for nn in 0..nstate {
                let idx = step.hh * nstate + nn;
                let gs = gstate[idx];
                let bs = step.b_sum[nn];
                let decay = step.decay[nn];
                let s_old = step.s_old[nn];
                let av = a.elems[idx];
                for r in 0..rank {
                    let bidx = ((step.t * head + step.hh) * rank + r) * nstate + nn;
                    db[bidx] = db[bidx] + gs * step.dti * step.xi;
                    dc[bidx] = dc[bidx] + gout_v * step.s_new[nn];
                }
                dx[flat] = dx[flat] + gs * step.dti * bs;
                ddelta[flat] = ddelta[flat] + gs * bs * step.xi;
                da[idx] = da[idx] + gs * decay * step.dti * s_old;
                ddelta[flat] = ddelta[flat] + gs * decay * av * s_old;
                dd[step.hh * dim + step.dd] = dd[step.hh * dim + step.dd] + gout_v * step.xi;
                dx[flat] = dx[flat] + step.gain * gout_v;
                gstate[idx] = decay * gs;
            }
        }
        Ok((dx, ddelta, da, db, dc, dd))
    }

    /// 一组参考输出缓冲：形状 + 物化元素（状态 / 输出各一份）。
    pub(crate) type ScanBuffers<E> = (Vec<usize>, Vec<E>);

    /// Mamba-3 MIMO 梯形三项状态扫描（单 token 步进，主机 oracle，对齐台账 §28.11）。
    ///
    /// 维度记法：`N`=head，`H`=headdim，`S`=d_state，`R`=mimo_rank。
    /// - `state [N,H,S]` 当前递归状态；`x [N,H]` 当前 token x；`xproj [R,N,H]`（`mimo_x`）；
    /// - `b [R,N,S]` 当前 B（已加 bias / RMSNorm / RoPE）；`b_prev [R,N,S]` 上一 token B
    ///   （K_state）；`x_prev [N,H]` 上一 token x（V_state）；`c [R,N,S]` 当前 C；
    /// - `a/dt/trap/d [N]`：状态系数、步长、梯形权重 λ、D skip 增益。
    ///
    /// 逐分量（固定 `n,h,s,r`）：
    /// ```text
    /// alpha = exp(a[n]·dt[n])；beta = (1−trap[n])·dt[n]·alpha；gamma = trap[n]·dt[n]
    /// x_vals[r,n,h]  = x[n,h]·xproj[r,n,h]；xs_vals[r,n,h] = x_prev[n,h]·xproj[r,n,h]
    /// new_state[n,h,s] = alpha·state[n,h,s]
    ///   + Σ_r gamma·x_vals[r,n,h]·b[r,n,s]
    ///   + Σ_r beta·xs_vals[r,n,h]·b_prev[r,n,s]
    /// out_r[r,n,h] = Σ_s new_state[n,h,s]·c[r,n,s] + d[n]·x_vals[r,n,h]
    /// ```
    /// 输出 `new_state [N,H,S]` 与未门控、未压缩的 `out_r [R,N,H]`；z 门控（SiLU）与
    /// `mimo_o` 秩压缩由上层经 `Silu`/`Mul`/`MimoRankProj` 编排。形状不符返回对账错误，
    /// 不静默广播。
    // 十一槽对齐上游 `selective_state_update_fused_ref_v2` 单 token 步进契约（状态 / 当前与
    // 上一 token 的 x、B、C、秩投影、a/dt/trap/d），槽位由公式固定，不合并打包。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mimo_scan<E: HostScalar>(
        state: &Slice<E>,
        x: &Slice<E>,
        xproj: &Slice<E>,
        b: &Slice<E>,
        b_prev: &Slice<E>,
        x_prev: &Slice<E>,
        c: &Slice<E>,
        a: &Slice<E>,
        dt: &Slice<E>,
        trap: &Slice<E>,
        d: &Slice<E>,
    ) -> Result<(ScanBuffers<E>, ScanBuffers<E>)> {
        if state.dims.len() != 3 {
            return Err(mismatch(&[3], &state.dims));
        }
        let (n, h, s) = (state.dims[0], state.dims[1], state.dims[2]);
        if x.dims != vec![n, h] || x_prev.dims != vec![n, h] {
            return Err(mismatch(&[n, h], &x.dims));
        }
        if xproj.dims.len() != 3 {
            return Err(mismatch(&[3], &xproj.dims));
        }
        let r = xproj.dims[0];
        if xproj.dims[1] != n || xproj.dims[2] != h {
            return Err(mismatch(&[r, n, h], &xproj.dims));
        }
        for (name, tens) in [("b", b), ("b_prev", b_prev), ("c", c)] {
            if tens.dims != vec![r, n, s] {
                return Err(mismatch(&[r, n, s], &tens.dims));
            }
            let _ = name;
        }
        for (name, tens) in [("a", a), ("dt", dt), ("trap", trap), ("d", d)] {
            if tens.dims != vec![n] {
                return Err(mismatch(&[n], &tens.dims));
            }
            let _ = name;
        }

        let zero = E::zero();
        let one = E::one();
        let mut new_state = vec![zero; n * h * s];
        let mut out_r = vec![zero; r * n * h];

        let idx_state = |nn: usize, hh: usize, ss: usize| (nn * h + hh) * s + ss;
        let idx_x = |nn: usize, hh: usize| nn * h + hh;
        let idx_xproj = |rr: usize, nn: usize, hh: usize| (rr * n + nn) * h + hh;
        let idx_b = |rr: usize, nn: usize, ss: usize| (rr * n + nn) * s + ss;

        for nn in 0..n {
            let alpha = (a.elems[nn] * dt.elems[nn]).exp();
            let beta = (one - trap.elems[nn]) * dt.elems[nn] * alpha;
            let gamma = trap.elems[nn] * dt.elems[nn];

            // 当前 / 上一 token 的秩展开 x_vals、xs_vals（按 head·headdim 缓存，避免重复外积）。
            let mut x_vals = vec![zero; r * h];
            let mut xs_vals = vec![zero; r * h];
            for rr in 0..r {
                for hh in 0..h {
                    let xv = x.elems[idx_x(nn, hh)] * xproj.elems[idx_xproj(rr, nn, hh)];
                    x_vals[rr * h + hh] = xv;
                    xs_vals[rr * h + hh] =
                        x_prev.elems[idx_x(nn, hh)] * xproj.elems[idx_xproj(rr, nn, hh)];
                }
            }

            for hh in 0..h {
                for ss in 0..s {
                    let mut v = alpha * state.elems[idx_state(nn, hh, ss)];
                    for rr in 0..r {
                        v = v + gamma * x_vals[rr * h + hh] * b.elems[idx_b(rr, nn, ss)];
                        v = v + beta * xs_vals[rr * h + hh] * b_prev.elems[idx_b(rr, nn, ss)];
                    }
                    new_state[idx_state(nn, hh, ss)] = v;
                }
            }

            for rr in 0..r {
                for hh in 0..h {
                    let mut acc = zero;
                    for ss in 0..s {
                        acc = acc + new_state[idx_state(nn, hh, ss)] * c.elems[idx_b(rr, nn, ss)];
                    }
                    out_r[idx_xproj(rr, nn, hh)] = acc + d.elems[nn] * x_vals[rr * h + hh];
                }
            }
        }

        Ok(((vec![n, h, s], new_state), (vec![r, n, h], out_r)))
    }

    /// MimoScan 反向十一槽梯度：`[dstate, dx, dxproj, db, db_prev, dx_prev, dc, da, ddt,
    /// dtrap, dd]`，与入边同序。
    pub(crate) type MimoGrads<E> = (
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
        Vec<E>,
    );

    /// MimoScan 反向：梯形三项状态更新 + 未门控秩输出的复合偏导。
    ///
    /// 两路上游 `g_state [N,H,S]`（new_state）与 `g_out [R,N,H]`（out_r）合并到状态梯度
    /// `g = g_state + Σ_r g_out·c`；`xv/xsv` 外积分解回 `x/x_prev/xproj`；`alpha/beta/gamma`
    /// 标量系数链复合回 `a/dt/trap`。前向中间量（`x_vals/xs_vals/new_state`）本地重算，不落设备。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mimo_scan_grad<E: HostScalar>(
        state: &Slice<E>,
        x: &Slice<E>,
        xproj: &Slice<E>,
        b: &Slice<E>,
        b_prev: &Slice<E>,
        x_prev: &Slice<E>,
        c: &Slice<E>,
        a: &Slice<E>,
        dt: &Slice<E>,
        trap: &Slice<E>,
        d: &Slice<E>,
        g_state: &Slice<E>,
        g_out: &Slice<E>,
    ) -> Result<MimoGrads<E>> {
        if state.dims.len() != 3 {
            return Err(mismatch(&[3], &state.dims));
        }
        let (n, h, s) = (state.dims[0], state.dims[1], state.dims[2]);
        if x.dims != vec![n, h] || x_prev.dims != vec![n, h] {
            return Err(mismatch(&[n, h], &x.dims));
        }
        if xproj.dims.len() != 3 {
            return Err(mismatch(&[3], &xproj.dims));
        }
        let r = xproj.dims[0];
        if xproj.dims[1] != n || xproj.dims[2] != h {
            return Err(mismatch(&[r, n, h], &xproj.dims));
        }
        for tens in [b, b_prev, c] {
            if tens.dims != vec![r, n, s] {
                return Err(mismatch(&[r, n, s], &tens.dims));
            }
        }
        for tens in [a, dt, trap, d] {
            if tens.dims != vec![n] {
                return Err(mismatch(&[n], &tens.dims));
            }
        }
        if g_state.dims != state.dims {
            return Err(mismatch(&state.dims, &g_state.dims));
        }
        if g_out.dims != vec![r, n, h] {
            return Err(mismatch(&[r, n, h], &g_out.dims));
        }

        let zero = E::zero();
        let one = E::one();
        let mut dstate = vec![zero; n * h * s];
        let mut dx = vec![zero; n * h];
        let mut dxproj = vec![zero; r * n * h];
        let mut db = vec![zero; r * n * s];
        let mut db_prev = vec![zero; r * n * s];
        let mut dx_prev = vec![zero; n * h];
        let mut dc = vec![zero; r * n * s];
        let mut da = vec![zero; n];
        let mut ddt = vec![zero; n];
        let mut dtrap = vec![zero; n];
        let mut dd = vec![zero; n];

        let idx_state = |nn: usize, hh: usize, ss: usize| (nn * h + hh) * s + ss;
        let idx_x = |nn: usize, hh: usize| nn * h + hh;
        let idx_xproj = |rr: usize, nn: usize, hh: usize| (rr * n + nn) * h + hh;
        let idx_b = |rr: usize, nn: usize, ss: usize| (rr * n + nn) * s + ss;

        for nn in 0..n {
            let alpha = (a.elems[nn] * dt.elems[nn]).exp();
            let beta = (one - trap.elems[nn]) * dt.elems[nn] * alpha;
            let gamma = trap.elems[nn] * dt.elems[nn];

            let mut x_vals = vec![zero; r * h];
            let mut xs_vals = vec![zero; r * h];
            for rr in 0..r {
                for hh in 0..h {
                    x_vals[rr * h + hh] =
                        x.elems[idx_x(nn, hh)] * xproj.elems[idx_xproj(rr, nn, hh)];
                    xs_vals[rr * h + hh] =
                        x_prev.elems[idx_x(nn, hh)] * xproj.elems[idx_xproj(rr, nn, hh)];
                }
            }

            let mut new_state = vec![zero; h * s];
            for hh in 0..h {
                for ss in 0..s {
                    let mut v = alpha * state.elems[idx_state(nn, hh, ss)];
                    for rr in 0..r {
                        v = v + gamma * x_vals[rr * h + hh] * b.elems[idx_b(rr, nn, ss)];
                        v = v + beta * xs_vals[rr * h + hh] * b_prev.elems[idx_b(rr, nn, ss)];
                    }
                    new_state[hh * s + ss] = v;
                }
            }

            // 合并两路上游到状态梯度 g[n,h,s]。
            let mut g = vec![zero; h * s];
            for hh in 0..h {
                for ss in 0..s {
                    let mut val = g_state.elems[idx_state(nn, hh, ss)];
                    for rr in 0..r {
                        val = val + g_out.elems[idx_xproj(rr, nn, hh)] * c.elems[idx_b(rr, nn, ss)];
                    }
                    g[hh * s + ss] = val;
                }
            }

            let mut dalpha_state = zero;
            let mut dbeta = zero;
            let mut dgamma = zero;
            for hh in 0..h {
                for ss in 0..s {
                    let gs = g[hh * s + ss];
                    dstate[idx_state(nn, hh, ss)] = gs * alpha;
                    dalpha_state = dalpha_state + gs * state.elems[idx_state(nn, hh, ss)];
                    for rr in 0..r {
                        let bi = idx_b(rr, nn, ss);
                        db[bi] = db[bi] + gs * gamma * x_vals[rr * h + hh];
                        db_prev[bi] = db_prev[bi] + gs * beta * xs_vals[rr * h + hh];
                        dbeta = dbeta + gs * xs_vals[rr * h + hh] * b_prev.elems[bi];
                        dgamma = dgamma + gs * x_vals[rr * h + hh] * b.elems[bi];
                    }
                }
            }

            let mut dx_vals = vec![zero; r * h];
            let mut dxs_vals = vec![zero; r * h];
            for rr in 0..r {
                for hh in 0..h {
                    let go = g_out.elems[idx_xproj(rr, nn, hh)];
                    dd[nn] = dd[nn] + go * x_vals[rr * h + hh];
                    dx_vals[rr * h + hh] = go * d.elems[nn];
                    for ss in 0..s {
                        let bi = idx_b(rr, nn, ss);
                        dc[bi] = dc[bi] + go * new_state[hh * s + ss];
                        dx_vals[rr * h + hh] =
                            dx_vals[rr * h + hh] + g[hh * s + ss] * gamma * b.elems[bi];
                        dxs_vals[rr * h + hh] =
                            dxs_vals[rr * h + hh] + g[hh * s + ss] * beta * b_prev.elems[bi];
                    }
                }
            }

            for rr in 0..r {
                for hh in 0..h {
                    let xi = x.elems[idx_x(nn, hh)];
                    let xpi = xproj.elems[idx_xproj(rr, nn, hh)];
                    let xpi_prev = x_prev.elems[idx_x(nn, hh)];
                    dx[idx_x(nn, hh)] = dx[idx_x(nn, hh)] + dx_vals[rr * h + hh] * xpi;
                    dxproj[idx_xproj(rr, nn, hh)] = dxproj[idx_xproj(rr, nn, hh)]
                        + dx_vals[rr * h + hh] * xi
                        + dxs_vals[rr * h + hh] * xpi_prev;
                    dx_prev[idx_x(nn, hh)] = dx_prev[idx_x(nn, hh)] + dxs_vals[rr * h + hh] * xpi;
                }
            }

            let trap_v = trap.elems[nn];
            let dt_v = dt.elems[nn];
            let a_v = a.elems[nn];
            let dalpha_total = dalpha_state + dbeta * (one - trap_v) * dt_v;
            da[nn] = dalpha_total * dt_v;
            ddt[nn] = dgamma * trap_v + dbeta * (one - trap_v) * alpha + dalpha_total * a_v;
            dtrap[nn] = dgamma * dt_v - dbeta * dt_v * alpha;
        }

        Ok((
            dstate, dx, dxproj, db, db_prev, dx_prev, dc, da, ddt, dtrap, dd,
        ))
    }

    /// RoPE 成对旋转 + 角度状态累积（Mamba-3 Q/K 旋转，主机 oracle，对齐台账 §28.11 ②）。
    ///
    /// 维度：`R`=mimo_rank，`N`=head，`D`=headdim，`S`=rope_angles（`rotary_dim/2`）。
    /// - `q/k [R,N,D]`；`angle_state/angle_proj [N,S]`；`dt [N]`。
    /// - `angle = angle_state + tanh(angle_proj)·dt·π`；`cos/sin` 由 angle 求；`conjugate` 时
    ///   `sin` 取负。
    /// - `pairwise=true`：交错配对 `(2j,2j+1)`，仅前 `2S` 维旋转，其余直通；
    ///   `pairwise=false`（halved）：前半 `j` 与后半 `half+j` 配对，超出 `S` 的维垫
    ///   `cos=1, sin=0` 恒等。
    ///
    /// 输出 `(q_out, k_out, angle_new)`，形状同输入。bias 前置加法（`bias_q/bias_k`）未纳入
    /// 本槽，由层外预处理完成；`conjugate` 口径就位，当前内核固定 `false`（K 侧共轭待属性通道接线）。
    pub(crate) fn rope<E: HostScalar>(
        q: &Slice<E>,
        k: &Slice<E>,
        angle_state: &Slice<E>,
        angle_proj: &Slice<E>,
        dt: &Slice<E>,
        pairwise: bool,
        conjugate: bool,
    ) -> Result<(Slice<E>, Slice<E>, Slice<E>)> {
        if q.dims.len() != 3 || k.dims != q.dims {
            return Err(mismatch(&[3], &q.dims));
        }
        let (r, n, d) = (q.dims[0], q.dims[1], q.dims[2]);
        if d % 2 != 0 {
            return Err(FrameError::InvalidState(
                "rope: headdim must be even".into(),
            ));
        }
        if angle_state.dims.len() != 2 || angle_proj.dims != angle_state.dims {
            return Err(mismatch(&[2], &angle_state.dims));
        }
        let s = angle_state.dims[1];
        if angle_state.dims[0] != n || dt.dims != vec![n] {
            return Err(mismatch(&[n], &dt.dims));
        }
        if 2 * s > d {
            return Err(mismatch(&[d], &[2 * s]));
        }

        let pi = E::from_f64(std::f64::consts::PI);
        let mut cos: Vec<Vec<E>> = vec![vec![E::zero(); s]; n];
        let mut sin: Vec<Vec<E>> = vec![vec![E::zero(); s]; n];
        let mut angle_new = vec![E::zero(); n * s];
        for nn in 0..n {
            for ss in 0..s {
                let ap = angle_proj.elems[nn * s + ss].tanh();
                let ang = angle_state.elems[nn * s + ss] + ap * dt.elems[nn] * pi;
                angle_new[nn * s + ss] = ang;
                let sn = if conjugate {
                    E::zero() - ang.sin()
                } else {
                    ang.sin()
                };
                cos[nn][ss] = ang.cos();
                sin[nn][ss] = sn;
            }
        }

        let half = d / 2;
        let rotate = |xx: &Slice<E>| -> Vec<E> {
            let mut out = vec![E::zero(); r * n * d];
            for rr in 0..r {
                for nn in 0..n {
                    if pairwise {
                        for dd in 0..d {
                            let flat = (rr * n + nn) * d + dd;
                            if dd < 2 * s {
                                let j = dd / 2;
                                let c = cos[nn][j];
                                let sg = sin[nn][j];
                                let x0 = xx.elems[(rr * n + nn) * d + 2 * j];
                                let x1 = xx.elems[(rr * n + nn) * d + 2 * j + 1];
                                out[flat] = if dd % 2 == 0 {
                                    x0 * c - x1 * sg
                                } else {
                                    x0 * sg + x1 * c
                                };
                            } else {
                                out[flat] = xx.elems[flat];
                            }
                        }
                    } else {
                        for j in 0..half {
                            let c = if j < s { cos[nn][j] } else { E::one() };
                            let sg = if j < s { sin[nn][j] } else { E::zero() };
                            let x0 = xx.elems[(rr * n + nn) * d + j];
                            let x1 = xx.elems[(rr * n + nn) * d + half + j];
                            out[(rr * n + nn) * d + j] = x0 * c - x1 * sg;
                            out[(rr * n + nn) * d + half + j] = x0 * sg + x1 * c;
                        }
                    }
                }
            }
            out
        };

        let q_out = rotate(q);
        let k_out = rotate(k);
        Ok((
            Slice {
                dims: q.dims.clone(),
                elems: q_out,
            },
            Slice {
                dims: k.dims.clone(),
                elems: k_out,
            },
            Slice {
                dims: angle_state.dims.clone(),
                elems: angle_new,
            },
        ))
    }

    /// RoPE 反向五槽梯度：`[dq, dk, dstate, dproj, ddt]`，与入边同序。
    pub(crate) type RopeGrads<E> = (Vec<E>, Vec<E>, Vec<E>, Vec<E>, Vec<E>);

    /// RoPE 反向：逆旋转 `R(−θ)=R(θ)ᵀ` 回 `dq/dk`；角度链回 `dstate/dproj/ddt`。
    ///
    /// 逆旋转配对同前向布局，未旋转维梯度直通。`angle = state + tanh(proj)·dt·π`：
    /// `dstate = dangle`；`dproj = dangle·(1−tanh²)·dt·π`；`ddt[n] = Σ_s dangle·tanh(proj)·π`。
    #[allow(clippy::too_many_arguments)] // 五槽前向 + 三槽上游梯度 + 布局标志按算子契约固定拆槽。
    pub(crate) fn rope_grad<E: HostScalar>(
        q: &Slice<E>,
        k: &Slice<E>,
        state: &Slice<E>,
        proj: &Slice<E>,
        dt: &Slice<E>,
        gq: &Slice<E>,
        gk: &Slice<E>,
        gang: &Slice<E>,
        pairwise: bool,
    ) -> Result<RopeGrads<E>> {
        if q.dims.len() != 3 || k.dims != q.dims {
            return Err(mismatch(&[3], &q.dims));
        }
        let (r, n, d) = (q.dims[0], q.dims[1], q.dims[2]);
        if d % 2 != 0 {
            return Err(FrameError::InvalidState(
                "rope: headdim must be even".into(),
            ));
        }
        if state.dims.len() != 2 || proj.dims != state.dims {
            return Err(mismatch(&[2], &state.dims));
        }
        let s = state.dims[1];
        if state.dims[0] != n || dt.dims != vec![n] {
            return Err(mismatch(&[n], &dt.dims));
        }
        if gq.dims != q.dims || gk.dims != k.dims || gang.dims != state.dims {
            return Err(mismatch(&q.dims, &gq.dims));
        }
        let pi = E::from_f64(std::f64::consts::PI);
        let one = E::one();
        let zero = E::zero();

        let mut cos = vec![vec![zero; s]; n];
        let mut sin = vec![vec![zero; s]; n];
        for nn in 0..n {
            for ss in 0..s {
                let ap = proj.elems[nn * s + ss].tanh();
                let ang = state.elems[nn * s + ss] + ap * dt.elems[nn] * pi;
                cos[nn][ss] = ang.cos();
                sin[nn][ss] = ang.sin();
            }
        }

        let half = d / 2;
        let inv_rotate = |g: &Slice<E>| -> Vec<E> {
            let mut dx = vec![zero; r * n * d];
            for rr in 0..r {
                for nn in 0..n {
                    if pairwise {
                        for dd in 0..d {
                            let flat = (rr * n + nn) * d + dd;
                            if dd < 2 * s {
                                let j = dd / 2;
                                let c = cos[nn][j];
                                let sg = sin[nn][j];
                                let g0 = g.elems[(rr * n + nn) * d + 2 * j];
                                let g1 = g.elems[(rr * n + nn) * d + 2 * j + 1];
                                dx[flat] = if dd % 2 == 0 {
                                    c * g0 + sg * g1
                                } else {
                                    zero - sg * g0 + c * g1
                                };
                            } else {
                                dx[flat] = g.elems[flat];
                            }
                        }
                    } else {
                        for j in 0..half {
                            let c = if j < s { cos[nn][j] } else { one };
                            let sg = if j < s { sin[nn][j] } else { zero };
                            let g0 = g.elems[(rr * n + nn) * d + j];
                            let g1 = g.elems[(rr * n + nn) * d + half + j];
                            dx[(rr * n + nn) * d + j] = c * g0 + sg * g1;
                            dx[(rr * n + nn) * d + half + j] = zero - sg * g0 + c * g1;
                        }
                    }
                }
            }
            dx
        };

        let dq = inv_rotate(gq);
        let dk = inv_rotate(gk);

        let mut dstate = vec![zero; n * s];
        let mut dproj = vec![zero; n * s];
        let mut ddt = vec![zero; n];
        for nn in 0..n {
            let mut dt_acc = zero;
            for ss in 0..s {
                let idx = nn * s + ss;
                let ga = gang.elems[idx];
                let t = proj.elems[idx].tanh();
                let sech2 = one - t * t;
                dstate[idx] = ga;
                dproj[idx] = ga * sech2 * dt.elems[nn] * pi;
                dt_acc = dt_acc + ga * t * pi;
            }
            ddt[nn] = dt_acc;
        }
        Ok((dq, dk, dstate, dproj, ddt))
    }
}

mod kernels {
    //! 参考内核私有契约与各族主机 oracle 实现（matmul / add / mul / silu / rms_norm / embedding）。
    //!
    //! 上层调度只经擦除态 [`crate::api::Kernel`] 持有本类型；本 trait 的单态方法
    //! 在装配边界由 [`super::bridge::HostKernel`] 按精度下钻调用，不暴露给 nn / engine / graph。

    use super::host::{
        arity, attention, attention_grad, binary, conv1d_causal, conv1d_causal_grad, embedding,
        embedding_grad, gelu, gelu_grad, gemv, gemv_grad_a, gemv_grad_x, heavy_tail,
        heavy_tail_grad, layer_norm, layer_norm_grad, matmul, matmul_grad_a, matmul_grad_b,
        mimo_gate, mimo_gate_grad, mimo_rank_proj, mimo_rank_proj_grad, mimo_scan, mimo_scan_grad,
        read_ids, read_view, recip_grad, reduce_to, rms_norm, rms_norm_grad, rope, rope_grad,
        route_topk, route_topk_grad, sigmoid, sigmoid_grad, silu, silu_grad, softmax, softmax_grad,
        softplus, softplus_grad, split_grad_put, split_slice, sqrt_grad, ssm_scan, ssm_scan_grad,
        trap_mix, unary, write_view, HostScalar, Slice, DEFAULT_NORM_EPS,
    };
    use crate::api::ExecutionContext;
    use crate::dtype::DType;
    use crate::prof::operator::{Adjoint, OpKind};
    use crate::std::error::{FrameError, Result};
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    /// 参考内核私有契约：同一算子族在不同后端 / 精度下各实现一份。
    pub(crate) trait ReferenceKernel: Send + Sync {
        /// 算子族（与内置算子对齐，供选核与回退匹配）。
        fn kind(&self) -> OpKind;

        /// 内核唯一名：默认 `reference_<族名>`；需要独立标签时覆写。
        fn name(&self) -> String {
            format!("reference_{}", self.kind().as_str())
        }

        /// 单态执行：精度已在装配适配器下钻到具体标量类型。
        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>>;

        /// 本算子族的局部 adjoint；纯推理 / 无反传需求的算子默认 `None`。
        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            None
        }
    }

    /// 取上游梯度首元素；缺失时按算子名报 arity（0 个上游梯度）。
    fn first_grad<'a>(op: &str, grad_out: &'a [TensorView]) -> Result<&'a TensorView> {
        grad_out.first().ok_or_else(|| arity(op, 1, 0))
    }

    /// 解包前向保存的单个输入；数量不符按算子名报 arity。
    fn saved_one<'a>(op: &str, saved: &'a [TensorView]) -> Result<&'a TensorView> {
        let [v] = saved else {
            return Err(arity(op, 1, saved.len()));
        };
        Ok(v)
    }

    /// 解包前向保存的两个输入；数量不符按算子名报 arity。
    fn saved_two<'a>(
        op: &str,
        saved: &'a [TensorView],
    ) -> Result<(&'a TensorView, &'a TensorView)> {
        let [a, b] = saved else {
            return Err(arity(op, 2, saved.len()));
        };
        Ok((a, b))
    }

    /// 解包前向保存的三个输入；数量不符按算子名报 arity。
    fn saved_three<'a>(
        op: &str,
        saved: &'a [TensorView],
    ) -> Result<(&'a TensorView, &'a TensorView, &'a TensorView)> {
        let [a, b, c] = saved else {
            return Err(arity(op, 3, saved.len()));
        };
        Ok((a, b, c))
    }

    /// 二元逐元素算子骨架：解包两输入 → 读视图 → `binary` 逐元素 → 写回；`op` 为无捕获
    /// 二元函数，`adjoint` 可选。算子只给族名 / 策略函数，执行样板只在本宏臂写一次。
    macro_rules! ref_binary {
        ($struct:ident, $kind:expr, $name:expr, $op:expr $(, adjoint = $adj:ident)?) => {
            pub(crate) struct $struct;

            impl ReferenceKernel for $struct {
                fn kind(&self) -> OpKind {
                    $kind
                }

                fn run_typed<E: HostScalar>(
                    &self,
                    inputs: &[TensorView],
                    ctx: &dyn ExecutionContext,
                ) -> Result<Vec<TensorView>> {
                    let [x, y] = inputs else {
                        return Err(arity($name, 2, inputs.len()));
                    };
                    let a = read_view::<E>(x)?;
                    let b = read_view::<E>(y)?;
                    let out = binary(&a, &b, $op)?;
                    Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
                }

                $(
                    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
                        Some(Box::new($adj))
                    }
                )?
            }
        };
    }

    /// 一元逐元素算子骨架：解包单输入 → 读视图 → `unary` 逐元素（形状不变）→ 写回。
    macro_rules! ref_unary {
        ($struct:ident, $kind:expr, $name:expr, $op:expr $(, adjoint = $adj:ident)?) => {
            pub(crate) struct $struct;

            impl ReferenceKernel for $struct {
                fn kind(&self) -> OpKind {
                    $kind
                }

                fn run_typed<E: HostScalar>(
                    &self,
                    inputs: &[TensorView],
                    ctx: &dyn ExecutionContext,
                ) -> Result<Vec<TensorView>> {
                    let [x] = inputs else {
                        return Err(arity($name, 1, inputs.len()));
                    };
                    let a = read_view::<E>(x)?;
                    let out = unary(&a, $op);
                    Ok(vec![write_view(&a.dims, &out.elems, ctx.device())?])
                }

                $(
                    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
                        Some(Box::new($adj))
                    }
                )?
            }
        };
    }

    pub(crate) struct RefMatmul;

    impl ReferenceKernel for RefMatmul {
        fn kind(&self) -> OpKind {
            OpKind::Matmul
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [a, b] = inputs else {
                return Err(arity("matmul", 2, inputs.len()));
            };
            let a = read_view::<E>(a)?;
            let b = read_view::<E>(b)?;
            let out = matmul(&a, &b)?;
            let dims = vec![a.dims[0], b.dims[1]];
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(MatmulAdjoint))
        }
    }

    pub(crate) struct RefGemv;

    impl ReferenceKernel for RefGemv {
        fn kind(&self) -> OpKind {
            OpKind::Gemv
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [a, x] = inputs else {
                return Err(arity("gemv", 2, inputs.len()));
            };
            let a = read_view::<E>(a)?;
            let x = read_view::<E>(x)?;
            let (dims, out) = gemv(&a, &x)?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(GemvAdjoint))
        }
    }

    /// 量化融合矩阵乘参考档：f32 激活 `[M, K]` × 量化块权重 `[K, N]`；权重先经 codec 解码到
    /// f32，再走主机矩阵乘。解码是纯主机闭环，不绑后端指令集；后端 mmq/mmvq 融合内核留 P2。
    pub(crate) struct RefQuantMatmul;

    impl ReferenceKernel for RefQuantMatmul {
        fn kind(&self) -> OpKind {
            OpKind::Matmul
        }

        fn name(&self) -> String {
            "reference_quant_matmul".into()
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [a, w] = inputs else {
                return Err(arity("quant_matmul", 2, inputs.len()));
            };
            if a.dtype() != DType::F32 {
                return Err(FrameError::UnsupportedDtype(a.dtype().as_str()));
            }
            let wd = w.dtype();
            if crate::dtype::codec::codec(wd).is_none() {
                return Err(FrameError::UnsupportedDtype(wd.as_str()));
            }
            let packed = w.storage().host_bytes().ok_or_else(|| {
                FrameError::InvalidState("quant matmul weight storage is not host-readable".into())
            })?;
            let w_numel = w.numel_checked()?;
            let mut wf = vec![0.0f32; w_numel];
            crate::dtype::codec::dequant(wd, packed, &mut wf)?;
            let av = read_view::<f32>(a)?;
            let ws = Slice {
                dims: w.shape().dims().to_vec(),
                elems: wf,
            };
            let out = matmul(&av, &ws)?;
            let dims = vec![av.dims[0], ws.dims[1]];
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }
    }

    /// FP8 权重矩阵乘参考档：f32 激活 `[M,K]` × FP8（e4m3 / e5m2）权重 `[K,N]`，
    /// 权重逐元素解码到 f32 后走主机矩阵乘；非 FP8 权重 / 非 f32 激活显式拒绝。
    /// 把 FP8 标量视图逐元素解码为 f32 切片；调用方先校验 dtype。
    fn fp8_slice(view: &TensorView) -> Result<Slice<f32>> {
        let dtype = view.dtype();
        let bytes = view.storage().host_bytes().ok_or_else(|| {
            FrameError::InvalidState("fp8 view storage is not host-readable".into())
        })?;
        let numel = view.numel_checked()?;
        let elems = (0..numel)
            .map(|i| dtype.decode_host_f64(bytes, i).map(|v| v as f32))
            .collect::<Result<Vec<_>>>()?;
        Ok(Slice {
            dims: view.shape().dims().to_vec(),
            elems,
        })
    }

    pub(crate) struct RefFp8Matmul;

    impl ReferenceKernel for RefFp8Matmul {
        fn kind(&self) -> OpKind {
            OpKind::Matmul
        }

        fn name(&self) -> String {
            "reference_fp8_matmul".into()
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [a, w] = inputs else {
                return Err(arity("fp8_matmul", 2, inputs.len()));
            };
            let wd = w.dtype();
            if !matches!(wd, DType::F8E4M3 | DType::F8E5M2) {
                return Err(FrameError::UnsupportedDtype(wd.as_str()));
            }
            let ws = fp8_slice(w)?;
            // 激活固定解码到 f32：f32 直读，FP8 逐元素解码；其余精度显式拒绝。
            let av = match a.dtype() {
                DType::F32 => read_view::<f32>(a)?,
                DType::F8E4M3 | DType::F8E5M2 => fp8_slice(a)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            let out = matmul(&av, &ws)?;
            let dims = vec![av.dims[0], ws.dims[1]];
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }
    }

    /// 矩阵乘反向：`C=A·B`，`grad_A = gout·Bᵀ`，`grad_B = Aᵀ·gout`。
    pub(crate) struct MatmulAdjoint;

    impl Adjoint for MatmulAdjoint {
        fn name(&self) -> &str {
            "matmul"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("matmul adjoint", grad_out)?;
            let (a, b) = saved_two("matmul adjoint saved", saved)?;
            let (grad_a, grad_b) = match gout.dtype() {
                DType::F32 => matmul_grad_typed::<f32>(gout, a, b)?,
                DType::F64 => matmul_grad_typed::<f64>(gout, a, b)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_a, grad_b])
        }
    }

    fn matmul_grad_typed<E: HostScalar>(
        gout: &TensorView,
        a: &TensorView,
        b: &TensorView,
    ) -> Result<(TensorView, TensorView)> {
        let g = read_view::<E>(gout)?;
        let av = read_view::<E>(a)?;
        let bv = read_view::<E>(b)?;
        let (da, ga) = matmul_grad_a(&g, &bv)?;
        let (db, gb) = matmul_grad_b(&av, &g)?;
        Ok((
            write_view(&da, &ga, gout.device())?,
            write_view(&db, &gb, gout.device())?,
        ))
    }

    /// 矩阵向量乘反向：`out = A·x`，`grad_A = gout·xᵀ`（外积），`grad_x = Aᵀ·gout`。
    pub(crate) struct GemvAdjoint;

    impl Adjoint for GemvAdjoint {
        fn name(&self) -> &str {
            "gemv"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("gemv adjoint", grad_out)?;
            let (a, x) = saved_two("gemv adjoint saved", saved)?;
            let (grad_a, grad_x) = match gout.dtype() {
                DType::F32 => gemv_grad_typed::<f32>(gout, a, x)?,
                DType::F64 => gemv_grad_typed::<f64>(gout, a, x)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_a, grad_x])
        }
    }

    fn gemv_grad_typed<E: HostScalar>(
        gout: &TensorView,
        a: &TensorView,
        x: &TensorView,
    ) -> Result<(TensorView, TensorView)> {
        let g = read_view::<E>(gout)?;
        let av = read_view::<E>(a)?;
        let xv = read_view::<E>(x)?;
        let (da, ga) = gemv_grad_a(&g, &xv)?;
        let (dx, gx) = gemv_grad_x(&av, &g)?;
        Ok((
            write_view(&da, &ga, gout.device())?,
            write_view(&dx, &gx, gout.device())?,
        ))
    }

    ref_binary!(
        RefAdd,
        OpKind::Add,
        "add",
        |l, r| l + r,
        adjoint = AddAdjoint
    );
    ref_binary!(
        RefMul,
        OpKind::Mul,
        "mul",
        |l, r| l * r,
        adjoint = MulAdjoint
    );
    ref_binary!(
        RefSub,
        OpKind::Sub,
        "sub",
        |l, r| l - r,
        adjoint = SubAdjoint
    );
    ref_binary!(
        RefScale,
        OpKind::Scale,
        "scale",
        |l, r| l * r,
        adjoint = MulAdjoint
    );
    ref_unary!(
        RefSqrt,
        OpKind::Sqrt,
        "sqrt",
        |v| v.sqrt(),
        adjoint = SqrtAdjoint
    );
    ref_binary!(
        RefMaximum,
        OpKind::Maximum,
        "maximum",
        |l, r| if l > r { l } else { r },
        adjoint = MaximumAdjoint
    );
    ref_binary!(
        RefClampMax,
        OpKind::ClampMax,
        "clamp_max",
        |l, r| if l > r { r } else { l },
        adjoint = ClampMaxAdjoint
    );
    ref_unary!(
        RefRecip,
        OpKind::Recip,
        "recip",
        |v| E::one() / v,
        adjoint = RecipAdjoint
    );

    /// Add 反向：两输入梯度均为上游梯度；广播维按分量求和归约到输入形状。
    pub(crate) struct AddAdjoint;

    impl Adjoint for AddAdjoint {
        fn name(&self) -> &str {
            "add"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("add adjoint", grad_out)?;
            let (a, b) = saved_two("add adjoint saved", saved)?;
            let grad_a = reduce_grad(gout, a)?;
            let grad_b = reduce_grad(gout, b)?;
            Ok(vec![grad_a, grad_b])
        }
    }

    /// 把上游梯度归约到目标输入形状；精度边界与前向参考内核一致。
    fn reduce_grad(gout: &TensorView, target: &TensorView) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => reduce_grad_typed::<f32>(gout, target),
            DType::F64 => reduce_grad_typed::<f64>(gout, target),
            _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
        }
    }

    fn reduce_grad_typed<E: HostScalar>(
        gout: &TensorView,
        target: &TensorView,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let t = read_view::<E>(target)?;
        let reduced = reduce_to(&g, &t.dims)?;
        write_view(&reduced.dims, &reduced.elems, gout.device())
    }

    /// Mul 反向：`z = x·y`，`∂L/∂x = ∂L/∂z·y`，`∂L/∂y = ∂L/∂z·x`；广播维归约到输入形状。
    pub(crate) struct MulAdjoint;

    impl Adjoint for MulAdjoint {
        fn name(&self) -> &str {
            "mul"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("mul adjoint", grad_out)?;
            let (x, y) = saved_two("mul adjoint saved", saved)?;
            let grad_x = mul_grad_broadcast(gout, y, x)?;
            let grad_y = mul_grad_broadcast(gout, x, y)?;
            Ok(vec![grad_x, grad_y])
        }
    }

    /// `gout · other` 后归约到 `target` 形状；精度边界与前向参考内核一致。
    fn mul_grad_broadcast(
        gout: &TensorView,
        other: &TensorView,
        target: &TensorView,
    ) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => mul_grad_broadcast_typed::<f32>(gout, other, target),
            DType::F64 => mul_grad_broadcast_typed::<f64>(gout, other, target),
            _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
        }
    }

    fn mul_grad_broadcast_typed<E: HostScalar>(
        gout: &TensorView,
        other: &TensorView,
        target: &TensorView,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let o = read_view::<E>(other)?;
        let t = read_view::<E>(target)?;
        let prod = binary(&g, &o, |l, r| l * r)?;
        let reduced = reduce_to(&prod, &t.dims)?;
        write_view(&reduced.dims, &reduced.elems, gout.device())
    }

    /// 一元逐元素反传通用下钻：`grad_x = f(x, gout)`，形状不变；精度边界同前向参考内核。
    fn unary_grad_typed<E: HostScalar>(
        gout: &TensorView,
        x: &TensorView,
        f: fn(&Slice<E>, &Slice<E>) -> Vec<E>,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let a = read_view::<E>(x)?;
        let out = f(&a, &g);
        write_view(&a.dims, &out, gout.device())
    }

    fn unary_grad_dispatch(
        gout: &TensorView,
        x: &TensorView,
        f32: fn(&Slice<f32>, &Slice<f32>) -> Vec<f32>,
        f64: fn(&Slice<f64>, &Slice<f64>) -> Vec<f64>,
    ) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => unary_grad_typed::<f32>(gout, x, f32),
            DType::F64 => unary_grad_typed::<f64>(gout, x, f64),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    /// Sqrt 反向：`grad_x = gout / (2·√x)`，saved 为前向输入 `x`。
    pub(crate) struct SqrtAdjoint;

    impl Adjoint for SqrtAdjoint {
        fn name(&self) -> &str {
            "sqrt"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("sqrt adjoint", grad_out)?;
            let x = saved_one("sqrt adjoint saved", saved)?;
            Ok(vec![unary_grad_dispatch(gout, x, sqrt_grad, sqrt_grad)?])
        }
    }

    /// Recip 反向：`grad_x = −gout / x²`，saved 为前向输入 `x`。
    pub(crate) struct RecipAdjoint;

    impl Adjoint for RecipAdjoint {
        fn name(&self) -> &str {
            "recip"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("recip adjoint", grad_out)?;
            let x = saved_one("recip adjoint saved", saved)?;
            Ok(vec![unary_grad_dispatch(gout, x, recip_grad, recip_grad)?])
        }
    }

    /// Softplus 反向：`grad_x = gout · σ(x)`，saved 为前向输入 `x`。
    pub(crate) struct SoftplusAdjoint;

    impl Adjoint for SoftplusAdjoint {
        fn name(&self) -> &str {
            "softplus"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("softplus adjoint", grad_out)?;
            let x = saved_one("softplus adjoint saved", saved)?;
            Ok(vec![unary_grad_dispatch(
                gout,
                x,
                softplus_grad,
                softplus_grad,
            )?])
        }
    }

    /// Sigmoid 反向：`grad_x = gout · σ(x)(1 − σ(x))`，saved 为前向输入 `x`。
    pub(crate) struct SigmoidAdjoint;

    impl Adjoint for SigmoidAdjoint {
        fn name(&self) -> &str {
            "sigmoid"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("sigmoid adjoint", grad_out)?;
            let x = saved_one("sigmoid adjoint saved", saved)?;
            Ok(vec![unary_grad_dispatch(
                gout,
                x,
                sigmoid_grad,
                sigmoid_grad,
            )?])
        }
    }

    /// Heavy-tail 反向：分段导数 `x ≥ 0 → 1`；`x < 0 → 1/(1−x)²`，saved 为输入 `x`。
    pub(crate) struct HeavyTailAdjoint;

    impl Adjoint for HeavyTailAdjoint {
        fn name(&self) -> &str {
            "heavy_tail"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("heavy_tail adjoint", grad_out)?;
            let x = saved_one("heavy_tail adjoint saved", saved)?;
            Ok(vec![unary_grad_dispatch(
                gout,
                x,
                heavy_tail_grad,
                heavy_tail_grad,
            )?])
        }
    }

    /// Sub 反向：`z = a − b`，`grad_a = gout`，`grad_b = −gout`；广播维归约到输入形状。
    pub(crate) struct SubAdjoint;

    impl Adjoint for SubAdjoint {
        fn name(&self) -> &str {
            "sub"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("sub adjoint", grad_out)?;
            let (a, b) = saved_two("sub adjoint saved", saved)?;
            let grad_a = reduce_grad(gout, a)?;
            let grad_b = reduce_grad_neg(gout, b)?;
            Ok(vec![grad_a, grad_b])
        }
    }

    /// 上游梯度取负后归约到目标形状（Sub 右输入反传）。
    fn reduce_grad_neg(gout: &TensorView, target: &TensorView) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => reduce_grad_neg_typed::<f32>(gout, target),
            DType::F64 => reduce_grad_neg_typed::<f64>(gout, target),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn reduce_grad_neg_typed<E: HostScalar>(
        gout: &TensorView,
        target: &TensorView,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let t = read_view::<E>(target)?;
        let neg = Slice {
            dims: g.dims.clone(),
            elems: g.elems.iter().map(|&v| -v).collect(),
        };
        let reduced = reduce_to(&neg, &t.dims)?;
        write_view(&reduced.dims, &reduced.elems, gout.device())
    }

    /// Maximum 反向：`z = max(l, r)`；`grad_l = gout·[l>r]`，`grad_r = gout·[r>l]`，相等取 0 次梯度。
    pub(crate) struct MaximumAdjoint;

    impl Adjoint for MaximumAdjoint {
        fn name(&self) -> &str {
            "maximum"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("maximum adjoint", grad_out)?;
            let (l, r) = saved_two("maximum adjoint saved", saved)?;
            let grad_l = binary_mask_grad(gout, l, r, l, true)?;
            let grad_r = binary_mask_grad(gout, l, r, r, false)?;
            Ok(vec![grad_l, grad_r])
        }
    }

    /// ClampMax 反向：`z = min(l, cap)`；`grad_l = gout·[l<cap]`，`grad_cap = gout·[cap<l]`。
    pub(crate) struct ClampMaxAdjoint;

    impl Adjoint for ClampMaxAdjoint {
        fn name(&self) -> &str {
            "clamp_max"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("clamp_max adjoint", grad_out)?;
            let (l, cap) = saved_two("clamp_max adjoint saved", saved)?;
            let grad_l = binary_mask_grad(gout, l, cap, l, false)?;
            let grad_cap = binary_mask_grad(gout, l, cap, cap, true)?;
            Ok(vec![grad_l, grad_cap])
        }
    }

    /// 二元逐元素掩码梯度：`gout · keep(l, r)` 后归约到目标形状。
    ///
    /// `left=true` 谓词为 `l > r`（Maximum 左路）；`left=false` 谓词为 `r > l`。
    /// ClampMax 把两路口谓词对调：被截断输入路谓词 `l < cap`，阈值路 `cap < l`。
    fn binary_mask_grad(
        gout: &TensorView,
        l: &TensorView,
        r: &TensorView,
        target: &TensorView,
        left: bool,
    ) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => binary_mask_grad_typed::<f32>(gout, l, r, target, left),
            DType::F64 => binary_mask_grad_typed::<f64>(gout, l, r, target, left),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn binary_mask_grad_typed<E: HostScalar>(
        gout: &TensorView,
        l: &TensorView,
        r: &TensorView,
        target: &TensorView,
        left: bool,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let lv = read_view::<E>(l)?;
        let rv = read_view::<E>(r)?;
        let t = read_view::<E>(target)?;
        let mask = if left {
            binary(&lv, &rv, |a, b| if a > b { E::one() } else { E::zero() })?
        } else {
            binary(&lv, &rv, |a, b| if b > a { E::one() } else { E::zero() })?
        };
        let gated = binary(&g, &mask, |gg, m| gg * m)?;
        let reduced = reduce_to(&gated, &t.dims)?;
        write_view(&reduced.dims, &reduced.elems, gout.device())
    }

    pub(crate) struct RefSilu;

    impl ReferenceKernel for RefSilu {
        fn kind(&self) -> OpKind {
            OpKind::Silu
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x] = inputs else {
                return Err(arity("silu", 1, inputs.len()));
            };
            let a = read_view::<E>(x)?;
            let out = silu(&a);
            Ok(vec![write_view(&a.dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(SiluAdjoint))
        }
    }

    /// SiLU 反向：`grad_x = grad_out · σ(x)·(1 + x·(1 − σ(x)))`，saved 为前向输入 `x`。
    pub(crate) struct SiluAdjoint;

    impl Adjoint for SiluAdjoint {
        fn name(&self) -> &str {
            "silu"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("silu adjoint", grad_out)?;
            let x = saved_one("silu adjoint saved", saved)?;
            let grad_x = silu_backward_grad(gout, x)?;
            Ok(vec![grad_x])
        }
    }

    /// 重算 `silu(x)` 为同形视图；Gate 反传需要门控前向值作乘子。
    fn silu_view(x: &TensorView) -> Result<TensorView> {
        match x.dtype() {
            DType::F32 => silu_view_typed::<f32>(x),
            DType::F64 => silu_view_typed::<f64>(x),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn silu_view_typed<E: HostScalar>(x: &TensorView) -> Result<TensorView> {
        let a = read_view::<E>(x)?;
        let s = Slice {
            dims: a.dims.clone(),
            elems: silu(&a),
        };
        write_view(&s.dims, &s.elems, x.device())
    }

    /// `1 − x` 同形视图；TrapMix 反传 prev 路乘子。
    fn one_minus_view(x: &TensorView) -> Result<TensorView> {
        match x.dtype() {
            DType::F32 => one_minus_view_typed::<f32>(x),
            DType::F64 => one_minus_view_typed::<f64>(x),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn one_minus_view_typed<E: HostScalar>(x: &TensorView) -> Result<TensorView> {
        let a = read_view::<E>(x)?;
        let one = E::one();
        let elems = a.elems.iter().map(|&v| one - v).collect();
        let s = Slice {
            dims: a.dims.clone(),
            elems,
        };
        write_view(&s.dims, &s.elems, x.device())
    }

    /// `a − b` 广播视图；TrapMix 反传 trap 路差值乘子。
    fn sub_view(a: &TensorView, b: &TensorView) -> Result<TensorView> {
        match a.dtype() {
            DType::F32 => sub_view_typed::<f32>(a, b),
            DType::F64 => sub_view_typed::<f64>(a, b),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn sub_view_typed<E: HostScalar>(a: &TensorView, b: &TensorView) -> Result<TensorView> {
        let la = read_view::<E>(a)?;
        let lb = read_view::<E>(b)?;
        let s = binary(&la, &lb, |l, r| l - r)?;
        write_view(&s.dims, &s.elems, a.device())
    }

    /// Gate 反向：`out = silu(gate)·up`；`grad_up = silu(gate)·gout`，
    /// `grad_gate = silu'(gate)·up·gout`；广播维归约到各输入形状。
    pub(crate) struct GateAdjoint;

    impl Adjoint for GateAdjoint {
        fn name(&self) -> &str {
            "gate"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("gate adjoint", grad_out)?;
            let (gate, up) = saved_two("gate adjoint saved", saved)?;
            let silu_gate = silu_view(gate)?;
            let grad_up = mul_grad_broadcast(gout, &silu_gate, up)?;
            let dgate_pre = silu_backward_grad(gout, gate)?;
            let grad_gate = mul_grad_broadcast(&dgate_pre, up, gate)?;
            Ok(vec![grad_gate, grad_up])
        }
    }

    /// TrapMix 反向：`out = trap·cur + (1−trap)·prev`；`grad_cur = trap·gout`，
    /// `grad_prev = (1−trap)·gout`，`grad_trap = (cur−prev)·gout`；广播维归约到各输入形状。
    pub(crate) struct TrapMixAdjoint;

    impl Adjoint for TrapMixAdjoint {
        fn name(&self) -> &str {
            "trap_mix"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("trap_mix adjoint", grad_out)?;
            let (trap, cur, prev) = saved_three("trap_mix adjoint saved", saved)?;
            let grad_cur = mul_grad_broadcast(gout, trap, cur)?;
            let one_minus = one_minus_view(trap)?;
            let grad_prev = mul_grad_broadcast(gout, &one_minus, prev)?;
            let diff = sub_view(cur, prev)?;
            let grad_trap = mul_grad_broadcast(gout, &diff, trap)?;
            Ok(vec![grad_trap, grad_cur, grad_prev])
        }
    }

    /// Split 反向：段梯度回填到原张量 `[lo, hi)` 区间，轴外其余位置填零；`bounds` 是常量配置边，
    /// 不回流梯度，返回槽只对应可微输入 `x`。
    pub(crate) struct SplitAdjoint;

    impl Adjoint for SplitAdjoint {
        fn name(&self) -> &str {
            "split"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("split adjoint", grad_out)?;
            let (x, bounds) = saved_two("split adjoint saved", saved)?;
            let ids = read_ids(bounds)?;
            let [axis, lo, hi] = ids[..] else {
                return Err(FrameError::InvalidState(
                    "split bounds must be [axis, lo, hi]".into(),
                ));
            };
            let grad_x = match gout.dtype() {
                DType::F32 => split_grad_typed::<f32>(gout, x, axis, lo, hi)?,
                DType::F64 => split_grad_typed::<f64>(gout, x, axis, lo, hi)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_x])
        }
    }

    fn split_grad_typed<E: HostScalar>(
        gout: &TensorView,
        x: &TensorView,
        axis: usize,
        lo: usize,
        hi: usize,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let src_dims = x.shape().dims().to_vec();
        let (dims, elems) = split_grad_put(&g, &src_dims, axis, lo, hi)?;
        write_view(&dims, &elems, gout.device())
    }

    /// SwiGLU 门控：`out = silu(gate) · up`，两路按广播逐元素相乘；参考档固定 silu 门控。
    pub(crate) struct RefGate;

    impl ReferenceKernel for RefGate {
        fn kind(&self) -> OpKind {
            OpKind::Gate
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [gate, up] = inputs else {
                return Err(arity("gate", 2, inputs.len()));
            };
            let gate = read_view::<E>(gate)?;
            let up = read_view::<E>(up)?;
            let gated = Slice {
                dims: gate.dims.clone(),
                elems: silu(&gate),
            };
            let out = binary(&gated, &up, |l, r| l * r)?;
            Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(GateAdjoint))
        }
    }

    /// `gout · silu'(x)` 元素级梯度；精度边界与前向参考内核一致。
    fn silu_backward_grad(gout: &TensorView, x: &TensorView) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => silu_backward_grad_typed::<f32>(gout, x),
            DType::F64 => silu_backward_grad_typed::<f64>(gout, x),
            _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
        }
    }

    fn silu_backward_grad_typed<E: HostScalar>(
        gout: &TensorView,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let a = read_view::<E>(x)?;
        let out = silu_grad(&a, &g);
        write_view(&a.dims, &out, gout.device())
    }

    pub(crate) struct RefRmsNorm;

    impl ReferenceKernel for RefRmsNorm {
        fn kind(&self) -> OpKind {
            OpKind::RmsNorm
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, weight] = inputs else {
                return Err(arity("rms_norm", 2, inputs.len()));
            };
            let a = read_view::<E>(x)?;
            let w = read_view::<E>(weight)?;
            let eps = E::from_f64(DEFAULT_NORM_EPS);
            let out = rms_norm(&a, &w, eps)?;
            Ok(vec![write_view(&a.dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(RmsNormAdjoint))
        }
    }

    /// RMSNorm 反向：`grad_x` 回映到输入，`grad_w` 按列累加。
    pub(crate) struct RmsNormAdjoint;

    impl Adjoint for RmsNormAdjoint {
        fn name(&self) -> &str {
            "rms_norm"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("rms_norm adjoint", grad_out)?;
            let (x, w) = saved_two("rms_norm adjoint saved", saved)?;
            let (grad_x, grad_w) = match gout.dtype() {
                DType::F32 => norm_grad_typed::<f32, _>(gout, x, w, rms_norm_grad)?,
                DType::F64 => norm_grad_typed::<f64, _>(gout, x, w, rms_norm_grad)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_x, grad_w])
        }
    }

    /// 归一化族两输入反传通用下钻：`f(x, w, gout, eps) → (grad_x, grad_w)`。
    fn norm_grad_typed<E: HostScalar, F>(
        gout: &TensorView,
        x: &TensorView,
        w: &TensorView,
        f: F,
    ) -> Result<(TensorView, TensorView)>
    where
        F: FnOnce(&Slice<E>, &Slice<E>, &Slice<E>, E) -> Result<(Vec<E>, Vec<E>)>,
    {
        let g = read_view::<E>(gout)?;
        let xv = read_view::<E>(x)?;
        let wv = read_view::<E>(w)?;
        let eps = E::from_f64(DEFAULT_NORM_EPS);
        let (gx, gw) = f(&xv, &wv, &g, eps)?;
        Ok((
            write_view(&xv.dims, &gx, gout.device())?,
            write_view(&wv.dims, &gw, gout.device())?,
        ))
    }

    pub(crate) struct RefEmbedding;

    impl ReferenceKernel for RefEmbedding {
        fn kind(&self) -> OpKind {
            OpKind::Embedding
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [ids, weight] = inputs else {
                return Err(arity("embedding", 2, inputs.len()));
            };
            let index = read_ids(ids)?;
            let w = read_view::<E>(weight)?;
            let (dims, out) = embedding(&index, &w)?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(EmbeddingAdjoint))
        }
    }

    /// Embedding 反向：权重行按引用累加梯度；索引不可微，占位零梯度保持槽位对齐。
    pub(crate) struct EmbeddingAdjoint;

    impl Adjoint for EmbeddingAdjoint {
        fn name(&self) -> &str {
            "embedding"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("embedding adjoint", grad_out)?;
            let (ids, weight) = saved_two("embedding adjoint saved", saved)?;
            let grad_w = match gout.dtype() {
                DType::F32 => embed_grad_typed::<f32>(gout, ids, weight)?,
                DType::F64 => embed_grad_typed::<f64>(gout, ids, weight)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            let ids_grad = zero_like(ids)?;
            Ok(vec![ids_grad, grad_w])
        }
    }

    fn embed_grad_typed<E: HostScalar>(
        gout: &TensorView,
        ids: &TensorView,
        weight: &TensorView,
    ) -> Result<TensorView> {
        let index = read_ids(ids)?;
        let g = read_view::<E>(gout)?;
        let wv = read_view::<E>(weight)?;
        let vocab = wv.dims[0];
        let d = wv.dims[1];
        let gw = embedding_grad(&index, &g, vocab, d);
        write_view(&wv.dims, &gw, gout.device())
    }

    /// 构造与视图同形的零梯度占位（不可微输入槽位对齐用）；宽度按视图精度取，量化子字节类型按 1B 兜底。
    fn zero_like(view: &TensorView) -> Result<TensorView> {
        let numel = view.numel_checked()?;
        let width = view.dtype().scalar_bytes().max(1);
        let bytes = vec![0u8; numel * width];
        let storage = Storage::from_host(bytes, view.dtype(), view.device());
        TensorView::contiguous(storage, view.shape().clone())
    }

    pub(crate) struct RefLayerNorm;

    impl ReferenceKernel for RefLayerNorm {
        fn kind(&self) -> OpKind {
            OpKind::LayerNorm
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, weight] = inputs else {
                return Err(arity("layer_norm", 2, inputs.len()));
            };
            let a = read_view::<E>(x)?;
            let w = read_view::<E>(weight)?;
            let eps = E::from_f64(DEFAULT_NORM_EPS);
            let out = layer_norm(&a, &w, eps)?;
            Ok(vec![write_view(&a.dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(LayerNormAdjoint))
        }
    }

    /// LayerNorm 反向：`grad_x` 回映到输入，`grad_w` 按列累加。
    pub(crate) struct LayerNormAdjoint;

    impl Adjoint for LayerNormAdjoint {
        fn name(&self) -> &str {
            "layer_norm"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("layer_norm adjoint", grad_out)?;
            let (x, w) = saved_two("layer_norm adjoint saved", saved)?;
            let (grad_x, grad_w) = match gout.dtype() {
                DType::F32 => norm_grad_typed::<f32, _>(gout, x, w, layer_norm_grad)?,
                DType::F64 => norm_grad_typed::<f64, _>(gout, x, w, layer_norm_grad)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_x, grad_w])
        }
    }

    pub(crate) struct RefSoftmax;

    impl ReferenceKernel for RefSoftmax {
        fn kind(&self) -> OpKind {
            OpKind::Softmax
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x] = inputs else {
                return Err(arity("softmax", 1, inputs.len()));
            };
            let a = read_view::<E>(x)?;
            let out = softmax(&a)?;
            Ok(vec![write_view(&a.dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(SoftmaxAdjoint))
        }
    }

    /// Softmax 反向：`grad_x = y ⊙ (gout − Σ(y⊙gout))`，saved 为前向输出 `y`。
    pub(crate) struct SoftmaxAdjoint;

    impl Adjoint for SoftmaxAdjoint {
        fn name(&self) -> &str {
            "softmax"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("softmax adjoint", grad_out)?;
            let y = saved_one("softmax adjoint saved", saved)?;
            let grad_x = match gout.dtype() {
                DType::F32 => softmax_grad_typed::<f32>(gout, y)?,
                DType::F64 => softmax_grad_typed::<f64>(gout, y)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_x])
        }
    }

    fn softmax_grad_typed<E: HostScalar>(gout: &TensorView, y: &TensorView) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let yv = read_view::<E>(y)?;
        let out = softmax_grad(&yv, &g)?;
        write_view(&yv.dims, &out, gout.device())
    }

    pub(crate) struct RefAttention;

    impl ReferenceKernel for RefAttention {
        fn kind(&self) -> OpKind {
            OpKind::Attention
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [q, k, v] = inputs else {
                return Err(arity("attention", 3, inputs.len()));
            };
            let qs = read_view::<E>(q)?;
            let ks = read_view::<E>(k)?;
            let vs = read_view::<E>(v)?;
            let (dims, out) = attention(&qs, &ks, &vs)?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(AttentionAdjoint))
        }
    }

    /// 注意力反向：saved 为前向 `[q, k, v]`；返回同序 `[dq, dk, dv]`。
    pub(crate) struct AttentionAdjoint;

    impl Adjoint for AttentionAdjoint {
        fn name(&self) -> &str {
            "attention"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("attention adjoint", grad_out)?;
            let (q, k, v) = saved_three("attention adjoint saved", saved)?;
            let grads = match gout.dtype() {
                DType::F32 => attention_grad_typed::<f32>(gout, q, k, v)?,
                DType::F64 => attention_grad_typed::<f64>(gout, q, k, v)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    fn attention_grad_typed<E: HostScalar>(
        gout: &TensorView,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
    ) -> Result<Vec<TensorView>> {
        let g = read_view::<E>(gout)?;
        let qs = read_view::<E>(q)?;
        let ks = read_view::<E>(k)?;
        let vs = read_view::<E>(v)?;
        let (dq, dk, dv) = attention_grad(&qs, &ks, &vs, &g)?;
        let dq_v = write_view(&qs.dims, &dq, gout.device())?;
        let dk_v = write_view(&ks.dims, &dk, gout.device())?;
        let dv_v = write_view(&vs.dims, &dv, gout.device())?;
        Ok(vec![dq_v, dk_v, dv_v])
    }

    pub(crate) struct RefRouteTopK;

    impl ReferenceKernel for RefRouteTopK {
        fn kind(&self) -> OpKind {
            OpKind::RouteTopK
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [logits, k_view] = inputs else {
                return Err(arity("route_topk", 2, inputs.len()));
            };
            let k = read_ids(k_view)?
                .first()
                .copied()
                .ok_or_else(|| arity("route_topk k", 1, 0))?;
            let lg = read_view::<E>(logits)?;
            let (dims, out) = route_topk(&lg, k)?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(RouteTopKAdjoint))
        }
    }

    /// 路由反向：saved `[logits, k]`；`k` 不可微，仅回 `dlogits` 一槽。
    pub(crate) struct RouteTopKAdjoint;

    impl Adjoint for RouteTopKAdjoint {
        fn name(&self) -> &str {
            "route_topk"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("route_topk adjoint", grad_out)?;
            let (logits, k_view) = saved_two("route_topk adjoint saved", saved)?;
            let k = read_ids(k_view)?
                .first()
                .copied()
                .ok_or_else(|| arity("route_topk k", 1, 0))?;
            let grad = match gout.dtype() {
                DType::F32 => route_topk_grad_typed::<f32>(gout, logits, k)?,
                DType::F64 => route_topk_grad_typed::<f64>(gout, logits, k)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad])
        }
    }

    fn route_topk_grad_typed<E: HostScalar>(
        gout: &TensorView,
        logits: &TensorView,
        k: usize,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let lg = read_view::<E>(logits)?;
        let out = route_topk_grad(&lg, k, &g)?;
        write_view(&lg.dims, &out, gout.device())
    }

    pub(crate) struct RefGelu;

    impl ReferenceKernel for RefGelu {
        fn kind(&self) -> OpKind {
            OpKind::Gelu
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x] = inputs else {
                return Err(arity("gelu", 1, inputs.len()));
            };
            let a = read_view::<E>(x)?;
            let out = gelu(&a);
            Ok(vec![write_view(&a.dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(GeluAdjoint))
        }
    }

    macro_rules! unary_activation {
        ($struct:ident, $kind:expr, $name:expr, $helper:ident $(, adjoint = $adj:ident)?) => {
            pub(crate) struct $struct;

            impl ReferenceKernel for $struct {
                fn kind(&self) -> OpKind {
                    $kind
                }

                fn run_typed<E: HostScalar>(
                    &self,
                    inputs: &[TensorView],
                    ctx: &dyn ExecutionContext,
                ) -> Result<Vec<TensorView>> {
                    let [x] = inputs else {
                        return Err(arity($name, 1, inputs.len()));
                    };
                    let a = read_view::<E>(x)?;
                    let out = $helper(&a);
                    Ok(vec![write_view(&a.dims, &out, ctx.device())?])
                }

                $(
                    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
                        Some(Box::new($adj))
                    }
                )?
            }
        };
    }

    unary_activation!(
        RefSoftplus,
        OpKind::Softplus,
        "softplus",
        softplus,
        adjoint = SoftplusAdjoint
    );
    unary_activation!(
        RefSigmoid,
        OpKind::Sigmoid,
        "sigmoid",
        sigmoid,
        adjoint = SigmoidAdjoint
    );
    unary_activation!(
        RefHeavyTail,
        OpKind::HeavyTail,
        "heavy_tail",
        heavy_tail,
        adjoint = HeavyTailAdjoint
    );

    /// GELU 反向：`grad_x = grad_out · (0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π))`，saved 为前向输入 `x`。
    pub(crate) struct GeluAdjoint;

    impl Adjoint for GeluAdjoint {
        fn name(&self) -> &str {
            "gelu"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("gelu adjoint", grad_out)?;
            let x = saved_one("gelu adjoint saved", saved)?;
            let grad_x = gelu_backward_grad(gout, x)?;
            Ok(vec![grad_x])
        }
    }

    /// `gout · gelu'(x)` 元素级梯度；精度边界与前向参考内核一致。
    fn gelu_backward_grad(gout: &TensorView, x: &TensorView) -> Result<TensorView> {
        match gout.dtype() {
            DType::F32 => gelu_backward_grad_typed::<f32>(gout, x),
            DType::F64 => gelu_backward_grad_typed::<f64>(gout, x),
            _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
        }
    }

    fn gelu_backward_grad_typed<E: HostScalar>(
        gout: &TensorView,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = read_view::<E>(gout)?;
        let a = read_view::<E>(x)?;
        let out = gelu_grad(&a, &g);
        write_view(&a.dims, &out, gout.device())
    }

    /// 因果一维卷积参考内核：`x [L, Cin]`、`w [Cout, Cin, K]`、可选 `bias [Cout]`。
    pub(crate) struct RefConv1dCausal;

    impl ReferenceKernel for RefConv1dCausal {
        fn kind(&self) -> OpKind {
            OpKind::Conv1dCausal
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, w, bias @ ..] = inputs else {
                return Err(arity("conv1d_causal", 3, inputs.len()));
            };
            let x = read_view::<E>(x)?;
            let w = read_view::<E>(w)?;
            let bias = bias.first().map(read_view::<E>).transpose()?;
            let (dims, out) = conv1d_causal(&x, &w, bias.as_ref())?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(Conv1dCausalAdjoint))
        }
    }

    /// Conv1dCausal 反向：saved `[x, w, bias?]`；梯度 `[gout]`；
    /// 返回同序 `[dx, dw, db?]`，bias 槽随前向可选。
    pub(crate) struct Conv1dCausalAdjoint;

    impl Adjoint for Conv1dCausalAdjoint {
        fn name(&self) -> &str {
            "conv1d_causal"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let [gout] = grad_out else {
                return Err(arity("conv1d_causal adjoint grad", 1, grad_out.len()));
            };
            let [x, w, bias @ ..] = saved else {
                return Err(arity("conv1d_causal adjoint saved", 2, saved.len()));
            };
            let bias = bias.first();
            let grads = match gout.dtype() {
                DType::F32 => conv1d_causal_grad_typed::<f32>(x, w, bias, gout)?,
                DType::F64 => conv1d_causal_grad_typed::<f64>(x, w, bias, gout)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    fn conv1d_causal_grad_typed<E: HostScalar>(
        x: &TensorView,
        w: &TensorView,
        bias: Option<&TensorView>,
        gout: &TensorView,
    ) -> Result<Vec<TensorView>> {
        let xs = read_view::<E>(x)?;
        let ws = read_view::<E>(w)?;
        let bs = bias.map(read_view::<E>).transpose()?;
        let gs = read_view::<E>(gout)?;
        let has_bias = bs.is_some();
        let (dx, dw, db) = conv1d_causal_grad(&gs, &xs, &ws, has_bias)?;
        let mut out = vec![
            write_view(&xs.dims, &dx, gout.device())?,
            write_view(&ws.dims, &dw, gout.device())?,
        ];
        if let (Some(db), Some(bs)) = (db, bs) {
            out.push(write_view(&bs.dims, &db, gout.device())?);
        }
        Ok(out)
    }

    /// 选择性状态空间扫描参考内核：六槽 `[x, delta, a, b, c, d]`，形状见 [`ssm_scan`]。
    pub(crate) struct RefSsmScan;

    impl ReferenceKernel for RefSsmScan {
        fn kind(&self) -> OpKind {
            OpKind::SsmScan
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, delta, a, b, c, d] = inputs else {
                return Err(arity("ssm_scan", 6, inputs.len()));
            };
            let x = read_view::<E>(x)?;
            let delta = read_view::<E>(delta)?;
            let a = read_view::<E>(a)?;
            let b = read_view::<E>(b)?;
            let c = read_view::<E>(c)?;
            let d = read_view::<E>(d)?;
            let (dims, out) = ssm_scan(&x, &delta, &a, &b, &c, &d)?;
            Ok(vec![write_view(&dims, &out, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(SsmScanAdjoint))
        }
    }

    /// SsmScan 反向：saved 六槽 `[x, delta, a, b, c, d]`；梯度 `[gout]`；
    /// 返回同序 `[dx, ddelta, da, db, dc, dd]`。
    pub(crate) struct SsmScanAdjoint;

    impl Adjoint for SsmScanAdjoint {
        fn name(&self) -> &str {
            "ssm_scan"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let [gout] = grad_out else {
                return Err(arity("ssm_scan adjoint grad", 1, grad_out.len()));
            };
            let [x, delta, a, b, c, d] = saved else {
                return Err(arity("ssm_scan adjoint saved", 6, saved.len()));
            };
            let grads = match gout.dtype() {
                DType::F32 => ssm_scan_grad_typed::<f32>(x, delta, a, b, c, d, gout)?,
                DType::F64 => ssm_scan_grad_typed::<f64>(x, delta, a, b, c, d, gout)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    fn ssm_scan_grad_typed<E: HostScalar>(
        x: &TensorView,
        delta: &TensorView,
        a: &TensorView,
        b: &TensorView,
        c: &TensorView,
        d: &TensorView,
        gout: &TensorView,
    ) -> Result<Vec<TensorView>> {
        let xs = read_view::<E>(x)?;
        let ds = read_view::<E>(delta)?;
        let as_ = read_view::<E>(a)?;
        let bs = read_view::<E>(b)?;
        let cs = read_view::<E>(c)?;
        let dvs = read_view::<E>(d)?;
        let gs = read_view::<E>(gout)?;
        let (dx, ddelta, da, db, dc, dd) = ssm_scan_grad(&xs, &ds, &as_, &bs, &cs, &dvs, &gs)?;
        let dxv = write_view(&xs.dims, &dx, x.device())?;
        let ddeltav = write_view(&ds.dims, &ddelta, delta.device())?;
        let dav = write_view(&as_.dims, &da, a.device())?;
        let dbv = write_view(&bs.dims, &db, b.device())?;
        let dcv = write_view(&cs.dims, &dc, c.device())?;
        let dskipv = write_view(&dvs.dims, &dd, d.device())?;
        Ok(vec![dxv, ddeltav, dav, dbv, dcv, dskipv])
    }

    /// Mamba-3 MIMO 梯形三项扫描参考内核：十一槽 `[state, x, xproj, b, b_prev, x_prev,
    /// c, a, dt, trap, d]`，输出 `[new_state, out_r]`；形状见 [`mimo_scan`]。
    pub(crate) struct RefMimoScan;

    impl ReferenceKernel for RefMimoScan {
        fn kind(&self) -> OpKind {
            OpKind::MimoScan
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d] = inputs else {
                return Err(arity("mimo_scan", 11, inputs.len()));
            };
            let state = read_view::<E>(state)?;
            let x = read_view::<E>(x)?;
            let xproj = read_view::<E>(xproj)?;
            let b = read_view::<E>(b)?;
            let b_prev = read_view::<E>(b_prev)?;
            let x_prev = read_view::<E>(x_prev)?;
            let c = read_view::<E>(c)?;
            let a = read_view::<E>(a)?;
            let dt = read_view::<E>(dt)?;
            let trap = read_view::<E>(trap)?;
            let d = read_view::<E>(d)?;
            let ((st_dims, st), (out_dims, out)) = mimo_scan(
                &state, &x, &xproj, &b, &b_prev, &x_prev, &c, &a, &dt, &trap, &d,
            )?;
            let st_view = write_view(&st_dims, &st, ctx.device())?;
            let out_view = write_view(&out_dims, &out, ctx.device())?;
            Ok(vec![st_view, out_view])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(MimoScanAdjoint))
        }
    }

    /// MimoScan 反向：saved 十一槽 `[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d]`；
    /// 梯度双槽 `[g_state, g_out]`；返回同序十一槽梯度。
    pub(crate) struct MimoScanAdjoint;

    impl Adjoint for MimoScanAdjoint {
        fn name(&self) -> &str {
            "mimo_scan"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let [g_state, g_out] = grad_out else {
                return Err(arity("mimo_scan adjoint grad", 2, grad_out.len()));
            };
            let [state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d] = saved else {
                return Err(arity("mimo_scan adjoint saved", 11, saved.len()));
            };
            let grads = match g_state.dtype() {
                DType::F32 => mimo_scan_grad_typed::<f32>(
                    state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d, g_state, g_out,
                )?,
                DType::F64 => mimo_scan_grad_typed::<f64>(
                    state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d, g_state, g_out,
                )?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mimo_scan_grad_typed<E: HostScalar>(
        state: &TensorView,
        x: &TensorView,
        xproj: &TensorView,
        b: &TensorView,
        b_prev: &TensorView,
        x_prev: &TensorView,
        c: &TensorView,
        a: &TensorView,
        dt: &TensorView,
        trap: &TensorView,
        d: &TensorView,
        g_state: &TensorView,
        g_out: &TensorView,
    ) -> Result<Vec<TensorView>> {
        let st = read_view::<E>(state)?;
        let xs = read_view::<E>(x)?;
        let xps = read_view::<E>(xproj)?;
        let bs = read_view::<E>(b)?;
        let bps = read_view::<E>(b_prev)?;
        let xps_prev = read_view::<E>(x_prev)?;
        let cs = read_view::<E>(c)?;
        let as_ = read_view::<E>(a)?;
        let dts = read_view::<E>(dt)?;
        let tr = read_view::<E>(trap)?;
        let dv = read_view::<E>(d)?;
        let gs = read_view::<E>(g_state)?;
        let go = read_view::<E>(g_out)?;
        let (dstate, dx, dxproj, db, db_prev, dx_prev, dc, da, ddt, dtrap, dd) = mimo_scan_grad(
            &st, &xs, &xps, &bs, &bps, &xps_prev, &cs, &as_, &dts, &tr, &dv, &gs, &go,
        )?;
        let dstatev = write_view(&st.dims, &dstate, state.device())?;
        let dxv = write_view(&xs.dims, &dx, x.device())?;
        let dxpjv = write_view(&xps.dims, &dxproj, xproj.device())?;
        let dbv = write_view(&bs.dims, &db, b.device())?;
        let dbpv = write_view(&bps.dims, &db_prev, b_prev.device())?;
        let dxprv = write_view(&xps_prev.dims, &dx_prev, x_prev.device())?;
        let dcv = write_view(&cs.dims, &dc, c.device())?;
        let dav = write_view(&as_.dims, &da, a.device())?;
        let ddtv = write_view(&dts.dims, &ddt, dt.device())?;
        let dtrv = write_view(&tr.dims, &dtrap, trap.device())?;
        let ddv = write_view(&dv.dims, &dd, d.device())?;
        Ok(vec![
            dstatev, dxv, dxpjv, dbv, dbpv, dxprv, dcv, dav, ddtv, dtrv, ddv,
        ])
    }

    /// RoPE 成对旋转参考内核（交错 pairwise，SISO 口径）：五槽
    /// `[q, k, angle_state, angle_proj, dt]`，输出 `[q_out, k_out, angle_new]`；形状见 [`rope`]。
    pub(crate) struct RefRopePairwise;

    impl ReferenceKernel for RefRopePairwise {
        fn kind(&self) -> OpKind {
            OpKind::RoPE
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [q, k, angle_state, angle_proj, dt] = inputs else {
                return Err(arity("rope", 5, inputs.len()));
            };
            let q = read_view::<E>(q)?;
            let k = read_view::<E>(k)?;
            let angle_state = read_view::<E>(angle_state)?;
            let angle_proj = read_view::<E>(angle_proj)?;
            let dt = read_view::<E>(dt)?;
            let (q_out, k_out, angle_new) =
                rope(&q, &k, &angle_state, &angle_proj, &dt, true, false)?;
            let qv = write_view(&q_out.dims, &q_out.elems, ctx.device())?;
            let kv = write_view(&k_out.dims, &k_out.elems, ctx.device())?;
            let av = write_view(&angle_new.dims, &angle_new.elems, ctx.device())?;
            Ok(vec![qv, kv, av])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(RopeAdjoint { pairwise: true }))
        }
    }

    /// RoPE 成对旋转参考内核（halved 半段配对，MIMO 口径）：槽序与输出同 [`RefRopePairwise`]。
    pub(crate) struct RefRopeHalved;

    impl ReferenceKernel for RefRopeHalved {
        fn kind(&self) -> OpKind {
            OpKind::RoPE
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [q, k, angle_state, angle_proj, dt] = inputs else {
                return Err(arity("rope", 5, inputs.len()));
            };
            let q = read_view::<E>(q)?;
            let k = read_view::<E>(k)?;
            let angle_state = read_view::<E>(angle_state)?;
            let angle_proj = read_view::<E>(angle_proj)?;
            let dt = read_view::<E>(dt)?;
            let (q_out, k_out, angle_new) =
                rope(&q, &k, &angle_state, &angle_proj, &dt, false, false)?;
            let qv = write_view(&q_out.dims, &q_out.elems, ctx.device())?;
            let kv = write_view(&k_out.dims, &k_out.elems, ctx.device())?;
            let av = write_view(&angle_new.dims, &angle_new.elems, ctx.device())?;
            Ok(vec![qv, kv, av])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(RopeAdjoint { pairwise: false }))
        }
    }

    /// RoPE 反向：saved `[q, k, angle_state, angle_proj, dt]`；梯度 `[gq, gk, gang]`；
    /// 返回同序 `[dq, dk, dstate, dproj, ddt]`。`pairwise` 对齐前向布局。
    pub(crate) struct RopeAdjoint {
        pub(crate) pairwise: bool,
    }

    impl Adjoint for RopeAdjoint {
        fn name(&self) -> &str {
            "rope"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let [gq, gk, gang] = grad_out else {
                return Err(arity("rope adjoint grad", 3, grad_out.len()));
            };
            let [q, k, state, proj, dt] = saved else {
                return Err(arity("rope adjoint saved", 5, saved.len()));
            };
            let grads = match gq.dtype() {
                DType::F32 => {
                    rope_grad_typed::<f32>(q, k, state, proj, dt, gq, gk, gang, self.pairwise)?
                }
                DType::F64 => {
                    rope_grad_typed::<f64>(q, k, state, proj, dt, gq, gk, gang, self.pairwise)?
                }
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    #[allow(clippy::too_many_arguments)] // 五槽 saved + 三槽上游梯度 + 布局标志沿 host 契约透传。
    fn rope_grad_typed<E: HostScalar>(
        q: &TensorView,
        k: &TensorView,
        state: &TensorView,
        proj: &TensorView,
        dt: &TensorView,
        gq: &TensorView,
        gk: &TensorView,
        gang: &TensorView,
        pairwise: bool,
    ) -> Result<Vec<TensorView>> {
        let qs = read_view::<E>(q)?;
        let ks = read_view::<E>(k)?;
        let sts = read_view::<E>(state)?;
        let pjs = read_view::<E>(proj)?;
        let dts = read_view::<E>(dt)?;
        let gqs = read_view::<E>(gq)?;
        let gks = read_view::<E>(gk)?;
        let gas = read_view::<E>(gang)?;
        let (dq, dk, dstate, dproj, ddt) =
            rope_grad(&qs, &ks, &sts, &pjs, &dts, &gqs, &gks, &gas, pairwise)?;
        let dqv = write_view(&qs.dims, &dq, gq.device())?;
        let dkv = write_view(&ks.dims, &dk, gk.device())?;
        let dsv = write_view(&sts.dims, &dstate, gang.device())?;
        let dpv = write_view(&pjs.dims, &dproj, gang.device())?;
        let dtv = write_view(&dts.dims, &ddt, gang.device())?;
        Ok(vec![dqv, dkv, dsv, dpv, dtv])
    }

    /// 段切分参考内核：`x` 任意秩，`bounds` i32 `[axis, lo, hi]`；输出该轴 `[lo, hi)` 连续副本。
    pub(crate) struct RefSplit;

    impl ReferenceKernel for RefSplit {
        fn kind(&self) -> OpKind {
            OpKind::Split
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, bounds] = inputs else {
                return Err(arity("split", 2, inputs.len()));
            };
            let ids = read_ids(bounds)?;
            let [axis, lo, hi] = ids[..] else {
                return Err(FrameError::InvalidState(
                    "split bounds must be [axis, lo, hi]".into(),
                ));
            };
            let src = read_view::<E>(x)?;
            let out = split_slice(&src, axis, lo, hi)?;
            Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(SplitAdjoint))
        }
    }

    /// MIMO 秩投影参考内核：`[x, weight]`，方向由 `x` 秩决定（展开 3D→4D / 压缩 4D→3D）。
    pub(crate) struct RefMimoRankProj;

    impl ReferenceKernel for RefMimoRankProj {
        fn kind(&self) -> OpKind {
            OpKind::MimoRankProj
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [x, weight] = inputs else {
                return Err(arity("mimo_rank_proj", 2, inputs.len()));
            };
            let x = read_view::<E>(x)?;
            let w = read_view::<E>(weight)?;
            let out = mimo_rank_proj(&x, &w)?;
            Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(MimoRankProjAdjoint))
        }
    }

    /// MIMO 秩投影反向：按 `x` 秩分派两态梯度（展开 3D / 压缩 4D）。
    pub(crate) struct MimoRankProjAdjoint;

    impl Adjoint for MimoRankProjAdjoint {
        fn name(&self) -> &str {
            "mimo_rank_proj"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let gout = first_grad("mimo_rank_proj adjoint", grad_out)?;
            let (x, w) = saved_two("mimo_rank_proj adjoint saved", saved)?;
            let (grad_x, grad_w) = match gout.dtype() {
                DType::F32 => rank_proj_grad_typed::<f32>(gout, x, w)?,
                DType::F64 => rank_proj_grad_typed::<f64>(gout, x, w)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(vec![grad_x, grad_w])
        }
    }

    fn rank_proj_grad_typed<E: HostScalar>(
        gout: &TensorView,
        x: &TensorView,
        w: &TensorView,
    ) -> Result<(TensorView, TensorView)> {
        let g = read_view::<E>(gout)?;
        let xv = read_view::<E>(x)?;
        let wv = read_view::<E>(w)?;
        let (gx, gw) = mimo_rank_proj_grad(&g, &xv, &wv)?;
        Ok((
            write_view(&gx.dims, &gx.elems, gout.device())?,
            write_view(&gw.dims, &gw.elems, gout.device())?,
        ))
    }

    /// MIMO 门控压缩参考内核：四槽 `[out_r, z, zproj, oproj]`，输出 `[out]`；形状见
    /// [`mimo_gate`]。z 秩展开 → SiLU 门控 → `mimo_o` 沿秩压缩。
    pub(crate) struct RefMimoGate;

    impl ReferenceKernel for RefMimoGate {
        fn kind(&self) -> OpKind {
            OpKind::MimoGate
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [out_r, z, zproj, oproj] = inputs else {
                return Err(arity("mimo_gate", 4, inputs.len()));
            };
            let out_r = read_view::<E>(out_r)?;
            let z = read_view::<E>(z)?;
            let zproj = read_view::<E>(zproj)?;
            let oproj = read_view::<E>(oproj)?;
            let out = mimo_gate(&out_r, &z, &zproj, &oproj)?;
            Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(MimoGateAdjoint))
        }
    }

    /// MimoGate 反向：saved 四槽 `[out_r, z, zproj, oproj]`；梯度 `[gout]`；
    /// 返回同序 `[dout_r, dz, dzproj, doproj]`。
    pub(crate) struct MimoGateAdjoint;

    impl Adjoint for MimoGateAdjoint {
        fn name(&self) -> &str {
            "mimo_gate"
        }

        fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
            let [gout] = grad_out else {
                return Err(arity("mimo_gate adjoint grad", 1, grad_out.len()));
            };
            let [out_r, z, zproj, oproj] = saved else {
                return Err(arity("mimo_gate adjoint saved", 4, saved.len()));
            };
            let grads = match gout.dtype() {
                DType::F32 => mimo_gate_grad_typed::<f32>(out_r, z, zproj, oproj, gout)?,
                DType::F64 => mimo_gate_grad_typed::<f64>(out_r, z, zproj, oproj, gout)?,
                other => return Err(FrameError::UnsupportedDtype(other.as_str())),
            };
            Ok(grads)
        }
    }

    fn mimo_gate_grad_typed<E: HostScalar>(
        out_r: &TensorView,
        z: &TensorView,
        zproj: &TensorView,
        oproj: &TensorView,
        gout: &TensorView,
    ) -> Result<Vec<TensorView>> {
        let orv = read_view::<E>(out_r)?;
        let zv = read_view::<E>(z)?;
        let zpv = read_view::<E>(zproj)?;
        let opv = read_view::<E>(oproj)?;
        let gv = read_view::<E>(gout)?;
        let (dout_r, dz, dzproj, doproj) = mimo_gate_grad(&gv, &orv, &zv, &zpv, &opv)?;
        Ok(vec![
            write_view(&orv.dims, &dout_r, gout.device())?,
            write_view(&zv.dims, &dz, gout.device())?,
            write_view(&zpv.dims, &dzproj, gout.device())?,
            write_view(&opv.dims, &doproj, gout.device())?,
        ])
    }

    /// 两端点线性混合参考内核：`[trap, cur, prev] → trap·cur + (1−trap)·prev`。
    pub(crate) struct RefTrapMix;

    impl ReferenceKernel for RefTrapMix {
        fn kind(&self) -> OpKind {
            OpKind::TrapMix
        }

        fn run_typed<E: HostScalar>(
            &self,
            inputs: &[TensorView],
            ctx: &dyn ExecutionContext,
        ) -> Result<Vec<TensorView>> {
            let [trap, cur, prev] = inputs else {
                return Err(arity("trap_mix", 3, inputs.len()));
            };
            let trap = read_view::<E>(trap)?;
            let cur = read_view::<E>(cur)?;
            let prev = read_view::<E>(prev)?;
            let out = trap_mix(&trap, &cur, &prev)?;
            Ok(vec![write_view(&out.0, &out.1, ctx.device())?])
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            Some(Box::new(TrapMixAdjoint))
        }
    }
}

mod bridge {
    //! 装配桥：把单态 [`ReferenceKernel`] 接到擦除态 [`Kernel`] 注册表，并登记参考档回退实现。

    use super::kernels::{
        RefAdd, RefAttention, RefClampMax, RefConv1dCausal, RefEmbedding, RefFp8Matmul, RefGate,
        RefGelu, RefGemv, RefHeavyTail, RefLayerNorm, RefMatmul, RefMaximum, RefMimoGate,
        RefMimoRankProj, RefMimoScan, RefMul, RefQuantMatmul, RefRecip, RefRmsNorm, RefRopeHalved,
        RefRopePairwise, RefRouteTopK, RefScale, RefSigmoid, RefSilu, RefSoftmax, RefSoftplus,
        RefSplit, RefSqrt, RefSsmScan, RefSub, RefTrapMix, ReferenceKernel,
    };
    use crate::api::ExecutionContext;
    use crate::api::{Kernel, OpKey, Operator};
    use crate::device::{FrameworkArchive, KernelArchive};
    use crate::dtype::DType;
    use crate::identity::DeviceId;
    use crate::prof::operator::{Adjoint, OpDef};
    use crate::registry::Dispatcher;
    use crate::shape::MemoryLayout;
    use crate::std::error::{FrameError, Result};
    use crate::tensor::TensorView;
    use std::sync::Arc;

    /// 装配桥：把单态 [`ReferenceKernel`] 接到擦除态 [`Kernel`] 注册表。
    ///
    /// 泛型参数 `H` 在内核构造期单态化；`dyn Kernel` vtable 只见 `Operator::forward` 擦除签名，
    /// 主机字节与标量类型不泄漏到上层。
    pub(crate) struct HostKernel<H: ReferenceKernel> {
        op: H,
        def: OpDef,
        key: OpKey,
    }

    impl<H: ReferenceKernel> HostKernel<H> {
        pub(crate) fn new(op: H, device: DeviceId, dtype: DType, layout: MemoryLayout) -> Self {
            let key = OpKey {
                kind: op.kind(),
                device,
                dtype,
                layout,
            };
            let def = OpDef::new(op.kind(), op.name());
            Self { op, def, key }
        }
    }

    impl<H: ReferenceKernel> Operator for HostKernel<H> {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            // 标量类型取首个浮点槽位：embedding 等算子首槽是 I32 索引，权重槽才是 HostScalar；
            // 窄浮点（F16 / BF16）一并视为可解码槽，由 `read_view` 按存储 dtype 解进 f32 轨；
            // 全非标量时回退首输入，保留原不支持 dtype 报错口径。
            let scalar = inputs
                .iter()
                .map(TensorView::dtype)
                .find(|&d| matches!(d, DType::F32 | DType::F64 | DType::F16 | DType::BF16))
                .or_else(|| inputs.first().map(TensorView::dtype))
                .unwrap_or(DType::F32);
            match scalar {
                DType::F64 => self.op.run_typed::<f64>(inputs, ctx),
                DType::F32 | DType::F16 | DType::BF16 => self.op.run_typed::<f32>(inputs, ctx),
                other => Err(FrameError::UnsupportedDtype(other.as_str())),
            }
        }

        fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
            self.op.adjoint()
        }
    }

    impl<H: ReferenceKernel> Kernel for HostKernel<H> {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    /// 参考内核工厂：工厂键（`registry.toml` 的 `name`）→ 单态内核实例。Rust 无运行期反射，
    /// 名→类型映射是一次性代码原语；宏按 (键, 类型) 清单展开 match，新增参考算子只追加一对。
    /// 装配选择 / 后端门控 / 兜底轨由 `registry.toml` 配置决定，不在代码写死清单。
    macro_rules! ref_kernel_factory {
        ($name:expr, $device:expr, $dtype:expr, $layout:expr, $(($key:literal, $op:ident)),+ $(,)?) => {
            match $name {
                $( $key => Some(Arc::new(HostKernel::new($op, $device.clone(), $dtype, $layout)) as Arc<dyn Kernel>), )+
                _ => None,
            }
        };
    }

    /// 内核工厂函数：按工厂键（`registry.toml` 的 `name`）构造擦除态内核。后端各自提供工厂
    /// （参考档 / 厂商档），装配层按配置 + 门控选择，只认函数契约不认具体后端。
    pub type KernelFactoryFn = fn(&str, DeviceId, DType, MemoryLayout) -> Option<Arc<dyn Kernel>>;

    /// 参考档工厂：按工厂键实例化主机参考内核；未登记的键返回 `None`（厂商内核待 P2）。
    pub fn reference_factory(
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
    ) -> Option<Arc<dyn Kernel>> {
        ref_kernel_factory!(
            name,
            device,
            dtype,
            layout,
            ("ref-matmul", RefMatmul),
            ("ref-qmatmul", RefQuantMatmul),
            ("ref-fp8matmul", RefFp8Matmul),
            ("ref-gemv", RefGemv),
            ("ref-gate", RefGate),
            ("ref-add", RefAdd),
            ("ref-sub", RefSub),
            ("ref-mul", RefMul),
            ("ref-scale", RefScale),
            ("ref-sqrt", RefSqrt),
            ("ref-recip", RefRecip),
            ("ref-maximum", RefMaximum),
            ("ref-clamp-max", RefClampMax),
            ("ref-silu", RefSilu),
            ("ref-rms-norm", RefRmsNorm),
            ("ref-layer-norm", RefLayerNorm),
            ("ref-softmax", RefSoftmax),
            ("ref-attention", RefAttention),
            ("ref-route-topk", RefRouteTopK),
            ("ref-gelu", RefGelu),
            ("ref-embedding", RefEmbedding),
            ("ref-conv1d-causal", RefConv1dCausal),
            ("ref-ssm-scan", RefSsmScan),
            ("ref-mimo-scan", RefMimoScan),
            ("ref-rope-pairwise", RefRopePairwise),
            ("ref-rope-halved", RefRopeHalved),
            ("ref-split", RefSplit),
            ("ref-softplus", RefSoftplus),
            ("ref-heavy-tail", RefHeavyTail),
            ("ref-sigmoid", RefSigmoid),
            ("ref-mimo-rank-proj", RefMimoRankProj),
            ("ref-mimo-gate", RefMimoGate),
            ("ref-trap-mix", RefTrapMix),
        )
    }

    /// 配置驱动的内核装配（L4）：按 `registry.toml` 逐条登记，后端门控、注入工厂按名实例化、
    /// 兜底 / 精确双轨与精度集合均由配置决定。`native` 参考路径常驻；其余后端须本机已编译对应
    /// feature（`compiled`）。工厂未提供的内核名骨架期跳过，不伪接通。装配遍历 / 门控 / 双轨
    /// 逻辑与具体后端解耦：新增内核只改档案 + 工厂键，新增后端只注入其工厂，本函数不动。
    pub fn register_kernels(
        dispatcher: &mut Dispatcher,
        archive: &KernelArchive,
        device: DeviceId,
        frameworks: &FrameworkArchive,
        factory: KernelFactoryFn,
    ) {
        let layout = MemoryLayout::RowMajor;
        for entry in &archive.kernels {
            if entry.backend != "native"
                && !crate::device::framework::compiled(&entry.backend, frameworks)
            {
                continue;
            }
            if entry.fallback {
                // 族兜底按 kind 登记（精度无关）；取首档精度构造实例。
                let dtype = entry.dtypes.first().copied().unwrap_or(DType::F32);
                if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                    dispatcher.register_fallback(entry.kind.clone(), kernel);
                }
            } else {
                // 精确键按配置精度集合逐档登记；空表回退 F32。
                let dtypes = if entry.dtypes.is_empty() {
                    &[DType::F32][..]
                } else {
                    &entry.dtypes[..]
                };
                for &dtype in dtypes {
                    if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                        dispatcher.register(kernel);
                    }
                }
            }
        }
    }

    /// 把随仓参考内核登记为各算子族回退实现（配置驱动）。
    ///
    /// 参考档在策略链中作为对拍基准：硬件 / 库内核同键命中时优先，未命中精确键回退到本实现。
    /// 登记清单由 `registry.toml` 决定（native 后端常驻），不再硬编码类型清单；
    /// 上层 `Dispatcher` 只见 [`Kernel`] 抽象。
    pub fn register_reference(dispatcher: &mut Dispatcher, device: DeviceId) {
        let archive = crate::device::registry::shipped_kernel_archive();
        register_kernels(
            dispatcher,
            &archive,
            device,
            &FrameworkArchive::default(),
            reference_factory,
        );
    }
}

mod compare {
    //! 数值对拍比对：reference oracle 与候选内核同输入双跑后的逐张量一致性核对。
    //!
    //! 分层口径：
    //! - 比对器只消费擦除态 [`TensorView`]，不感知后端 / 设备内核；任一端产出主机可读视图
    //!   即可参与对拍，设备侧结果经适配回拷到主机后进入本边界。
    //! - 结构对账先行（dtype / 形状 / 连续性 / 主机可读），再逐元素按
    //!   `|a − e| ≤ atol + rtol · |e|` 判定；容差由 [`ToleranceSpec::resolve`] 按精度取档。
    //! - 报告保留首个失配位置与全局最大绝对 / 相对偏差，供日志与质量门禁定位，不吞错误。

    use crate::profile::ToleranceSpec;
    use crate::std::error::{FrameError, Result};
    use crate::tensor::TensorView;

    /// 首个失配元素的定位与偏差量。
    #[derive(Clone, Debug, PartialEq)]
    pub struct Mismatch {
        /// 行主序线性下标。
        pub index: usize,
        /// oracle 参考值。
        pub expected: f64,
        /// 候选内核产出值。
        pub actual: f64,
        pub abs: f64,
        pub rel: f64,
    }

    /// 逐张量比对报告。
    #[derive(Clone, Debug)]
    pub struct CompareReport {
        pub matched: bool,
        pub numel: usize,
        pub max_abs: f64,
        pub max_rel: f64,
        pub first: Option<Mismatch>,
    }

    /// 按精度解析容差（档案显式优先，否则取分级默认）后逐元素核对。
    pub fn compare(
        expected: &TensorView,
        actual: &TensorView,
        configured: Option<ToleranceSpec>,
    ) -> Result<CompareReport> {
        let tol = ToleranceSpec::resolve(expected.dtype(), configured);
        allclose(expected, actual, &tol)
    }

    /// 逐元素容差核对：`|a − e| ≤ atol + rtol · |e|`；NaN 按失配处理。
    pub fn allclose(
        expected: &TensorView,
        actual: &TensorView,
        tol: &ToleranceSpec,
    ) -> Result<CompareReport> {
        if expected.dtype() != actual.dtype() {
            return Err(FrameError::InvalidState(format!(
                "compare dtype mismatch: {} vs {}",
                expected.dtype().as_str(),
                actual.dtype().as_str()
            )));
        }
        if expected.shape() != actual.shape() {
            return Err(FrameError::shape_mismatch(
                expected.shape().dims(),
                actual.shape().dims(),
            ));
        }
        if !expected.is_contiguous() || !actual.is_contiguous() {
            return Err(FrameError::InvalidState(
                "compare requires contiguous views".into(),
            ));
        }
        let numel = expected.numel_checked()?;
        let expected_bytes = host_bytes(expected)?;
        let actual_bytes = host_bytes(actual)?;

        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        let mut first: Option<Mismatch> = None;
        let mut matched = true;

        for index in 0..numel {
            let e = expected.dtype().decode_host_f64(expected_bytes, index)?;
            let a = actual.dtype().decode_host_f64(actual_bytes, index)?;
            if e.is_nan() || a.is_nan() {
                matched = false;
                if first.is_none() {
                    first = Some(Mismatch {
                        index,
                        expected: e,
                        actual: a,
                        abs: f64::NAN,
                        rel: f64::NAN,
                    });
                }
                continue;
            }
            let abs = (a - e).abs();
            let rel = if e != 0.0 { abs / e.abs() } else { 0.0 };
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
            let bound = tol.atol as f64 + tol.rtol as f64 * e.abs();
            if abs > bound {
                matched = false;
                if first.is_none() {
                    first = Some(Mismatch {
                        index,
                        expected: e,
                        actual: a,
                        abs,
                        rel,
                    });
                }
            }
        }

        Ok(CompareReport {
            matched,
            numel,
            max_abs,
            max_rel,
            first,
        })
    }

    fn host_bytes(view: &TensorView) -> Result<&[u8]> {
        view.storage().host_bytes().ok_or_else(|| {
            FrameError::InvalidState("foreign device storage not comparable on host".into())
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::dtype::DType;
        use crate::identity::DeviceId;
        use crate::reference::host::read_view;
        use crate::shape::Shape;
        use crate::storage::Storage;

        fn view_f32(elems: &[f32]) -> TensorView {
            let mut bytes = Vec::with_capacity(elems.len() * 4);
            for e in elems {
                bytes.extend_from_slice(&e.to_le_bytes());
            }
            let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
        }

        fn view_i32(elems: &[i32]) -> TensorView {
            let mut bytes = Vec::with_capacity(elems.len() * 4);
            for e in elems {
                bytes.extend_from_slice(&e.to_le_bytes());
            }
            let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
        }

        fn view_fp8(dtype: DType, bits: &[u8]) -> TensorView {
            let storage = Storage::from_host(bits.to_vec(), dtype, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[bits.len()])).expect("view")
        }

        fn view_bool(elems: &[bool]) -> TensorView {
            let bytes: Vec<u8> = elems.iter().map(|&b| b as u8).collect();
            let storage = Storage::from_host(bytes, DType::Bool, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
        }

        /// 把 f32 值按目标窄精度（F16 / BF16）编码为主机字节，构造同 dtype 连续视图。
        fn view_narrow(dtype: DType, elems: &[f32]) -> TensorView {
            let mut bytes = Vec::with_capacity(elems.len() * dtype.scalar_bytes());
            for e in elems {
                bytes.extend_from_slice(
                    &DType::encode_host_scalar(dtype, *e as f64).expect("encode narrow"),
                );
            }
            let storage = Storage::from_host(bytes, dtype, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
        }

        crate::rstest!(compare_fp8_decodes, [] {
            // E4M3 0x38 与 E5M2 0x3C 均解码为 1.0，自比对应通过。
            let e4 = view_fp8(DType::F8E4M3, &[0x38]);
            assert!(compare(&e4, &e4, None).expect("compare").matched);
            let e5 = view_fp8(DType::F8E5M2, &[0x3C]);
            assert!(compare(&e5, &e5, None).expect("compare").matched);
        });

        crate::rstest!(read_view_decodes_bf16_and_f16_to_f32, [] {
            // 可精确表示的值往返无误差；0.1 在窄精度下有舍入，按 dtype 各自宽松容差核对。
            let exact = [1.0_f32, 0.5, 2.0, -1.0];
            for dtype in [DType::BF16, DType::F16] {
                let view = view_narrow(dtype, &exact);
                let slice = read_view::<f32>(&view).expect("read narrow view");
                assert_eq!(slice.dims, &[exact.len()]);
                for (got, want) in slice.elems.iter().zip(exact.iter()) {
                    assert!((got - want).abs() < 1e-6, "{dtype:?}: {got} vs {want}");
                }

                let rounded = view_narrow(dtype, &[0.1]);
                let got = read_view::<f32>(&rounded).expect("read rounded").elems[0];
                let tol = if dtype == DType::BF16 { 4e-3 } else { 1e-3 };
                assert!((got - 0.1).abs() < tol, "{dtype:?}: {got}");
            }
        });

        crate::rstest!(compare_identical_f32_matches, [] {
            let a = view_f32(&[1.0, 2.0, 3.0]);
            let report = compare(&a, &a, None).expect("compare");
            assert!(report.matched);
            assert_eq!(report.numel, 3);
            assert!(report.first.is_none());
        });

        crate::rstest!(compare_within_rtol_passes, [] {
            // 大值相对容差内的小偏差通过：10000.0 与 10000.001，f32 rtol 1.3e-6。
            let e = view_f32(&[10_000.0]);
            let a = view_f32(&[10_000.001]);
            let report = compare(&e, &a, None).expect("compare");
            assert!(report.matched);
        });

        crate::rstest!(compare_outside_tolerance_reports_mismatch, [] {
            let e = view_f32(&[0.0, 1.0]);
            let a = view_f32(&[0.0, 1.5]);
            let report = compare(&e, &a, None).expect("compare");
            assert!(!report.matched);
            let mismatch = report.first.expect("first mismatch");
            assert_eq!(mismatch.index, 1);
            assert!((mismatch.abs - 0.5).abs() < 1e-6);
        });

        crate::rstest!(compare_bool_exact, [] {
            let e = view_bool(&[false, true, false]);
            let a = view_bool(&[false, true, true]);
            let report = compare(&e, &a, None).expect("compare");
            assert!(!report.matched);
            assert_eq!(report.first.expect("mismatch").index, 2);
        });

        crate::rstest!(compare_integer_exact, [] {
            let e = view_i32(&[1, 2, 3]);
            let close = view_i32(&[1, 2, 4]);
            let report = compare(&e, &close, None).expect("compare");
            assert!(!report.matched);
            assert_eq!(report.first.expect("mismatch").index, 2);
        });

        crate::rstest!(compare_shape_mismatch_rejected, [] {
            let e = view_f32(&[1.0, 2.0]);
            let a = view_f32(&[1.0]);
            assert!(compare(&e, &a, None).is_err());
        });

        crate::rstest!(compare_dtype_mismatch_rejected, [] {
            let e = view_f32(&[1.0]);
            let a = view_i32(&[1]);
            assert!(compare(&e, &a, None).is_err());
        });

        crate::rstest!(compare_configured_tolerance_overrides_default, [] {
            let e = view_f32(&[1.0]);
            let a = view_f32(&[1.1]);
            // 档案宽限 atol 0.2 放行 0.1 偏差；默认 1e-5 会拒绝。
            let loose = Some(ToleranceSpec {
                atol: 0.2,
                rtol: 0.0,
            });
            let report = compare(&e, &a, loose).expect("compare");
            assert!(report.matched);
        });
    }
}

pub use bridge::{reference_factory, register_kernels, register_reference, KernelFactoryFn};
pub use compare::{allclose, compare, CompareReport, Mismatch};

#[cfg(test)]
mod tests {
    use super::bridge::{reference_factory, register_kernels, register_reference, HostKernel};
    use super::host::read_view;
    use super::host::{
        expand_axis, mimo_block_seq, mimo_step, mimo_step_seq, reshape, split_projections,
        MimoStateHost, MimoWeights,
    };
    use super::kernels::ReferenceKernel;
    use super::kernels::{
        AddAdjoint, AttentionAdjoint, ClampMaxAdjoint, Conv1dCausalAdjoint, EmbeddingAdjoint,
        GateAdjoint, GemvAdjoint, HeavyTailAdjoint, LayerNormAdjoint, MatmulAdjoint,
        MaximumAdjoint, MimoGateAdjoint, MimoRankProjAdjoint, MimoScanAdjoint, MulAdjoint,
        RecipAdjoint, RefAdd, RefAttention, RefClampMax, RefConv1dCausal, RefEmbedding,
        RefFp8Matmul, RefGate, RefGelu, RefGemv, RefHeavyTail, RefLayerNorm, RefMatmul, RefMaximum,
        RefMimoGate, RefMimoRankProj, RefMimoScan, RefMul, RefQuantMatmul, RefRecip, RefRmsNorm,
        RefRopeHalved, RefRopePairwise, RefRouteTopK, RefScale, RefSigmoid, RefSilu, RefSoftmax,
        RefSoftplus, RefSplit, RefSqrt, RefSsmScan, RefSub, RefTrapMix, RmsNormAdjoint,
        RopeAdjoint, RouteTopKAdjoint, SigmoidAdjoint, SoftmaxAdjoint, SoftplusAdjoint,
        SplitAdjoint, SqrtAdjoint, SsmScanAdjoint, SubAdjoint, TrapMixAdjoint,
    };
    use crate::api::Operator;
    use crate::dtype::DType;
    use crate::identity::DeviceId;
    use crate::prof::operator::{Adjoint, OpKind};
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::registry::Dispatcher;
    use crate::shape::{MemoryLayout, Shape};
    use crate::std::error::FrameError;
    use crate::storage::Storage;
    use crate::tensor::TensorView;
    use crate::train::autodiff::{GradEdge, GradGraph};

    // ── L4 配置驱动内核装配：registry.toml 决定清单 / 后端门控 / 兜底精确双轨 ──────
    use crate::device::{FrameworkArchive, KernelArchive, KernelEntry};
    use crate::strategy::KernelStrategy;

    fn kernel_entry(name: &str, kind: OpKind, backend: &str, fallback: bool) -> KernelEntry {
        KernelEntry {
            name: name.into(),
            kind,
            strategy: KernelStrategy::Reference,
            backend: backend.into(),
            fallback,
            dtypes: vec![DType::F32],
            mps: None,
            cublas: None,
            musa: None,
            sycl: None,
            opencl: None,
            vulkan: None,
        }
    }

    fn select_add(
        dispatcher: &Dispatcher,
    ) -> crate::std::error::Result<std::sync::Arc<dyn crate::api::Kernel>> {
        dispatcher.select(
            OpKind::Add,
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        )
    }

    crate::rstest!(register_kernels_native_fallback_from_config, [] {
        // 清单由档案决定：单条 native 兜底条目装配后，族回退命中。
        let archive = KernelArchive { kernels: vec![kernel_entry("ref-add", OpKind::Add, "native", true)] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), reference_factory);
        assert!(select_add(&dispatcher).is_ok());
    });

    crate::rstest!(register_kernels_exact_track_from_config, [] {
        // fallback=false 走精确键登记：同键选核命中。
        let archive = KernelArchive { kernels: vec![kernel_entry("ref-add", OpKind::Add, "native", false)] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), reference_factory);
        assert!(select_add(&dispatcher).is_ok());
    });

    crate::rstest!(register_kernels_backend_gated, [] {
        // 非 native 后端须本机已编译；空栈档案下 cuda 未登记 → 跳过，不伪接通。
        let archive = KernelArchive { kernels: vec![kernel_entry("ref-add", OpKind::Add, "cuda", true)] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), reference_factory);
        assert!(select_add(&dispatcher).is_err());
    });

    crate::rstest!(register_kernels_unknown_factory_skipped, [] {
        // 工厂未提供的内核名骨架期跳过（厂商内核待 P2），不 panic、不伪登记。
        let archive = KernelArchive { kernels: vec![kernel_entry("ref-nonexistent", OpKind::Add, "native", true)] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), reference_factory);
        assert!(select_add(&dispatcher).is_err());
    });

    crate::rstest!(register_reference_loads_shipped_archive, [] {
        // register_reference 配置驱动：随仓 registry.toml 的 native 兜底条目全部装配。
        let mut dispatcher = Dispatcher::new();
        register_reference(&mut dispatcher, DeviceId::cpu());
        for kind in [OpKind::Matmul, OpKind::Add, OpKind::Softmax, OpKind::Embedding] {
            assert!(dispatcher.select(kind, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor, &[]).is_ok());
        }
    });

    crate::rstest!(reference_native_coverage_matches_implemented_kinds, [] {
        // 覆盖边界可枚举：已落地参考族装配后选核命中；OpKind 已声明但参考档未落地的族，
        // 选核显式报 Dispatch 错误（无内核），不静默回退到空实现。未落地族属能力缺口，待桥 /
        // 参考内核落地后再补对拍，本测试锁定当前已实现集合不被悄悄漏登记。
        let mut dispatcher = Dispatcher::new();
        register_reference(&mut dispatcher, DeviceId::cpu());

        let implemented = [
            OpKind::Matmul,
            OpKind::Gemv,
            OpKind::Gate,
            OpKind::Add,
            OpKind::Sub,
            OpKind::Mul,
            OpKind::Scale,
            OpKind::Sqrt,
            OpKind::Recip,
            OpKind::Maximum,
            OpKind::ClampMax,
            OpKind::Silu,
            OpKind::RmsNorm,
            OpKind::LayerNorm,
            OpKind::Softmax,
            OpKind::Attention,
            OpKind::RouteTopK,
            OpKind::Gelu,
            OpKind::Embedding,
            OpKind::RoPE,
            OpKind::Conv1dCausal,
            OpKind::SsmScan,
            OpKind::MimoScan,
            OpKind::Split,
            OpKind::Softplus,
            OpKind::HeavyTail,
            OpKind::Sigmoid,
            OpKind::MimoRankProj,
            OpKind::MimoGate,
            OpKind::TrapMix,
        ];
        for kind in implemented {
            assert!(
                dispatcher
                    .select(kind.clone(), DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor, &[])
                    .is_ok(),
                "implemented kind `{}` should resolve a native fallback",
                kind.as_str()
            );
        }

        let unimplemented = [
            OpKind::Quantize,
            OpKind::Dequantize,
            OpKind::AllReduce,
            OpKind::AllGather,
            OpKind::ReduceScatter,
            OpKind::Broadcast,
        ];
        for kind in unimplemented {
            assert!(
                dispatcher
                    .select(kind.clone(), DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor, &[])
                    .is_err(),
                "unimplemented kind `{}` must not silently resolve",
                kind.as_str()
            );
        }
    });

    crate::rstest!(register_kernels_pluggable_factory, [] {
        // 工厂注入：装配循环与具体后端解耦，自定义工厂按名提供内核即可登记，循环不动。
        fn vendor_factory(name: &str, device: DeviceId, dtype: DType, layout: MemoryLayout) -> Option<std::sync::Arc<dyn crate::api::Kernel>> {
            (name == "vendor-add").then(|| std::sync::Arc::new(HostKernel::new(RefAdd, device, dtype, layout)) as std::sync::Arc<dyn crate::api::Kernel>)
        }
        let archive = KernelArchive { kernels: vec![kernel_entry("vendor-add", OpKind::Add, "native", true)] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), vendor_factory);
        assert!(select_add(&dispatcher).is_ok());
    });

    crate::rstest!(register_kernels_exact_per_dtype, [] {
        // 精确键按配置精度集合逐档登记：f32 / f64 两键各自命中。
        let mut entry = kernel_entry("ref-add", OpKind::Add, "native", false);
        entry.dtypes = vec![DType::F32, DType::F64];
        let archive = KernelArchive { kernels: vec![entry] };
        let mut dispatcher = Dispatcher::new();
        register_kernels(&mut dispatcher, &archive, DeviceId::cpu(), &FrameworkArchive::default(), reference_factory);
        for dtype in [DType::F32, DType::F64] {
            assert!(dispatcher.select(OpKind::Add, DeviceId::cpu(), dtype, MemoryLayout::RowMajor, &[]).is_ok());
        }
    });

    fn view_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::fixture_f32(dims, elems)
    }

    fn view_i32(dims: &[usize], elems: &[i32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("contiguous view")
    }

    fn read_f32(view: &TensorView) -> Vec<f32> {
        read_view::<f32>(view).expect("host read").elems
    }

    crate::rstest!(reference_matmul_numeric, [] {
        let a = view_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = view_f32(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMatmul
            .run_typed::<f32>(&[a, b], &ctx)
            .expect("matmul runs");
        assert_eq!(read_f32(&out[0]), &[58.0, 64.0, 139.0, 154.0]);
    });

    crate::rstest!(reference_gemv_numeric, [] {
        let a = view_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = view_f32(&[3], &[7.0, 8.0, 9.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefGemv
            .run_typed::<f32>(&[a, x], &ctx)
            .expect("gemv runs");
        assert_eq!(read_f32(&out[0]), &[50.0, 122.0]);
    });

    fn view_quant_weight(dtype: DType, w_f32: &[f32], dims: &[usize]) -> TensorView {
        let codec = crate::dtype::codec::codec(dtype).expect("quant codec registered");
        let mut block = vec![0u8; codec.block_bytes() * (w_f32.len() / codec.block_len())];
        for (values, chunk) in w_f32
            .chunks(codec.block_len())
            .zip(block.chunks_mut(codec.block_bytes()))
        {
            codec.quantize_block(values, chunk).expect("quantize block");
        }
        let storage = Storage::from_host(block, dtype, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("quant weight view")
    }

    fn view_fp8_weight(dtype: DType, w_f32: &[f32], dims: &[usize]) -> TensorView {
        let bytes: Vec<u8> = w_f32
            .iter()
            .flat_map(|v| DType::encode_host_scalar(dtype, *v as f64).expect("encode fp8"))
            .collect();
        let storage = Storage::from_host(bytes, dtype, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("fp8 weight view")
    }

    crate::rstest!(reference_quant_matmul_numeric, [] {
        // f32 激活 [2, 32] × Q8_0 量化权重 [32, 1]：权重解码后融合乘加，与 f32 参考 matmul 容差内。
        let w_f32: Vec<f32> = (0..32).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();
        let a = view_f32(&[2, 32], &[1.0; 64]);
        let w = view_quant_weight(DType::Q8_0, &w_f32, &[32, 1]);
        let ctx = crate::test::fixture_cpu_ctx();

        let q = RefQuantMatmul
            .run_typed::<f32>(&[a.clone(), w], &ctx)
            .expect("quant matmul runs");
        let reference = RefMatmul
            .run_typed::<f32>(&[a, view_f32(&[32, 1], &w_f32)], &ctx)
            .expect("reference matmul runs");

        let qv = read_f32(&q[0]);
        let rv = read_f32(&reference[0]);
        assert_eq!(qv.len(), rv.len());
        for (x, y) in qv.iter().zip(rv.iter()) {
            assert!((x - y).abs() < 0.25, "quant {x} vs reference {y}");
        }
    });

    crate::rstest!(reference_quant_matmul_packable_families_roundtrip, [] {
        // 10 个可打包族逐档走参考档解码融合乘加：权重解码回环值与 f32 参考 matmul 容差内。
        let packable = [
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_1,
            DType::Q2_K,
            DType::Q3_K,
            DType::Q5_K,
            DType::Q8_K,
        ];
        let ctx = crate::test::fixture_cpu_ctx();
        for wd in packable {
            let codec = crate::dtype::codec::codec(wd).expect("registered");
            let k = codec.block_len();
            let w_f32: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();
            let a = view_f32(&[1, k], &vec![1.0; k]);
            let w = view_quant_weight(wd, &w_f32, &[k, 1]);
            let q = RefQuantMatmul
                .run_typed::<f32>(&[a.clone(), w], &ctx)
                .expect("quant matmul runs");
            let reference = RefMatmul
                .run_typed::<f32>(&[a, view_f32(&[k, 1], &w_f32)], &ctx)
                .expect("reference matmul runs");
            let qv = read_f32(&q[0]);
            let rv = read_f32(&reference[0]);
            assert_eq!(qv.len(), rv.len(), "{wd:?} out length");
            for (x, y) in qv.iter().zip(rv.iter()) {
                // Q2_K 为 2-bit 最粗族，块内共享尺度，256 元素和的累积量化损失放宽到 1.0。
                assert!((x - y).abs() < 1.0, "{wd:?} quant {x} vs reference {y}");
            }
        }
    });

    crate::rstest!(reference_quant_matmul_rejects_non_quant_weight, [] {
        // 权重槽非量化块族：参考档不解包，显式拒绝而非按 f32 误读。
        let a = view_f32(&[2, 32], &[1.0; 64]);
        let w = view_f32(&[32, 1], &[0.0; 32]);
        let ctx = crate::test::fixture_cpu_ctx();
        assert!(RefQuantMatmul
            .run_typed::<f32>(&[a, w], &ctx)
            .is_err());
    });

    crate::rstest!(reference_fp8_matmul_numeric, [] {
        // f32 激活 [1, 8] × FP8 e4m3 权重 [8, 1]：权重解码到 f32 后乘加，与 f32 参考 matmul 容差内。
        let w_f32: Vec<f32> = (0..8).map(|i| i as f32 * 0.1 - 0.4).collect();
        let a = view_f32(&[1, 8], &[1.0; 8]);
        let w = view_fp8_weight(DType::F8E4M3, &w_f32, &[8, 1]);
        let ctx = crate::test::fixture_cpu_ctx();

        let q = RefFp8Matmul
            .run_typed::<f32>(&[a.clone(), w], &ctx)
            .expect("fp8 matmul runs");
        let reference = RefMatmul
            .run_typed::<f32>(&[a, view_f32(&[8, 1], &w_f32)], &ctx)
            .expect("reference matmul runs");

        let qv = read_f32(&q[0]);
        let rv = read_f32(&reference[0]);
        assert_eq!(qv.len(), rv.len());
        for (x, y) in qv.iter().zip(rv.iter()) {
            assert!((x - y).abs() < 0.1, "fp8 {x} vs reference {y}");
        }
    });

    crate::rstest!(reference_fp8_matmul_fp8_activation_roundtrip, [] {
        // FP8 e4m3 激活 [1,8] × FP8 e4m3 权重 [8,1]：两侧解码到 f32 后乘加，与 f32 参考容差内。
        let a_f32: Vec<f32> = (0..8).map(|i| i as f32 * 0.05).collect();
        let w_f32: Vec<f32> = (0..8).map(|i| (i % 5) as f32 * 0.1 - 0.4).collect();
        let a = view_fp8_weight(DType::F8E4M3, &a_f32, &[1, 8]);
        let w = view_fp8_weight(DType::F8E4M3, &w_f32, &[8, 1]);
        let ctx = crate::test::fixture_cpu_ctx();
        let q = RefFp8Matmul
            .run_typed::<f32>(&[a, w], &ctx)
            .expect("fp8 activation matmul runs");
        let reference = RefMatmul
            .run_typed::<f32>(
                &[view_f32(&[1, 8], &a_f32), view_f32(&[8, 1], &w_f32)],
                &ctx,
            )
            .expect("reference matmul runs");
        let qv = read_f32(&q[0]);
        let rv = read_f32(&reference[0]);
        assert_eq!(qv.len(), rv.len());
        for (x, y) in qv.iter().zip(rv.iter()) {
            assert!((x - y).abs() < 0.15, "fp8 activation {x} vs reference {y}");
        }
    });

    crate::rstest!(reference_fp8_matmul_rejects_non_fp8_weight, [] {
        // 权重槽非 FP8（量化块族 / f32）：参考档不解包，显式拒绝。
        let a = view_f32(&[1, 8], &[1.0; 8]);
        let w = view_f32(&[8, 1], &[0.0; 8]);
        let ctx = crate::test::fixture_cpu_ctx();
        assert!(RefFp8Matmul
            .run_typed::<f32>(&[a, w], &ctx)
            .is_err());
    });

    crate::rstest!(reference_gemv_shape_mismatch_rejected, [] {
        let a = view_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = view_f32(&[4], &[7.0, 8.0, 9.0, 10.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        assert!(RefGemv.run_typed::<f32>(&[a, x], &ctx).is_err());
    });

    crate::rstest!(reference_gate_swiglu_matches_silu_times_up, [] {
        let gate = view_f32(&[2], &[0.0, 1.0]);
        let up = view_f32(&[2], &[2.0, 3.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefGate
            .run_typed::<f32>(&[gate, up], &ctx)
            .expect("gate runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 2.193_175_8).abs() < 1e-5);
    });

    crate::rstest!(reference_gate_arity_rejected, [] {
        let gate = view_f32(&[2], &[0.0, 1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        assert!(RefGate.run_typed::<f32>(&[gate], &ctx).is_err());
    });

    crate::rstest!(reference_add_broadcasts_trailing_dim, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let bias = view_f32(&[2], &[10.0, 20.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefAdd
            .run_typed::<f32>(&[x, bias], &ctx)
            .expect("add runs");
        assert_eq!(read_f32(&out[0]), &[11.0, 22.0, 13.0, 24.0]);
    });

    crate::rstest!(reference_mul_same_shape, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let y = view_f32(&[2, 2], &[2.0, 3.0, 4.0, 5.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMul
            .run_typed::<f32>(&[x, y], &ctx)
            .expect("mul runs");
        assert_eq!(read_f32(&out[0]), &[2.0, 6.0, 12.0, 20.0]);
    });

    crate::rstest!(reference_sub_elementwise, [] {
        let x = view_f32(&[3], &[6.0, 9.0, 12.0]);
        let y = view_f32(&[3], &[2.0, 4.0, 6.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSub
            .run_typed::<f32>(&[x, y], &ctx)
            .expect("sub runs");
        assert_eq!(read_f32(&out[0]), &[4.0, 5.0, 6.0]);
    });

    crate::rstest!(reference_scale_broadcasts_scalar, [] {
        let x = view_f32(&[3], &[2.0, 3.0, 4.0]);
        let scalar = view_f32(&[1], &[2.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefScale
            .run_typed::<f32>(&[x, scalar], &ctx)
            .expect("scale runs");
        assert_eq!(read_f32(&out[0]), &[4.0, 6.0, 8.0]);
    });

    crate::rstest!(reference_sqrt_elementwise, [] {
        let x = view_f32(&[3], &[4.0, 9.0, 16.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSqrt
            .run_typed::<f32>(&[x], &ctx)
            .expect("sqrt runs");
        assert_eq!(read_f32(&out[0]), &[2.0, 3.0, 4.0]);
    });

    crate::rstest!(reference_recip_elementwise, [] {
        let x = view_f32(&[3], &[2.0, 4.0, 5.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefRecip
            .run_typed::<f32>(&[x], &ctx)
            .expect("recip runs");
        let values = read_f32(&out[0]);
        for (v, e) in values.iter().zip([0.5, 0.25, 0.2].iter()) {
            assert!((v - e).abs() < 1e-5);
        }
    });

    crate::rstest!(reference_maximum_elementwise, [] {
        let x = view_f32(&[3], &[3.0, 7.0, 2.0]);
        let y = view_f32(&[3], &[5.0, 2.0, 2.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMaximum
            .run_typed::<f32>(&[x, y], &ctx)
            .expect("maximum runs");
        assert_eq!(read_f32(&out[0]), &[5.0, 7.0, 2.0]);
    });

    crate::rstest!(reference_clamp_max_truncates_to_cap, [] {
        // A 阈值截断：A ≤ −A_floor（cap 为负上限）；比 cap 更接近 0 的元素被截到 cap。
        let x = view_f32(&[3], &[-1.0, -0.00005, -0.5]);
        let cap = view_f32(&[1], &[-0.0001]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefClampMax
            .run_typed::<f32>(&[x, cap], &ctx)
            .expect("clamp_max runs");
        assert_eq!(read_f32(&out[0]), &[-1.0, -0.0001, -0.5]);
    });

    crate::rstest!(reference_trap_mix_blends_two_endpoints, [] {
        // 双端点插值：trap=0 取 prev，trap=1 取 cur，trap=0.5 等权。
        let trap = view_f32(&[3], &[0.5, 0.0, 1.0]);
        let cur = view_f32(&[3], &[2.0, 4.0, 6.0]);
        let prev = view_f32(&[3], &[10.0, 20.0, 30.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefTrapMix
            .run_typed::<f32>(&[trap, cur, prev], &ctx)
            .expect("trap_mix runs");
        assert_eq!(read_f32(&out[0]), &[6.0, 20.0, 6.0]);
    });

    crate::rstest!(reference_silu_matches_sigmoid_gate, [] {
        let x = view_f32(&[2], &[0.0, 1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSilu
            .run_typed::<f32>(&[x], &ctx)
            .expect("silu runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.731_058_6).abs() < 1e-5);
    });

    crate::rstest!(reference_rms_norm_scales_by_rms, [] {
        let x = view_f32(&[2], &[3.0, 4.0]);
        let w = view_f32(&[2], &[1.0, 1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefRmsNorm
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("rms_norm runs");
        let values = read_f32(&out[0]);
        assert!((values[0] - 0.848_528_1).abs() < 1e-5);
        assert!((values[1] - 1.131_370_8).abs() < 1e-5);
    });

    crate::rstest!(reference_layer_norm_centers_and_scales, [] {
        let x = view_f32(&[3], &[3.0, 4.0, 5.0]);
        let w = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefLayerNorm
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("layer_norm runs");
        let values = read_f32(&out[0]);
        assert!((values[0] + 1.2247449).abs() < 1e-5);
        assert!(values[1].abs() < 1e-5);
        assert!((values[2] - 1.2247449).abs() < 1e-5);
    });

    crate::rstest!(reference_softmax_normalizes_last_dim, [] {
        let x = view_f32(&[3], &[1.0, 2.0, 3.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSoftmax
            .run_typed::<f32>(&[x], &ctx)
            .expect("softmax runs");
        let values = read_f32(&out[0]);
        let expected = [0.0900306, 0.2447285, 0.665241];
        for (v, e) in values.iter().zip(expected.iter()) {
            assert!((v - e).abs() < 1e-5);
        }
        assert!(values.iter().sum::<f32>() - 1.0 < 1e-5);
    });

    crate::rstest!(reference_attention_causal_masks_future_keys, [] {
        // L=2, Dh=2, 单头 2 维几何 `[L,Dh]`；inv_sqrt(2)。
        // q0=[1,0], q1=[0,1]；k0=[1,0], k1=[0,1]；v0=[1,2], v1=[3,4]。
        let q = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let k = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let v = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefAttention
            .run_typed::<f32>(&[q, k, v], &ctx)
            .expect("attention runs");
        let values = read_f32(&out[0]);
        // t=0 只 attend v0。
        assert!((values[0] - 1.0).abs() < 1e-5);
        assert!((values[1] - 2.0).abs() < 1e-5);
        // t=1：softmax([0, 1/√2])，a0≈0.33024, a1≈0.66976。
        assert!((values[2] - 2.3396).abs() < 1e-3);
        assert!((values[3] - 3.3395).abs() < 1e-3);
    });

    crate::rstest!(reference_route_topk_masks_unselected_experts, [] {
        // N=2, E=3, k=2。行0 logits [1,2,0.5] 选 idx1/idx0；行1 [0,-1,3] 选 idx2/idx0。
        let logits = view_f32(&[2, 3], &[1.0, 2.0, 0.5, 0.0, -1.0, 3.0]);
        let k = view_i32(&[1], &[2]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefRouteTopK
            .run_typed::<f32>(&[logits, k], &ctx)
            .expect("route_topk runs");
        let w = read_f32(&out[0]);
        // 未选专家权重置零。
        assert_eq!(w[2], 0.0);
        assert_eq!(w[4], 0.0);
        // 选中位为行内 softmax 权重。
        assert!((w[1] - 0.6285).abs() < 1e-3);
        assert!((w[5] - 0.9362).abs() < 1e-3);
    });

    crate::rstest!(reference_gelu_matches_erf_formula, [] {
        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefGelu
            .run_typed::<f32>(&[x], &ctx)
            .expect("gelu runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.8413447).abs() < 1e-5);
        assert!((values[2] + 0.1586553).abs() < 1e-5);
    });

    crate::rstest!(reference_embedding_looks_up_rows, [] {
        let weight = view_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ids = view_i32(&[2], &[0, 2]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefEmbedding
            .run_typed::<f32>(&[ids, weight], &ctx)
            .expect("embedding runs");
        assert_eq!(read_f32(&out[0]), &[1.0, 2.0, 5.0, 6.0]);
    });

    crate::rstest!(reference_conv1d_causal_left_pads_keeps_past_only, [] {
        // L=2, Cin=1, Cout=1, K=2；核位 0 最旧、1 当前。无偏置。
        // t=0 旧核越界按零：y0 = w_cur·x0 = 2·1 = 2；t=1：y1 = w_old·x0 + w_cur·x1 = 1·1 + 2·2 = 5。
        let x = view_f32(&[2, 1], &[1.0, 2.0]);
        let w = view_f32(&[1, 1, 2], &[1.0, 2.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefConv1dCausal
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("conv1d_causal runs");
        assert_eq!(read_f32(&out[0]), &[2.0, 5.0]);
    });

    crate::rstest!(conv1d_causal_adjoint_backpropagates_causal_mask_and_weights, [] {
        // seq=2, cin=1, cout=1, k=2；kk=0 为左项 src=t−1，kk=1 为当前项 src=t。
        // x=[2,3]，w=[4,5]，gout=[1,1]。t=0 左项 src=−1 因果跳过；
        // dx[0]=g0·w_kk1 + g1·w_kk0=5+4=9，dx[1]=g1·w_kk1=5；
        // dw[kk0]=g1·x[0]=2，dw[kk1]=g0·x[0]+g1·x[1]=2+3=5。
        let x = view_f32(&[2, 1], &[2.0, 3.0]);
        let w = view_f32(&[1, 1, 2], &[4.0, 5.0]);
        let gout = view_f32(&[2, 1], &[1.0, 1.0]);
        let grads = Conv1dCausalAdjoint
            .apply(&[gout], &[x, w])
            .expect("conv1d_causal adjoint applies");
        assert_eq!(grads.len(), 2);
        assert_close(&read_f32(&grads[0]), &[9.0, 5.0], 1e-6);
        assert_close(&read_f32(&grads[1]), &[2.0, 5.0], 1e-6);
        for slot in &grads {
            let g = read_f32(slot);
            assert!(g.iter().all(|v| v.is_finite()));
        }
    });

    crate::rstest!(conv1d_causal_adjoint_reduces_bias_over_sequence, [] {
        // 带 bias 第三槽：db[o]=Σ_t gout[t,o]=1+1=2；dx/dw 与无 bias 例一致。
        let x = view_f32(&[2, 1], &[2.0, 3.0]);
        let w = view_f32(&[1, 1, 2], &[4.0, 5.0]);
        let bias = view_f32(&[1], &[0.0]);
        let gout = view_f32(&[2, 1], &[1.0, 1.0]);
        let grads = Conv1dCausalAdjoint
            .apply(&[gout], &[x, w, bias])
            .expect("conv1d_causal adjoint bias applies");
        assert_eq!(grads.len(), 3);
        assert_close(&read_f32(&grads[2]), &[2.0], 1e-6);
    });

    crate::rstest!(reference_ssm_scan_recurses_state_without_lookahead, [] {
        // 单头单维、L=2；a=-1，delta=0.5，b=c=1，跳连 d=0。
        // h0 = 0.5·1 = 0.5；h1 = e^{-0.5}·0.5 + 0.5 = 0.8032654；输出即状态（c=1, d=0）。
        let x = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let delta = view_f32(&[2, 1, 1], &[0.5, 0.5]);
        let a = view_f32(&[1, 1], &[-1.0]);
        let b = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let c = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let d = view_f32(&[1, 1], &[0.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSsmScan
            .run_typed::<f32>(&[x, delta, a, b, c, d], &ctx)
            .expect("ssm_scan runs");
        let values = read_f32(&out[0]);
        assert!((values[0] - 0.5).abs() < 1e-6);
        assert!((values[1] - 0.803_265_4).abs() < 1e-5);
    });

    crate::rstest!(reference_ssm_scan_sums_over_rank_dimension, [] {
        // 单头单维、L=2、R=2；b/c 每时刻两秩各 1.0 → 秩和 2.0。
        // h0 = 0.5·2·1 = 1；y0 = 2·h0 = 2；h1 = e^{-0.5}·1 + 0.5·2·1 = 1.606531；y1 = 2·h1。
        let x = view_f32(&[2, 1], &[1.0, 1.0]);
        let delta = view_f32(&[2, 1], &[0.5, 0.5]);
        let a = view_f32(&[1, 1], &[-1.0]);
        let b = view_f32(&[2, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let c = view_f32(&[2, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let d = view_f32(&[1, 1], &[0.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSsmScan
            .run_typed::<f32>(&[x, delta, a, b, c, d], &ctx)
            .expect("ssm_scan rank runs");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 1]);
        assert!((values[0] - 2.0).abs() < 1e-6);
        assert!((values[1] - 3.213_061_4).abs() < 1e-5);
    });

    crate::rstest!(reference_ssm_scan_sums_over_state_dimension, [] {
        // 单头单通道、L=2、R=1、N=2；两个状态维独立递归，输出对 N 求和。
        // 每状态 h0=0.5、h1=0.8032654；y0=2·0.5=1.0，y1=2·0.8032654=1.6065307。
        let x = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let delta = view_f32(&[2, 1, 1], &[0.5, 0.5]);
        let a = view_f32(&[1, 2], &[-1.0, -1.0]);
        let b = view_f32(&[2, 1, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let c = view_f32(&[2, 1, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let d = view_f32(&[1, 1], &[0.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSsmScan
            .run_typed::<f32>(&[x, delta, a, b, c, d], &ctx)
            .expect("ssm_scan state-n runs");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 1, 1]);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 1.606_530_7).abs() < 1e-5);
    });

    crate::rstest!(ssm_scan_adjoint_backpropagates_state_skip_and_gate_slots, [] {
        // L=2, head=dim=nstate=rank=1；a=-1, delta=0.5, b=c=1, d=0；gout=[0,1]。
        // α=e^{-0.5}；s0=0.5，s1=α·0.5+0.5=0.8032653。状态梯度仅 t=1 直接激活，
        // 经衰减 α 回传 t=0；跳连 dd=Σ gout·x。解析对账六槽分量。
        let x = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let delta = view_f32(&[2, 1, 1], &[0.5, 0.5]);
        let a = view_f32(&[1, 1], &[-1.0]);
        let b = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let c = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let d = view_f32(&[1, 1], &[0.0]);
        let gout = view_f32(&[2, 1, 1], &[0.0, 1.0]);
        let grads = SsmScanAdjoint
            .apply(&[gout], &[x, delta, a, b, c, d])
            .expect("ssm_scan adjoint applies");
        assert_eq!(grads.len(), 6);
        let alpha = (-0.5_f32).exp();
        let dx = read_f32(&grads[0]);
        let ddelta = read_f32(&grads[1]);
        let da = read_f32(&grads[2]);
        let db = read_f32(&grads[3]);
        let dc = read_f32(&grads[4]);
        let dd = read_f32(&grads[5]);
        // 状态通道：dx[1]=gs·dt·b=0.5；dx[0]=α·0.5。
        assert_close(&dx, &[0.5 * alpha, 0.5], 1e-4);
        // dt：b 通道 + decay 通道复合；t=0 旧状态为 0，decay 通道消去。
        assert_close(&ddelta, &[alpha, 1.0 - 0.5 * alpha], 1e-4);
        // da = gs·decay·dt·s_old；t=0 s_old=0 无贡献。
        assert_close(&da, &[0.25 * alpha], 1e-4);
        assert_close(&db, &[0.5 * alpha, 0.5], 1e-4);
        // dc = gout·s_new；t=0 上游梯度为 0。
        assert_close(&dc, &[0.0, 0.803_265_3], 1e-4);
        // 跳连：dd = Σ gout·x = 1·1。
        assert_close(&dd, &[1.0], 1e-4);
        for slot in &grads {
            let g = read_f32(slot);
            assert!(g.iter().all(|v| v.is_finite()));
        }
    });

    crate::rstest!(reference_mimo_scan_trapezoidal_three_terms_with_skip, [] {
        // N=H=S=R=1；α=e^{-0.5}，β=(1−λ)Δα=0.25α，γ=λΔ=0.25，D skip=0.25·x_vals。
        // new_state = α·0.5 + γ·x·b + β·xs·b_prev；out_r = new_state·c + d·x_vals。
        let state = view_f32(&[1, 1, 1], &[0.5]);
        let x = view_f32(&[1, 1], &[2.0]);
        let xproj = view_f32(&[1, 1, 1], &[1.0]);
        let b = view_f32(&[1, 1, 1], &[3.0]);
        let b_prev = view_f32(&[1, 1, 1], &[4.0]);
        let x_prev = view_f32(&[1, 1], &[5.0]);
        let c = view_f32(&[1, 1, 1], &[6.0]);
        let a = view_f32(&[1], &[-1.0]);
        let dt = view_f32(&[1], &[0.5]);
        let trap = view_f32(&[1], &[0.5]);
        let d = view_f32(&[1], &[0.25]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMimoScan
            .run_typed::<f32>(
                &[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d],
                &ctx,
            )
            .expect("mimo_scan runs");
        assert_eq!(out[0].shape().dims(), &[1, 1, 1]);
        assert_eq!(out[1].shape().dims(), &[1, 1, 1]);
        let new_state = read_f32(&out[0]);
        let out_r = read_f32(&out[1]);
        let alpha = (-0.5_f32).exp();
        let expect_state = alpha * 0.5 + 0.25 * 2.0 * 3.0 + 0.25 * alpha * 5.0 * 4.0;
        let expect_out = expect_state * 6.0 + 0.25 * 2.0;
        assert!((new_state[0] - expect_state).abs() < 1e-5);
        assert!((out_r[0] - expect_out).abs() < 1e-4);
    });

    crate::rstest!(reference_mimo_scan_sums_over_rank_and_reads_per_rank, [] {
        // N=H=S=1、R=2；trap=1 → β=0，上一端点项消去退化为当前端点 Euler。
        // new_state = Σ_r x_vals_r·b_r = 2+3 = 5；out_r[r] = new_state·c_r = 20 / 25。
        let state = view_f32(&[1, 1, 1], &[0.0]);
        let x = view_f32(&[1, 1], &[1.0]);
        let xproj = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let b = view_f32(&[2, 1, 1], &[2.0, 3.0]);
        let b_prev = view_f32(&[2, 1, 1], &[0.0, 0.0]);
        let x_prev = view_f32(&[1, 1], &[0.0]);
        let c = view_f32(&[2, 1, 1], &[4.0, 5.0]);
        let a = view_f32(&[1], &[0.0]);
        let dt = view_f32(&[1], &[1.0]);
        let trap = view_f32(&[1], &[1.0]);
        let d = view_f32(&[1], &[0.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMimoScan
            .run_typed::<f32>(
                &[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d],
                &ctx,
            )
            .expect("mimo_scan rank runs");
        let new_state = read_f32(&out[0]);
        let out_r = read_f32(&out[1]);
        assert_eq!(out[1].shape().dims(), &[2, 1, 1]);
        assert!((new_state[0] - 5.0).abs() < 1e-6);
        assert_eq!(out_r, &[20.0, 25.0]);
    });

    crate::rstest!(mimo_scan_adjoint_backpropagates_three_terms_and_skip_slots, [] {
        // N=H=S=R=1；g_state=0、g_out=1。α=e^{−0.5}，β=0.25α，γ=0.25；
        // xv=2，xsv=5，new_state=5.5α+1.5。合并状态梯度 g=g_out·c=6，逐槽对账三项与跳连分量。
        let state = view_f32(&[1, 1, 1], &[0.5]);
        let x = view_f32(&[1, 1], &[2.0]);
        let xproj = view_f32(&[1, 1, 1], &[1.0]);
        let b = view_f32(&[1, 1, 1], &[3.0]);
        let b_prev = view_f32(&[1, 1, 1], &[4.0]);
        let x_prev = view_f32(&[1, 1], &[5.0]);
        let c = view_f32(&[1, 1, 1], &[6.0]);
        let a = view_f32(&[1], &[-1.0]);
        let dt = view_f32(&[1], &[0.5]);
        let trap = view_f32(&[1], &[0.5]);
        let d = view_f32(&[1], &[0.25]);
        let g_state = view_f32(&[1, 1, 1], &[0.0]);
        let g_out = view_f32(&[1, 1, 1], &[1.0]);
        let grads = MimoScanAdjoint
            .apply(&[g_state, g_out], &[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d])
            .expect("mimo_scan adjoint applies");
        assert_eq!(grads.len(), 11);
        let alpha = (-0.5_f32).exp();
        let dstate = read_f32(&grads[0]);
        let dx = read_f32(&grads[1]);
        let dxproj = read_f32(&grads[2]);
        let db = read_f32(&grads[3]);
        let db_prev = read_f32(&grads[4]);
        let dx_prev = read_f32(&grads[5]);
        let dc = read_f32(&grads[6]);
        let da = read_f32(&grads[7]);
        let ddt = read_f32(&grads[8]);
        let dtrap = read_f32(&grads[9]);
        let dd = read_f32(&grads[10]);
        let new_state = 5.5 * alpha + 1.5;
        // 状态回传 α·g；当前端点 b 通道 db=g·γ·xv；跳连 dd=g_out·xv。
        assert_close(&dstate, &[6.0 * alpha], 1e-3);
        assert_close(&db, &[3.0], 1e-3);
        assert_close(&dd, &[2.0], 1e-3);
        // 外积分解：dx=dx_vals·xproj，dx_prev=dxs_vals·xproj。
        assert_close(&dx, &[4.75], 1e-3);
        assert_close(&dx_prev, &[6.0 * alpha], 1e-3);
        // dc=g_out·new_state；da=dalpha_total·dt=33·0.5。
        assert_close(&dc, &[new_state], 1e-3);
        assert_close(&da, &[16.5], 1e-3);
        // 系数链：ddt=γ项+β项+α项；dtrap=γ·dt−β·dt·α。
        assert_close(&ddt, &[60.0 * alpha - 15.0], 1e-3);
        assert_close(&dtrap, &[18.0 - 60.0 * alpha], 1e-3);
        assert_close(&db_prev, &[7.5 * alpha], 1e-3);
        assert_close(&dxproj, &[9.5 + 30.0 * alpha], 1e-3);
        for slot in &grads {
            let g = read_f32(slot);
            assert!(g.iter().all(|v| v.is_finite()));
        }
    });

    crate::rstest!(reference_mimo_gate_fuses_z_gate_and_rank_compress, [] {
        // R=N=H=1；z_r = z·zproj = 1.0·0.5 = 0.5；gate = silu(0.5)；
        // out = out_r·gate·oproj = 2.0·silu(0.5)·0.25。
        let out_r = view_f32(&[1, 1, 1], &[2.0]);
        let z = view_f32(&[1, 1], &[1.0]);
        let zproj = view_f32(&[1, 1, 1], &[0.5]);
        let oproj = view_f32(&[1, 1, 1], &[0.25]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMimoGate
            .run_typed::<f32>(&[out_r, z, zproj, oproj], &ctx)
            .expect("mimo_gate runs");
        assert_eq!(out[0].shape().dims(), &[1, 1]);
        let gate = 0.5 / (1.0 + (-0.5_f32).exp());
        let expect = 2.0 * gate * 0.25;
        assert!((read_f32(&out[0])[0] - expect).abs() < 1e-5);
    });

    crate::rstest!(reference_mimo_gate_sums_across_rank, [] {
        // N=H=1、R=2；两路 z_r = 2.0·1.0 = 2.0，gate = silu(2.0)。
        // out = Σ_r out_r[r]·gate·oproj[r] = 3.0·gate·0.5 + 4.0·gate·2.0。
        let out_r = view_f32(&[2, 1, 1], &[3.0, 4.0]);
        let z = view_f32(&[1, 1], &[2.0]);
        let zproj = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let oproj = view_f32(&[2, 1, 1], &[0.5, 2.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefMimoGate
            .run_typed::<f32>(&[out_r, z, zproj, oproj], &ctx)
            .expect("mimo_gate rank runs");
        assert_eq!(out[0].shape().dims(), &[1, 1]);
        let gate = 2.0 / (1.0 + (-2.0_f32).exp());
        let expect = 3.0 * gate * 0.5 + 4.0 * gate * 2.0;
        assert!((read_f32(&out[0])[0] - expect).abs() < 1e-5);
    });

    crate::rstest!(mimo_gate_adjoint_backpropagates_gate_and_rank_slots, [] {
        // R=N=H=1；z_r=z·zproj=0.5，gate=silu(0.5)，gated=out_r·gate。
        // 四路：dout_r=gout·gate·oproj；doproj=gout·gated；
        // dz_r=gout·out_r·oproj·σ'(z_r)；dz=dz_r·zproj；dzproj=dz_r·z。
        let out_r = view_f32(&[1, 1, 1], &[2.0]);
        let z = view_f32(&[1, 1], &[1.0]);
        let zproj = view_f32(&[1, 1, 1], &[0.5]);
        let oproj = view_f32(&[1, 1, 1], &[0.25]);
        let gout = view_f32(&[1, 1], &[1.0]);
        let grads = MimoGateAdjoint
            .apply(&[gout], &[out_r, z, zproj, oproj])
            .expect("mimo_gate adjoint applies");
        assert_eq!(grads.len(), 4);
        let z_r: f32 = 1.0 * 0.5;
        let sig = 1.0 / (1.0 + (-z_r).exp());
        let gate = z_r * sig;
        let deriv = sig * (1.0 + z_r * (1.0 - sig));
        let gated = 2.0 * gate;
        let dz_r = 1.0 * 2.0 * 0.25 * deriv;
        assert_close(&read_f32(&grads[0]), &[gate * 0.25], 1e-4);
        assert_close(&read_f32(&grads[1]), &[dz_r * 0.5], 1e-4);
        assert_close(&read_f32(&grads[2]), &[dz_r * 1.0], 1e-4);
        assert_close(&read_f32(&grads[3]), &[gated], 1e-4);
        for slot in &grads {
            let g = read_f32(slot);
            assert!(g.iter().all(|v| v.is_finite()));
        }
    });

    crate::rstest!(mimo_gate_adjoint_reduces_z_grad_across_rank, [] {
        // N=H=1、R=2；z_r=2.0，两路 dz_r 经 zproj 归约到 dz。
        let out_r = view_f32(&[2, 1, 1], &[3.0, 4.0]);
        let z = view_f32(&[1, 1], &[2.0]);
        let zproj = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let oproj = view_f32(&[2, 1, 1], &[0.5, 2.0]);
        let gout = view_f32(&[1, 1], &[1.0]);
        let grads = MimoGateAdjoint
            .apply(&[gout], &[out_r, z, zproj, oproj])
            .expect("mimo_gate adjoint rank applies");
        let sig = 1.0 / (1.0 + (-2.0_f32).exp());
        let deriv = sig * (1.0 + 2.0 * (1.0 - sig));
        let dz_r0 = 1.0 * 3.0 * 0.5 * deriv;
        let dz_r1 = 1.0 * 4.0 * 2.0 * deriv;
        let dz = dz_r0 * 1.0 + dz_r1 * 1.0;
        assert_close(&read_f32(&grads[1]), &[dz], 1e-4);
        assert_close(&read_f32(&grads[2]), &[dz_r0 * 2.0, dz_r1 * 2.0], 1e-4);
    });

    crate::rstest!(reference_mimo_step_chains_preprocess_norm_rope_scan_gate, [] {
        // N=R=H=1、S=2、Rd=1；全 1 输入 + 零初态退化手算：rope 角度增量为 0 直通，
        // scan 退化为当前端点（x_prev=0 → 上一端点项消去），gate 单秩压缩。
        let x = view_f32(&[1, 1], &[1.0]);
        let z = view_f32(&[1, 1], &[1.0]);
        let b_raw = view_f32(&[1, 1, 2], &[1.0, 1.0]);
        let c_raw = view_f32(&[1, 1, 2], &[1.0, 1.0]);
        let dd_dt = view_f32(&[1], &[0.0]);
        let dd_a = view_f32(&[1], &[0.0]);
        let trap_raw = view_f32(&[1], &[0.0]);
        let angles = view_f32(&[1, 1], &[0.0]);
        let dt_bias = view_f32(&[1], &[0.0]);
        let d = view_f32(&[1], &[1.0]);
        let b_w = view_f32(&[2], &[1.0, 1.0]);
        let c_w = view_f32(&[2], &[1.0, 1.0]);
        let mimo_x = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_z = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_o = view_f32(&[1, 1, 1], &[1.0]);
        let angle = view_f32(&[1, 1], &[0.0]);
        let ssm = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let k = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let v = view_f32(&[1, 1], &[0.0]);

        let sl = |view: &TensorView| read_view::<f32>(view).expect("host slice");
        let w = MimoWeights {
            dt_bias: sl(&dt_bias),
            d: sl(&d),
            b_norm_w: sl(&b_w),
            c_norm_w: sl(&c_w),
            mimo_x: sl(&mimo_x),
            mimo_z: sl(&mimo_z),
            mimo_o: sl(&mimo_o),
        };
        let st = MimoStateHost {
            angle: sl(&angle),
            ssm: sl(&ssm),
            k: sl(&k),
            v: sl(&v),
        };
        let (y, nxt) = mimo_step(
            &sl(&x),
            &sl(&z),
            &sl(&b_raw),
            &sl(&c_raw),
            &sl(&dd_dt),
            &sl(&dd_a),
            &sl(&trap_raw),
            &sl(&angles),
            &w,
            &st,
            1e-4_f32,
        )
        .expect("mimo_step runs");

        assert_eq!(y.dims, &[1, 1]);
        // softplus(0)=ln2；trap=0.5 → γ=λ·Δ；初态/上一端点消去；
        // out_r = Σ_s new_state·c + d·x_vals（S=2、c=1、d=1、x_vals=1）。
        let dt = 2.0_f32.ln();
        let gamma = 0.5 * dt;
        let out_r = 2.0 * gamma + 1.0;
        let gate = 1.0 / (1.0 + (-1.0_f32).exp());
        let expect = out_r * gate;
        assert!((y.elems[0] - expect).abs() < 1e-3);

        assert_eq!(nxt.ssm.dims, &[1, 1, 2]);
        assert!((nxt.ssm.elems[0] - gamma).abs() < 1e-5);
        assert!((nxt.ssm.elems[1] - gamma).abs() < 1e-5);
        assert!((nxt.k.elems[0] - 1.0).abs() < 1e-4);
        assert!((nxt.k.elems[1] - 1.0).abs() < 1e-4);
        assert_eq!(nxt.v.elems, &[1.0]);
        assert_eq!(nxt.angle.elems, &[0.0]);
    });

    crate::rstest!(reference_mimo_step_seq_loops_tokens_and_carries_state, [] {
        // L=2、N=R=H=1、S=2、Rd=1；两段全 1，零初态起步。token0 退化为单 token 手算基准；
        // token1 承接递归状态，只断言有限性与状态回写一致性（跨端点项闭式留大形状对拍）。
        let x = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let z = view_f32(&[2, 1, 1], &[1.0, 1.0]);
        let b_raw = view_f32(&[2, 1, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let c_raw = view_f32(&[2, 1, 1, 2], &[1.0, 1.0, 1.0, 1.0]);
        let dd_dt = view_f32(&[2, 1], &[0.0, 0.0]);
        let dd_a = view_f32(&[2, 1], &[0.0, 0.0]);
        let trap_raw = view_f32(&[2, 1], &[0.0, 0.0]);
        let angles = view_f32(&[2, 1, 1], &[0.0, 0.0]);
        let dt_bias = view_f32(&[1], &[0.0]);
        let d = view_f32(&[1], &[1.0]);
        let b_w = view_f32(&[2], &[1.0, 1.0]);
        let c_w = view_f32(&[2], &[1.0, 1.0]);
        let mimo_x = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_z = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_o = view_f32(&[1, 1, 1], &[1.0]);
        let angle = view_f32(&[1, 1], &[0.0]);
        let ssm = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let k = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let v = view_f32(&[1, 1], &[0.0]);

        let sl = |view: &TensorView| read_view::<f32>(view).expect("host slice");
        let w = MimoWeights {
            dt_bias: sl(&dt_bias),
            d: sl(&d),
            b_norm_w: sl(&b_w),
            c_norm_w: sl(&c_w),
            mimo_x: sl(&mimo_x),
            mimo_z: sl(&mimo_z),
            mimo_o: sl(&mimo_o),
        };
        let init = MimoStateHost {
            angle: sl(&angle),
            ssm: sl(&ssm),
            k: sl(&k),
            v: sl(&v),
        };
        let (y, nxt) = mimo_step_seq(
            &sl(&x),
            &sl(&z),
            &sl(&b_raw),
            &sl(&c_raw),
            &sl(&dd_dt),
            &sl(&dd_a),
            &sl(&trap_raw),
            &sl(&angles),
            &w,
            init,
            1e-4_f32,
        )
        .expect("mimo_step_seq runs");

        assert_eq!(y.dims, &[2, 1, 1]);
        let dt = 2.0_f32.ln();
        let gamma = 0.5 * dt;
        let out_r = 2.0 * gamma + 1.0;
        let gate = 1.0 / (1.0 + (-1.0_f32).exp());
        let expect0 = out_r * gate;
        assert!((y.elems[0] - expect0).abs() < 1e-3);
        assert!(y.elems[1].is_finite() && y.elems[1] > 0.0);
        assert_eq!(nxt.v.elems, &[1.0]);
        assert!((nxt.k.elems[0] - 1.0).abs() < 1e-4);
        assert!((nxt.k.elems[1] - 1.0).abs() < 1e-4);
        assert_eq!(nxt.angle.elems, &[0.0]);
        assert_eq!(nxt.ssm.elems[0], nxt.ssm.elems[1]);
    });

    crate::rstest!(reference_mimo_block_seq_rearranges_segments_and_runs_scan, [] {
        // L=2、N=R=H=1、S=2、Rd=1：八段展平二维 `[L, width]`，重排口径与既有序列编排等价。
        let z = view_f32(&[2, 1], &[1.0, 1.0]);
        let x = view_f32(&[2, 1], &[1.0, 1.0]);
        let b = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let c = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let dd_dt = view_f32(&[2, 1], &[0.0, 0.0]);
        let dd_a = view_f32(&[2, 1], &[0.0, 0.0]);
        let trap = view_f32(&[2, 1], &[0.0, 0.0]);
        let angles = view_f32(&[2, 1], &[0.0, 0.0]);
        let dt_bias = view_f32(&[1], &[0.0]);
        let d = view_f32(&[1], &[1.0]);
        let b_w = view_f32(&[2], &[1.0, 1.0]);
        let c_w = view_f32(&[2], &[1.0, 1.0]);
        let mimo_x = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_z = view_f32(&[1, 1, 1], &[1.0]);
        let mimo_o = view_f32(&[1, 1, 1], &[1.0]);
        let angle = view_f32(&[1, 1], &[0.0]);
        let ssm = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let k = view_f32(&[1, 1, 2], &[0.0, 0.0]);
        let v = view_f32(&[1, 1], &[0.0]);

        let sl = |view: &TensorView| read_view::<f32>(view).expect("host slice");
        let parts = vec![
            sl(&z), sl(&x), sl(&b), sl(&c), sl(&dd_dt), sl(&dd_a), sl(&trap), sl(&angles),
        ];
        let w = MimoWeights {
            dt_bias: sl(&dt_bias),
            d: sl(&d),
            b_norm_w: sl(&b_w),
            c_norm_w: sl(&c_w),
            mimo_x: sl(&mimo_x),
            mimo_z: sl(&mimo_z),
            mimo_o: sl(&mimo_o),
        };
        let init = MimoStateHost {
            angle: sl(&angle),
            ssm: sl(&ssm),
            k: sl(&k),
            v: sl(&v),
        };
        // 段数不符拒绝：错误路径单独重读一份零状态，正常调用再 move `init`。
        let rejected = MimoStateHost {
            angle: sl(&angle),
            ssm: sl(&ssm),
            k: sl(&k),
            v: sl(&v),
        };
        assert!(mimo_block_seq(&parts[..7], 1, 1, 2, 1, 1, &w, rejected, 1e-4_f32).is_err());

        let (y, nxt) = mimo_block_seq(
            &parts, 1, 1, 2, 1, 1, &w, init, 1e-4_f32,
        )
        .expect("mimo_block_seq runs");

        assert_eq!(y.dims, &[2, 1, 1]);
        let dt = 2.0_f32.ln();
        let gamma = 0.5 * dt;
        let gate = 1.0 / (1.0 + (-1.0_f32).exp());
        let expect0 = (2.0 * gamma + 1.0) * gate;
        assert!((y.elems[0] - expect0).abs() < 1e-3);
        assert!(y.elems[1].is_finite() && y.elems[1] > 0.0);
        assert_eq!(nxt.v.elems, &[1.0]);
    });

    crate::rstest!(reference_rope_pairwise_rotates_interleaved_pairs, [] {
        // angle=π/2 → cos=0, sin=1；pairwise 交错对 (q0,q1)/(q2,q3)：(x0,x1)→(−x1,x0)。
        // q=[1,0,1,0] → q_out=[0,1,0,1]；angle_proj=0，angle_new=angle_state=π/2。
        let q = view_f32(&[1, 1, 4], &[1.0, 0.0, 1.0, 0.0]);
        let k = view_f32(&[1, 1, 4], &[1.0, 0.0, 1.0, 0.0]);
        let ang = std::f32::consts::FRAC_PI_2;
        let angle_state = view_f32(&[1, 2], &[ang, ang]);
        let angle_proj = view_f32(&[1, 2], &[0.0, 0.0]);
        let dt = view_f32(&[1], &[1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefRopePairwise
            .run_typed::<f32>(&[q, k, angle_state, angle_proj, dt], &ctx)
            .expect("rope pairwise runs");
        assert_eq!(out[0].shape().dims(), &[1, 1, 4]);
        assert_eq!(out[2].shape().dims(), &[1, 2]);
        let q_out = read_f32(&out[0]);
        let angle_new = read_f32(&out[2]);
        let expect = [0.0_f32, 1.0, 0.0, 1.0];
        for (a, b) in q_out.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for v in &angle_new {
            assert!((v - ang).abs() < 1e-5);
        }
    });

    crate::rstest!(reference_rope_halved_pairs_halves_with_passthrough, [] {
        // D=4, half=2, S=1；j=0 旋转，j=1 垫 cos=1/sin=0 恒等。q0=[1,2], q1=[3,4]。
        // 实际角度 ang=π/2+tanh(0.5)·dt·π；按 c=cos(ang), s=sin(ang) 现算配对期望，
        // 恒等维保留原值：out=[1·c−3·s, 2, 1·s+3·c, 4]。
        let q = view_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let k = view_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let ang0 = std::f32::consts::FRAC_PI_2;
        let angle_state = view_f32(&[1, 1], &[ang0]);
        let angle_proj = view_f32(&[1, 1], &[0.5]);
        let dt = view_f32(&[1], &[2.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefRopeHalved
            .run_typed::<f32>(&[q, k, angle_state, angle_proj, dt], &ctx)
            .expect("rope halved runs");
        let q_out = read_f32(&out[0]);
        let angle_new = read_f32(&out[2]);
        let ang = ang0 + (0.5_f32).tanh() * 2.0 * std::f32::consts::PI;
        let (c, s) = (ang.cos(), ang.sin());
        let expect = [1.0 * c - 3.0 * s, 2.0, 1.0 * s + 3.0 * c, 4.0];
        for (a, b) in q_out.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!((angle_new[0] - ang).abs() < 1e-5);
    });

    crate::rstest!(rope_pairwise_adjoint_inverse_rotates_and_angle_chain, [] {
        // angle=π/2（proj=0, dt=1），cos=0/sin=1；pairwise 逆旋转 dx0=g1, dx1=−g0。
        let q = view_f32(&[1, 1, 4], &[1.0, 0.0, 1.0, 0.0]);
        let k = view_f32(&[1, 1, 4], &[1.0, 0.0, 1.0, 0.0]);
        let ang = std::f32::consts::FRAC_PI_2;
        let state = view_f32(&[1, 2], &[ang, ang]);
        let proj = view_f32(&[1, 2], &[0.0, 0.0]);
        let dt = view_f32(&[1], &[1.0]);
        let gq = view_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let gk = view_f32(&[1, 1, 4], &[1.0, 0.0, 0.0, 1.0]);
        let gang = view_f32(&[1, 2], &[3.0, 4.0]);
        let grads = RopeAdjoint { pairwise: true }
            .apply(&[gq, gk, gang], &[q, k, state, proj, dt])
            .expect("rope pairwise adjoint applies");
        assert_eq!(grads.len(), 5);
        let dq = read_f32(&grads[0]);
        let dk = read_f32(&grads[1]);
        let dstate = read_f32(&grads[2]);
        let dproj = read_f32(&grads[3]);
        let ddt = read_f32(&grads[4]);
        assert_close(&dq, &[2.0, -1.0, 4.0, -3.0], 1e-5);
        assert_close(&dk, &[0.0, -1.0, 1.0, 0.0], 1e-5);
        // 角度链：dstate=gang；proj=0 时 dproj=gang·dt·π；ddt 经 tanh(0)=0 为 0。
        assert_close(&dstate, &[3.0, 4.0], 1e-5);
        let pi = std::f32::consts::PI;
        assert_close(&dproj, &[3.0 * pi, 4.0 * pi], 1e-5);
        assert_close(&ddt, &[0.0], 1e-5);
    });

    crate::rstest!(rope_halved_adjoint_passthrough_and_angle_chain, [] {
        // D=4, S=1, half=2；j=0 旋转，j=1 直通。ang=ang0+tanh(0.5)·2π。
        let q = view_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let k = view_f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let ang0 = std::f32::consts::FRAC_PI_2;
        let state = view_f32(&[1, 1], &[ang0]);
        let proj = view_f32(&[1, 1], &[0.5]);
        let dt = view_f32(&[1], &[2.0]);
        let gq = view_f32(&[1, 1, 4], &[1.0, 0.0, 0.0, 0.0]);
        let gk = view_f32(&[1, 1, 4], &[0.0, 1.0, 0.0, 0.0]);
        let gang = view_f32(&[1, 1], &[1.0]);
        let grads = RopeAdjoint { pairwise: false }
            .apply(&[gq, gk, gang], &[q, k, state, proj, dt])
            .expect("rope halved adjoint applies");
        assert_eq!(grads.len(), 5);
        let ang = ang0 + (0.5_f32).tanh() * 2.0 * std::f32::consts::PI;
        let (c, s) = (ang.cos(), ang.sin());
        let dq = read_f32(&grads[0]);
        // 逆旋转 j=0：dq0=c, dq2=−s；j=1 直通：dq1=0, dq3=0。
        assert_close(&dq, &[c, 0.0, -s, 0.0], 1e-5);
        let dk = read_f32(&grads[1]);
        // gk=[0,1,0,0]：j=0 配对两维均 0；j=1 直通 dk1=1。
        assert_close(&dk, &[0.0, 1.0, 0.0, 0.0], 1e-5);
        let dstate = read_f32(&grads[2]);
        let dproj = read_f32(&grads[3]);
        let ddt = read_f32(&grads[4]);
        let t = (0.5_f32).tanh();
        let sech2 = 1.0 - t * t;
        let pi = std::f32::consts::PI;
        assert_close(&dstate, &[1.0], 1e-5);
        assert_close(&dproj, &[sech2 * 2.0 * pi], 1e-5);
        assert_close(&ddt, &[t * pi], 1e-5);
    });

    crate::rstest!(reference_split_slices_segment_along_axis_contiguously, [] {
        // x [2, 4]：行0 [1,2,3,4]，行1 [5,6,7,8]。沿轴 1 取列 [1,3) → [2,2]：[2,3,6,7]。
        let x = view_f32(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let bounds = view_i32(&[3], &[1, 1, 3]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSplit
            .run_typed::<f32>(&[x.clone(), bounds], &ctx)
            .expect("split runs");
        assert_eq!(out[0].shape().dims(), &[2, 2]);
        assert_eq!(read_f32(&out[0]), &[2.0, 3.0, 6.0, 7.0]);

        // 沿轴 0 取行 [0,1) → [1,4]：行0 整体。
        let row = view_i32(&[3], &[0, 0, 1]);
        let head = RefSplit
            .run_typed::<f32>(&[x.clone(), row], &ctx)
            .expect("split axis 0 runs");
        assert_eq!(head[0].shape().dims(), &[1, 4]);
        assert_eq!(read_f32(&head[0]), &[1.0, 2.0, 3.0, 4.0]);
    });

    crate::rstest!(reference_split_projections_cuts_eight_column_segments, [] {
        // 宽向量 [2,10]，行主序 0..19；八段连续列区间宽 [2,2,1,1,1,1,1,1]。
        let elems: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let src = read_view::<f32>(&view_f32(&[2, 10], &elems)).expect("host read");
        let segs = vec![
            (0, 2),
            (2, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
        ];
        let parts = split_projections(&src, &segs).expect("split projections");
        assert_eq!(parts.len(), 8);
        assert_eq!(parts[0].dims, &[2, 2]);
        assert_eq!(parts[0].elems, vec![0.0, 1.0, 10.0, 11.0]);
        assert_eq!(parts[1].elems, vec![2.0, 3.0, 12.0, 13.0]);
        assert_eq!(parts[2].dims, &[2, 1]);
        assert_eq!(parts[2].elems, vec![4.0, 14.0]);
        assert_eq!(parts[7].elems, vec![9.0, 19.0]);

        // 非二维宽向量拒绝。
        let flat = read_view::<f32>(&view_f32(&[3], &[1.0, 2.0, 3.0])).expect("flat read");
        assert!(split_projections(&flat, &segs).is_err());
    });

    crate::rstest!(reference_reshape_preserves_rowmajor_elements, [] {
        // [2,6] → [2,3,2]：元素顺序不变，仅重设维度。
        let elems: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let src = read_view::<f32>(&view_f32(&[2, 6], &elems)).expect("host read");
        let out = reshape(&src, &[2, 3, 2]).expect("reshape");
        assert_eq!(out.dims, &[2, 3, 2]);
        assert_eq!(out.elems, elems);

        // 元素总数不符拒绝。
        assert!(reshape(&src, &[3, 3]).is_err());
    });

    crate::rstest!(reference_expand_axis_copies_head_dim, [] {
        // [2,1,3] 沿 axis=1 复制到 4：group 维 1→4，每份元素原样复制。
        let elems = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let src = read_view::<f32>(&view_f32(&[2, 1, 3], &elems)).expect("host read");
        let out = expand_axis(&src, 1, 4).expect("expand");
        assert_eq!(out.dims, &[2, 4, 3]);
        assert_eq!(
            out.elems,
            vec![
                0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0,
                3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0,
            ]
        );

        // 源维已等于目标大小：直通不复制。
        let same = expand_axis(&out, 1, 4).expect("expand passthrough");
        assert_eq!(same.dims, out.dims);
        assert_eq!(same.elems, out.elems);

        // 源维既非 1 也非目标大小：拒绝。
        let mismatched = read_view::<f32>(&view_f32(&[2, 3, 3], &[0.0; 18])).expect("read");
        assert!(expand_axis(&mismatched, 1, 4).is_err());
    });

    fn assert_close(got: &[f32], want: &[f32], eps: f32) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= eps, "got {g} want {w}");
        }
    }

    crate::rstest!(reference_softplus_matches_log1p_exp, [] {
        let x = view_f32(&[3], &[0.0, -1.0, 1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSoftplus
            .run_typed::<f32>(&[x], &ctx)
            .expect("softplus runs");
        assert_close(
            &read_f32(&out[0]),
            &[std::f32::consts::LN_2, 0.3132617, 1.3132617],
            1e-6,
        );
    });

    crate::rstest!(reference_sigmoid_matches_logistic, [] {
        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefSigmoid
            .run_typed::<f32>(&[x], &ctx)
            .expect("sigmoid runs");
        assert_close(
            &read_f32(&out[0]),
            &[0.5, 0.7310586, 0.2689414],
            1e-6,
        );
    });

    crate::rstest!(reference_heavy_tail_piecewise, [] {
        // x ≥ 0 → 1 + x；x < 0 → 1 / (1 − x)。
        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let ctx = crate::test::fixture_cpu_ctx();
        let out = RefHeavyTail
            .run_typed::<f32>(&[x], &ctx)
            .expect("heavy tail runs");
        assert_eq!(read_f32(&out[0]), &[1.0, 2.0, 0.5]);
    });

    crate::rstest!(reference_mimo_rank_proj_expand_then_compress, [] {
        // L=1, H=2, R=2, P=2；权重全 1。展开外积乘复制秩维，压缩沿秩维求和。
        let x = view_f32(&[1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let w = view_f32(&[2, 2, 2], &[1.0; 8]);
        let ctx = crate::test::fixture_cpu_ctx();

        let expanded = RefMimoRankProj
            .run_typed::<f32>(&[x.clone(), w.clone()], &ctx)
            .expect("mimo expand runs");
        assert_eq!(expanded[0].shape().dims(), &[1, 2, 2, 2]);
        assert_eq!(
            read_f32(&expanded[0]),
            &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        );

        let compressed = RefMimoRankProj
            .run_typed::<f32>(&[expanded[0].clone(), w], &ctx)
            .expect("mimo compress runs");
        assert_eq!(compressed[0].shape().dims(), &[1, 2, 2]);
        assert_eq!(read_f32(&compressed[0]), &[2.0, 4.0, 6.0, 8.0]);
    });

    crate::rstest!(reference_mamba3_preprocess_chain_wires_segments, [] {
        // Mamba-3 mixer 可算预处理链（scan 本体 / RoPE / 两端点混合属后续边界）：
        // dt = softplus(dd_dt + dt_bias)；A = −heavy_tail(dd_A)；B = B_norm(B)；
        // trap = sigmoid(dd_trap)；x 经 mimo_x 秩展开。逐段贯通、形状对账。
        let ctx = crate::test::fixture_cpu_ctx();

        // dt 段：加偏置后过 softplus。
        let dd_dt = view_f32(&[2], &[0.0, 1.0]);
        let dt_bias = view_f32(&[2], &[0.0, 0.0]);
        let dt_sum = RefAdd
            .run_typed::<f32>(&[dd_dt, dt_bias], &ctx)
            .expect("dt add runs");
        let dt = RefSoftplus
            .run_typed::<f32>(&[dt_sum[0].clone()], &ctx)
            .expect("dt softplus runs");
        assert_close(&read_f32(&dt[0]), &[std::f32::consts::LN_2, 1.3132617], 1e-6);

        // A 段：heavy-tail 后取负（clamp 到 −A_floor 留装载口径）。
        let dd_a = view_f32(&[2], &[0.0, -1.0]);
        let a_raw = RefHeavyTail
            .run_typed::<f32>(&[dd_a], &ctx)
            .expect("a heavy tail runs");
        let a: Vec<f32> = read_f32(&a_raw[0]).iter().map(|v| -v).collect();
        assert_eq!(a, &[-1.0, -0.5]);

        // B 段：B_norm 归一化（权重全 1，仅验形状与贯通）。
        let b = view_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let b_w = view_f32(&[4], &[1.0; 4]);
        let b_normed = RefRmsNorm
            .run_typed::<f32>(&[b, b_w], &ctx)
            .expect("b norm runs");
        assert_eq!(b_normed[0].shape().dims(), &[1, 4]);

        // trap 段：sigmoid 端点门。
        let dd_trap = view_f32(&[2], &[0.0, 1.0]);
        let trap = RefSigmoid
            .run_typed::<f32>(&[dd_trap], &ctx)
            .expect("trap sigmoid runs");
        assert_close(&read_f32(&trap[0]), &[0.5, 0.7310586], 1e-6);

        // x 段：mimo_x 秩展开到 [L,R,H,P]。
        let x = view_f32(&[1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let mimo_x = view_f32(&[2, 2, 2], &[1.0; 8]);
        let x_expanded = RefMimoRankProj
            .run_typed::<f32>(&[x, mimo_x], &ctx)
            .expect("x mimo expand runs");
        assert_eq!(x_expanded[0].shape().dims(), &[1, 2, 2, 2]);
    });

    crate::rstest!(reference_rejects_unsupported_dtype, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        // I32 索引槽不进 HostScalar 计算轨：输入无浮点槽可单态化，回退首输入报不支持精度。
        let bytes = x
            .storage()
            .host_bytes()
            .expect("host bytes")
            .to_vec();
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        let ids = TensorView::contiguous(storage, Shape::new(&[2])).expect("view");
        let ctx = crate::test::fixture_cpu_ctx();
        let kernel = HostKernel::new(RefAdd, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let result = kernel.forward(&ctx, &[ids.clone(), ids]);
        assert!(matches!(
            result,
            Err(FrameError::UnsupportedDtype("i32"))
        ));
    });

    crate::rstest!(dispatcher_fallback_runs_reference, [] {
        let mut dispatcher = Dispatcher::new();
        register_reference(&mut dispatcher, DeviceId::cpu());
        let ctx = crate::test::fixture_cpu_ctx();
        let a = view_f32(&[1, 2], &[2.0, 3.0]);
        let b = view_f32(&[2, 1], &[4.0, 5.0]);
        let outs = dispatcher
            .run(OpKind::Matmul, &ctx, &[a, b], MemoryLayout::RowMajor)
            .expect("reference fallback selected");
        assert_eq!(read_f32(&outs[0]), &[23.0]);
    });

    crate::rstest!(reference_kernel_exposes_adjoint, [] {
        let kernel = HostKernel::new(RefMul, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let adjoint = kernel.adjoint().expect("adjoint attached to reference kernel");
        assert_eq!(adjoint.name(), "mul");
    });

    crate::rstest!(mul_adjoint_chain_rule, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = MulAdjoint
            .apply(&[gout], &[x, y])
            .expect("adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[3.0, 4.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 2.0]);
    });

    crate::rstest!(silu_adjoint_chain_rule, [] {
        let kernel = RefSilu;
        let adjoint = kernel
            .adjoint()
            .expect("silu exposes an adjoint");
        assert_eq!(adjoint.name(), "silu");

        let x = view_f32(&[2], &[0.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = adjoint.apply(&[gout], &[x]).expect("adjoint applies");
        let grad_x = read_f32(&grads[0]);
        assert!((grad_x[0] - 0.5).abs() < 1e-5);
        assert!((grad_x[1] - 0.927_670_7).abs() < 1e-5);
    });

    crate::rstest!(gelu_adjoint_chain_rule, [] {
        let kernel = RefGelu;
        let adjoint = kernel
            .adjoint()
            .expect("gelu exposes an adjoint");
        assert_eq!(adjoint.name(), "gelu");

        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let gout = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let grads = adjoint.apply(&[gout], &[x]).expect("adjoint applies");
        let grad_x = read_f32(&grads[0]);
        assert!((grad_x[0] - 0.5).abs() < 1e-4);
        assert!((grad_x[1] - 1.083_315_5).abs() < 1e-4);
        assert!((grad_x[2] + 0.083_315_5).abs() < 1e-4);
    });

    crate::rstest!(sqrt_adjoint_chain_rule, [] {
        let x = view_f32(&[1], &[4.0]);
        let gout = view_f32(&[1], &[1.0]);
        let grads = SqrtAdjoint
            .apply(&[gout], &[x])
            .expect("sqrt adjoint applies");
        // d√x/dx = 1/(2√x) = 1/4。
        assert_eq!(read_f32(&grads[0]), &[0.25]);
    });

    crate::rstest!(recip_adjoint_chain_rule, [] {
        let x = view_f32(&[1], &[2.0]);
        let gout = view_f32(&[1], &[1.0]);
        let grads = RecipAdjoint
            .apply(&[gout], &[x])
            .expect("recip adjoint applies");
        // d(1/x)/dx = −1/x² = −1/4。
        assert_eq!(read_f32(&grads[0]), &[-0.25]);
    });

    crate::rstest!(softplus_adjoint_chain_rule, [] {
        let x = view_f32(&[1], &[0.0]);
        let gout = view_f32(&[1], &[1.0]);
        let grads = SoftplusAdjoint
            .apply(&[gout], &[x])
            .expect("softplus adjoint applies");
        // σ(0) = 0.5。
        assert_eq!(read_f32(&grads[0]), &[0.5]);
    });

    crate::rstest!(sigmoid_adjoint_chain_rule, [] {
        let x = view_f32(&[1], &[0.0]);
        let gout = view_f32(&[1], &[1.0]);
        let grads = SigmoidAdjoint
            .apply(&[gout], &[x])
            .expect("sigmoid adjoint applies");
        // σ(0)(1−σ(0)) = 0.25。
        assert_eq!(read_f32(&grads[0]), &[0.25]);
    });

    crate::rstest!(heavy_tail_adjoint_chain_rule, [] {
        let x = view_f32(&[2], &[1.0, -1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = HeavyTailAdjoint
            .apply(&[gout], &[x])
            .expect("heavy tail adjoint applies");
        // x≥0 → 1；x<0 → 1/(1−x)² = 1/4。
        assert_eq!(read_f32(&grads[0]), &[1.0, 0.25]);
    });

    crate::rstest!(sub_adjoint_chain_rule, [] {
        let a = view_f32(&[2], &[2.0, 3.0]);
        let b = view_f32(&[2], &[1.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = SubAdjoint
            .apply(&[gout], &[a, b])
            .expect("sub adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[1.0, 1.0]);
        assert_eq!(read_f32(&grads[1]), &[-1.0, -1.0]);
    });

    crate::rstest!(maximum_adjoint_chain_rule, [] {
        let l = view_f32(&[2], &[3.0, 1.0]);
        let r = view_f32(&[2], &[1.0, 3.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = MaximumAdjoint
            .apply(&[gout], &[l, r])
            .expect("maximum adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[1.0, 0.0]);
        assert_eq!(read_f32(&grads[1]), &[0.0, 1.0]);
    });

    crate::rstest!(clamp_max_adjoint_chain_rule, [] {
        let l = view_f32(&[2], &[1.0, 3.0]);
        let cap = view_f32(&[2], &[3.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = ClampMaxAdjoint
            .apply(&[gout], &[l, cap])
            .expect("clamp max adjoint applies");
        // min(l, cap)：l<cap 路回 l，cap<l 路回 cap。
        assert_eq!(read_f32(&grads[0]), &[1.0, 0.0]);
        assert_eq!(read_f32(&grads[1]), &[0.0, 1.0]);
    });

    crate::rstest!(gate_adjoint_chain_rule, [] {
        let gate = view_f32(&[2], &[0.0, 1.0]);
        let up = view_f32(&[2], &[2.0, 3.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = GateAdjoint
            .apply(&[gout], &[gate, up])
            .expect("gate adjoint applies");
        // d_up = silu(gate)·gout：silu(0)=0，silu(1)≈0.7310586。
        let grad_up = read_f32(&grads[1]);
        assert!(grad_up[0].abs() < 1e-5);
        assert!((grad_up[1] - 0.731_058_6).abs() < 1e-5);
        // d_gate = silu'(gate)·up·gout：silu'(0)=0.5，silu'(1)≈0.9276707。
        let grad_gate = read_f32(&grads[0]);
        assert!((grad_gate[0] - 1.0).abs() < 1e-5);
        assert!((grad_gate[1] - 0.927_670_7 * 3.0).abs() < 1e-5);
    });

    crate::rstest!(trap_mix_adjoint_chain_rule, [] {
        let trap = view_f32(&[2], &[0.25, 0.5]);
        let cur = view_f32(&[2], &[4.0, 6.0]);
        let prev = view_f32(&[2], &[2.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = TrapMixAdjoint
            .apply(&[gout], &[trap, cur, prev])
            .expect("trap mix adjoint applies");
        // d_cur = trap·gout；d_prev = (1−trap)·gout；d_trap = (cur−prev)·gout。
        assert_eq!(read_f32(&grads[1]), &[0.25, 0.5]);
        assert_eq!(read_f32(&grads[2]), &[0.75, 0.5]);
        assert_eq!(read_f32(&grads[0]), &[2.0, 5.0]);
    });

    crate::rstest!(gemv_adjoint_chain_rule, [] {
        let a = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let x = view_f32(&[2], &[5.0, 6.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = GemvAdjoint
            .apply(&[gout], &[a, x])
            .expect("gemv adjoint applies");
        // d_A[i,p] = gout[i]·x[p]：两行均为 x 的拷贝；d_x[p] = Σ_i A[i,p]·gout[i]。
        assert_eq!(read_f32(&grads[0]), &[5.0, 6.0, 5.0, 6.0]);
        assert_eq!(read_f32(&grads[1]), &[4.0, 6.0]);
    });

    crate::rstest!(gemv_kernel_exposes_adjoint, [] {
        let adjoint = RefGemv.adjoint().expect("gemv exposes adjoint");
        assert_eq!(adjoint.name(), "gemv");
    });

    crate::rstest!(split_adjoint_chain_rule, [] {
        // x [2,4]：行0 [1,2,3,4]，行1 [5,6,7,8]；沿轴 1 取列 [1,3)。
        let x = view_f32(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let bounds = view_i32(&[3], &[1, 1, 3]);
        // 段梯度 [2,2]：列 1/2 回填，列 0/3 区间外填零。
        let gout = view_f32(&[2, 2], &[0.1, 0.2, 0.3, 0.4]);
        let grads = SplitAdjoint
            .apply(&[gout], &[x, bounds])
            .expect("split adjoint applies");
        assert_eq!(grads[0].shape().dims(), &[2, 4]);
        assert_eq!(
            read_f32(&grads[0]),
            &[0.0, 0.1, 0.2, 0.0, 0.0, 0.3, 0.4, 0.0]
        );
    });

    crate::rstest!(split_kernel_exposes_adjoint, [] {
        let adjoint = RefSplit.adjoint().expect("split exposes adjoint");
        assert_eq!(adjoint.name(), "split");
    });

    crate::rstest!(mimo_rank_proj_expand_adjoint_chain_rule, [] {
        // 展开态 `x[1,1,1]=2`, `w[1,2,1]=[3,4]`, `gout[1,2,1]=[1,1]`。
        // grad_x = Σ_r gout·w = 1·3 + 1·4 = 7；grad_w = gout·l·x = [2, 2]。
        let x = view_f32(&[1, 1, 1], &[2.0]);
        let w = view_f32(&[1, 2, 1], &[3.0, 4.0]);
        let gout = view_f32(&[1, 2, 1, 1], &[1.0, 1.0]);
        let grads = MimoRankProjAdjoint
            .apply(&[gout], &[x, w])
            .expect("mimo_rank_proj expand adjoint applies");
        assert_eq!(grads[0].shape().dims(), &[1, 1, 1]);
        assert_eq!(read_f32(&grads[0]), &[7.0]);
        assert_eq!(grads[1].shape().dims(), &[1, 2, 1]);
        assert_eq!(read_f32(&grads[1]), &[2.0, 2.0]);
    });

    crate::rstest!(mimo_rank_proj_compress_adjoint_chain_rule, [] {
        // 压缩态 `x[1,2,1,1]=[2,3]`, `w[1,2,1]=[4,5]`, `gout[1,1,1]=[1]`。
        // grad_x 逐元素 = gout·w = [4, 5]；grad_w = gout·x = [2, 3]。
        let x = view_f32(&[1, 2, 1, 1], &[2.0, 3.0]);
        let w = view_f32(&[1, 2, 1], &[4.0, 5.0]);
        let gout = view_f32(&[1, 1, 1], &[1.0]);
        let grads = MimoRankProjAdjoint
            .apply(&[gout], &[x, w])
            .expect("mimo_rank_proj compress adjoint applies");
        assert_eq!(grads[0].shape().dims(), &[1, 2, 1, 1]);
        assert_eq!(read_f32(&grads[0]), &[4.0, 5.0]);
        assert_eq!(grads[1].shape().dims(), &[1, 2, 1]);
        assert_eq!(read_f32(&grads[1]), &[2.0, 3.0]);
    });

    crate::rstest!(mimo_rank_proj_kernel_exposes_adjoint, [] {
        let adjoint = RefMimoRankProj
            .adjoint()
            .expect("mimo_rank_proj exposes adjoint");
        assert_eq!(adjoint.name(), "mimo_rank_proj");
    });

    crate::rstest!(scale_kernel_reuses_mul_adjoint, [] {
        let kernel = RefScale;
        let adjoint = kernel.adjoint().expect("scale reuses mul adjoint");
        assert_eq!(adjoint.name(), "mul");
    });

    crate::rstest!(graph_backward_mul_accumulates_leaves, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let mut params = ParameterSet::new(vec![
            Parameter::trainable("x", x.clone()),
            Parameter::trainable("y", y.clone()),
        ]);
        let mut graph = GradGraph::default();
        let nx = graph.record_leaf("x".into());
        let ny = graph.record_leaf("y".into());
        let node = graph.record(
            Box::new(MulAdjoint),
            vec![
                GradEdge { node: nx, slot: 0 },
                GradEdge { node: ny, slot: 0 },
            ],
            vec![x, y],
        );
        graph.set_root(GradEdge { node, slot: 0 });

        let ctx = crate::test::fixture_cpu_ctx();
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let grad = view_f32(&[2], &[1.0, 1.0]);
        graph
            .backward(&[grad], &mut params, &ctx, &registry)
            .expect("backward propagates");

        let gx = read_f32(params.get("x").expect("x").grad().expect("grad"));
        let gy = read_f32(params.get("y").expect("y").grad().expect("grad"));
        assert_eq!(gx, &[3.0, 4.0]);
        assert_eq!(gy, &[1.0, 2.0]);
    });

    crate::rstest!(graph_backward_second_pass_accumulates_via_add, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let mut params = ParameterSet::new(vec![
            Parameter::trainable("x", x.clone()),
            Parameter::trainable("y", y.clone()),
        ]);
        let mut graph = GradGraph::default();
        let nx = graph.record_leaf("x".into());
        let ny = graph.record_leaf("y".into());
        let node = graph.record(
            Box::new(MulAdjoint),
            vec![
                GradEdge { node: nx, slot: 0 },
                GradEdge { node: ny, slot: 0 },
            ],
            vec![x, y],
        );
        graph.set_root(GradEdge { node, slot: 0 });

        let ctx = crate::test::fixture_cpu_ctx();
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let grad = view_f32(&[2], &[1.0, 1.0]);
        graph
            .backward(std::slice::from_ref(&grad), &mut params, &ctx, &registry)
            .expect("first backward");
        // 第二次反传经 Add 内核叠加到已有梯度上，不应覆盖首份。
        graph
            .backward(&[grad], &mut params, &ctx, &registry)
            .expect("second backward");

        let gx = read_f32(params.get("x").expect("x").grad().expect("grad"));
        let gy = read_f32(params.get("y").expect("y").grad().expect("grad"));
        assert_eq!(gx, &[6.0, 8.0]);
        assert_eq!(gy, &[2.0, 4.0]);
    });

    crate::rstest!(matmul_adjoint_chain_rule, [] {
        let a = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = view_f32(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let gout = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let grads = MatmulAdjoint
            .apply(&[gout], &[a, b])
            .expect("matmul adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[5.0, 7.0, 6.0, 8.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 3.0, 2.0, 4.0]);
    });

    crate::rstest!(add_adjoint_reduces_broadcast_dim, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = AddAdjoint
            .apply(&[gout], &[x, y])
            .expect("add adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[2.0, 2.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 1.0, 1.0, 1.0]);
    });

    crate::rstest!(mul_adjoint_reduces_broadcast_dim, [] {
        let x = view_f32(&[2], &[2.0, 3.0]);
        let y = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = MulAdjoint
            .apply(&[gout], &[x, y])
            .expect("mul adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[2.0, 2.0]);
        assert_eq!(read_f32(&grads[1]), &[2.0, 3.0, 2.0, 3.0]);
    });

    crate::rstest!(softmax_adjoint_residual_form, [] {
        let y = view_f32(&[2], &[0.25, 0.75]);
        let gout = view_f32(&[2], &[1.0, 0.0]);
        let grads = SoftmaxAdjoint
            .apply(&[gout], &[y])
            .expect("softmax adjoint applies");
        let grad = read_f32(&grads[0]);
        assert!((grad[0] - 0.1875).abs() < 1e-6);
        assert!((grad[1] + 0.1875).abs() < 1e-6);
    });

    crate::rstest!(attention_adjoint_backpropagates_q_k_v, [] {
        // 同前向几何：L=2, Dh=2 单头；gout 仅 t=1 第 0 维为 1。
        let q = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let k = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let v = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let gout = view_f32(&[2, 2], &[0.0, 0.0, 1.0, 0.0]);
        let grads = AttentionAdjoint
            .apply(&[gout], &[q, k, v])
            .expect("attention adjoint applies");
        assert_eq!(grads.len(), 3);
        let dv = read_f32(&grads[2]);
        // dv[i,0] = a[1,i]·gout1[0]：a0≈0.33024, a1≈0.66976。
        assert!((dv[0] - 0.33024).abs() < 1e-3);
        assert!((dv[2] - 0.66976).abs() < 1e-3);
        for slot in &grads {
            let g = read_f32(slot);
            assert_eq!(g.len(), 4);
            assert!(g.iter().all(|x| x.is_finite()));
        }
    });

    crate::rstest!(route_topk_adjoint_masks_unselected_grad, [] {
        // N=2, E=3, k=2；行0 gout 全 1，行1 gout 全 0。
        let logits = view_f32(&[2, 3], &[1.0, 2.0, 0.5, 0.0, -1.0, 3.0]);
        let k = view_i32(&[1], &[2]);
        let gout = view_f32(&[2, 3], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        let grads = RouteTopKAdjoint
            .apply(&[gout], &[logits, k])
            .expect("route_topk adjoint applies");
        assert_eq!(grads.len(), 1);
        let d = read_f32(&grads[0]);
        assert_eq!(d.len(), 6);
        // 未选专家梯度置零。
        assert_eq!(d[2], 0.0);
        assert_eq!(d[4], 0.0);
        // 选中位 softmax 残差：w0≈0.2312, w1≈0.6285, 掩码行和≈0.8598，残差=w·w2。
        assert!((d[0] - 0.0324).abs() < 2e-2);
        assert!((d[1] - 0.0881).abs() < 2e-2);
        assert!(d.iter().all(|x| x.is_finite()));
    });

    crate::rstest!(rms_norm_adjoint_weight_grad, [] {
        let x = view_f32(&[2], &[3.0, 4.0]);
        let w = view_f32(&[2], &[1.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = RmsNormAdjoint
            .apply(&[gout], &[x, w])
            .expect("rms_norm adjoint applies");
        let grad_w = read_f32(&grads[1]);
        assert!((grad_w[0] - 0.8485281).abs() < 1e-5);
        assert!((grad_w[1] - 1.1313708).abs() < 1e-5);
    });

    crate::rstest!(layer_norm_adjoint_weight_grad, [] {
        let x = view_f32(&[3], &[3.0, 4.0, 5.0]);
        let w = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let gout = view_f32(&[3], &[1.0, 0.0, 0.0]);
        let grads = LayerNormAdjoint
            .apply(&[gout], &[x, w])
            .expect("layer_norm adjoint applies");
        let grad_w = read_f32(&grads[1]);
        assert!((grad_w[0] + 1.2247449).abs() < 1e-5);
        assert!(grad_w[1].abs() < 1e-6);
        assert!(grad_w[2].abs() < 1e-6);
    });

    crate::rstest!(embedding_adjoint_accumulates_rows, [] {
        let weight = view_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ids = view_i32(&[2], &[0, 2]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = EmbeddingAdjoint
            .apply(&[gout], &[ids, weight])
            .expect("embedding adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[0.0, 0.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    });

    crate::rstest!(archive_ref_entries_resolve_to_factory, [] {
        // 档案 ↔ 参考工厂闭包：native 条目名必须被工厂认出，族名必须命中已知固定变体；
        // 拼写漂移 / 缺工厂在此硬失败，不靠 Custom 臂或工厂返回 None 静默跳过。
        let archive = crate::device::registry::shipped_kernel_archive();
        for entry in &archive.kernels {
            if entry.backend != "native" {
                continue;
            }
            assert!(
                !matches!(entry.kind, OpKind::Custom(_)),
                "archive entry `{}` resolves to unknown custom kind",
                entry.name
            );
            let kernel = reference_factory(
                &entry.name,
                DeviceId::cpu(),
                DType::F32,
                MemoryLayout::RowMajor,
            );
            assert!(
                kernel.is_some(),
                "reference factory has no kernel for archive entry `{}`",
                entry.name
            );
        }
    });
}
