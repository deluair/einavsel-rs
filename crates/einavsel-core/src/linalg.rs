//! Dense and sparse numerical linear algebra in pure base Rust (`f64`).
//!
//! Provides a contiguous row-major [`Matrix`] container and compressed sparse row [`CsrMatrix`]
//! container along with Householder QR (including column-equilibrated least squares),
//! LU with partial pivoting, Cholesky ($LL^\top$), least-squares solvers, matrix inversion,
//! symmetric tridiagonal QL eigendecomposition (used by Golub-Welsch Gauss-Hermite
//! quadrature in [`crate::stats`]), and scale-invariant dense symmetric Jacobi eigendecomposition.

use crate::error::{EinavselError, Result};

/// Dense row-major `f64` matrix with checked dimensions and zero-panic indexing helpers.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

/// Thin Householder QR factorization of an $m \times n$ matrix ($m \ge n$): $A = Q R$.
#[derive(Debug, Clone)]
pub struct QrFactorization {
    /// Orthonormal factor $Q \in \mathbb{R}^{m \times n}$ ($Q^\top Q = I_n$).
    pub q: Matrix,
    /// Upper-triangular factor $R \in \mathbb{R}^{n \times n}$.
    pub r: Matrix,
    /// Numerical rank detected under machine-precision tolerance.
    pub rank: usize,
}

/// LU factorization with partial pivoting of an $n \times n$ matrix: $P A = L U$.
#[derive(Debug, Clone)]
pub struct LuFactorization {
    /// Combined unit-lower $L$ and upper $U$ storage ($n \times n$).
    pub lu: Matrix,
    /// Row permutation vector of length $n$.
    pub pivot: Vec<usize>,
    /// Parity sign (`+1.0` or `-1.0`) for determinant computation.
    pub sign: f64,
}

/// Lower-triangular Cholesky factorization of a symmetric positive-definite matrix: $A = L L^\top$.
#[derive(Debug, Clone)]
pub struct CholeskyFactorization {
    /// Lower-triangular factor $L \in \mathbb{R}^{n \times n}$.
    pub lower: Matrix,
}

/// Fast 4x-unrolled inner product of two equal-length slices (auto-vectorizable on AVX2 and NEON).
#[inline]
pub(crate) fn dot_unrolled4_raw(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let n4 = n & !3;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Threshold dimension above which dense Level-3 matrix multiplication, Cholesky, and
/// Compact-WY Householder QR switch from unblocked Level-1/2 loops to L1/L2 cache-blocked kernels.
const DENSE_BLOCK_THRESHOLD: usize = 64;

/// Cache tile dimension (`32 x 32` `f64` = `8 KiB`, so three active tiles fit inside a `32 KiB` L1d cache).
const TILE_SIZE: usize = 32;

/// Row-panel height for compensated `A^T x` and `A^T B` reductions (eliminates 63/64 inner branches
/// while bounding blockwise rounding drift by `O(eps)` before outer Neumaier compensation).
const COMP_PANEL_ROWS: usize = 64;

/// Fast 4x-unrolled `dst[i] += alpha * src[i]` slice update (auto-vectorizable on AVX2 and NEON).
#[inline]
pub(crate) fn axpy_unrolled4_raw(dst: &mut [f64], alpha: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let n4 = n & !3;
    let mut i = 0usize;
    while i < n4 {
        dst[i] += alpha * src[i];
        dst[i + 1] += alpha * src[i + 1];
        dst[i + 2] += alpha * src[i + 2];
        dst[i + 3] += alpha * src[i + 3];
        i += 4;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

/// Register-blocked 4x4 GEMM micro-kernel over a packed `k_len x j_len` B-tile.
/// Holds all 16 output accumulators (`4 rows x 4 cols`) in CPU registers across the entire
/// `k = 0..k_len` loop, eliminating 31/32 L1d read-modify-write cycles on `C` while preserving
/// exact left-to-right IEEE-754 accumulation order.
#[inline]
#[allow(clippy::too_many_arguments)]
fn gemm_micro_4x4(
    k_len: usize,
    a0: &[f64],
    a1: &[f64],
    a2: &[f64],
    a3: &[f64],
    b_pack: &[f64],
    b_stride: usize,
    j_off: usize,
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
    c3: &mut [f64],
    negate: bool,
) {
    let mut s00 = 0.0_f64;
    let mut s01 = 0.0_f64;
    let mut s02 = 0.0_f64;
    let mut s03 = 0.0_f64;
    let mut s10 = 0.0_f64;
    let mut s11 = 0.0_f64;
    let mut s12 = 0.0_f64;
    let mut s13 = 0.0_f64;
    let mut s20 = 0.0_f64;
    let mut s21 = 0.0_f64;
    let mut s22 = 0.0_f64;
    let mut s23 = 0.0_f64;
    let mut s30 = 0.0_f64;
    let mut s31 = 0.0_f64;
    let mut s32 = 0.0_f64;
    let mut s33 = 0.0_f64;

    for k in 0..k_len {
        let bk = &b_pack[k * b_stride + j_off..k * b_stride + j_off + 4];
        let b0 = bk[0];
        let b1 = bk[1];
        let b2 = bk[2];
        let b3 = bk[3];

        let r0 = a0[k];
        s00 += r0 * b0;
        s01 += r0 * b1;
        s02 += r0 * b2;
        s03 += r0 * b3;

        let r1 = a1[k];
        s10 += r1 * b0;
        s11 += r1 * b1;
        s12 += r1 * b2;
        s13 += r1 * b3;

        let r2 = a2[k];
        s20 += r2 * b0;
        s21 += r2 * b1;
        s22 += r2 * b2;
        s23 += r2 * b3;

        let r3 = a3[k];
        s30 += r3 * b0;
        s31 += r3 * b1;
        s32 += r3 * b2;
        s33 += r3 * b3;
    }

    if negate {
        c0[0] -= s00;
        c0[1] -= s01;
        c0[2] -= s02;
        c0[3] -= s03;
        c1[0] -= s10;
        c1[1] -= s11;
        c1[2] -= s12;
        c1[3] -= s13;
        c2[0] -= s20;
        c2[1] -= s21;
        c2[2] -= s22;
        c2[3] -= s23;
        c3[0] -= s30;
        c3[1] -= s31;
        c3[2] -= s32;
        c3[3] -= s33;
    } else {
        c0[0] += s00;
        c0[1] += s01;
        c0[2] += s02;
        c0[3] += s03;
        c1[0] += s10;
        c1[1] += s11;
        c1[2] += s12;
        c1[3] += s13;
        c2[0] += s20;
        c2[1] += s21;
        c2[2] += s22;
        c2[3] += s23;
        c3[0] += s30;
        c3[1] += s31;
        c3[2] += s32;
        c3[3] += s33;
    }
}

#[inline]
fn neumaier_acc(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Fast 4x-unrolled sum of squares $\sum_i x_i^2$.
#[inline]
pub(crate) fn sum_sq_unrolled4_raw(x: &[f64]) -> f64 {
    let n = x.len();
    let n4 = n & !3;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i < n4 {
        s0 += x[i] * x[i];
        s1 += x[i + 1] * x[i + 1];
        s2 += x[i + 2] * x[i + 2];
        s3 += x[i + 3] * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += x[i] * x[i];
        i += 1;
    }
    sum
}

/// Compute inner product of two equal-length slices using 4x-unrolled pairwise accumulators.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(EinavselError::dim_mismatch(
            format!("vector length {}", a.len()),
            format!("vector length {}", b.len()),
        ));
    }
    Ok(dot_unrolled4_raw(a, b))
}

impl Matrix {
    /// Create a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| EinavselError::invalid_param("dimensions", "matrix size overflow"))?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Create an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        Ok(m)
    }

    /// Construct a matrix from a flat row-major vector, verifying length and finiteness.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| EinavselError::invalid_param("dimensions", "matrix size overflow"))?;
        if data.len() != expected {
            return Err(EinavselError::dim_mismatch(
                format!("{rows}x{cols} ({expected} elements)"),
                format!("{} elements", data.len()),
            ));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite("Matrix::from_vec"));
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows $m$.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns $n$.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Flat row-major backing slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable flat row-major backing slice.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element lookup at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(EinavselError::dim_mismatch(
                format!("index < ({}, {})", self.rows, self.cols),
                format!("({row}, {col})"),
            ));
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Checked element write at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, val: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(EinavselError::dim_mismatch(
                format!("index < ({}, {})", self.rows, self.cols),
                format!("({row}, {col})"),
            ));
        }
        if !val.is_finite() {
            return Err(EinavselError::non_finite("Matrix::set"));
        }
        self.data[row * self.cols + col] = val;
        Ok(())
    }

    /// Return the transpose $A^\top \in \mathbb{R}^{n \times m}$ using `32x32` L1d cache tiles.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        let rows = self.rows;
        let cols = self.cols;
        if rows <= TILE_SIZE && cols <= TILE_SIZE {
            for r in 0..rows {
                let src_row = &self.data[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    out.data[c * rows + r] = src_row[c];
                }
            }
            return Ok(out);
        }
        for r0 in (0..rows).step_by(TILE_SIZE) {
            let r_end = (r0 + TILE_SIZE).min(rows);
            for c0 in (0..cols).step_by(TILE_SIZE) {
                let c_end = (c0 + TILE_SIZE).min(cols);
                for r in r0..r_end {
                    let src_row = &self.data[r * cols..r * cols + c_end];
                    for c in c0..c_end {
                        out.data[c * rows + r] = src_row[c];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Matrix-vector product $y = A x$ written into preallocated `y` (zero allocations).
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(EinavselError::dim_mismatch(
                format!("vector length {}", self.cols),
                format!("vector length {}", x.len()),
            ));
        }
        if y.len() != self.rows {
            return Err(EinavselError::dim_mismatch(
                format!("output length {}", self.rows),
                format!("output length {}", y.len()),
            ));
        }
        for (r, yr) in y.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            *yr = dot_unrolled4_raw(row, x);
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0; self.rows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Transposed matrix-vector product $y = A^\top x$ written into preallocated `y` and `comp`.
    ///
    /// Uses 64-row SIMD-vectorizable AXPY panels folded with outer Neumaier compensation to avoid
    /// inner-loop branch mispredictions while preventing $O(m \epsilon_{\text{mach}})$ drift.
    pub fn transpose_matvec_into(&self, x: &[f64], y: &mut [f64], comp: &mut [f64]) -> Result<()> {
        if x.len() != self.rows {
            return Err(EinavselError::dim_mismatch(
                format!("vector length {}", self.rows),
                format!("vector length {}", x.len()),
            ));
        }
        if y.len() != self.cols || comp.len() != self.cols {
            return Err(EinavselError::dim_mismatch(
                format!("output/comp length {}", self.cols),
                format!("y={}, comp={}", y.len(), comp.len()),
            ));
        }
        let m = self.rows;
        let n = self.cols;
        y.fill(0.0);
        comp.fill(0.0);
        if m == 0 || n == 0 {
            return Ok(());
        }

        if m <= COMP_PANEL_ROWS {
            for (r, &xr) in x.iter().enumerate() {
                if xr == 0.0 {
                    continue;
                }
                let row = &self.data[r * n..(r + 1) * n];
                for c in 0..n {
                    neumaier_acc(&mut y[c], &mut comp[c], row[c] * xr);
                }
            }
        } else {
            // Process column tiles of size <= TILE_SIZE using stack-allocated L1d panel accumulators
            // (zero heap allocations even when cols > 64).
            for c0 in (0..n).step_by(TILE_SIZE) {
                let c_end = (c0 + TILE_SIZE).min(n);
                let c_len = c_end - c0;
                let mut panel = [0.0_f64; TILE_SIZE];
                for r0 in (0..m).step_by(COMP_PANEL_ROWS) {
                    let r_end = (r0 + COMP_PANEL_ROWS).min(m);
                    panel[..c_len].fill(0.0);
                    for (r, &xr) in x[r0..r_end].iter().enumerate() {
                        if xr == 0.0 {
                            continue;
                        }
                        let row_idx = r0 + r;
                        let row = &self.data[row_idx * n + c0..row_idx * n + c_end];
                        axpy_unrolled4_raw(&mut panel[..c_len], xr, row);
                    }
                    for cc in 0..c_len {
                        neumaier_acc(&mut y[c0 + cc], &mut comp[c0 + cc], panel[cc]);
                    }
                }
            }
        }

        for c in 0..n {
            y[c] += comp[c];
        }
        Ok(())
    }

    /// Transposed matrix-vector product $y = A^\top x$.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0; self.cols];
        let mut comp = vec![0.0; self.cols];
        self.transpose_matvec_into(x, &mut y, &mut comp)?;
        Ok(y)
    }

    /// Matrix-matrix product $C = A B$.
    ///
    /// Automatically dispatches to an L1/L2 cache-tiled (`32x32` tiles) and `4x4` register-blocked
    /// GEMM kernel whenever matrix dimensions exceed `64x64`, preserving exact `k = 0..cols`
    /// IEEE-754 accumulation order.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(EinavselError::dim_mismatch(
                format!("rhs rows == {}", self.cols),
                format!("rhs rows == {}", rhs.rows),
            ));
        }
        let m = self.rows;
        let p = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n)?;
        if m == 0 || p == 0 || n == 0 {
            return Ok(out);
        }

        let use_tiled = (m > DENSE_BLOCK_THRESHOLD && p > DENSE_BLOCK_THRESHOLD)
            || (p > DENSE_BLOCK_THRESHOLD && n > DENSE_BLOCK_THRESHOLD)
            || (m > DENSE_BLOCK_THRESHOLD && n > DENSE_BLOCK_THRESHOLD && p >= 16);

        if !use_tiled {
            for i in 0..m {
                let out_row = &mut out.data[i * n..(i + 1) * n];
                for k in 0..p {
                    let aik = self.data[i * p + k];
                    if aik == 0.0 {
                        continue;
                    }
                    let rhs_row = &rhs.data[k * n..(k + 1) * n];
                    axpy_unrolled4_raw(out_row, aik, rhs_row);
                }
            }
            return Ok(out);
        }

        // Cache-blocked 3-level tiled GEMM (j0 -> k0 -> i0) with L1d-packed B-tile (8 KiB)
        // and 4x4 register-accumulating micro-kernel keeping C hot in registers across k0..k_end.
        let mut b_pack = [0.0_f64; TILE_SIZE * TILE_SIZE];
        for j0 in (0..n).step_by(TILE_SIZE) {
            let j_end = (j0 + TILE_SIZE).min(n);
            let j_len = j_end - j0;
            let j_quads = j_len / 4;

            for k0 in (0..p).step_by(TILE_SIZE) {
                let k_end = (k0 + TILE_SIZE).min(p);
                let k_len = k_end - k0;

                // Pack B[k0..k_end, j0..j_end] contiguously in L1d.
                for kk in 0..k_len {
                    let src = &rhs.data[(k0 + kk) * n + j0..(k0 + kk) * n + j_end];
                    b_pack[kk * j_len..(kk + 1) * j_len].copy_from_slice(src);
                }

                for i0 in (0..m).step_by(TILE_SIZE) {
                    let i_end = (i0 + TILE_SIZE).min(m);
                    let i_count = i_end - i0;
                    let i_quads = i_count / 4;

                    for q in 0..i_quads {
                        let r_base = i0 + q * 4;
                        let a0 = &self.data[r_base * p + k0..r_base * p + k_end];
                        let a1 = &self.data[(r_base + 1) * p + k0..(r_base + 1) * p + k_end];
                        let a2 = &self.data[(r_base + 2) * p + k0..(r_base + 2) * p + k_end];
                        let a3 = &self.data[(r_base + 3) * p + k0..(r_base + 3) * p + k_end];

                        let (_, rest0) = out.data.split_at_mut(r_base * n);
                        let (row0, rest1) = rest0.split_at_mut(n);
                        let (row1, rest2) = rest1.split_at_mut(n);
                        let (row2, rest3) = rest2.split_at_mut(n);
                        let row3 = &mut rest3[..n];

                        let c0 = &mut row0[j0..j_end];
                        let c1 = &mut row1[j0..j_end];
                        let c2 = &mut row2[j0..j_end];
                        let c3 = &mut row3[j0..j_end];

                        for jq in 0..j_quads {
                            let jo = jq * 4;
                            gemm_micro_4x4(
                                k_len,
                                a0,
                                a1,
                                a2,
                                a3,
                                &b_pack,
                                j_len,
                                jo,
                                &mut c0[jo..jo + 4],
                                &mut c1[jo..jo + 4],
                                &mut c2[jo..jo + 4],
                                &mut c3[jo..jo + 4],
                                false,
                            );
                        }
                        if j_quads * 4 < j_len {
                            let rem_start = j_quads * 4;
                            for kk in 0..k_len {
                                let b_rem = &b_pack[kk * j_len + rem_start..(kk + 1) * j_len];
                                axpy_unrolled4_raw(&mut c0[rem_start..], a0[kk], b_rem);
                                axpy_unrolled4_raw(&mut c1[rem_start..], a1[kk], b_rem);
                                axpy_unrolled4_raw(&mut c2[rem_start..], a2[kk], b_rem);
                                axpy_unrolled4_raw(&mut c3[rem_start..], a3[kk], b_rem);
                            }
                        }
                    }

                    for i in (i0 + i_quads * 4)..i_end {
                        let c_slice = &mut out.data[i * n + j0..i * n + j_end];
                        let a_row = &self.data[i * p + k0..i * p + k_end];
                        for kk in 0..k_len {
                            let aik = a_row[kk];
                            if aik != 0.0 {
                                axpy_unrolled4_raw(
                                    c_slice,
                                    aik,
                                    &b_pack[kk * j_len..(kk + 1) * j_len],
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    /// Compute $A^\top B$ without explicitly allocating $A^\top$ using `32x32` cache-tiled and
    /// 64-row panel-blocked Neumaier compensated accumulation (zero auxiliary heap allocations).
    pub fn transpose_matmul(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows {
            return Err(EinavselError::dim_mismatch(
                format!("rhs rows == {}", self.rows),
                format!("rhs rows == {}", rhs.rows),
            ));
        }
        let m = self.rows;
        let p = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(p, n)?;
        if m == 0 || p == 0 || n == 0 {
            return Ok(out);
        }

        for i0 in (0..p).step_by(TILE_SIZE) {
            let i_end = (i0 + TILE_SIZE).min(p);
            let i_len = i_end - i0;
            for j0 in (0..n).step_by(TILE_SIZE) {
                let j_end = (j0 + TILE_SIZE).min(n);
                let j_len = j_end - j0;

                let mut tile_sum = [0.0_f64; TILE_SIZE * TILE_SIZE];
                let mut tile_comp = [0.0_f64; TILE_SIZE * TILE_SIZE];
                let mut panel_acc = [0.0_f64; TILE_SIZE * TILE_SIZE];
                let tile_elems = i_len * j_len;

                for r0 in (0..m).step_by(COMP_PANEL_ROWS) {
                    let r_end = (r0 + COMP_PANEL_ROWS).min(m);
                    panel_acc[..tile_elems].fill(0.0);
                    for r in r0..r_end {
                        let a_sub = &self.data[r * p + i0..r * p + i_end];
                        let b_sub = &rhs.data[r * n + j0..r * n + j_end];
                        for (ii, &ari) in a_sub.iter().enumerate() {
                            if ari != 0.0 {
                                axpy_unrolled4_raw(
                                    &mut panel_acc[ii * j_len..(ii + 1) * j_len],
                                    ari,
                                    b_sub,
                                );
                            }
                        }
                    }
                    for idx in 0..tile_elems {
                        neumaier_acc(&mut tile_sum[idx], &mut tile_comp[idx], panel_acc[idx]);
                    }
                }

                for ii in 0..i_len {
                    let dst_row = &mut out.data[(i0 + ii) * n + j0..(i0 + ii) * n + j_end];
                    let src_base = ii * j_len;
                    for jj in 0..j_len {
                        dst_row[jj] = tile_sum[src_base + jj] + tile_comp[src_base + jj];
                    }
                }
            }
        }

        Ok(out)
    }

    /// Compute thin Householder QR factorization $A = Q R$ ($m \ge n$).
    ///
    /// Uses scaled Parlett-style Householder reflectors stored in a single flat contiguous
    /// buffer (`house_data`) with Neumaier compensated projections for $n \le 64$, and
    /// automatically switches to a cache-blocked Level-3 Compact-WY ($I - Y T Y^\top$,
    /// Schreiber & Van Loan 1989) panel factorization whenever $n > 64$.
    pub fn qr(&self) -> Result<QrFactorization> {
        let m = self.rows;
        let n = self.cols;
        if m < n || n == 0 {
            return Err(EinavselError::dim_mismatch(
                "rows >= cols > 0 for thin QR",
                format!("{m}x{n}"),
            ));
        }
        if n > DENSE_BLOCK_THRESHOLD {
            return self.qr_blocked_wy();
        }

        let mut work = self.data.clone();
        // Flat contiguous storage: reflector k occupies house_data[k * m .. k * m + (m - k)].
        let mut house_data = vec![0.0_f64; n * m];
        let mut betas = vec![0.0_f64; n];
        let mut proj_buf = vec![0.0_f64; n];
        let mut comp_buf = vec![0.0_f64; n];

        for k in 0..n {
            let sub_len = m - k;
            let mut max_abs = 0.0_f64;
            for i in 0..sub_len {
                let val = work[(k + i) * n + k].abs();
                if val > max_abs {
                    max_abs = val;
                }
            }

            if max_abs == 0.0 {
                betas[k] = 0.0;
                continue;
            }

            let v = &mut house_data[k * m..k * m + sub_len];
            let inv_max = 1.0 / max_abs;
            let x0 = work[k * n + k] * inv_max;
            v[0] = 1.0;
            let mut sigma = 0.0_f64;
            let mut sigma_comp = 0.0_f64;
            if sub_len <= COMP_PANEL_ROWS {
                for i in 1..sub_len {
                    let xi = work[(k + i) * n + k] * inv_max;
                    v[i] = xi;
                    neumaier_acc(&mut sigma, &mut sigma_comp, xi * xi);
                }
            } else {
                for i0 in (1..sub_len).step_by(COMP_PANEL_ROWS) {
                    let i_end = (i0 + COMP_PANEL_ROWS).min(sub_len);
                    let mut p0 = 0.0_f64;
                    let mut p1 = 0.0_f64;
                    let mut i = i0;
                    while i + 1 < i_end {
                        let xi0 = work[(k + i) * n + k] * inv_max;
                        let xi1 = work[(k + i + 1) * n + k] * inv_max;
                        v[i] = xi0;
                        v[i + 1] = xi1;
                        p0 += xi0 * xi0;
                        p1 += xi1 * xi1;
                        i += 2;
                    }
                    if i < i_end {
                        let xi = work[(k + i) * n + k] * inv_max;
                        v[i] = xi;
                        p0 += xi * xi;
                    }
                    neumaier_acc(&mut sigma, &mut sigma_comp, p0 + p1);
                }
            }
            sigma += sigma_comp;

            let (beta, diag_val) = if sigma == 0.0 && x0 >= 0.0 {
                v[0] = 1.0;
                (0.0, x0 * max_abs)
            } else if sigma == 0.0 && x0 < 0.0 {
                v[0] = 1.0;
                (2.0, -x0 * max_abs)
            } else {
                let mu = (x0 * x0 + sigma).sqrt();
                let v0 = if x0 <= 0.0 {
                    x0 - mu
                } else {
                    -sigma / (x0 + mu)
                };
                let v0_sq = v0 * v0;
                let beta_val = 2.0 * v0_sq / (sigma + v0_sq);
                let inv_v0 = 1.0 / v0;
                v[0] = 1.0;
                for vi in v.iter_mut().skip(1) {
                    *vi *= inv_v0;
                }
                (beta_val, mu * max_abs)
            };

            betas[k] = beta;

            if beta != 0.0 {
                work[k * n + k] = diag_val;
                for i in 1..sub_len {
                    work[(k + i) * n + k] = 0.0;
                }
                let trail = n - (k + 1);
                if trail > 0 {
                    let p_slice = &mut proj_buf[(k + 1)..n];
                    let c_slice = &mut comp_buf[(k + 1)..n];
                    p_slice.fill(0.0);
                    c_slice.fill(0.0);
                    if sub_len <= COMP_PANEL_ROWS {
                        for (i, &vi) in v.iter().enumerate() {
                            if vi != 0.0 {
                                let row = &work[(k + i) * n + (k + 1)..(k + i) * n + n];
                                for j in 0..trail {
                                    neumaier_acc(&mut p_slice[j], &mut c_slice[j], vi * row[j]);
                                }
                            }
                        }
                    } else {
                        let mut panel = [0.0_f64; DENSE_BLOCK_THRESHOLD];
                        for i0 in (0..sub_len).step_by(COMP_PANEL_ROWS) {
                            let i_end = (i0 + COMP_PANEL_ROWS).min(sub_len);
                            panel[..trail].fill(0.0);
                            for (off, &vi) in v[i0..i_end].iter().enumerate() {
                                if vi != 0.0 {
                                    let row_idx = k + i0 + off;
                                    let row = &work[row_idx * n + (k + 1)..row_idx * n + n];
                                    axpy_unrolled4_raw(&mut panel[..trail], vi, row);
                                }
                            }
                            for j in 0..trail {
                                neumaier_acc(&mut p_slice[j], &mut c_slice[j], panel[j]);
                            }
                        }
                    }
                    for j in 0..trail {
                        p_slice[j] = -beta * (p_slice[j] + c_slice[j]);
                    }
                    for (i, &vi) in v.iter().enumerate() {
                        if vi != 0.0 {
                            let row = &mut work[(k + i) * n + (k + 1)..(k + i) * n + n];
                            axpy_unrolled4_raw(row, vi, p_slice);
                        }
                    }
                }
            }
        }

        // Extract upper-triangular R (n x n) and compute ||R||_inf = max_i sum_j |R_{ij}|.
        let mut r = Self::zeros(n, n)?;
        let mut r_inf_norm = 0.0_f64;
        for i in 0..n {
            let mut row_abs_sum = 0.0_f64;
            for j in i..n {
                let val = work[i * n + j];
                if !val.is_finite() {
                    return Err(EinavselError::non_finite("Matrix::qr::R"));
                }
                r.data[i * n + j] = val;
                row_abs_sum += val.abs();
            }
            if row_abs_sum > r_inf_norm {
                r_inf_norm = row_abs_sum;
            }
        }

        let rank_tol = f64::EPSILON * (m.max(n) as f64) * r_inf_norm;
        let mut rank = 0usize;
        if r_inf_norm > 0.0 {
            for i in 0..n {
                if r.data[i * n + i].abs() > rank_tol {
                    rank += 1;
                }
            }
        }

        // Accumulate thin Q (m x n) backward from k = n-1 down to 0 with compensated projections.
        let mut q = Self::zeros(m, n)?;
        for i in 0..n {
            q.data[i * n + i] = 1.0;
        }
        for k in (0..n).rev() {
            let beta = betas[k];
            if beta == 0.0 {
                continue;
            }
            let sub_len = m - k;
            let q_cols = n - k;
            let v = &house_data[k * m..k * m + sub_len];
            let p_slice = &mut proj_buf[k..n];
            let c_slice = &mut comp_buf[k..n];
            p_slice.fill(0.0);
            c_slice.fill(0.0);
            if sub_len <= COMP_PANEL_ROWS {
                for (i, &vi) in v.iter().enumerate() {
                    if vi != 0.0 {
                        let row = &q.data[(k + i) * n + k..(k + i) * n + n];
                        for j in 0..q_cols {
                            neumaier_acc(&mut p_slice[j], &mut c_slice[j], vi * row[j]);
                        }
                    }
                }
            } else {
                let mut panel = [0.0_f64; DENSE_BLOCK_THRESHOLD];
                for i0 in (0..sub_len).step_by(COMP_PANEL_ROWS) {
                    let i_end = (i0 + COMP_PANEL_ROWS).min(sub_len);
                    panel[..q_cols].fill(0.0);
                    for (off, &vi) in v[i0..i_end].iter().enumerate() {
                        if vi != 0.0 {
                            let row_idx = k + i0 + off;
                            let row = &q.data[row_idx * n + k..row_idx * n + n];
                            axpy_unrolled4_raw(&mut panel[..q_cols], vi, row);
                        }
                    }
                    for j in 0..q_cols {
                        neumaier_acc(&mut p_slice[j], &mut c_slice[j], panel[j]);
                    }
                }
            }
            for j in 0..q_cols {
                p_slice[j] = -beta * (p_slice[j] + c_slice[j]);
            }
            for (i, &vi) in v.iter().enumerate() {
                if vi != 0.0 {
                    let row = &mut q.data[(k + i) * n + k..(k + i) * n + n];
                    axpy_unrolled4_raw(row, vi, p_slice);
                }
            }
        }

        Ok(QrFactorization { q, r, rank })
    }

    /// Compute LU factorization with implicit row-scaled partial pivoting for a square matrix.
    ///
    /// Row scaling normalizes pivot selection and singularity detection by each row's
    /// $\ell_\infty$ norm so well-conditioned multi-scale Hessians and Fisher information
    /// matrices are never falsely flagged as singular. Automatically switches to right-looking
    /// panel-blocked LU (`32x32` tiles with Level-3 TRSM + register-blocked GEMM updates)
    /// whenever $n > 64$.
    pub fn lu(&self) -> Result<LuFactorization> {
        let n = self.rows;
        if n != self.cols || n == 0 {
            return Err(EinavselError::dim_mismatch(
                "non-empty square matrix for LU",
                format!("{}x{}", self.rows, self.cols),
            ));
        }
        if n > DENSE_BLOCK_THRESHOLD {
            return self.lu_blocked();
        }

        let mut lu = self.clone();
        let mut pivot: Vec<usize> = (0..n).collect();
        let mut sign = 1.0_f64;

        let mut row_scale = vec![0.0_f64; n];
        for i in 0..n {
            let mut rmax = 0.0_f64;
            for j in 0..n {
                let v = lu.data[i * n + j];
                if !v.is_finite() {
                    return Err(EinavselError::non_finite("Matrix::lu"));
                }
                let av = v.abs();
                if av > rmax {
                    rmax = av;
                }
            }
            if rmax == 0.0 {
                return Err(EinavselError::singular(
                    "Matrix::lu",
                    format!("all-zero row at index {i}"),
                ));
            }
            row_scale[i] = rmax;
        }
        let rel_tol = f64::EPSILON * (n as f64);

        for k in 0..n {
            // Find pivot row maximizing |lu[i, k]| / row_scale[i].
            let mut piv_row = k;
            let mut piv_scaled = lu.data[k * n + k].abs() / row_scale[k];
            for i in (k + 1)..n {
                let candidate = lu.data[i * n + k].abs() / row_scale[i];
                if candidate > piv_scaled {
                    piv_scaled = candidate;
                    piv_row = i;
                }
            }

            if piv_scaled <= rel_tol || !piv_scaled.is_finite() {
                return Err(EinavselError::singular(
                    "Matrix::lu",
                    format!("zero or near-zero scaled pivot {piv_scaled:.3e} at column {k}"),
                ));
            }

            if piv_row != k {
                pivot.swap(k, piv_row);
                row_scale.swap(k, piv_row);
                sign = -sign;
                for j in 0..n {
                    lu.data.swap(k * n + j, piv_row * n + j);
                }
            }

            let diag = lu.data[k * n + k];
            let (top, bot) = lu.data.split_at_mut((k + 1) * n);
            let piv_tail = &top[k * n + (k + 1)..k * n + n];
            for row_offset in 0..(n - k - 1) {
                let row_slice = &mut bot[row_offset * n..(row_offset + 1) * n];
                let mult = row_slice[k] / diag;
                row_slice[k] = mult;
                axpy_unrolled4_raw(&mut row_slice[(k + 1)..n], -mult, piv_tail);
            }
        }

        Ok(LuFactorization { lu, pivot, sign })
    }

    /// Compute Cholesky factorization $A = L L^\top$ for a symmetric positive-definite matrix.
    ///
    /// Automatically dispatches to a right-looking panel-blocked Cholesky ($32 \times 32$ tiles
    /// with Level-3 `TRSM` + `SYRK` updates) whenever $n > 64$.
    pub fn cholesky(&self) -> Result<CholeskyFactorization> {
        let n = self.rows;
        if n != self.cols || n == 0 {
            return Err(EinavselError::dim_mismatch(
                "non-empty square SPD matrix for Cholesky",
                format!("{}x{}", self.rows, self.cols),
            ));
        }
        if n > DENSE_BLOCK_THRESHOLD {
            return self.cholesky_blocked();
        }

        let mut lower = Self::zeros(n, n)?;
        for i in 0..n {
            for j in 0..=i {
                let a_ij = if i == j {
                    self.data[i * n + i]
                } else {
                    let upper = self.data[j * n + i];
                    let low = self.data[i * n + j];
                    if (upper - low).abs() > 1e-8 * (1.0 + upper.abs() + low.abs()) {
                        return Err(EinavselError::invalid_param(
                            "Matrix::cholesky",
                            format!("matrix is not symmetric at ({i}, {j}): {low} vs {upper}"),
                        ));
                    }
                    0.5 * (low + upper)
                };

                let sum =
                    dot_unrolled4_raw(&lower.data[i * n..i * n + j], &lower.data[j * n..j * n + j]);
                let diff = a_ij - sum;
                if i == j {
                    if !diff.is_finite() || diff <= 0.0 {
                        return Err(EinavselError::singular(
                            "Matrix::cholesky",
                            format!("non-positive diagonal pivot {diff:.3e} at index {i}"),
                        ));
                    }
                    lower.data[i * n + i] = diff.sqrt();
                } else {
                    let val = diff / lower.data[j * n + j];
                    if !val.is_finite() {
                        return Err(EinavselError::non_finite("Matrix::cholesky"));
                    }
                    lower.data[i * n + j] = val;
                }
            }
        }

        Ok(CholeskyFactorization { lower })
    }

    /// Invert a square non-singular matrix via LU with partial pivoting using a single
    /// preallocated scratch buffer (zero per-column allocations).
    pub fn inverse(&self) -> Result<Self> {
        let n = self.rows;
        if n != self.cols || n == 0 {
            return Err(EinavselError::dim_mismatch(
                "non-empty square matrix for inverse",
                format!("{}x{}", self.rows, self.cols),
            ));
        }
        let lu = self.lu()?;
        let mut inv = Self::zeros(n, n)?;
        let mut rhs = vec![0.0; n];
        let mut x = vec![0.0; n];
        for col in 0..n {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            lu.solve_into(&rhs, &mut x)?;
            for row in 0..n {
                inv.data[row * n + col] = x[row];
            }
        }
        Ok(inv)
    }

    /// Right-looking panel-blocked LU factorization with implicit row-scaled partial pivoting
    /// (`32x32` tiles with Level-3 TRSM + 4x4 register-blocked GEMM trailing updates) for $n > 64$.
    fn lu_blocked(&self) -> Result<LuFactorization> {
        let n = self.rows;
        let mut lu = self.clone();
        let mut pivot: Vec<usize> = (0..n).collect();
        let mut sign = 1.0_f64;

        let mut row_scale = vec![0.0_f64; n];
        for i in 0..n {
            let mut rmax = 0.0_f64;
            for j in 0..n {
                let v = lu.data[i * n + j];
                if !v.is_finite() {
                    return Err(EinavselError::non_finite("Matrix::lu"));
                }
                let av = v.abs();
                if av > rmax {
                    rmax = av;
                }
            }
            if rmax == 0.0 {
                return Err(EinavselError::singular(
                    "Matrix::lu",
                    format!("all-zero row at index {i}"),
                ));
            }
            row_scale[i] = rmax;
        }
        let rel_tol = f64::EPSILON * (n as f64);
        let mut u_pack = [0.0_f64; TILE_SIZE * TILE_SIZE];

        for b0 in (0..n).step_by(TILE_SIZE) {
            let b_end = (b0 + TILE_SIZE).min(n);
            let b_len = b_end - b0;

            // 1. Panel LU factorization on columns [b0..b_end], rows [b0..n], swapping full rows.
            for k in b0..b_end {
                let mut piv_row = k;
                let mut piv_scaled = lu.data[k * n + k].abs() / row_scale[k];
                for i in (k + 1)..n {
                    let cand = lu.data[i * n + k].abs() / row_scale[i];
                    if cand > piv_scaled {
                        piv_scaled = cand;
                        piv_row = i;
                    }
                }
                if piv_scaled <= rel_tol || !piv_scaled.is_finite() {
                    return Err(EinavselError::singular(
                        "Matrix::lu",
                        format!("zero or near-zero scaled pivot {piv_scaled:.3e} at column {k}"),
                    ));
                }
                if piv_row != k {
                    pivot.swap(k, piv_row);
                    row_scale.swap(k, piv_row);
                    sign = -sign;
                    for j in 0..n {
                        lu.data.swap(k * n + j, piv_row * n + j);
                    }
                }

                let diag = lu.data[k * n + k];
                let (top, bot) = lu.data.split_at_mut((k + 1) * n);
                let piv_tail = &top[k * n + (k + 1)..k * n + b_end];
                for row_off in 0..(n - k - 1) {
                    let row_slice = &mut bot[row_off * n..(row_off + 1) * n];
                    let mult = row_slice[k] / diag;
                    row_slice[k] = mult;
                    if k + 1 < b_end {
                        axpy_unrolled4_raw(&mut row_slice[(k + 1)..b_end], -mult, piv_tail);
                    }
                }
            }

            if b_end >= n {
                break;
            }

            // 2. Triangular solve U_12 <- L_11^{-1} A_12 on rows [b0..b_end], cols [b_end..n].
            for i in (b0 + 1)..b_end {
                let (top, bot) = lu.data.split_at_mut(i * n);
                let (l_part, dst) = bot[..n].split_at_mut(b_end);
                for k in b0..i {
                    let mult = l_part[k];
                    if mult != 0.0 {
                        axpy_unrolled4_raw(dst, -mult, &top[k * n + b_end..k * n + n]);
                    }
                }
            }

            // 3. Tiled register-blocked GEMM trailing update: A_22 -= L_21 * U_12.
            let (top_panel, bot_panel) = lu.data.split_at_mut(b_end * n);
            let m_rem = n - b_end;
            for j0 in (b_end..n).step_by(TILE_SIZE) {
                let j_end = (j0 + TILE_SIZE).min(n);
                let j_len = j_end - j0;
                let j_quads = j_len / 4;

                for kk in 0..b_len {
                    let src = &top_panel[(b0 + kk) * n + j0..(b0 + kk) * n + j_end];
                    u_pack[kk * j_len..(kk + 1) * j_len].copy_from_slice(src);
                }

                for i0 in (0..m_rem).step_by(TILE_SIZE) {
                    let i_end = (i0 + TILE_SIZE).min(m_rem);
                    let i_count = i_end - i0;
                    let i_quads = i_count / 4;

                    for q in 0..i_quads {
                        let r_base = i0 + q * 4;
                        let (_, rest0) = bot_panel.split_at_mut(r_base * n);
                        let (row0, rest1) = rest0.split_at_mut(n);
                        let (row1, rest2) = rest1.split_at_mut(n);
                        let (row2, rest3) = rest2.split_at_mut(n);
                        let row3 = &mut rest3[..n];

                        let (l0_part, c0_part) = row0.split_at_mut(j0);
                        let (l1_part, c1_part) = row1.split_at_mut(j0);
                        let (l2_part, c2_part) = row2.split_at_mut(j0);
                        let (l3_part, c3_part) = row3.split_at_mut(j0);

                        let a0 = &l0_part[b0..b_end];
                        let a1 = &l1_part[b0..b_end];
                        let a2 = &l2_part[b0..b_end];
                        let a3 = &l3_part[b0..b_end];

                        let c0 = &mut c0_part[..j_len];
                        let c1 = &mut c1_part[..j_len];
                        let c2 = &mut c2_part[..j_len];
                        let c3 = &mut c3_part[..j_len];

                        for jq in 0..j_quads {
                            let jo = jq * 4;
                            gemm_micro_4x4(
                                b_len,
                                a0,
                                a1,
                                a2,
                                a3,
                                &u_pack,
                                j_len,
                                jo,
                                &mut c0[jo..jo + 4],
                                &mut c1[jo..jo + 4],
                                &mut c2[jo..jo + 4],
                                &mut c3[jo..jo + 4],
                                true,
                            );
                        }
                        if j_quads * 4 < j_len {
                            let rem_start = j_quads * 4;
                            for kk in 0..b_len {
                                let u_rem = &u_pack[kk * j_len + rem_start..(kk + 1) * j_len];
                                axpy_unrolled4_raw(&mut c0[rem_start..], -a0[kk], u_rem);
                                axpy_unrolled4_raw(&mut c1[rem_start..], -a1[kk], u_rem);
                                axpy_unrolled4_raw(&mut c2[rem_start..], -a2[kk], u_rem);
                                axpy_unrolled4_raw(&mut c3[rem_start..], -a3[kk], u_rem);
                            }
                        }
                    }

                    for r_off in (i0 + i_quads * 4)..i_end {
                        let row = &mut bot_panel[r_off * n..(r_off + 1) * n];
                        let (l_part, c_part) = row.split_at_mut(j0);
                        let a_row = &l_part[b0..b_end];
                        let c_slice = &mut c_part[..j_len];
                        for kk in 0..b_len {
                            let aik = a_row[kk];
                            if aik != 0.0 {
                                axpy_unrolled4_raw(
                                    c_slice,
                                    -aik,
                                    &u_pack[kk * j_len..(kk + 1) * j_len],
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(LuFactorization { lu, pivot, sign })
    }

    /// Right-looking panel-blocked Cholesky factorization ($A = L L^\top$) for $n > 64$.
    fn cholesky_blocked(&self) -> Result<CholeskyFactorization> {
        let n = self.rows;
        let mut lower = Self::zeros(n, n)?;

        // Validate symmetry across the full matrix and initialize lower triangle.
        for i in 0..n {
            lower.data[i * n + i] = self.data[i * n + i];
            for j in 0..i {
                let upper = self.data[j * n + i];
                let low = self.data[i * n + j];
                if (upper - low).abs() > 1e-8 * (1.0 + upper.abs() + low.abs()) {
                    return Err(EinavselError::invalid_param(
                        "Matrix::cholesky",
                        format!("matrix is not symmetric at ({i}, {j}): {low} vs {upper}"),
                    ));
                }
                lower.data[i * n + j] = 0.5 * (low + upper);
            }
        }

        let mut bt_pack = [0.0_f64; TILE_SIZE * TILE_SIZE];
        for b0 in (0..n).step_by(TILE_SIZE) {
            let b_end = (b0 + TILE_SIZE).min(n);

            // 1. Unblocked Cholesky on L1d-resident diagonal block [b0..b_end, b0..b_end].
            for i in b0..b_end {
                for j in b0..=i {
                    let sum = dot_unrolled4_raw(
                        &lower.data[i * n + b0..i * n + j],
                        &lower.data[j * n + b0..j * n + j],
                    );
                    let diff = lower.data[i * n + j] - sum;
                    if i == j {
                        if !diff.is_finite() || diff <= 0.0 {
                            return Err(EinavselError::singular(
                                "Matrix::cholesky",
                                format!("non-positive diagonal pivot {diff:.3e} at index {i}"),
                            ));
                        }
                        lower.data[i * n + i] = diff.sqrt();
                    } else {
                        let val = diff / lower.data[j * n + j];
                        if !val.is_finite() {
                            return Err(EinavselError::non_finite("Matrix::cholesky"));
                        }
                        lower.data[i * n + j] = val;
                    }
                }
            }

            if b_end >= n {
                break;
            }

            // 2. Panel triangular solve (TRSM) on sub-diagonal strip [b_end..n, b0..b_end].
            let (top_panel, bot_panel) = lower.data.split_at_mut(b_end * n);
            let b_len = b_end - b0;
            for r_off in 0..(n - b_end) {
                let row_panel = &mut bot_panel[r_off * n + b0..r_off * n + b_end];
                for jj in 0..b_len {
                    let j = b0 + jj;
                    let sum =
                        dot_unrolled4_raw(&row_panel[..jj], &top_panel[j * n + b0..j * n + j]);
                    let val = (row_panel[jj] - sum) / top_panel[j * n + j];
                    if !val.is_finite() {
                        return Err(EinavselError::non_finite("Matrix::cholesky"));
                    }
                    row_panel[jj] = val;
                }
            }

            // 3. Tiled symmetric rank-B update (SYRK) on trailing lower triangle [b_end..n, b_end..n]
            //    with L1d-packed transposed panel B^T (b_len x tj_len) and 4x4 register-blocked kernel.
            for ti0 in (b_end..n).step_by(TILE_SIZE) {
                let ti_end = (ti0 + TILE_SIZE).min(n);

                // Off-diagonal 32x32 tiles strictly below diagonal (tj_end <= ti0).
                for tj0 in (b_end..ti0).step_by(TILE_SIZE) {
                    let tj_end = (tj0 + TILE_SIZE).min(ti0);
                    let tj_len = tj_end - tj0;
                    let tj_quads = tj_len / 4;
                    let (upper_rows, lower_rows) = lower.data.split_at_mut(ti0 * n);

                    // Pack L[tj0..tj_end, b0..b_end]^T into bt_pack[kk * tj_len + jj].
                    for jj in 0..tj_len {
                        let pj = &upper_rows[(tj0 + jj) * n + b0..(tj0 + jj) * n + b_end];
                        for kk in 0..b_len {
                            bt_pack[kk * tj_len + jj] = pj[kk];
                        }
                    }

                    let ti_count = ti_end - ti0;
                    let ti_quads = ti_count / 4;
                    for q in 0..ti_quads {
                        let r_base = q * 4;
                        let (_, rem0) = lower_rows.split_at_mut(r_base * n);
                        let (row0, rem1) = rem0.split_at_mut(n);
                        let (row1, rem2) = rem1.split_at_mut(n);
                        let (row2, rem3) = rem2.split_at_mut(n);
                        let row3 = &mut rem3[..n];

                        let (l0_part, c0_part) = row0.split_at_mut(tj0);
                        let (l1_part, c1_part) = row1.split_at_mut(tj0);
                        let (l2_part, c2_part) = row2.split_at_mut(tj0);
                        let (l3_part, c3_part) = row3.split_at_mut(tj0);

                        let a0 = &l0_part[b0..b_end];
                        let a1 = &l1_part[b0..b_end];
                        let a2 = &l2_part[b0..b_end];
                        let a3 = &l3_part[b0..b_end];

                        let c0 = &mut c0_part[..tj_len];
                        let c1 = &mut c1_part[..tj_len];
                        let c2 = &mut c2_part[..tj_len];
                        let c3 = &mut c3_part[..tj_len];

                        for jq in 0..tj_quads {
                            let jo = jq * 4;
                            gemm_micro_4x4(
                                b_len,
                                a0,
                                a1,
                                a2,
                                a3,
                                &bt_pack,
                                tj_len,
                                jo,
                                &mut c0[jo..jo + 4],
                                &mut c1[jo..jo + 4],
                                &mut c2[jo..jo + 4],
                                &mut c3[jo..jo + 4],
                                true,
                            );
                        }
                        if tj_quads * 4 < tj_len {
                            let rem_start = tj_quads * 4;
                            for kk in 0..b_len {
                                let b_rem = &bt_pack[kk * tj_len + rem_start..(kk + 1) * tj_len];
                                axpy_unrolled4_raw(&mut c0[rem_start..], -a0[kk], b_rem);
                                axpy_unrolled4_raw(&mut c1[rem_start..], -a1[kk], b_rem);
                                axpy_unrolled4_raw(&mut c2[rem_start..], -a2[kk], b_rem);
                                axpy_unrolled4_raw(&mut c3[rem_start..], -a3[kk], b_rem);
                            }
                        }
                    }
                    for r_off in (ti_quads * 4)..ti_count {
                        let row = &mut lower_rows[r_off * n..(r_off + 1) * n];
                        let (l_part, c_part) = row.split_at_mut(tj0);
                        let a_row = &l_part[b0..b_end];
                        let c_slice = &mut c_part[..tj_len];
                        for kk in 0..b_len {
                            let aik = a_row[kk];
                            if aik != 0.0 {
                                axpy_unrolled4_raw(
                                    c_slice,
                                    -aik,
                                    &bt_pack[kk * tj_len..(kk + 1) * tj_len],
                                );
                            }
                        }
                    }
                }

                // Diagonal lower-triangular tile [ti0..ti_end, ti0..ti_end].
                for i in ti0..ti_end {
                    let (before_i, from_i) = lower.data.split_at_mut(i * n);
                    let row_i = &mut from_i[..n];
                    for j in ti0..i {
                        let d = dot_unrolled4_raw(
                            &row_i[b0..b_end],
                            &before_i[j * n + b0..j * n + b_end],
                        );
                        row_i[j] -= d;
                    }
                    let diag_sq = sum_sq_unrolled4_raw(&row_i[b0..b_end]);
                    row_i[i] -= diag_sq;
                }
            }
        }

        Ok(CholeskyFactorization { lower })
    }

    /// Compact-WY cache-blocked thin Householder QR ($Q_{\text{panel}} = I - Y T Y^\top$,
    /// Schreiber & Van Loan 1989) for dense matrices with $n > 64$.
    fn qr_blocked_wy(&self) -> Result<QrFactorization> {
        let m = self.rows;
        let n = self.cols;
        let mut work = self.data.clone();
        // Store unit lower-trapezoidal reflector vectors row-major in `y_store` (m x n) so
        // Level-3 panel projections stream contiguous panel slices in L1/L2 cache.
        let mut y_store = vec![0.0_f64; m * n];
        let num_panels = n.div_ceil(TILE_SIZE);
        let mut t_panels = vec![[0.0_f64; TILE_SIZE * TILE_SIZE]; num_panels];
        let mut proj_col = vec![0.0_f64; TILE_SIZE];
        let mut comp_col = vec![0.0_f64; TILE_SIZE];
        let mut w_buf = vec![0.0_f64; TILE_SIZE * n];

        for (p_idx, b0) in (0..n).step_by(TILE_SIZE).enumerate() {
            let b_end = (b0 + TILE_SIZE).min(n);
            let r_width = b_end - b0;
            let t_mat = &mut t_panels[p_idx];

            // 1. Factor current panel [b0..m, b0..b_end] and build r_width x r_width upper T.
            for jj in 0..r_width {
                let k = b0 + jj;
                let sub_len = m - k;
                let mut max_abs = 0.0_f64;
                for i in 0..sub_len {
                    let val = work[(k + i) * n + k].abs();
                    if val > max_abs {
                        max_abs = val;
                    }
                }
                if max_abs == 0.0 {
                    t_mat[jj * TILE_SIZE + jj] = 0.0;
                    continue;
                }

                let x0 = work[k * n + k] / max_abs;
                let mut sigma = 0.0_f64;
                let mut sigma_comp = 0.0_f64;
                for i in 1..sub_len {
                    let xi = work[(k + i) * n + k] / max_abs;
                    y_store[(k + i) * n + k] = xi;
                    neumaier_acc(&mut sigma, &mut sigma_comp, xi * xi);
                }
                sigma += sigma_comp;

                let (beta, diag_val) = if sigma == 0.0 && x0 >= 0.0 {
                    y_store[k * n + k] = 1.0;
                    (0.0, x0 * max_abs)
                } else if sigma == 0.0 && x0 < 0.0 {
                    y_store[k * n + k] = 1.0;
                    (2.0, -x0 * max_abs)
                } else {
                    let mu = (x0 * x0 + sigma).sqrt();
                    let v0 = if x0 <= 0.0 {
                        x0 - mu
                    } else {
                        -sigma / (x0 + mu)
                    };
                    let v0_sq = v0 * v0;
                    let beta_val = 2.0 * v0_sq / (sigma + v0_sq);
                    let inv_v0 = 1.0 / v0;
                    y_store[k * n + k] = 1.0;
                    for i in 1..sub_len {
                        y_store[(k + i) * n + k] *= inv_v0;
                    }
                    (beta_val, mu * max_abs)
                };

                t_mat[jj * TILE_SIZE + jj] = beta;
                if beta != 0.0 {
                    work[k * n + k] = diag_val;
                    for i in 1..sub_len {
                        work[(k + i) * n + k] = 0.0;
                    }

                    // Update remaining columns inside the narrow panel (k+1 .. b_end).
                    let panel_trail = b_end - (k + 1);
                    if panel_trail > 0 {
                        let p_slice = &mut proj_col[..panel_trail];
                        let c_slice = &mut comp_col[..panel_trail];
                        p_slice.fill(0.0);
                        c_slice.fill(0.0);
                        for i in 0..sub_len {
                            let vi = y_store[(k + i) * n + k];
                            if vi != 0.0 {
                                let row = &work[(k + i) * n + (k + 1)..(k + i) * n + b_end];
                                for c in 0..panel_trail {
                                    neumaier_acc(&mut p_slice[c], &mut c_slice[c], vi * row[c]);
                                }
                            }
                        }
                        for c in 0..panel_trail {
                            p_slice[c] = -beta * (p_slice[c] + c_slice[c]);
                        }
                        for i in 0..sub_len {
                            let vi = y_store[(k + i) * n + k];
                            if vi != 0.0 {
                                let row = &mut work[(k + i) * n + (k + 1)..(k + i) * n + b_end];
                                axpy_unrolled4_raw(row, vi, p_slice);
                            }
                        }
                    }

                    // Build column `jj` of Compact-WY factor T:
                    // T[0..jj, jj] = -beta * T[0..jj, 0..jj] * (Y[:, b0..k]^T * y_k).
                    if jj > 0 {
                        let mut z_vec = [0.0_f64; TILE_SIZE];
                        let mut z_comp = [0.0_f64; TILE_SIZE];
                        for i in 0..sub_len {
                            let r = k + i;
                            let vk = y_store[r * n + k];
                            if vk != 0.0 {
                                let y_row = &y_store[r * n + b0..r * n + k];
                                for p in 0..jj {
                                    neumaier_acc(&mut z_vec[p], &mut z_comp[p], y_row[p] * vk);
                                }
                            }
                        }
                        for p in 0..jj {
                            z_vec[p] = -beta * (z_vec[p] + z_comp[p]);
                        }
                        for row_t in 0..jj {
                            let mut acc = 0.0_f64;
                            for col_t in row_t..jj {
                                acc += t_mat[row_t * TILE_SIZE + col_t] * z_vec[col_t];
                            }
                            t_mat[row_t * TILE_SIZE + jj] = acc;
                        }
                    }
                }
            }

            // 2. Level-3 block update of trailing submatrix [b0..m, b_end..n]:
            //    A_trail <- (I - Y T^T Y^T) A_trail.
            let trail = n - b_end;
            if trail > 0 {
                apply_compact_wy_block(
                    m, n, b0, r_width, b_end, trail, &y_store, t_mat, true, &mut work, &mut w_buf,
                );
            }
        }

        // Extract upper-triangular R (n x n) and numerical rank.
        let mut r = Self::zeros(n, n)?;
        let mut r_inf_norm = 0.0_f64;
        for i in 0..n {
            let mut row_abs_sum = 0.0_f64;
            for j in i..n {
                let val = work[i * n + j];
                if !val.is_finite() {
                    return Err(EinavselError::non_finite("Matrix::qr::R"));
                }
                r.data[i * n + j] = val;
                row_abs_sum += val.abs();
            }
            if row_abs_sum > r_inf_norm {
                r_inf_norm = row_abs_sum;
            }
        }
        let rank_tol = f64::EPSILON * (m.max(n) as f64) * r_inf_norm;
        let mut rank = 0usize;
        if r_inf_norm > 0.0 {
            for i in 0..n {
                if r.data[i * n + i].abs() > rank_tol {
                    rank += 1;
                }
            }
        }

        // 3. Backward Level-3 accumulation of thin Q (m x n) via Q_sub <- (I - Y T Y^T) Q_sub.
        let mut q = Self::zeros(m, n)?;
        for i in 0..n {
            q.data[i * n + i] = 1.0;
        }
        for p_idx in (0..num_panels).rev() {
            let b0 = p_idx * TILE_SIZE;
            let b_end = (b0 + TILE_SIZE).min(n);
            let r_width = b_end - b0;
            let q_cols = n - b0;
            apply_compact_wy_block(
                m,
                n,
                b0,
                r_width,
                b0,
                q_cols,
                &y_store,
                &t_panels[p_idx],
                false,
                &mut q.data,
                &mut w_buf,
            );
        }

        Ok(QrFactorization { q, r, rank })
    }
}

/// Apply Compact-WY block reflector `(I - Y * op(T) * Y^T)` to `target[b0..m, col0..col0+width]`
/// using `32x32` cache tiles and 64-row compensated panels (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn apply_compact_wy_block(
    m: usize,
    stride: usize,
    b0: usize,
    r_width: usize,
    col0: usize,
    width: usize,
    y_store: &[f64],
    t_mat: &[f64; TILE_SIZE * TILE_SIZE],
    transpose_t: bool,
    target: &mut [f64],
    w_buf: &mut [f64],
) {
    let mut w_comp = [0.0_f64; TILE_SIZE * TILE_SIZE];
    let mut panel_acc = [0.0_f64; TILE_SIZE * TILE_SIZE];
    // Process target columns in L1d-friendly tiles of width <= TILE_SIZE.
    for c_off in (0..width).step_by(TILE_SIZE) {
        let c_len = (width - c_off).min(TILE_SIZE);
        let c_start = col0 + c_off;
        let c_end = c_start + c_len;
        let w_tile = &mut w_buf[..r_width * c_len];
        w_tile.fill(0.0);
        w_comp[..r_width * c_len].fill(0.0);

        // 1. W_tile = Y^T * target_sub (r_width x c_len) with 64-row compensated panels.
        for r0 in (b0..m).step_by(COMP_PANEL_ROWS) {
            let r_end = (r0 + COMP_PANEL_ROWS).min(m);
            panel_acc[..r_width * c_len].fill(0.0);
            for r in r0..r_end {
                let max_jj = (r - b0 + 1).min(r_width);
                let y_row = &y_store[r * stride + b0..r * stride + b0 + max_jj];
                let tgt_row = &target[r * stride + c_start..r * stride + c_end];
                for (jj, &y_val) in y_row.iter().enumerate() {
                    if y_val != 0.0 {
                        axpy_unrolled4_raw(
                            &mut panel_acc[jj * c_len..(jj + 1) * c_len],
                            y_val,
                            tgt_row,
                        );
                    }
                }
            }
            for idx in 0..(r_width * c_len) {
                neumaier_acc(&mut w_tile[idx], &mut w_comp[idx], panel_acc[idx]);
            }
        }
        for idx in 0..(r_width * c_len) {
            w_tile[idx] += w_comp[idx];
        }

        // 2. W_tile <- op(T) * W_tile in-place (T is r_width x r_width upper-triangular).
        if transpose_t {
            // T^T is lower-triangular: sweep jj backward from r_width-1 down to 0.
            for jj in (0..r_width).rev() {
                let t_diag = t_mat[jj * TILE_SIZE + jj];
                for cc in 0..c_len {
                    w_tile[jj * c_len + cc] *= t_diag;
                }
                for p in 0..jj {
                    let t_pj = t_mat[p * TILE_SIZE + jj];
                    if t_pj != 0.0 {
                        let (top_w, bot_w) = w_tile.split_at_mut(jj * c_len);
                        axpy_unrolled4_raw(
                            &mut bot_w[..c_len],
                            t_pj,
                            &top_w[p * c_len..(p + 1) * c_len],
                        );
                    }
                }
            }
        } else {
            // T is upper-triangular: sweep jj forward from 0 up to r_width-1.
            for jj in 0..r_width {
                let t_diag = t_mat[jj * TILE_SIZE + jj];
                for cc in 0..c_len {
                    w_tile[jj * c_len + cc] *= t_diag;
                }
                for p in (jj + 1)..r_width {
                    let t_jp = t_mat[jj * TILE_SIZE + p];
                    if t_jp != 0.0 {
                        let (top_w, bot_w) = w_tile.split_at_mut(p * c_len);
                        axpy_unrolled4_raw(
                            &mut top_w[jj * c_len..(jj + 1) * c_len],
                            t_jp,
                            &bot_w[..c_len],
                        );
                    }
                }
            }
        }

        // 3. target_sub <- target_sub - Y * W_tile.
        for r in b0..m {
            let max_jj = (r - b0 + 1).min(r_width);
            let y_row = &y_store[r * stride + b0..r * stride + b0 + max_jj];
            let tgt_row = &mut target[r * stride + c_start..r * stride + c_end];
            for (jj, &y_val) in y_row.iter().enumerate() {
                if y_val != 0.0 {
                    axpy_unrolled4_raw(tgt_row, -y_val, &w_tile[jj * c_len..(jj + 1) * c_len]);
                }
            }
        }
    }
}

impl QrFactorization {
    /// Solve $\min_x \|A x - b\|_2$ into preallocated buffers (`qtb_buf`, `comp_buf`, `x_out`)
    /// with zero heap allocations.
    pub fn solve_least_squares_into(
        &self,
        b: &[f64],
        qtb_buf: &mut [f64],
        comp_buf: &mut [f64],
        x_out: &mut [f64],
    ) -> Result<()> {
        let m = self.q.rows();
        let n = self.r.cols();
        if b.len() != m {
            return Err(EinavselError::dim_mismatch(
                format!("rhs length {m}"),
                format!("rhs length {}", b.len()),
            ));
        }
        if x_out.len() != n || qtb_buf.len() != n || comp_buf.len() != n {
            return Err(EinavselError::dim_mismatch(
                format!("workspace length {n}"),
                format!(
                    "qtb={}, comp={}, x={}",
                    qtb_buf.len(),
                    comp_buf.len(),
                    x_out.len()
                ),
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite(
                "QrFactorization::solve_least_squares_into",
            ));
        }
        if self.rank < n {
            return Err(EinavselError::singular(
                "QrFactorization::solve_least_squares_into",
                format!(
                    "rank-deficient design matrix: rank {} < cols {n}",
                    self.rank
                ),
            ));
        }

        self.q.transpose_matvec_into(b, qtb_buf, comp_buf)?;
        for i in (0..n).rev() {
            let mut sum = qtb_buf[i];
            if i + 1 < n {
                sum -= dot_unrolled4_raw(
                    &self.r.data[i * n + (i + 1)..(i + 1) * n],
                    &x_out[(i + 1)..n],
                );
            }
            let diag = self.r.data[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(EinavselError::singular(
                    "QrFactorization::solve_least_squares_into",
                    format!("zero diagonal R[{i},{i}]"),
                ));
            }
            x_out[i] = sum / diag;
        }
        Ok(())
    }

    /// Solve the least-squares problem $\min_x \|A x - b\|_2$ using the precomputed QR factors.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.r.cols();
        let mut qtb = vec![0.0; n];
        let mut comp = vec![0.0; n];
        let mut x = vec![0.0; n];
        self.solve_least_squares_into(b, &mut qtb, &mut comp, &mut x)?;
        Ok(x)
    }

    /// Compute $(A^\top A)^{-1} = R^{-1} (R^{-1})^\top$ via upper-triangular back-substitution.
    pub fn xtx_inverse(&self) -> Result<Matrix> {
        let n = self.r.cols();
        if self.rank < n {
            return Err(EinavselError::singular(
                "QrFactorization::xtx_inverse",
                format!("rank-deficient R: rank {} < cols {n}", self.rank),
            ));
        }

        // Compute R^{-1} (upper triangular).
        let mut r_inv = Matrix::zeros(n, n)?;
        for col in 0..n {
            for row in (0..=col).rev() {
                let mut sum = if row == col { 1.0 } else { 0.0 };
                for k in (row + 1)..=col {
                    sum -= self.r.data[row * n + k] * r_inv.data[k * n + col];
                }
                let diag = self.r.data[row * n + row];
                if diag == 0.0 || !diag.is_finite() {
                    return Err(EinavselError::singular(
                        "QrFactorization::xtx_inverse",
                        format!("zero diagonal R[{row},{row}]"),
                    ));
                }
                r_inv.data[row * n + col] = sum / diag;
            }
        }

        // Multiply R^{-1} (R^{-1})^T, enforcing exact symmetry.
        let mut out = Matrix::zeros(n, n)?;
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0_f64;
                for k in j..n {
                    sum += r_inv.data[i * n + k] * r_inv.data[j * n + k];
                }
                out.data[i * n + j] = sum;
                out.data[j * n + i] = sum;
            }
        }
        Ok(out)
    }
}

impl LuFactorization {
    /// Solve $A x = b$ into preallocated `x_out` (zero heap allocations).
    pub fn solve_into(&self, b: &[f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.lu.rows();
        if b.len() != n || x_out.len() != n {
            return Err(EinavselError::dim_mismatch(
                format!("rhs/output length {n}"),
                format!("b={}, x_out={}", b.len(), x_out.len()),
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite("LuFactorization::solve"));
        }

        // Permute b: y = P b.
        for i in 0..n {
            x_out[i] = b[self.pivot[i]];
        }

        // Forward substitution: L z = P b (unit lower diagonal).
        for i in 1..n {
            x_out[i] -= dot_unrolled4_raw(&self.lu.data[i * n..i * n + i], &x_out[..i]);
        }

        // Back substitution: U x = z.
        for i in (0..n).rev() {
            let mut sum = x_out[i];
            if i + 1 < n {
                sum -= dot_unrolled4_raw(
                    &self.lu.data[i * n + (i + 1)..(i + 1) * n],
                    &x_out[(i + 1)..n],
                );
            }
            let diag = self.lu.data[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(EinavselError::singular(
                    "LuFactorization::solve",
                    format!("zero diagonal U[{i},{i}]"),
                ));
            }
            x_out[i] = sum / diag;
        }

        Ok(())
    }

    /// Solve $A x = b$ using the precomputed LU factors.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.rows();
        let mut x = vec![0.0; n];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Compute the exact determinant $\det(A) = \text{sign} \prod_i U_{ii}$.
    pub fn determinant(&self) -> f64 {
        let n = self.lu.rows();
        let mut prod = self.sign;
        for i in 0..n {
            prod *= self.lu.data[i * n + i];
        }
        prod
    }
}

impl CholeskyFactorization {
    /// Solve $A x = b$ into preallocated `y_buf` and `x_out` (zero heap allocations).
    pub fn solve_into(&self, b: &[f64], y_buf: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.lower.rows();
        if b.len() != n || y_buf.len() != n || x_out.len() != n {
            return Err(EinavselError::dim_mismatch(
                format!("rhs/workspace length {n}"),
                format!("b={}, y={}, x={}", b.len(), y_buf.len(), x_out.len()),
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite("CholeskyFactorization::solve"));
        }

        // Forward substitution: L y = b.
        for i in 0..n {
            let mut sum = b[i];
            if i > 0 {
                sum -= dot_unrolled4_raw(&self.lower.data[i * n..i * n + i], &y_buf[..i]);
            }
            y_buf[i] = sum / self.lower.data[i * n + i];
        }

        // Backward substitution: L^T x = y.
        for i in (0..n).rev() {
            let mut sum = y_buf[i];
            for j in (i + 1)..n {
                sum -= self.lower.data[j * n + i] * x_out[j];
            }
            x_out[i] = sum / self.lower.data[i * n + i];
        }
        Ok(())
    }

    /// Solve $A x = b$ via forward and backward substitution on $L L^\top x = b$.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.rows();
        let mut y = vec![0.0; n];
        let mut x = vec![0.0; n];
        self.solve_into(b, &mut y, &mut x)?;
        Ok(x)
    }

    /// Compute $\ln \det(A) = 2 \sum_{i=0}^{n-1} \ln L_{ii}$.
    pub fn log_det(&self) -> f64 {
        let n = self.lower.rows();
        let mut sum = 0.0_f64;
        for i in 0..n {
            sum += self.lower.data[i * n + i].ln();
        }
        2.0 * sum
    }

    /// Invert the SPD matrix $A^{-1}$ using the Cholesky factor with zero per-column allocations.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.lower.rows();
        let mut inv = Matrix::zeros(n, n)?;
        let mut rhs = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut x = vec![0.0; n];
        for col in 0..n {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            self.solve_into(&rhs, &mut y, &mut x)?;
            for row in 0..n {
                inv.data[row * n + col] = x[row];
            }
        }
        Ok(inv)
    }
}

/// Solve ordinary least squares $\min_\beta \|X \beta - y\|_2$ via Householder QR.
pub fn ols_qr(x: &Matrix, y: &[f64]) -> Result<Vec<f64>> {
    let qr = x.qr()?;
    qr.solve_least_squares(y)
}

/// Solve ordinary least squares $\min_\beta \|X \beta - y\|_2$ via column-equilibrated
/// Householder QR, preventing artificial ill-conditioning when regressor columns differ
/// by many orders of magnitude.
pub fn ols_qr_scaled(x: &Matrix, y: &[f64]) -> Result<Vec<f64>> {
    let m = x.rows();
    let n = x.cols();
    if m < n || n == 0 {
        return Err(EinavselError::dim_mismatch(
            "rows >= cols > 0 for ols_qr_scaled",
            format!("{m}x{n}"),
        ));
    }
    let mut scales = vec![0.0_f64; n];
    for c in 0..n {
        let mut sq = 0.0_f64;
        for r in 0..m {
            let v = x.data[r * n + c];
            sq += v * v;
        }
        let norm = sq.sqrt();
        if !norm.is_finite() || norm <= f64::MIN_POSITIVE {
            return Err(EinavselError::singular(
                "linalg::ols_qr_scaled",
                format!("column {c} has zero Euclidean norm"),
            ));
        }
        scales[c] = norm;
    }

    let mut x_scaled = Matrix::zeros(m, n)?;
    for r in 0..m {
        for c in 0..n {
            x_scaled.data[r * n + c] = x.data[r * n + c] / scales[c];
        }
    }
    let qr = x_scaled.qr()?;
    let mut beta = qr.solve_least_squares(y)?;
    for c in 0..n {
        beta[c] /= scales[c];
    }
    Ok(beta)
}

/// Solve $\min_\beta \|A \beta - b\|_2$ in-place on preallocated flat buffers without
/// materializing $Q \in \mathbb{R}^{m \times n}$ (zero heap allocations inside hot loops).
///
/// - `work`: row-major $m \times n$ design matrix (overwritten with $R$).
/// - `rhs`: length-$m$ response vector (overwritten with $Q^\top b$).
/// - `v_buf`: length-$m$ scratch buffer for current Householder vector.
/// - `proj_buf`: length-$n$ scratch buffer for trailing column projections.
/// - `beta_out`: length-$n$ output parameter vector.
pub(crate) fn qr_solve_in_place_no_alloc(
    m: usize,
    n: usize,
    work: &mut [f64],
    rhs: &mut [f64],
    v_buf: &mut [f64],
    proj_buf: &mut [f64],
    beta_out: &mut [f64],
) -> Result<()> {
    if m < n
        || n == 0
        || work.len() < m * n
        || rhs.len() < m
        || v_buf.len() < m
        || proj_buf.len() < n
        || beta_out.len() < n
    {
        return Err(EinavselError::dim_mismatch(
            format!("valid workspace for {m}x{n} in-place QR"),
            format!("work={}, rhs={}", work.len(), rhs.len()),
        ));
    }

    for k in 0..n {
        let sub_len = m - k;
        let mut max_abs = 0.0_f64;
        for i in 0..sub_len {
            let val = work[(k + i) * n + k].abs();
            if val > max_abs {
                max_abs = val;
            }
        }
        if max_abs == 0.0 {
            return Err(EinavselError::singular(
                "linalg::qr_solve_in_place_no_alloc",
                format!("zero column at index {k}"),
            ));
        }

        let v = &mut v_buf[..sub_len];
        let x0 = work[k * n + k] / max_abs;
        let mut sigma = 0.0_f64;
        v[0] = 1.0;
        for i in 1..sub_len {
            let xi = work[(k + i) * n + k] / max_abs;
            v[i] = xi;
            sigma += xi * xi;
        }

        let (beta, diag_val) = if sigma == 0.0 && x0 >= 0.0 {
            (0.0, x0 * max_abs)
        } else if sigma == 0.0 && x0 < 0.0 {
            (2.0, -x0 * max_abs)
        } else {
            let mu = (x0 * x0 + sigma).sqrt();
            let v0 = if x0 <= 0.0 {
                x0 - mu
            } else {
                -sigma / (x0 + mu)
            };
            let v0_sq = v0 * v0;
            let beta_val = 2.0 * v0_sq / (sigma + v0_sq);
            let inv_v0 = 1.0 / v0;
            for vi in v.iter_mut().skip(1) {
                *vi *= inv_v0;
            }
            (beta_val, mu * max_abs)
        };

        work[k * n + k] = diag_val;
        for i in 1..sub_len {
            work[(k + i) * n + k] = 0.0;
        }

        if beta != 0.0 {
            if k + 1 < n {
                let p_slice = &mut proj_buf[(k + 1)..n];
                p_slice.fill(0.0);
                for (i, &vi) in v.iter().enumerate() {
                    if vi != 0.0 {
                        let row = &work[(k + i) * n + (k + 1)..(k + i) * n + n];
                        axpy_unrolled4_raw(p_slice, vi, row);
                    }
                }
                for pj in p_slice.iter_mut() {
                    *pj *= -beta;
                }
                for (i, &vi) in v.iter().enumerate() {
                    if vi != 0.0 {
                        let row = &mut work[(k + i) * n + (k + 1)..(k + i) * n + n];
                        axpy_unrolled4_raw(row, vi, p_slice);
                    }
                }
            }
            // Apply reflector directly to rhs[k..m].
            let proj_y = dot_unrolled4_raw(v, &rhs[k..m]);
            axpy_unrolled4_raw(&mut rhs[k..m], -beta * proj_y, v);
        }
    }

    // Check numerical rank of R and back-substitute.
    let mut r_inf_norm = 0.0_f64;
    for i in 0..n {
        let mut row_abs = 0.0_f64;
        for j in i..n {
            row_abs += work[i * n + j].abs();
        }
        if row_abs > r_inf_norm {
            r_inf_norm = row_abs;
        }
    }
    let rank_tol = f64::EPSILON * (m.max(n) as f64) * r_inf_norm;
    if r_inf_norm <= 0.0 {
        return Err(EinavselError::singular(
            "linalg::qr_solve_in_place_no_alloc",
            "zero upper-triangular R",
        ));
    }

    for i in (0..n).rev() {
        let diag = work[i * n + i];
        if !diag.is_finite() || diag.abs() <= rank_tol {
            return Err(EinavselError::singular(
                "linalg::qr_solve_in_place_no_alloc",
                format!("rank-deficient diagonal R[{i},{i}] = {diag:.3e}"),
            ));
        }
        let mut sum = rhs[i];
        if i + 1 < n {
            sum -= dot_unrolled4_raw(&work[i * n + (i + 1)..(i + 1) * n], &beta_out[(i + 1)..n]);
        }
        let val = sum / diag;
        if !val.is_finite() {
            return Err(EinavselError::non_finite(
                "linalg::qr_solve_in_place_no_alloc",
            ));
        }
        beta_out[i] = val;
    }

    Ok(())
}

/// Solve 2SLS $\min_\beta \|\hat{W} \beta - y\|_2$ where $\hat{W} = P_Z W$ in-place on
/// preallocated flat buffers without materializing $Q_Z \in \mathbb{R}^{m \times l}$ or
/// $\hat{W} \in \mathbb{R}^{m \times k}$ (zero heap allocations inside hot loops).
///
/// Applies the Householder reflectors of $Z \in \mathbb{R}^{m \times l}$ directly to $W$
/// ($m \times k$) and $y$ ($m$), producing $Q_Z^\top W$ in the top $l \times k$ rows of `w_work`
/// and $Q_Z^\top y$ in `y_work[..l]`, then solves the small $l \times k$ least-squares problem
/// via [`qr_solve_in_place_no_alloc`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn qr_2sls_in_place_no_alloc(
    m: usize,
    k: usize,
    l: usize,
    z_work: &mut [f64],
    w_work: &mut [f64],
    y_work: &mut [f64],
    v_buf: &mut [f64],
    proj_buf: &mut [f64],
    beta_out: &mut [f64],
) -> Result<()> {
    if l < k
        || k == 0
        || m < l
        || z_work.len() < m * l
        || w_work.len() < m * k
        || y_work.len() < m
        || v_buf.len() < m
        || proj_buf.len() < l.max(k)
        || beta_out.len() < k
    {
        return Err(EinavselError::dim_mismatch(
            format!("valid workspace for {m}x{k} (l={l}) in-place 2SLS QR"),
            format!("z={}, w={}, y={}", z_work.len(), w_work.len(), y_work.len()),
        ));
    }

    for col in 0..l {
        let sub_len = m - col;
        let mut max_abs = 0.0_f64;
        for i in 0..sub_len {
            let val = z_work[(col + i) * l + col].abs();
            if val > max_abs {
                max_abs = val;
            }
        }
        if max_abs == 0.0 {
            return Err(EinavselError::singular(
                "linalg::qr_2sls_in_place_no_alloc",
                format!("rank-deficient instrument column at index {col}"),
            ));
        }

        let v = &mut v_buf[..sub_len];
        let x0 = z_work[col * l + col] / max_abs;
        let mut sigma = 0.0_f64;
        v[0] = 1.0;
        for i in 1..sub_len {
            let xi = z_work[(col + i) * l + col] / max_abs;
            v[i] = xi;
            sigma += xi * xi;
        }

        let (beta, diag_val) = if sigma == 0.0 && x0 >= 0.0 {
            (0.0, x0 * max_abs)
        } else if sigma == 0.0 && x0 < 0.0 {
            (2.0, -x0 * max_abs)
        } else {
            let mu = (x0 * x0 + sigma).sqrt();
            let v0 = if x0 <= 0.0 {
                x0 - mu
            } else {
                -sigma / (x0 + mu)
            };
            let v0_sq = v0 * v0;
            let beta_val = 2.0 * v0_sq / (sigma + v0_sq);
            let inv_v0 = 1.0 / v0;
            for vi in v.iter_mut().skip(1) {
                *vi *= inv_v0;
            }
            (beta_val, mu * max_abs)
        };

        z_work[col * l + col] = diag_val;
        for i in 1..sub_len {
            z_work[(col + i) * l + col] = 0.0;
        }

        if beta != 0.0 {
            // Apply reflector to trailing columns of Z.
            if col + 1 < l {
                let p_z = &mut proj_buf[(col + 1)..l];
                p_z.fill(0.0);
                for (i, &vi) in v.iter().enumerate() {
                    if vi != 0.0 {
                        let row = &z_work[(col + i) * l + (col + 1)..(col + i) * l + l];
                        axpy_unrolled4_raw(p_z, vi, row);
                    }
                }
                for pj in p_z.iter_mut() {
                    *pj *= -beta;
                }
                for (i, &vi) in v.iter().enumerate() {
                    if vi != 0.0 {
                        let row = &mut z_work[(col + i) * l + (col + 1)..(col + i) * l + l];
                        axpy_unrolled4_raw(row, vi, p_z);
                    }
                }
            }

            // Apply the same reflector to all k columns of W (rows col..m).
            let p_w = &mut proj_buf[..k];
            p_w.fill(0.0);
            for (i, &vi) in v.iter().enumerate() {
                if vi != 0.0 {
                    let row = &w_work[(col + i) * k..(col + i + 1) * k];
                    axpy_unrolled4_raw(p_w, vi, row);
                }
            }
            for pj in p_w.iter_mut() {
                *pj *= -beta;
            }
            for (i, &vi) in v.iter().enumerate() {
                if vi != 0.0 {
                    let row = &mut w_work[(col + i) * k..(col + i + 1) * k];
                    axpy_unrolled4_raw(row, vi, p_w);
                }
            }

            // Apply reflector to y_work[col..m].
            let proj_y = dot_unrolled4_raw(v, &y_work[col..m]);
            axpy_unrolled4_raw(&mut y_work[col..m], -beta * proj_y, v);
        }
    }

    // Verify full column rank of instrument matrix Z (rank(Z) == l) so deficient
    // columns never project W onto spurious directions in col(Z)^perp.
    let mut r_inf = 0.0_f64;
    for i in 0..l {
        let mut row_abs = 0.0_f64;
        for j in i..l {
            row_abs += z_work[i * l + j].abs();
        }
        if row_abs > r_inf {
            r_inf = row_abs;
        }
    }
    let z_tol = f64::EPSILON * (m.max(l) as f64) * r_inf;
    let mut z_rank = 0usize;
    if r_inf > 0.0 {
        for i in 0..l {
            if z_work[i * l + i].abs() > z_tol {
                z_rank += 1;
            }
        }
    }
    if z_rank < l {
        return Err(EinavselError::singular(
            "linalg::qr_2sls_in_place_no_alloc",
            format!("rank-deficient instrument matrix: rank {z_rank} < {l}"),
        ));
    }

    // Solve tiny l x k least squares: min_beta || (Q_Z^T W) beta - (Q_Z^T y) ||_2.
    qr_solve_in_place_no_alloc(
        l,
        k,
        &mut w_work[..l * k],
        &mut y_work[..l],
        v_buf,
        proj_buf,
        beta_out,
    )
}

/// Solve $A x = b$ in-place using partial-pivoting LU on preallocated `lu_buf` ($n \times n$)
/// and `pivot_buf` ($n$), performing zero heap allocations.
pub(crate) fn lu_solve_in_place_no_alloc(
    n: usize,
    a_data: &[f64],
    b: &[f64],
    lu_buf: &mut [f64],
    pivot_buf: &mut [usize],
    x_out: &mut [f64],
) -> Result<()> {
    if n == 0
        || a_data.len() < n * n
        || b.len() < n
        || lu_buf.len() < n * n
        || pivot_buf.len() < n
        || x_out.len() < n
    {
        return Err(EinavselError::dim_mismatch(
            format!("valid workspace for {n}x{n} in-place LU"),
            format!("a={}, b={}", a_data.len(), b.len()),
        ));
    }
    if b[..n].iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite(
            "linalg::lu_solve_in_place_no_alloc",
        ));
    }

    lu_buf[..n * n].copy_from_slice(&a_data[..n * n]);
    for (i, p) in pivot_buf[..n].iter_mut().enumerate() {
        *p = i;
    }

    let mut stack_scale = [0.0_f64; 64];
    let mut heap_scale = if n > 64 { vec![0.0_f64; n] } else { Vec::new() };
    let row_scale: &mut [f64] = if n <= 64 {
        &mut stack_scale[..n]
    } else {
        &mut heap_scale[..n]
    };
    for i in 0..n {
        let mut rmax = 0.0_f64;
        for j in 0..n {
            let v = lu_buf[i * n + j];
            if !v.is_finite() {
                return Err(EinavselError::non_finite(
                    "linalg::lu_solve_in_place_no_alloc",
                ));
            }
            let av = v.abs();
            if av > rmax {
                rmax = av;
            }
        }
        if rmax == 0.0 {
            return Err(EinavselError::singular(
                "linalg::lu_solve_in_place_no_alloc",
                format!("all-zero row at index {i}"),
            ));
        }
        row_scale[i] = rmax;
    }
    let rel_tol = f64::EPSILON * (n as f64);

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_scaled = lu_buf[k * n + k].abs() / row_scale[k];
        for i in (k + 1)..n {
            let cand = lu_buf[i * n + k].abs() / row_scale[i];
            if cand > piv_scaled {
                piv_scaled = cand;
                piv_row = i;
            }
        }
        if piv_scaled <= rel_tol || !piv_scaled.is_finite() {
            return Err(EinavselError::singular(
                "linalg::lu_solve_in_place_no_alloc",
                format!("zero or near-zero scaled pivot {piv_scaled:.3e} at column {k}"),
            ));
        }
        if piv_row != k {
            pivot_buf.swap(k, piv_row);
            row_scale.swap(k, piv_row);
            for j in 0..n {
                lu_buf.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = lu_buf[k * n + k];
        let (top, bot) = lu_buf[..n * n].split_at_mut((k + 1) * n);
        let piv_tail = &top[k * n + (k + 1)..k * n + n];
        for row_offset in 0..(n - k - 1) {
            let row_slice = &mut bot[row_offset * n..(row_offset + 1) * n];
            let mult = row_slice[k] / diag;
            row_slice[k] = mult;
            axpy_unrolled4_raw(&mut row_slice[(k + 1)..n], -mult, piv_tail);
        }
    }

    for i in 0..n {
        x_out[i] = b[pivot_buf[i]];
    }
    for i in 1..n {
        x_out[i] -= dot_unrolled4_raw(&lu_buf[i * n..i * n + i], &x_out[..i]);
    }
    for i in (0..n).rev() {
        let mut sum = x_out[i];
        if i + 1 < n {
            sum -= dot_unrolled4_raw(&lu_buf[i * n + (i + 1)..(i + 1) * n], &x_out[(i + 1)..n]);
        }
        let diag = lu_buf[i * n + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(EinavselError::singular(
                "linalg::lu_solve_in_place_no_alloc",
                format!("zero diagonal U[{i},{i}]"),
            ));
        }
        x_out[i] = sum / diag;
    }
    Ok(())
}

/// Compressed Sparse Row (CSR) matrix for zero-dependency sparse matrix-vector products.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Construct a [`CsrMatrix`] directly from validated CSR arrays.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        if row_ptr.len() != rows + 1 {
            return Err(EinavselError::dim_mismatch(
                format!("row_ptr length {}", rows + 1),
                format!("row_ptr length {}", row_ptr.len()),
            ));
        }
        if col_idx.len() != values.len() {
            return Err(EinavselError::dim_mismatch(
                format!("col_idx length == values length ({})", values.len()),
                format!("col_idx length {}", col_idx.len()),
            ));
        }
        if row_ptr[0] != 0 || row_ptr[rows] != values.len() {
            return Err(EinavselError::invalid_param(
                "row_ptr",
                "row_ptr must start at 0 and end at nnz",
            ));
        }
        for r in 0..rows {
            if row_ptr[r + 1] < row_ptr[r] {
                return Err(EinavselError::invalid_param(
                    "row_ptr",
                    format!("row_ptr is non-monotonic at row {r}"),
                ));
            }
        }
        for (&c, &v) in col_idx.iter().zip(values.iter()) {
            if c >= cols {
                return Err(EinavselError::dim_mismatch(
                    format!("column index < {cols}"),
                    format!("column index {c}"),
                ));
            }
            if !v.is_finite() {
                return Err(EinavselError::non_finite("CsrMatrix::from_csr"));
            }
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Construct a [`CsrMatrix`] from `(row, col, value)` triplets, summing duplicate coordinates.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        for &(r, c, v) in triplets {
            if r >= rows || c >= cols {
                return Err(EinavselError::dim_mismatch(
                    format!("triplet index < ({rows}, {cols})"),
                    format!("({r}, {c})"),
                ));
            }
            if !v.is_finite() {
                return Err(EinavselError::non_finite("CsrMatrix::from_triplets"));
            }
        }

        let mut sorted: Vec<(usize, usize, f64)> = triplets.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptr = vec![0usize; rows + 1];
        let mut col_idx = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut idx = 0usize;
        while idx < sorted.len() {
            let (r, c, mut acc) = sorted[idx];
            let mut comp = 0.0_f64;
            idx += 1;
            while idx < sorted.len() && sorted[idx].0 == r && sorted[idx].1 == c {
                let v = sorted[idx].2;
                let t = acc + v;
                if acc.abs() >= v.abs() {
                    comp += (acc - t) + v;
                } else {
                    comp += (v - t) + acc;
                }
                acc = t;
                idx += 1;
            }
            let val = acc + comp;
            if val != 0.0 {
                col_idx.push(c);
                values.push(val);
                row_ptr[r + 1] += 1;
            }
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }

        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stored structural non-zeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ using Neumaier compensated row dot products.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(EinavselError::dim_mismatch(
                format!("vector length {}", self.cols),
                format!("vector length {}", x.len()),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite("CsrMatrix::matvec"));
        }
        let mut y = vec![0.0_f64; self.rows];
        for (r, yr) in y.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for k in start..end {
                let prod = self.values[k] * x[self.col_idx[k]];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            *yr = sum + comp;
        }
        Ok(y)
    }

    /// Sparse transposed matrix-vector product $y = A^\top x$.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(EinavselError::dim_mismatch(
                format!("vector length {}", self.rows),
                format!("vector length {}", x.len()),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EinavselError::non_finite("CsrMatrix::transpose_matvec"));
        }
        let mut y = vec![0.0_f64; self.cols];
        let mut comp = vec![0.0_f64; self.cols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[k];
                let prod = self.values[k] * xr;
                let t = y[c] + prod;
                if y[c].abs() >= prod.abs() {
                    comp[c] += (y[c] - t) + prod;
                } else {
                    comp[c] += (prod - t) + y[c];
                }
                y[c] = t;
            }
        }
        for c in 0..self.cols {
            y[c] += comp[c];
        }
        Ok(y)
    }

    /// Materialize this sparse matrix into a dense [`Matrix`].
    pub fn to_dense(&self) -> Result<Matrix> {
        let mut dense = Matrix::zeros(self.rows, self.cols)?;
        for r in 0..self.rows {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                dense.set(r, self.col_idx[k], self.values[k])?;
            }
        }
        Ok(dense)
    }
}

/// Compute eigenvalues and eigenvectors of a real symmetric tridiagonal matrix with diagonal
/// `diag` (length $n$) and off-diagonal `subdiag` (length $n - 1$).
///
/// Uses the implicit symmetric QL algorithm with Wilkinson shifts (EISPACK `tql2`),
/// returning `(eigenvalues, eigenvectors)` sorted in ascending order of eigenvalues,
/// where column `k` of `eigenvectors` is the unit eigenvector corresponding to `eigenvalues[k]`.
///
/// Used by Golub-Welsch Gauss-Hermite quadrature in [`crate::stats::gauss_hermite_normal`].
pub fn symmetric_tridiagonal_eigen(diag: &[f64], subdiag: &[f64]) -> Result<(Vec<f64>, Matrix)> {
    let n = diag.len();
    if n == 0 {
        return Err(EinavselError::invalid_param(
            "diag",
            "tridiagonal matrix must have dimension >= 1",
        ));
    }
    if subdiag.len() + 1 != n {
        return Err(EinavselError::dim_mismatch(
            format!("subdiag length {}", n - 1),
            format!("subdiag length {}", subdiag.len()),
        ));
    }
    if diag.iter().any(|v| !v.is_finite()) || subdiag.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite(
            "linalg::symmetric_tridiagonal_eigen",
        ));
    }

    let mut d = diag.to_vec();
    let mut e = vec![0.0; n];
    e[..(n - 1)].copy_from_slice(&subdiag[..(n - 1)]);
    let mut z = Matrix::identity(n)?;

    if n == 1 {
        return Ok((d, z));
    }

    const MAX_QL_ITER: usize = 60;
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find smallest m >= l such that e[m] is negligible.
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > MAX_QL_ITER {
                return Err(EinavselError::ConvergenceFailure {
                    solver: String::from("linalg::symmetric_tridiagonal_eigen (tql2)"),
                    iterations: iter,
                    residual: e[l].abs(),
                });
            }

            // Wilkinson shift.
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut broke = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                // Accumulate eigenvectors.
                for k in 0..n {
                    let zk_i1 = z.data[k * n + (i + 1)];
                    let zk_i = z.data[k * n + i];
                    z.data[k * n + (i + 1)] = s * zk_i + c * zk_i1;
                    z.data[k * n + i] = c * zk_i - s * zk_i1;
                }
            }
            if !broke {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // Sort eigenvalues and corresponding eigenvector columns ascending.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));

    let mut d_sorted = vec![0.0; n];
    let mut z_sorted = Matrix::zeros(n, n)?;
    for (new_col, &old_col) in order.iter().enumerate() {
        d_sorted[new_col] = d[old_col];
        for row in 0..n {
            z_sorted.data[row * n + new_col] = z.data[row * n + old_col];
        }
    }

    Ok((d_sorted, z_sorted))
}

/// Compute all eigenvalues and eigenvectors of a dense real symmetric matrix via cyclic
/// Jacobi rotations, returning `(eigenvalues, eigenvectors)` sorted ascending.
pub fn symmetric_jacobi_eigen(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.rows();
    if n != a.cols() || n == 0 {
        return Err(EinavselError::dim_mismatch(
            "non-empty square symmetric matrix",
            format!("{}x{}", a.rows(), a.cols()),
        ));
    }

    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(EinavselError::non_finite("linalg::symmetric_jacobi_eigen"));
    }
    if n == 1 {
        return Ok((vec![a.data[0]], Matrix::identity(1)?));
    }

    let mut work = Matrix::zeros(n, n)?;
    let mut matrix_scale = 0.0_f64;
    for i in 0..n {
        let dii = a.data[i * n + i];
        work.data[i * n + i] = dii;
        if dii.abs() > matrix_scale {
            matrix_scale = dii.abs();
        }
        for j in (i + 1)..n {
            let avg = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            work.data[i * n + j] = avg;
            work.data[j * n + i] = avg;
            if avg.abs() > matrix_scale {
                matrix_scale = avg.abs();
            }
        }
    }
    if matrix_scale == 0.0 {
        return Ok((vec![0.0; n], Matrix::identity(n)?));
    }
    let mut v = Matrix::identity(n)?;

    let stop_tol = f64::EPSILON * (n as f64) * matrix_scale;
    let accept_tol = 1e-11 * matrix_scale;
    let max_sweeps = 100 * n * n;
    let mut off_norm = 0.0_f64;
    for _sweep in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = work.data[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        off_norm = max_off;
        if max_off <= stop_tol {
            break;
        }

        let app = work.data[p * n + p];
        let aqq = work.data[q * n + q];
        let apq = work.data[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        work.data[p * n + p] = app - t * apq;
        work.data[q * n + q] = aqq + t * apq;
        work.data[p * n + q] = 0.0;
        work.data[q * n + p] = 0.0;

        for k in 0..n {
            if k == p || k == q {
                continue;
            }
            let akp = work.data[k * n + p];
            let akq = work.data[k * n + q];
            let new_p = c * akp - s * akq;
            let new_q = s * akp + c * akq;
            work.data[k * n + p] = new_p;
            work.data[p * n + k] = new_p;
            work.data[k * n + q] = new_q;
            work.data[q * n + k] = new_q;
        }

        for k in 0..n {
            let vkp = v.data[k * n + p];
            let vkq = v.data[k * n + q];
            v.data[k * n + p] = c * vkp - s * vkq;
            v.data[k * n + q] = s * vkp + c * vkq;
        }
    }

    if off_norm > accept_tol {
        return Err(EinavselError::ConvergenceFailure {
            solver: String::from("linalg::symmetric_jacobi_eigen"),
            iterations: max_sweeps,
            residual: off_norm,
        });
    }

    let mut d = vec![0.0; n];
    for i in 0..n {
        d[i] = work.data[i * n + i];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));

    let mut d_sorted = vec![0.0; n];
    let mut v_sorted = Matrix::zeros(n, n)?;
    for (new_col, &old_col) in order.iter().enumerate() {
        d_sorted[new_col] = d[old_col];
        for row in 0..n {
            v_sorted.data[row * n + new_col] = v.data[row * n + old_col];
        }
    }

    Ok((d_sorted, v_sorted))
}
