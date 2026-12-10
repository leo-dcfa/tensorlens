//! Small dense `f32` primitives shared by the forward pass: matrix products, RMS normalisation,
//! activation functions and softmax.

use std::sync::atomic::{AtomicU8, Ordering};

use matrixmultiply::sgemm;
use rayon::prelude::*;

/// Which implementation of the `matmul` kernel slot is active.
///
/// `0` is the default: `matrixmultiply` for wide panels, a four-accumulator row reader for one row, and a
/// `bf16` copy of the weights where the tensor was stored in `bf16`. `1` is the plain triple-loop
/// reference. The three reduce in different orders, so switching the slot changes the last bits of a
/// product (speed and values differ slightly); the oracle's margins absorb it, and a short greedy
/// continuation keeps its tokens.
static MATMUL_IMPL: AtomicU8 = AtomicU8::new(0);

/// Which implementation of the `expert_matmul` kernel slot is active: the expert and head products, whose
/// weights are held as `bf16` bit patterns. `0` is the narrow row reader (or the blocked product for wide
/// panels), `1` the plain triple loop over the widened values.
static EXPERT_MATMUL_IMPL: AtomicU8 = AtomicU8::new(0);

/// The names of the available `expert_matmul` kernel implementations, in registry order.
pub const EXPERT_MATMUL_IMPLEMENTATIONS: [&str; 2] = ["blocked", "reference"];

/// The name of the active `expert_matmul` implementation.
pub fn expert_matmul_implementation() -> &'static str {
    EXPERT_MATMUL_IMPLEMENTATIONS[usize::from(EXPERT_MATMUL_IMPL.load(Ordering::Relaxed).min(1))]
}

/// Select the `expert_matmul` implementation by name. Returns false for an unknown name.
pub fn set_expert_matmul_implementation(name: &str) -> bool {
    match EXPERT_MATMUL_IMPLEMENTATIONS
        .iter()
        .position(|known| *known == name)
    {
        Some(index) => {
            EXPERT_MATMUL_IMPL.store(index as u8, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// The names of the available `matmul` kernel implementations, in registry order.
pub const MATMUL_IMPLEMENTATIONS: [&str; 2] = ["blocked", "reference"];

/// The name of the active `matmul` implementation.
pub fn matmul_implementation() -> &'static str {
    MATMUL_IMPLEMENTATIONS[usize::from(MATMUL_IMPL.load(Ordering::Relaxed).min(1))]
}

/// Select the `matmul` implementation by name. Returns false for an unknown name.
pub fn set_matmul_implementation(name: &str) -> bool {
    match MATMUL_IMPLEMENTATIONS
        .iter()
        .position(|known| *known == name)
    {
        Some(index) => {
            MATMUL_IMPL.store(index as u8, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// Panels this narrow (a single row: one token) use the row-read matvec instead of the blocked product.
///
/// With one row `matrixmultiply` spends its time packing the weight, while the matvec reads each weight
/// row once (measured: 0.162 s -> 0.016 s for a 2304 x 200058 product). Wider panels keep the blocked
/// product, whose tiled reduction is both faster and numerically closer to the reference's own matmul.
const NARROW_PANEL_ROWS: usize = 1;

/// One dot product, four independent accumulators over four-element groups.
///
/// Four partial sums let the compiler vectorise the multiply-adds and hide the latency of a single
/// dependency chain; the leftovers are added in order. This is the narrow-panel kernel, so its summation
/// order is what a one-row step produces.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let groups = a.len() / 4;
    for i in 0..groups {
        let j = i * 4;
        acc[0] += a[j] * b[j];
        acc[1] += a[j + 1] * b[j + 1];
        acc[2] += a[j + 2] * b[j + 2];
        acc[3] += a[j + 3] * b[j + 3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for i in groups * 4..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// A row-major dense matrix, `rows` outputs by `cols` inputs.
#[derive(Debug, Clone)]
pub struct Mat {
    /// Number of rows (outputs, for a projection weight).
    pub rows: usize,
    /// Number of columns (inputs, for a projection weight).
    pub cols: usize,
    /// The values, row major.
    pub data: Vec<f32>,
    /// The same values as `bf16` bit patterns, when the tensor was stored in `bf16`.
    ///
    /// A one-row product then reads half the bytes; the conversion is exact, so it produces the same
    /// values as the `f32` copy. Wider panels keep the `f32` copy and the blocked product.
    pub bf16: Option<Vec<u16>>,
}

impl Mat {
    /// Wrap data that is already in row-major layout.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            rows * cols,
            data.len(),
            "matrix shape does not match its data"
        );
        Self {
            rows,
            cols,
            data,
            bf16: None,
        }
    }

    /// The same matrix with a `bf16` copy kept for one-row products.
    pub fn with_bf16(rows: usize, cols: usize, data: Vec<f32>, bits: Vec<u16>) -> Self {
        assert_eq!(
            rows * cols,
            data.len(),
            "matrix shape does not match its data"
        );
        assert_eq!(bits.len(), data.len(), "the bf16 copy has the wrong length");
        Self {
            rows,
            cols,
            data,
            bf16: Some(bits),
        }
    }

    /// `x * w^T`: `x` is `rows x cols` row major.
    ///
    /// The product goes through the `matmul` kernel slot: the default uses the stored `bf16` copy for a
    /// single row (half the bytes, the same values) and the blocked product otherwise; the `reference`
    /// implementation always reads the `f32` copy.
    pub fn matmul_nt(&self, x: &[f32], rows: usize) -> Vec<f32> {
        if MATMUL_IMPL.load(Ordering::Relaxed) == 1 {
            return matmul_nt_reference(x, rows, self.cols, &self.data, self.rows);
        }
        match (&self.bf16, rows) {
            (Some(bits), 1) => matmul_nt_bf16(x, 1, self.cols, bits, self.rows),
            _ => matmul_nt_slice(x, rows, self.cols, &self.data, self.rows),
        }
    }
}

/// `c = a * b` for row-major `a` (`m x k`) and row-major `b` (`k x n`).
pub fn matmul_nn(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    assert!(a.len() >= m * k && b.len() >= k * n);
    // SAFETY: every pointer comes from a live slice with the strides and extents passed alongside it,
    // and the output does not overlap either input.
    unsafe {
        sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            0.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    c
}

/// `c = x * w^T`, for `x` (`rows x inner`) and a weight `w` of shape `[out, inner]`.
pub fn matmul_nt(x: &[f32], rows: usize, inner: usize, w: &Mat) -> Vec<f32> {
    matmul_nt_slice(x, rows, inner, &w.data, w.rows)
}

/// `c = x * w^T` for a weight given as a slice rather than a [`Mat`], `[out, inner]` row major.
///
/// Each output row is one dot product per input row, summed in ascending order of the inputs. The
/// narrow-panel path and the triple-loop reference therefore produce the same values; only the blocked
/// product (used for wide panels) reduces in its own order.
pub fn matmul_nt_slice(
    x: &[f32],
    rows: usize,
    inner: usize,
    w_data: &[f32],
    out: usize,
) -> Vec<f32> {
    if rows == 0 || out == 0 || inner == 0 {
        return vec![0.0f32; rows * out];
    }
    assert!(x.len() >= rows * inner && w_data.len() >= out * inner);
    match MATMUL_IMPL.load(Ordering::Relaxed) {
        1 => matmul_nt_reference(x, rows, inner, w_data, out),
        _ if rows <= NARROW_PANEL_ROWS => matmul_nt_rows(x, rows, inner, w_data, out),
        _ => matmul_nt_blocked(x, rows, inner, w_data, out),
    }
}

/// The blocked product, `matrixmultiply`'s `sgemm`.
fn matmul_nt_blocked(x: &[f32], rows: usize, inner: usize, w_data: &[f32], out: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; rows * out];
    // SAFETY: as in `matmul_nn`; `w` is read transposed through its strides.
    unsafe {
        sgemm(
            rows,
            inner,
            out,
            1.0,
            x.as_ptr(),
            inner as isize,
            1,
            w_data.as_ptr(),
            1,
            inner as isize,
            0.0,
            c.as_mut_ptr(),
            out as isize,
            1,
        );
    }
    c
}

/// The narrow-panel product: one sequential pass over the weights, one dot per (output, input row).
///
/// Outputs are split across threads, so each weight row is read once by one thread. The intermediate is
/// output-major and transposed at the end (a few thousand moves), which keeps the inner loop a plain
/// dot product.
fn matmul_nt_rows(x: &[f32], rows: usize, inner: usize, w_data: &[f32], out: usize) -> Vec<f32> {
    let mut scratch = vec![0.0f32; out * rows];
    scratch
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(o, cells)| {
            let weight = &w_data[o * inner..(o + 1) * inner];
            for (r, cell) in cells.iter_mut().enumerate() {
                *cell = dot(&x[r * inner..(r + 1) * inner], weight);
            }
        });
    if rows == 1 {
        return scratch;
    }
    let mut c = vec![0.0f32; rows * out];
    for o in 0..out {
        for r in 0..rows {
            c[r * out + o] = scratch[o * rows + r];
        }
    }
    c
}

/// The plain triple loop, for checking the other two against.
fn matmul_nt_reference(
    x: &[f32],
    rows: usize,
    inner: usize,
    w_data: &[f32],
    out: usize,
) -> Vec<f32> {
    let mut c = vec![0.0f32; rows * out];
    for r in 0..rows {
        let input = &x[r * inner..(r + 1) * inner];
        let output = &mut c[r * out..(r + 1) * out];
        for (o, value) in output.iter_mut().enumerate() {
            *value = dot(input, &w_data[o * inner..(o + 1) * inner]);
        }
    }
    c
}

/// One dot product against `bf16` weights, summed in ascending order (the reference path).
#[inline]
fn dot_bf16_plain(a: &[f32], b: &[u16]) -> f32 {
    let mut sum = 0.0f32;
    for (x, bits) in a.iter().zip(b) {
        sum += x * f32::from_bits(u32::from(*bits) << 16);
    }
    sum
}

/// `x * w^T` where every weight row is produced on demand by `expand(row, buffer)`.
///
/// This is the fused expert product: the stored (packed) weights are decoded one row at a time into a
/// per-thread `bf16` buffer and immediately consumed, so no decoded matrix is ever held and the bytes read
/// are the stored 4- or 8-bit values. The values are identical to `matmul_nt_bf16` on the same matrix,
/// because the expansion is `bf16`-exact and the dot has the same order.
pub fn matmul_nt_expanded<F>(
    x: &[f32],
    rows: usize,
    inner: usize,
    out: usize,
    expand: F,
) -> Vec<f32>
where
    F: Fn(usize, &mut [u16]) + Sync,
{
    if rows == 0 || out == 0 || inner == 0 {
        return vec![0.0f32; rows * out];
    }
    assert!(
        x.len() >= rows * inner,
        "matmul_nt_expanded: x is too small"
    );
    let reference = EXPERT_MATMUL_IMPL.load(Ordering::Relaxed) == 1;
    if rows == 1 {
        let mut c = vec![0.0f32; out];
        c.par_chunks_mut(1)
            .enumerate()
            .map_init(
                || vec![0u16; inner],
                |buffer, (row, cell)| {
                    expand(row, buffer);
                    cell[0] = if reference {
                        dot_bf16_plain(&x[..inner], buffer)
                    } else {
                        dot_bf16(&x[..inner], buffer)
                    };
                },
            )
            .collect::<Vec<()>>();
        return c;
    }
    let mut scratch = vec![0.0f32; out * rows];
    scratch
        .par_chunks_mut(rows)
        .enumerate()
        .map_init(
            || vec![0u16; inner],
            |buffer, (row, cells)| {
                expand(row, buffer);
                for (r, cell) in cells.iter_mut().enumerate() {
                    let input = &x[r * inner..(r + 1) * inner];
                    *cell = if reference {
                        dot_bf16_plain(input, buffer)
                    } else {
                        dot_bf16(input, buffer)
                    };
                }
            },
        )
        .collect::<Vec<()>>();
    let mut c = vec![0.0f32; rows * out];
    for o in 0..out {
        for r in 0..rows {
            c[r * out + o] = scratch[o * rows + r];
        }
    }
    c
}

/// One dot product against `bf16` weights held as raw bit patterns, four accumulators deep.
#[inline]
fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let mut acc = [0.0f32; 4];
    let groups = a.len() / 4;
    for i in 0..groups {
        let j = i * 4;
        acc[0] += a[j] * f32::from_bits(u32::from(b[j]) << 16);
        acc[1] += a[j + 1] * f32::from_bits(u32::from(b[j + 1]) << 16);
        acc[2] += a[j + 2] * f32::from_bits(u32::from(b[j + 2]) << 16);
        acc[3] += a[j + 3] * f32::from_bits(u32::from(b[j + 3]) << 16);
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for i in groups * 4..a.len() {
        sum += a[i] * f32::from_bits(u32::from(b[i]) << 16);
    }
    sum
}

/// `c = x * w^T` for a weight stored as `bf16` bit patterns, `[out, inner]` row major.
///
/// The expert matrices are held this way: every quantised expert value is exactly representable in
/// `bf16` (see `quant::decode_nvfp4_bf16`), so the cache is lossless and half the size of `f32`.
pub fn matmul_nt_bf16(x: &[f32], rows: usize, inner: usize, w: &[u16], out: usize) -> Vec<f32> {
    if rows == 0 || out == 0 || inner == 0 {
        return vec![0.0f32; rows * out];
    }
    assert!(
        x.len() >= rows * inner && w.len() >= out * inner,
        "matmul_nt_bf16: operands are too small"
    );
    if EXPERT_MATMUL_IMPL.load(Ordering::Relaxed) == 1 {
        // The plain triple loop over the widened values, for checking the fast paths.
        let mut c = vec![0.0f32; rows * out];
        for r in 0..rows {
            let input = &x[r * inner..(r + 1) * inner];
            for o in 0..out {
                let weight = &w[o * inner..(o + 1) * inner];
                let mut sum = 0.0f32;
                for i in 0..inner {
                    sum += input[i] * f32::from_bits(u32::from(weight[i]) << 16);
                }
                c[r * out + o] = sum;
            }
        }
        return c;
    }
    if rows == 1 {
        let mut c = vec![0.0f32; out];
        c.par_chunks_mut(1).enumerate().for_each(|(o, cell)| {
            cell[0] = dot_bf16(&x[..inner], &w[o * inner..(o + 1) * inner]);
        });
        return c;
    }
    let mut scratch = vec![0.0f32; out * rows];
    scratch
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(o, cells)| {
            let weight = &w[o * inner..(o + 1) * inner];
            for (r, cell) in cells.iter_mut().enumerate() {
                *cell = dot_bf16(&x[r * inner..(r + 1) * inner], weight);
            }
        });
    let mut c = vec![0.0f32; rows * out];
    for o in 0..out {
        for r in 0..rows {
            c[r * out + o] = scratch[o * rows + r];
        }
    }
    c
}

/// Root-mean-square normalisation over the last axis, with an optional learned gain.
///
/// `x` is `rows x dim` row major; the result has the same shape.
pub fn rms_norm(x: &[f32], rows: usize, dim: usize, weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        let src = &x[row * dim..(row + 1) * dim];
        let mut sum = 0.0f32;
        for value in src {
            sum += value * value;
        }
        let scale = 1.0 / (sum / dim as f32 + eps).sqrt();
        let dst = &mut out[row * dim..(row + 1) * dim];
        match weight {
            Some(gain) => {
                for i in 0..dim {
                    dst[i] = src[i] * scale * gain[i];
                }
            }
            None => {
                for i in 0..dim {
                    dst[i] = src[i] * scale;
                }
            }
        }
    }
    out
}

/// The logistic sigmoid.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// In-place softmax over `values`, skipping entries that are negative infinity.
pub fn softmax_in_place(values: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for value in values.iter() {
        if *value > max {
            max = *value;
        }
    }
    if !max.is_finite() {
        // Every entry was masked out; leave zeros so the caller sees a neutral distribution.
        for value in values.iter_mut() {
            *value = 0.0;
        }
        return;
    }
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        let e = (*value - max).exp();
        *value = e;
        sum += e;
    }
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

/// The error function, to about 1e-15: the Taylor series near zero, the continued fraction of `erfc`
/// further out.
pub fn erf(x: f64) -> f64 {
    let magnitude = x.abs();
    if magnitude < 2.0 {
        // erf(x) = 2/sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = magnitude;
        let mut sum = magnitude;
        for n in 1..60 {
            term *= -magnitude * magnitude / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        return (sum * std::f64::consts::FRAC_2_SQRT_PI).copysign(x);
    }
    if magnitude > 6.0 {
        return 1.0f64.copysign(x);
    }
    // erfc(x) = exp(-x^2)/sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))), evaluated from the tail.
    let mut fraction = magnitude;
    for k in (1..=80).rev() {
        fraction = magnitude + (k as f64 / 2.0) / fraction;
    }
    let erfc = (-magnitude * magnitude).exp() / (fraction * std::f64::consts::PI.sqrt());
    (1.0 - erfc).copysign(x)
}

/// The exact GELU, `x * Phi(x)`.
pub fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// The tanh approximation of GELU that GPT-2 was trained with (`gelu_new`):
/// `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`.
pub fn gelu_tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    (0.5 * x * (1.0 + inner.tanh())) as f32
}

/// Layer norm over the last axis: `(x - mean) / sqrt(variance + eps) * weight + bias`.
pub fn layer_norm(x: &[f32], dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(dim) {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        out.extend(
            row.iter()
                .zip(weight.iter().zip(bias))
                .map(|(v, (w, b))| (v - mean) * scale * w + b),
        );
    }
    out
}

/// The L2 norm of a slice.
pub fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_gelu_match_known_values() {
        // Reference values to 15 digits.
        for (x, expected) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (1.999, 0.995_301_556_651_370_5),
            (2.001, 0.995_342_890_718_524_7),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (5.0, 0.999_999_999_998_462_5),
        ] {
            assert!((erf(x) - expected).abs() < 1e-13, "erf({x}) = {}", erf(x));
            assert!((erf(-x) + expected).abs() < 1e-13);
        }
        assert!((gelu(1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((gelu(-1.0) + 0.158_655_25).abs() < 1e-6);
        assert_eq!(gelu(0.0), 0.0);
        assert!(gelu(-20.0).abs() < 1e-12);
        assert_eq!(gelu(20.0), 20.0);
    }

    #[test]
    fn layer_norm_centres_scales_and_shifts() {
        let out = layer_norm(&[1.0, 2.0, 3.0, 4.0], 4, &[1.0; 4], &[0.0; 4], 0.0);
        let expected = [-1.341_640_8, -0.447_213_6, 0.447_213_6, 1.341_640_8];
        for (got, want) in out.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6);
        }
        let shifted = layer_norm(&[1.0, 3.0], 2, &[2.0, 2.0], &[1.0, 1.0], 0.0);
        assert_eq!(shifted, vec![-1.0, 3.0]);
    }

    #[test]
    fn matrix_products_agree() {
        // a = [[1, 2], [3, 4]], b (weight) = [[5, 6], [7, 8]] -> x * w^T = [[17, 23], [39, 53]]
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let w = Mat::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let got = matmul_nt(&x, 2, 2, &w);
        assert_eq!(got, vec![17.0, 23.0, 39.0, 53.0]);
        // Same product through matmul_nn with the transposed weight.
        let wt = vec![5.0, 7.0, 6.0, 8.0];
        assert_eq!(matmul_nn(&x, 2, 2, &wt, 2), got);
    }

    #[test]
    fn matrix_products_handle_the_attention_widths() {
        // The argument order of `sgemm` is (m, k, n); a mix-up here reads out of bounds.
        let rows = 5;
        let inner = 2304;
        let x: Vec<f32> = (0..rows * inner).map(|i| (i % 7) as f32 * 0.01).collect();
        for out in [24usize, 384, 1024, 3072] {
            let w = Mat::new(out, inner, vec![0.5; out * inner]);
            let y = matmul_nt(&x, rows, inner, &w);
            assert_eq!(y.len(), rows * out);
            let expected: f32 = (0..inner).map(|i| (i % 7) as f32 * 0.01 * 0.5).sum();
            assert!(
                (y[0] - expected).abs() < 1e-2 * expected.abs().max(1.0),
                "out {out}"
            );
        }
    }

    #[test]
    fn rms_norm_matches_its_definition() {
        let x = vec![3.0, 4.0];
        let got = rms_norm(&x, 1, 2, Some(&[2.0, 2.0]), 1e-6);
        let scale = 1.0 / (12.5f32 + 1e-6).sqrt();
        assert!((got[0] - 6.0 * scale).abs() < 1e-5);
        assert!((got[1] - 8.0 * scale).abs() < 1e-5);
    }

    #[test]
    fn softmax_sums_to_one_and_ignores_masks() {
        let mut values = vec![0.0, f32::NEG_INFINITY, 2.0];
        softmax_in_place(&mut values);
        assert!((values.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(values[1], 0.0);
        assert!(values[2] > values[0]);
    }
}
