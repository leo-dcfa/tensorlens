//! Storage formats of the Inkling 2 Mini checkpoint and their conversion to `f32`.
//!
//! The checkpoint keeps most matrices in `BF16`. The routed experts are stored quantised: `NVFP4` for
//! layers 0-19 and `MXFP8` for layers 20-23. This module holds the pure decoders (bytes in, `f32` out)
//! and the activation quantisers the reference implementation applies before each expert product.
//! Nothing here touches files or the model; `weights` and `inkling` feed it slices.

use anyhow::{bail, Result};
use rayon::prelude::*;

/// The storage formats this engine can decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// 32-bit IEEE float.
    F32,
    /// 16-bit IEEE half float.
    F16,
    /// 16-bit brain float (the upper half of an `f32`).
    Bf16,
    /// 8-bit E4M3 float (`float8_e4m3fn`).
    F8E4M3,
    /// Raw bytes, used for packed `NVFP4` codes and `MXFP8` (ue8m0) block scales.
    U8,
}

impl Format {
    /// Parse the name a safetensors header uses for this format.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Format::F32),
            "F16" => Some(Format::F16),
            "BF16" => Some(Format::Bf16),
            "F8_E4M3" => Some(Format::F8E4M3),
            // `BOOL` is one byte per element too: GPT-2 checkpoints carry their causal masks as buffers.
            "U8" | "I8" | "BOOL" => Some(Format::U8),
            _ => None,
        }
    }

    /// Number of bytes one element occupies on disk.
    pub fn size(self) -> usize {
        match self {
            Format::F32 => 4,
            Format::F16 | Format::Bf16 => 2,
            Format::F8E4M3 | Format::U8 => 1,
        }
    }

    /// The format's name as written in the checkpoint header.
    pub fn name(self) -> &'static str {
        match self {
            Format::F32 => "F32",
            Format::F16 => "F16",
            Format::Bf16 => "BF16",
            Format::F8E4M3 => "F8_E4M3",
            Format::U8 => "U8",
        }
    }
}

/// Widen the upper 16 bits of a brain float to `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Decode one `float8_e4m3fn` byte to `f32`.
///
/// The encoding has 4 exponent bits (bias 7), 3 mantissa bits, subnormals at `m * 2^-9`, a largest
/// magnitude of 448 and a single NaN pattern (`0x7f`, also `0xff`).
pub fn f8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    if exp == 0x0f && mantissa == 7.0 {
        return f32::NAN;
    }
    let magnitude = if exp == 0 {
        mantissa * (2.0f32).powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * (2.0f32).powi(exp - 7)
    };
    sign * magnitude
}

/// The value of a 3-bit `e2m1` code (`0..8`): `0, .5, 1, 1.5, 2, 3, 4, 6`.
pub const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The value of one packed `NVFP4` element: three magnitude bits and a sign bit in a nibble.
pub fn e2m1_to_f32(code: u8) -> f32 {
    let value = E2M1_VALUES[usize::from(code & 0x07)];
    if code & 0x08 != 0 {
        -value
    } else {
        value
    }
}

/// The value of an `MXFP8` (ue8m0) block scale byte: a biased power of two.
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    match byte {
        // Subnormal power of two, and the NaN pattern.
        0 => (2.0f32).powi(-127),
        0xff => f32::NAN,
        e => (2.0f32).powi(i32::from(e) - 127),
    }
}

/// Decode `count` densely stored elements (no block scales) to `f32`.
pub fn decode_dense(bytes: &[u8], format: Format, count: usize) -> Result<Vec<f32>> {
    let size = format.size();
    let needed = count
        .checked_mul(size)
        .ok_or_else(|| anyhow::anyhow!("tensor size overflow"))?;
    if bytes.len() < needed {
        bail!(
            "decoder needs {needed} bytes for {count} elements, got {}",
            bytes.len()
        );
    }
    let mut out = Vec::with_capacity(count);
    match format {
        Format::F32 => {
            for chunk in bytes[..needed].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
        }
        Format::F16 => {
            for chunk in bytes[..needed].as_chunks::<2>().0 {
                out.push(half::f16::from_bits(u16::from_le_bytes(*chunk)).to_f32());
            }
        }
        Format::Bf16 => {
            for chunk in bytes[..needed].as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
        Format::F8E4M3 => out.extend(bytes[..needed].iter().map(|b| f8_e4m3_to_f32(*b))),
        Format::U8 => out.extend(bytes[..needed].iter().map(|b| f32::from(*b))),
    }
    Ok(out)
}

/// Decode a `rows x cols` `NVFP4` matrix.
///
/// `codes` holds two `e2m1` elements per byte, the even column in the low nibble and the odd column in
/// the high nibble. `scales` holds one `float8_e4m3` block scale per 16 input columns, row major. The
/// returned value is `e2m1 * scale * outer`, where `outer` is the per-expert (or per-tensor) outer
/// scale the checkpoint stores separately.
pub fn decode_nvfp4(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    outer: f32,
) -> Result<Vec<f32>> {
    if !cols.is_multiple_of(16) {
        bail!("nvfp4 columns {cols} are not a multiple of 16");
    }
    if codes.len() < rows * cols / 2 || scales.len() < rows * (cols / 16) {
        bail!("nvfp4 buffer too small for {rows}x{cols}");
    }
    let blocks = cols / 16;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let code_row = &codes[row * (cols / 2)..(row + 1) * (cols / 2)];
        let scale_row = &scales[row * blocks..(row + 1) * blocks];
        for (block, scale_byte) in scale_row.iter().enumerate() {
            let scale = f8_e4m3_to_f32(*scale_byte) * outer;
            let code = &code_row[block * 8..block * 8 + 8];
            for (i, byte) in code.iter().enumerate() {
                dst[block * 16 + 2 * i] = e2m1_to_f32(byte & 0x0f) * scale;
                dst[block * 16 + 2 * i + 1] = e2m1_to_f32(byte >> 4) * scale;
            }
        }
    });
    Ok(out)
}

/// Decode a `rows x cols` `NVFP4` matrix to `bf16` (as raw bit patterns), without the outer scale.
///
/// Every value is `e2m1 * e4m3 scale`: at most seven significant bits, so `bf16` holds it exactly. The
/// per-expert outer scale is applied to the matmul result, as the reference does, so storing the
/// matrix without it keeps the cache lossless and halves its bytes.
pub fn decode_nvfp4_bf16(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    if !cols.is_multiple_of(16) {
        bail!("nvfp4 columns {cols} are not a multiple of 16");
    }
    if codes.len() < rows * cols / 2 || scales.len() < rows * (cols / 16) {
        bail!("nvfp4 buffer too small for {rows}x{cols}");
    }
    let blocks = cols / 16;
    let mut out = vec![0u16; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let code_row = &codes[row * (cols / 2)..(row + 1) * (cols / 2)];
        let scale_row = &scales[row * blocks..(row + 1) * blocks];
        for (block, scale_byte) in scale_row.iter().enumerate() {
            let scale = f8_e4m3_to_f32(*scale_byte);
            let code = &code_row[block * 8..block * 8 + 8];
            for (i, byte) in code.iter().enumerate() {
                dst[block * 16 + 2 * i] =
                    half::bf16::from_f32(e2m1_to_f32(byte & 0x0f) * scale).to_bits();
                dst[block * 16 + 2 * i + 1] =
                    half::bf16::from_f32(e2m1_to_f32(byte >> 4) * scale).to_bits();
            }
        }
    });
    Ok(out)
}

/// Decode a `rows x cols` `MXFP8` matrix to `bf16` (as raw bit patterns).
///
/// `e4m3 * 2^k` has at most four mantissa bits, so `bf16` holds every value exactly.
pub fn decode_mxfp8_bf16(
    values: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    if !cols.is_multiple_of(32) {
        bail!("mxfp8 columns {cols} are not a multiple of 32");
    }
    if values.len() < rows * cols || scales.len() < rows * (cols / 32) {
        bail!("mxfp8 buffer too small for {rows}x{cols}");
    }
    let groups = cols / 32;
    let mut out = vec![0u16; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let value_row = &values[row * cols..(row + 1) * cols];
        let scale_row = &scales[row * groups..(row + 1) * groups];
        for (group, scale_byte) in scale_row.iter().enumerate() {
            let scale = ue8m0_to_f32(*scale_byte);
            for i in 0..32 {
                dst[group * 32 + i] =
                    half::bf16::from_f32(f8_e4m3_to_f32(value_row[group * 32 + i]) * scale)
                        .to_bits();
            }
        }
    });
    Ok(out)
}

/// Decode a `rows x cols` `MXFP8` matrix.
///
/// `values` holds one `float8_e4m3` per element, row major. `scales` holds one ue8m0 exponent per 32
/// input columns, row major.
pub fn decode_mxfp8(values: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    if !cols.is_multiple_of(32) {
        bail!("mxfp8 columns {cols} are not a multiple of 32");
    }
    if values.len() < rows * cols || scales.len() < rows * (cols / 32) {
        bail!("mxfp8 buffer too small for {rows}x{cols}");
    }
    let groups = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let value_row = &values[row * cols..(row + 1) * cols];
        let scale_row = &scales[row * groups..(row + 1) * groups];
        for (group, scale_byte) in scale_row.iter().enumerate() {
            let scale = ue8m0_to_f32(*scale_byte);
            for i in 0..32 {
                dst[group * 32 + i] = f8_e4m3_to_f32(value_row[group * 32 + i]) * scale;
            }
        }
    });
    Ok(out)
}

/// Round to nearest, ties to even, as MLX's `round` does.
pub fn round_half_even(x: f32) -> f32 {
    let trunc = x.trunc();
    let frac = x - trunc;
    if frac.abs() == 0.5 {
        if (trunc / 2.0).fract() == 0.0 {
            trunc
        } else {
            trunc + frac.signum()
        }
    } else {
        x.round()
    }
}

/// Round `x` to the nearest `float8_e4m3` value, as the reference's software encoder does
/// (clamped to 448 and rounded to a step set by the binary exponent of `|x|`).
fn round_e4m3(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let magnitude = x.abs().min(448.0);
    let unit =
        (2.0f32).powi((-9).max((magnitude.max((2.0f32).powi(-6)).log2().floor() as i32) - 3));
    let rounded = round_half_even(magnitude / unit) * unit;
    if x.is_sign_negative() {
        -rounded
    } else {
        rounded
    }
}

/// Round `x` to the nearest `e2m1` value (ties to even, saturating at 6).
fn round_e2m1(x: f32) -> f32 {
    let a = x.abs();
    let mut code = 0usize;
    if a > 0.25 {
        code += 1;
    }
    if a >= 0.75 {
        code += 1;
    }
    if a > 1.25 {
        code += 1;
    }
    if a >= 1.75 {
        code += 1;
    }
    if a > 2.5 {
        code += 1;
    }
    if a >= 3.5 {
        code += 1;
    }
    if a > 5.0 {
        code += 1;
    }
    let value = E2M1_VALUES[code];
    if x.is_sign_negative() {
        -value
    } else {
        value
    }
}

/// Quantise activation rows to the format the experts were trained with.
///
/// `x` is `rows x cols` row major. Returns the rounded values (still `f32`; they are exactly the
/// values the quantised format represents) and, for `NVFP4`, the per-row outer scale the product is
/// multiplied by afterwards. `MXFP8` returns outer scales of 1.
pub fn quantize_activations(
    x: &[f32],
    rows: usize,
    cols: usize,
    format: ExpertFormat,
) -> (Vec<f32>, Vec<f32>) {
    match format {
        ExpertFormat::NvFp4 => quantize_nvfp4(x, rows, cols),
        ExpertFormat::MxFp8 => quantize_mxfp8(x, rows, cols),
    }
}

/// Whether to keep the 6.0-based encoding when the two reconstruction errors tie.
///
/// The reference writes `error4 < error6 ? four : six` (and its Metal kernel `be < ae ? b : a`), so an
/// exact tie — and a NaN error, since every comparison with NaN is false — keeps the **6-based**
/// candidate. Reversing this would make the reference backend disagree with the model it checks.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn keep_six(error4: f32, error6: f32) -> bool {
    // Written as the negation of `<` rather than `>=` so that a NaN error keeps the 6-based candidate,
    // exactly as the reference's ternary does.
    !(error4 < error6)
}

/// Encode one 16-element block with a `limit`-based e4m3 block scale, returning the values and their
/// summed absolute reconstruction error.
fn nvfp4_block(
    values: &[f32],
    limit: f32,
    high: f32,
    encoder: f32,
    row_outer: f32,
) -> ([f32; 16], f32) {
    let scale = round_e4m3(high * (encoder / limit));
    let divisor = scale * row_outer;
    let rounder = if divisor != 0.0 { divisor } else { 1.0 };
    let mut candidate = [0.0f32; 16];
    let mut error = 0.0f32;
    for (i, value) in values.iter().enumerate() {
        let rounded = round_e2m1(value / rounder) * scale;
        candidate[i] = rounded;
        error += (rounded * row_outer - value).abs();
    }
    (candidate, error)
}

/// Quantise activation rows the way the reference does for `NVFP4` experts.
///
/// Each row gets a global scale `peak / 1536`. Each 16-element block is encoded twice, with a 6.0- and
/// a 4.0-based e4m3 block scale, and the encoding with the smaller absolute reconstruction error is
/// kept (the 6-based one on an exact tie, as in the reference).
fn quantize_nvfp4(x: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * cols];
    let mut outer = vec![0.0f32; rows];
    for row in 0..rows {
        let src = &x[row * cols..(row + 1) * cols];
        let dst = &mut out[row * cols..(row + 1) * cols];
        let peak = src.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let row_outer = peak / 1536.0;
        outer[row] = row_outer;
        let encoder = if peak > 0.0 { 1536.0 / peak } else { 0.0 };
        for block in 0..cols / 16 {
            let values = &src[block * 16..block * 16 + 16];
            let high = values.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let (four, error4) = nvfp4_block(values, 4.0, high, encoder, row_outer);
            let (six, error6) = nvfp4_block(values, 6.0, high, encoder, row_outer);
            let chosen = if keep_six(error4, error6) { six } else { four };
            dst[block * 16..block * 16 + 16].copy_from_slice(&chosen);
        }
    }
    (out, outer)
}

/// Quantise activation rows the way the reference does for `MXFP8` experts: one power-of-two block
/// scale per 32 columns, rounding up so the largest magnitude never saturates.
fn quantize_mxfp8(x: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let src = &x[row * cols..(row + 1) * cols];
        let dst = &mut out[row * cols..(row + 1) * cols];
        for group in 0..cols / 32 {
            let values = &src[group * 32..group * 32 + 32];
            let high = values.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let scale = if high > 0.0 {
                (2.0f32).powf((high / 448.0).log2().ceil())
            } else {
                1.0
            };
            for (i, value) in values.iter().enumerate() {
                dst[group * 32 + i] = round_e4m3(value / scale) * scale;
            }
        }
    }
    (out, vec![1.0; rows])
}

/// Which quantisation the experts of a layer store, and which format their inputs are quantised to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    /// Four-bit `e2m1` elements with `float8_e4m3` block scales and a per-expert outer scale.
    NvFp4,
    /// Eight-bit `e4m3` elements with ue8m0 block scales.
    MxFp8,
}

impl ExpertFormat {
    /// Parse the `compute_dtype` of a quantisation group in `hf_quant_config.json`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "nvfp4" => Some(ExpertFormat::NvFp4),
            "mxfp8" => Some(ExpertFormat::MxFp8),
            _ => None,
        }
    }

    /// The block size (in input columns) of the format's block scales.
    pub fn block(&self) -> usize {
        match self {
            ExpertFormat::NvFp4 => 16,
            ExpertFormat::MxFp8 => 32,
        }
    }

    /// A short name for reports.
    pub fn name(self) -> &'static str {
        match self {
            ExpertFormat::NvFp4 => "nvfp4",
            ExpertFormat::MxFp8 => "mxfp8",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_widens_the_upper_half() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn f8_e4m3_decodes_known_values() {
        assert_eq!(f8_e4m3_to_f32(0x00), 0.0);
        // 0b0_0111_000 = 1.0 (exponent 7, mantissa 0).
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        // 0b0_0111_100 = 1.5.
        assert_eq!(f8_e4m3_to_f32(0x3c), 1.5);
        // Largest finite value.
        assert_eq!(f8_e4m3_to_f32(0x7e), 448.0);
        // Smallest subnormal.
        assert_eq!(f8_e4m3_to_f32(0x01), (2.0f32).powi(-9));
        assert!(f8_e4m3_to_f32(0x7f).is_nan());
        assert_eq!(f8_e4m3_to_f32(0xb8), -1.0);
    }

    #[test]
    fn e2m1_codes_round_trip() {
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (code, value) in values.iter().enumerate() {
            assert_eq!(e2m1_to_f32(code as u8), *value);
        }
        // The top bit of the nibble is a sign bit.
        assert_eq!(e2m1_to_f32(0x8f), -6.0);
        assert_eq!(e2m1_to_f32(0x89), -0.5);
    }

    #[test]
    fn ue8m0_is_a_biased_power_of_two() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(0), (2.0f32).powi(-127));
    }

    #[test]
    fn dense_decoders_read_little_endian() {
        let f32_bytes: Vec<u8> = [1.0f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            decode_dense(&f32_bytes, Format::F32, 2).unwrap(),
            vec![1.0, -2.0]
        );
        // bf16 1.0 = 0x3f80
        assert_eq!(
            decode_dense(&[0x80, 0x3f], Format::Bf16, 1).unwrap(),
            vec![1.0]
        );
        assert!(decode_dense(&[0u8; 3], Format::Bf16, 2).is_err());
    }

    #[test]
    fn nvfp4_nibble_order_and_block_scales() {
        // One row, two blocks (32 columns). Even columns take the low nibble.
        // Block 0: all 1.5 (code 3) in low nibbles, all -0.5 (code 9) in high nibbles.
        let mut codes = vec![0u8; 16];
        for (b, byte) in codes.iter_mut().enumerate() {
            *byte = if b < 8 { 0x93 } else { 0x00 };
        }
        // Block 0 scale 1.0, block 1 scale 2.0.
        let scales = vec![0x38, 0x40];
        let got = decode_nvfp4(&codes, &scales, 1, 32, 1.0).unwrap();
        for (col, value) in got.iter().take(16).enumerate() {
            assert_eq!(*value, if col.is_multiple_of(2) { 1.5 } else { -0.5 });
        }
        assert!(got[16..].iter().all(|value| *value == 0.0));
        // Outer scale multiplies every value.
        let got = decode_nvfp4(&codes, &scales, 1, 32, 2.0).unwrap();
        assert_eq!(got[0], 3.0);
        assert!(decode_nvfp4(&codes, &scales, 1, 24, 1.0).is_err());
    }

    #[test]
    fn mxfp8_block_scales() {
        // One row of 32 columns: all e4m3 1.0, scale exponent 128 = 2.
        let values = vec![0x38u8; 32];
        let scales = vec![128u8];
        let got = decode_mxfp8(&values, &scales, 1, 32).unwrap();
        assert!(got.iter().all(|v| (*v - 2.0).abs() < 1e-7));
    }

    #[test]
    fn the_bf16_expert_decoders_are_lossless() {
        // NVFP4: e2m1 codes (<= 3 mantissa bits) times an e4m3 scale (4 bits) fits bf16 exactly.
        let mut codes = vec![0u8; 16];
        for (b, byte) in codes.iter_mut().enumerate() {
            *byte = if b < 8 { 0x9d } else { 0x37 };
        }
        let scales = vec![0x38u8, 0x40];
        let wide = decode_nvfp4(&codes, &scales, 1, 32, 1.0).unwrap();
        let narrow = decode_nvfp4_bf16(&codes, &scales, 1, 32).unwrap();
        for (a, b) in wide.iter().zip(&narrow) {
            assert_eq!(
                *a,
                half::bf16::from_bits(*b).to_f32(),
                "nvfp4 value lost in bf16"
            );
        }
        // MXFP8: an e4m3 value times a power of two also fits.
        let values: Vec<u8> = (0..32).map(|i| 0x30 + (i % 8) as u8).collect();
        let mscales = vec![129u8];
        let wide = decode_mxfp8(&values, &mscales, 1, 32).unwrap();
        let narrow = decode_mxfp8_bf16(&values, &mscales, 1, 32).unwrap();
        for (a, b) in wide.iter().zip(&narrow) {
            assert_eq!(
                *a,
                half::bf16::from_bits(*b).to_f32(),
                "mxfp8 value lost in bf16"
            );
        }
    }

    #[test]
    fn rounding_is_half_to_even() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(-1.5), -2.0);
        assert_eq!(round_half_even(0.6), 1.0);
    }

    #[test]
    fn e2m1_thresholds_match_the_reference() {
        assert_eq!(round_e2m1(0.25), 0.0);
        assert_eq!(round_e2m1(0.3), 0.5);
        assert_eq!(round_e2m1(0.75), 1.0);
        assert_eq!(round_e2m1(1.25), 1.0);
        assert_eq!(round_e2m1(1.3), 1.5);
        assert_eq!(round_e2m1(2.5), 2.0);
        assert_eq!(round_e2m1(2.6), 3.0);
        assert_eq!(round_e2m1(5.0), 4.0);
        assert_eq!(round_e2m1(-5.1), -6.0);
    }

    #[test]
    fn nvfp4_activation_quantisation_keeps_a_row_outer_scale() {
        let x = vec![
            1.0f32, -1.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let (values, outer) = quantize_nvfp4(&x, 1, 16);
        assert!((outer[0] - 1.0 / 1536.0).abs() < 1e-9);
        // The stored values are code * block scale; the row outer scale is applied afterwards.
        assert!((values[0] * outer[0] - 1.0).abs() < 0.05);
        assert!((values[1] * outer[0] + 1.0).abs() < 0.05);
    }

    #[test]
    fn the_fp4_block_scale_keeps_the_six_based_encoding_on_a_tie() {
        // The reference is `error4 < error6 ? four : six`, so a tie keeps six; NaN compares false.
        assert!(keep_six(0.0, 0.0));
        assert!(keep_six(f32::NAN, 0.0));
        assert!(keep_six(0.0, f32::NAN));
        assert!(
            keep_six(1.0, 0.5),
            "the 6-based encoding has the larger error"
        );
        assert!(
            !keep_six(0.5, 1.0),
            "the 4-based encoding wins when it is better"
        );
        // A tie reached through the block encoder itself: both candidates are exact, so a zero-error
        // block of zeros ties, and the 6-based scale (also zero) is the one kept without NaN.
        let block = [0.0f32; 16];
        let (values, error) = nvfp4_block(&block, 4.0, 0.0, 0.0, 0.0);
        assert_eq!(error, 0.0);
        assert!(values.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn an_fp4_block_with_a_non_finite_value_reports_a_non_finite_error() {
        // A NaN input makes the block's reconstruction error NaN. The reference's rule then keeps the
        // 6-based candidate (every comparison with NaN is false), whose finite elements are still
        // encoded; the old "first best error wins" loop instead threw the whole block away and left
        // zeros. The error field is what tells a caller the block was not quantisable.
        let mut block = [0.0f32; 16];
        block[0] = 1.0;
        block[3] = f32::NAN;
        let (_, error4) = nvfp4_block(&block, 4.0, 1.0, 1536.0, 1.0 / 1536.0);
        let (six, error6) = nvfp4_block(&block, 6.0, 1.0, 1536.0, 1.0 / 1536.0);
        assert!(error4.is_nan() && error6.is_nan(), "{error4} {error6}");
        assert!(keep_six(error4, error6));
        assert!(six[0] > 0.0, "the finite elements are still encoded");
        assert_eq!(
            six[3], 0.0,
            "e2m1 maps a non-finite value to zero, as the reference does"
        );
    }

    #[test]
    fn mxfp8_activation_quantisation_uses_a_power_of_two() {
        let x = vec![3.0f32; 32];
        let (values, _) = quantize_mxfp8(&x, 1, 32);
        // 3/448 -> ceil(log2) = -7 -> scale 2^-7.
        let scale = (2.0f32).powi(-7);
        assert!((values[0] - 3.0).abs() <= scale);
    }
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    fn sample_row(cols: usize) -> Vec<f32> {
        (0..cols)
            .map(|i| {
                let x = i as f32;
                (0.7 * x.sin() + 0.3 * (x * 0.13).cos()) * (1.0 + 0.05 * x)
            })
            .collect()
    }

    #[test]
    fn nvfp4_activation_roundtrip_is_close() {
        let cols = 2304;
        let original = sample_row(cols);
        let (values, outer) = quantize_nvfp4(&original, 1, cols);
        let mut error = 0.0f64;
        let mut total = 0.0f64;
        for i in 0..cols {
            let reconstructed = f64::from(values[i]) * f64::from(outer[0]);
            error += (reconstructed - f64::from(original[i])).powi(2);
            total += f64::from(original[i]).powi(2);
        }
        let relative = (error / total).sqrt();
        assert!(
            relative < 0.15,
            "nvfp4 activation roundtrip error {relative}"
        );
    }

    #[test]
    fn mxfp8_activation_roundtrip_is_close() {
        let cols = 2304;
        let original = sample_row(cols);
        let (values, _) = quantize_mxfp8(&original, 1, cols);
        let mut error = 0.0f64;
        let mut total = 0.0f64;
        for i in 0..cols {
            error += (f64::from(values[i]) - f64::from(original[i])).powi(2);
            total += f64::from(original[i]).powi(2);
        }
        let relative = (error / total).sqrt();
        assert!(
            relative < 0.1,
            "mxfp8 activation roundtrip error {relative}"
        );
    }
}

/// Decode one matrix row (`cols` values) of a quantised expert matrix into `bf16` bit patterns.
///
/// `codes` and `scales` are that row's stored bytes: packed `e2m1` pairs and one `e4m3` block scale per
/// 16 columns for `NVFP4`, one `e4m3` value per element and one ue8m0 exponent per 32 columns for `MXFP8`.
/// The outer scale is not applied here; it multiplies the product afterwards. `dst` must hold `cols`
/// values.
pub fn decode_row_bf16(
    format: ExpertFormat,
    codes: &[u8],
    scales: &[u8],
    cols: usize,
    dst: &mut [u16],
) {
    debug_assert!(dst.len() >= cols);
    match format {
        ExpertFormat::NvFp4 => {
            for block in 0..cols.div_ceil(16) {
                let scale = f8_e4m3_to_f32(scales[block]);
                let code = &codes[block * 8..block * 8 + 8];
                let start = block * 16;
                for (i, byte) in code.iter().enumerate() {
                    if start + 2 * i + 1 >= cols {
                        break;
                    }
                    dst[start + 2 * i] =
                        half::bf16::from_f32(e2m1_to_f32(byte & 0x0f) * scale).to_bits();
                    dst[start + 2 * i + 1] =
                        half::bf16::from_f32(e2m1_to_f32(byte >> 4) * scale).to_bits();
                }
            }
        }
        ExpertFormat::MxFp8 => {
            for (group, exponent) in scales.iter().take(cols.div_ceil(32)).enumerate() {
                let scale = ue8m0_to_f32(*exponent);
                for i in 0..32 {
                    let index = group * 32 + i;
                    if index >= cols {
                        break;
                    }
                    dst[index] =
                        half::bf16::from_f32(f8_e4m3_to_f32(codes[index]) * scale).to_bits();
                }
            }
        }
    }
}

#[cfg(test)]
mod row_tests {
    use super::*;

    #[test]
    fn decoding_a_row_matches_decoding_the_matrix() {
        // A 3 x 32 NVFP4 matrix, decoded as a matrix and row by row.
        let rows = 3;
        let cols = 32;
        let codes: Vec<u8> = (0..rows * cols / 2).map(|i| (i * 7 + 3) as u8).collect();
        let scales: Vec<u8> = (0..rows * cols / 16)
            .map(|i| (0x30 + (i % 8)) as u8)
            .collect();
        let matrix = decode_nvfp4_bf16(&codes, &scales, rows, cols).unwrap();
        for row in 0..rows {
            let mut decoded = vec![0u16; cols];
            decode_row_bf16(
                ExpertFormat::NvFp4,
                &codes[row * cols / 2..(row + 1) * cols / 2],
                &scales[row * cols / 16..(row + 1) * cols / 16],
                cols,
                &mut decoded,
            );
            assert_eq!(decoded, matrix[row * cols..(row + 1) * cols].to_vec());
        }
        // And the same for MXFP8.
        let values: Vec<u8> = (0..rows * cols).map(|i| (i * 13 + 1) as u8).collect();
        let exponents: Vec<u8> = (0..rows * cols / 32).map(|i| (120 + i) as u8).collect();
        let matrix = decode_mxfp8_bf16(&values, &exponents, rows, cols).unwrap();
        for row in 0..rows {
            let mut decoded = vec![0u16; cols];
            decode_row_bf16(
                ExpertFormat::MxFp8,
                &values[row * cols..(row + 1) * cols],
                &exponents[row * cols / 32..(row + 1) * cols / 32],
                cols,
                &mut decoded,
            );
            assert_eq!(decoded, matrix[row * cols..(row + 1) * cols].to_vec());
        }
    }
}
