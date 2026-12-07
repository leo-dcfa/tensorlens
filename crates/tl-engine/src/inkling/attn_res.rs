//! AttnRes: the sublayer input read over the residual stream's closed blocks.
//!
//! The model keeps a list of block residuals (the stream entering every sixth layer) together with the
//! partial stream of the visit being run. Each sublayer input is an attention read over that list: the
//! values are RMS-normalised, scored by a learned pseudo-query, softmaxed over the list and recombined.

use crate::ops::rms_norm;

/// Read the AttnRes mix of `blocks + partial` with one or more queries.
///
/// `blocks` are the closed block residuals and `partial` the current stream, each `rows x dim` row
/// major. `queries` is `count x dim`. The result is `rows x count x dim`.
///
/// The keys are RMS-normalised without a gain; the read returns those normalised values when
/// `normalize_values` is set and the raw ones otherwise.
#[allow(clippy::too_many_arguments)]
pub fn read(
    blocks: &[Vec<f32>],
    partial: &[f32],
    queries: &[f32],
    count: usize,
    rows: usize,
    dim: usize,
    eps: f32,
    normalize_values: bool,
) -> Vec<f32> {
    let sources = blocks.len() + 1;
    let scale = 1.0 / (dim as f32).sqrt();
    // Normalised keys, laid out `[row][source][dim]`.
    let mut keys = Vec::with_capacity(rows * sources * dim);
    for row in 0..rows {
        for block in blocks {
            keys.extend_from_slice(&block[row * dim..(row + 1) * dim]);
        }
        keys.extend_from_slice(&partial[row * dim..(row + 1) * dim]);
    }
    let keys = rms_norm(&keys, rows * sources, dim, None, eps);
    let mut out = vec![0.0f32; rows * count * dim];
    for row in 0..rows {
        for c in 0..count {
            let query = &queries[c * dim..(c + 1) * dim];
            let mut scores = vec![0.0f32; sources];
            for source in 0..sources {
                let key = &keys[(row * sources + source) * dim..(row * sources + source + 1) * dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += query[d] * key[d];
                }
                scores[source] = dot * scale;
            }
            crate::ops::softmax_in_place(&mut scores);
            let dst = &mut out[(row * count + c) * dim..(row * count + c + 1) * dim];
            for source in 0..sources {
                let p = scores[source];
                if p == 0.0 {
                    continue;
                }
                let value = if normalize_values {
                    &keys[(row * sources + source) * dim..(row * sources + source + 1) * dim]
                } else if source < blocks.len() {
                    &blocks[source][row * dim..(row + 1) * dim]
                } else {
                    &partial[row * dim..(row + 1) * dim]
                };
                for d in 0..dim {
                    dst[d] += p * value[d];
                }
            }
        }
    }
    out
}
