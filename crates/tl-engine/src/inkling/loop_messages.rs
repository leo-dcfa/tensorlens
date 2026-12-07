//! The messages a looped core pass reads from the pass before it, and the controllers that blend them.
//!
//! Before every core pass after the first, the residual stream restarts from the state the prelude left.
//! The blocks the previous pass closed (after the prelude's) and the stream it ended with become a small
//! bank of states. Four pseudo-queries read that bank with a softmax, and four gated low-rank controllers
//! blend each read into one sublayer input.

use crate::ops::{rms_norm, Mat};

/// Stack the previous pass's states into the message bank, `[rows][sources][dim]`.
pub fn build(blocks: &[Vec<f32>], x: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut stacked = Vec::with_capacity(rows * blocks.len() * dim + x.len());
    for row in 0..rows {
        for block in blocks {
            stacked.extend_from_slice(&block[row * dim..(row + 1) * dim]);
        }
        stacked.extend_from_slice(&x[row * dim..(row + 1) * dim]);
    }
    rms_norm(&stacked, rows * (blocks.len() + 1), dim, None, eps)
}

/// Read the bank with four pseudo-queries, giving `rows x 4 x dim`.
///
/// The queries are applied at `dim^-0.5` and recombined by softmax over the bank.
pub fn stock_messages(
    queries: &[f32],
    states: &[f32],
    rows: usize,
    sources: usize,
    dim: usize,
) -> Vec<f32> {
    let count = 4;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = vec![0.0f32; rows * count * dim];
    for row in 0..rows {
        let bank = &states[row * sources * dim..(row + 1) * sources * dim];
        let mut scores = vec![0.0f32; sources];
        for c in 0..count {
            let query = &queries[c * dim..(c + 1) * dim];
            for (source, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += query[d] * bank[source * dim + d];
                }
                *score = dot * scale;
            }
            crate::ops::softmax_in_place(&mut scores);
            let dst = &mut out[(row * count + c) * dim..(row * count + c + 1) * dim];
            for (source, p) in scores.iter().enumerate() {
                if *p == 0.0 {
                    continue;
                }
                for d in 0..dim {
                    dst[d] += p * bank[source * dim + d];
                }
            }
        }
    }
    out
}

/// One sublayer's loop-message controller: a rank-`r` bottleneck with a forget and a gain gate.
#[derive(Debug)]
pub struct Controller {
    /// Down projection, `[rank, 2 * dim]`.
    pub down: Mat,
    /// Forget gate, `[dim, rank]`.
    pub forget: Mat,
    /// Gain gate, `[dim, rank]`.
    pub gain: Mat,
}

impl Controller {
    /// Blend `message` into `dest`: `(1 - tanh(forget)) * dest + tanh(gain) * message`.
    pub fn apply(
        &self,
        dest: &[f32],
        message: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        // The two RMS-normalised streams, concatenated per row.
        let mut mixed = Vec::with_capacity(rows * 2 * dim);
        let dest_norm = rms_norm(dest, rows, dim, None, eps);
        let message_norm = rms_norm(message, rows, dim, None, eps);
        for row in 0..rows {
            mixed.extend_from_slice(&dest_norm[row * dim..(row + 1) * dim]);
            mixed.extend_from_slice(&message_norm[row * dim..(row + 1) * dim]);
        }
        let state = self.down.matmul_nt(&mixed, rows);
        let forget = self.forget.matmul_nt(&state, rows);
        let gain = self.gain.matmul_nt(&state, rows);
        let mut out = vec![0.0f32; rows * dim];
        for i in 0..rows * dim {
            out[i] = (1.0 - forget[i].tanh()) * dest[i] + gain[i].tanh() * message[i];
        }
        out
    }
}

/// One controller stream of a message bank laid out `[row][4 streams][dim]`.
pub fn message_stream(message: &[f32], rows: usize, dim: usize, index: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * dim);
    for row in 0..rows {
        let base = (row * 4 + index) * dim;
        out.extend_from_slice(&message[base..base + dim]);
    }
    out
}
