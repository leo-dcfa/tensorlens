//! The short convolutions each layer visit runs four of.
//!
//! Every convolution is causal, four taps deep and depthwise (one weight per channel and tap). It reads
//! a tail of the previous three rows, adds the current row and returns `(x + sum of taps) / divisor`.
//! On the four global-attention visits the key and value convolutions are dynamic: every tap gets a
//! per-token, per-head offset projected from the sublayer's input.

use crate::ops::Mat;

/// The weights of one short convolution, in `f32`.
#[derive(Debug)]
pub struct ConvWeights {
    /// Number of taps.
    pub taps: usize,
    /// Channels.
    pub dim: usize,
    /// Static taps, laid out `[tap][channel]`.
    pub weight: Vec<f32>,
    /// For a dynamic convolution, the projection that produces the per-token tap offsets.
    pub dynamic: Option<Mat>,
    /// Number of heads the dynamic offsets are split over.
    pub heads: usize,
}

impl ConvWeights {
    /// The static taps for a convolution of `taps` by `dim` channels.
    pub fn static_only(taps: usize, dim: usize, weight: Vec<f32>) -> Self {
        Self {
            taps,
            dim,
            weight,
            dynamic: None,
            heads: 1,
        }
    }

    /// The number of rows the convolution keeps between calls.
    pub fn tail_rows(&self) -> usize {
        self.taps - 1
    }

    fn divisor(&self) -> f32 {
        if self.dynamic.is_some() {
            ((2 * self.taps + 1) as f32).sqrt()
        } else {
            ((self.taps + 1) as f32).sqrt()
        }
    }

    fn channels_per_head(&self) -> usize {
        self.dim / self.heads.max(1)
    }
}

/// The rows one visit's convolution keeps between calls.
#[derive(Debug, Clone)]
pub struct ConvState {
    /// The last `taps - 1` input rows, `f32`, row major.
    pub tail: Vec<f32>,
}

impl ConvState {
    /// Empty state for a convolution of `taps` by `dim`.
    pub fn new(taps: usize, dim: usize) -> Self {
        Self {
            tail: vec![0.0; (taps - 1) * dim],
        }
    }
}

/// Run one short convolution over `rows` new rows of `x` and update the tail.
///
/// `x` is `rows x dim` row major. `drive` supplies the projection input for a dynamic convolution;
/// it is required exactly when the convolution is dynamic.
pub fn convolve(
    weights: &ConvWeights,
    state: &mut ConvState,
    x: &[f32],
    rows: usize,
    drive: Option<&[f32]>,
) -> Vec<f32> {
    let taps = weights.taps;
    let dim = weights.dim;
    let keep = taps - 1;
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(state.tail.len(), keep * dim);
    let change = match (&weights.dynamic, drive) {
        (Some(projection), Some(input)) => Some(projection.matmul_nt(input, rows)),
        (Some(_), None) => panic!("a dynamic convolution needs its projection input"),
        (None, _) => None,
    };
    let divisor = weights.divisor();
    let channels_per_head = weights.channels_per_head();
    let mut history = Vec::with_capacity((keep + rows) * dim);
    history.extend_from_slice(&state.tail);
    history.extend_from_slice(x);
    let mut out = vec![0.0f32; rows * dim];
    match &change {
        None => {
            for t in 0..rows {
                for c in 0..dim {
                    let mut acc = 0.0f32;
                    for j in 0..taps {
                        acc += history[(t + j) * dim + c] * weights.weight[j * dim + c];
                    }
                    out[t * dim + c] = (x[t * dim + c] + acc) / divisor;
                }
            }
        }
        Some(change) => {
            let stride = weights.heads * taps;
            for t in 0..rows {
                for c in 0..dim {
                    let head = c / channels_per_head;
                    let mut acc = 0.0f32;
                    for lag in 0..taps {
                        let index = t + keep - lag;
                        let coefficient =
                            weights.weight[lag * dim + c] + change[t * stride + head * taps + lag];
                        acc += history[index * dim + c] * coefficient;
                    }
                    out[t * dim + c] = (x[t * dim + c] + acc) / divisor;
                }
            }
        }
    }
    // The new tail is the last `keep` rows of `[tail; x]`.
    let total = keep + rows;
    state
        .tail
        .copy_from_slice(&history[(total - keep) * dim..total * dim]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_convolution_matches_its_definition() {
        // One channel, two taps, weights [1, 2]; input [1, 2, 3].
        let weights = ConvWeights::static_only(2, 1, vec![1.0, 2.0]);
        let mut state = ConvState::new(2, 1);
        let out = convolve(&weights, &mut state, &[1.0, 2.0, 3.0], 3, None);
        // out[0] = (1 + 1*1 + 0) / sqrt(3); out[1] = (2 + 1*2 + 2*1)/sqrt(3)
        let d = 3.0f32.sqrt();
        assert!((out[0] - 3.0 / d).abs() < 1e-6);
        assert!((out[1] - 7.0 / d).abs() < 1e-6);
        assert!((out[2] - 11.0 / d).abs() < 1e-6);
        // The tail keeps the last input row.
        assert_eq!(state.tail, vec![3.0]);
    }

    #[test]
    fn tail_carries_across_calls() {
        let weights = ConvWeights::static_only(2, 1, vec![1.0, 0.0]);
        let mut state = ConvState::new(2, 1);
        let _ = convolve(&weights, &mut state, &[5.0], 1, None);
        let out = convolve(&weights, &mut state, &[7.0], 1, None);
        // out = (7 + 5*1 + 0) / sqrt(3)
        assert!((out[0] - 12.0 / 3.0f32.sqrt()).abs() < 1e-6);
    }
}
