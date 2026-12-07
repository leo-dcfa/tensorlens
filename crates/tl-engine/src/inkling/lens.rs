//! The logit lens: read the vocabulary straight out of the residual stream at every visit.
//!
//! For a looped AttnRes model the exact final read needs the closed blocks, so "the lens" is defined here
//! as **the final RMS norm applied to the residual stream entering the visit, followed by the
//! unembedding and the final logit soft cap**, then a softmax over the vocabulary. That is the model's own
//! head with the AttnRes read replaced by the stream itself, which is what makes it readable visit by
//! visit.
//!
//! The cost is one vocabulary product per (position, visit). It is done as one blocked `sgemm` per
//! sixteen-row panel over all visits of a position, so the unembedding is streamed once per panel and the
//! whole vocabulary of logits is never held for more than sixteen rows at a time.

use anyhow::{bail, Result};

use crate::inkling::model::Model;
use crate::ops::{matmul_nt_slice, rms_norm};

/// How many visits share one vocabulary product. A whole position (48 visits) is one panel: the
/// blocked product is much faster at 48 rows than at 16, and the logits buffer stays under 40 MB.
const LENS_PANEL: usize = 48;

/// One candidate at one visit: a token id and its probability.
pub type LensCandidate = (u32, f32);

/// The top-`k` (token id, logit) pairs of a logit row, strongest first.
pub fn top_k_ids(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (index, value) in logits.iter().enumerate() {
        if *value == f32::NEG_INFINITY {
            continue;
        }
        if best.len() == k && *value <= best[k - 1].0 {
            continue;
        }
        let position = best.partition_point(|(other, _)| *other >= *value);
        best.insert(position, (*value, index as u32));
        if best.len() > k {
            best.pop();
        }
    }
    best.into_iter().map(|(value, id)| (id, value)).collect()
}

/// Top-`k` candidates of `logits`, strongest first, with probabilities from a full softmax.
pub(crate) fn top_k(logits: &[f32], k: usize) -> Vec<LensCandidate> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (index, value) in logits.iter().enumerate() {
        if *value == f32::NEG_INFINITY {
            continue;
        }
        if best.len() == k && *value <= best[k - 1].0 {
            continue;
        }
        let position = best.partition_point(|(other, _)| *other >= *value);
        best.insert(position, (*value, index as u32));
        if best.len() > k {
            best.pop();
        }
    }
    let max = best.first().map(|(value, _)| *value).unwrap_or(0.0);
    let mut mass = 0.0f64;
    for value in logits {
        mass += f64::from((*value - max).exp());
    }
    best.into_iter()
        .map(|(value, id)| (id, (value - max).exp() / mass as f32))
        .collect()
}

/// The lens at every visit for every position.
///
/// `residuals[visit]` is `positions x hidden` row major (the stream entering the visit). The result is
/// indexed `[position][visit]`.
pub fn lens(
    model: &Model,
    residuals: &[Vec<f32>],
    positions: usize,
    top_k_count: usize,
) -> Result<Vec<Vec<Vec<LensCandidate>>>> {
    let visits = residuals.len();
    if top_k_count == 0 {
        bail!("a lens needs at least one candidate");
    }
    let width = model.hidden_size();
    let vocabulary = model.vocabulary();
    let unembed = model.unembed();
    if let Some(short) = residuals
        .iter()
        .find(|values| values.len() < positions * width)
    {
        bail!(
            "a residual record holds {} values, expected {positions} x {width}",
            short.len()
        );
    }
    let mut out = vec![Vec::with_capacity(visits); positions];
    let mut panel = vec![0.0f32; LENS_PANEL * width];
    for position in 0..positions {
        for start in (0..visits).step_by(LENS_PANEL) {
            let count = LENS_PANEL.min(visits - start);
            // The panel's rows: each visit's residual at this position, finally normed.
            for row in 0..count {
                let source = &residuals[start + row][position * width..(position + 1) * width];
                let normed = rms_norm(
                    source,
                    1,
                    width,
                    Some(model.final_norm_weight()),
                    model.rms_norm_eps(),
                );
                panel[row * width..(row + 1) * width].copy_from_slice(&normed);
            }
            // One vocabulary product per panel: the unembedding is streamed once and at most
            // `LENS_PANEL x vocabulary` logits are held at a time.
            let mut product = matmul_nt_slice(
                &panel[..count * width],
                count,
                width,
                &unembed.data,
                vocabulary,
            );
            model.apply_soft_cap(&mut product);
            for row in 0..count {
                let row_logits = &product[row * vocabulary..(row + 1) * vocabulary];
                out[position].push(top_k(row_logits, top_k_count));
            }
        }
    }
    Ok(out)
}

/// Softmax probabilities of a full logit row, restricted to `indices` and renormalised.
pub fn restrict_and_renormalise(logits: &[f32], indices: &[usize]) -> Vec<f32> {
    let picked: Vec<f32> = indices
        .iter()
        .map(|index| logits.get(*index).copied().unwrap_or(f32::NEG_INFINITY))
        .collect();
    let max = picked.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let exps: Vec<f32> = picked.iter().map(|value| (value - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|value| value / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_keeps_the_largest_and_normalises() {
        let logits = vec![1.0f32, 3.0, 2.0, -1.0, 3.5];
        let best = top_k(&logits, 3);
        assert_eq!(best.len(), 3);
        assert_eq!(best[0].0, 4);
        assert_eq!(best[1].0, 1);
        assert_eq!(best[2].0, 2);
        // Probabilities come from the full softmax, so they do not sum to one over the top three alone.
        assert!(best[0].1 > best[1].1);
        assert!(best.iter().all(|(_, p)| *p > 0.0 && *p < 1.0));
    }

    #[test]
    fn top_k_excludes_neg_infinity_and_handles_ties() {
        let logits = vec![f32::NEG_INFINITY; 4];
        assert!(top_k(&logits, 2).is_empty());
        let logits = vec![1.0f32, 1.0, 1.0];
        let best = top_k(&logits, 2);
        assert_eq!(best.len(), 2);
        assert_eq!(best[0].0, 0);
        assert_eq!(best[1].0, 1);
    }

    #[test]
    fn restriction_renormalises_over_the_given_ids() {
        let logits = vec![0.0f32, 1.0, 2.0];
        let probs = restrict_and_renormalise(&logits, &[0, 2]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(probs[1] > probs[0]);
    }
}
