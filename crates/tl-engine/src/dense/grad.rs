//! A backward pass, and attribution patching built on it.
//!
//! Activation patching answers "what if this activation were the other run's?" by running the model again,
//! once per cell. Attribution patching estimates every one of those answers at once: to first order, the
//! metric moves by the change in the activation times the metric's gradient there,
//!
//! ```text
//! metric(patched) ~ metric(target) + (source activation - target activation) . d metric / d activation
//! ```
//!
//! with the gradient taken on the target run. That costs two forward passes and one backward pass,
//! whatever the number of cells. It is an estimate: it is good where the metric is close to linear in the
//! activation and poor where a patch moves it a long way (the stream entering an early layer, a head whose
//! attention saturates), which is why the exact sweep stays.
//!
//! The backward pass reads a recorded run and recomputes what the record does not hold (the normed
//! streams, queries, keys, values and the MLP's hidden layer) one layer at a time, last layer first.

use rayon::prelude::*;
use tl_api::{PatchGrid, PatchRequest, PatchResult, PatchSite, Result};

use crate::dense::changes::{pull_back, LayerChange};
use crate::dense::model::{Activation, DenseModel, Norm, Positions};
use crate::dense::patch::{check, record, Metric, Run};
use crate::ops::{erf, layer_norm, matmul_nn};
use crate::request::internal;

/// The metric's gradient with respect to each site of a run: per layer, `rows x hidden`.
pub(crate) struct Gradients {
    pub resid: Vec<Vec<f32>>,
    pub attn: Vec<Vec<f32>>,
    pub mlp: Vec<Vec<f32>>,
    /// With respect to the heads' outputs before the output projection.
    pub mix: Vec<Vec<f32>>,
}

/// The gradient of a layer norm's input, given the gradient of its output. `x` is what it read.
fn layer_norm_back(x: &[f32], grad: &[f32], norm: &Norm, eps: f32) -> Vec<f32> {
    let width = norm.weight.len();
    let mut out = Vec::with_capacity(x.len());
    for (row, grad) in x.chunks_exact(width).zip(grad.chunks_exact(width)) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        // With z the centred, scaled row and h the gradient at z: (h - mean(h) - z mean(h z)) * scale.
        let mut sum = 0.0f32;
        let mut sum_z = 0.0f32;
        for ((value, g), gain) in row.iter().zip(grad).zip(&norm.weight) {
            let h = g * gain;
            sum += h;
            sum_z += h * (value - mean) * scale;
        }
        let (mean_h, mean_hz) = (sum / width as f32, sum_z / width as f32);
        out.extend(
            row.iter()
                .zip(grad)
                .zip(&norm.weight)
                .map(|((value, g), gain)| {
                    (g * gain - mean_h - (value - mean) * scale * mean_hz) * scale
                }),
        );
    }
    out
}

/// The slope of the activation at `x`.
fn slope(activation: Activation, x: f32) -> f32 {
    let x = f64::from(x);
    let value = match activation {
        // Phi(x) + x phi(x).
        Activation::Gelu => {
            0.5 * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))
                + x * (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
        }
        Activation::GeluTanh => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            let t = (c * (x + 0.044715 * x * x * x)).tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)
        }
    };
    value as f32
}

fn add(into: &mut [f32], from: &[f32]) {
    for (a, b) in into.iter_mut().zip(from) {
        *a += b;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Attention's backward pass at one layer: the gradient of the normed stream it read, given the gradient
/// of the heads' outputs. `weights` are the run's attention weights.
fn attention_back(
    model: &DenseModel,
    layer: usize,
    normed: &[f32],
    weights: &[f32],
    grad_mix: &[f32],
    rows: usize,
) -> Vec<f32> {
    let width = model.spec.hidden;
    let heads = model.spec.heads;
    let head_size = model.spec.head_size();
    let parts = &model.layers[layer];
    let mut queries = parts.query.apply(normed, rows);
    let mut keys = parts.key.apply(normed, rows);
    let values = parts.value.apply(normed, rows);
    let turn = |values: &mut [f32], sign: f32| {
        if let Positions::Rotary { frequencies } = &model.positions {
            for row in 0..rows {
                for head in 0..heads {
                    let slot = row * width + head * head_size;
                    DenseModel::turn(
                        frequencies,
                        &mut values[slot..slot + head_size],
                        sign * row as f32,
                    );
                }
            }
        }
    };
    turn(&mut queries, 1.0);
    turn(&mut keys, 1.0);
    let scale = 1.0 / (head_size as f32).sqrt();
    // Each head owns its own slice of the queries, keys and values, so heads run side by side.
    let per_head: Vec<[Vec<f32>; 3]> = (0..heads)
        .into_par_iter()
        .map(|head| {
            let slot = head * head_size;
            let at = |row: usize| row * width + slot..row * width + slot + head_size;
            let mut grad_q = vec![0.0f32; rows * head_size];
            let mut grad_k = vec![0.0f32; rows * head_size];
            let mut grad_v = vec![0.0f32; rows * head_size];
            let mut grad_w = vec![0.0f32; rows];
            for row in 0..rows {
                let visible = row + 1;
                let seen = &weights[heads * row * (row + 1) / 2 + head * visible..][..visible];
                let out = &grad_mix[at(row)];
                if out.iter().all(|value| *value == 0.0) {
                    continue;
                }
                let mut mean = 0.0f32;
                for (position, weight) in seen.iter().enumerate() {
                    grad_w[position] = dot(&values[at(position)], out);
                    mean += weight * grad_w[position];
                    for (sum, g) in grad_v[position * head_size..][..head_size]
                        .iter_mut()
                        .zip(out)
                    {
                        *sum += weight * g;
                    }
                }
                let query = &queries[at(row)];
                for (position, weight) in seen.iter().enumerate() {
                    // Through the softmax, to the score of this source.
                    let score = weight * (grad_w[position] - mean) * scale;
                    if score == 0.0 {
                        continue;
                    }
                    let key = &keys[at(position)];
                    for (sum, k) in grad_q[row * head_size..][..head_size].iter_mut().zip(key) {
                        *sum += score * k;
                    }
                    for (sum, q) in grad_k[position * head_size..][..head_size]
                        .iter_mut()
                        .zip(query)
                    {
                        *sum += score * q;
                    }
                }
            }
            [grad_q, grad_k, grad_v]
        })
        .collect();
    let gather = |which: usize| {
        let mut all = vec![0.0f32; rows * width];
        for (head, grads) in per_head.iter().enumerate() {
            for row in 0..rows {
                all[row * width + head * head_size..][..head_size]
                    .copy_from_slice(&grads[which][row * head_size..][..head_size]);
            }
        }
        all
    };
    let (mut grad_q, mut grad_k, grad_v) = (gather(0), gather(1), gather(2));
    // A rotation's transpose turns the other way.
    turn(&mut grad_q, -1.0);
    turn(&mut grad_k, -1.0);
    let mut grad = matmul_nn(&grad_q, rows, width, &parts.query.weight.data, width);
    add(
        &mut grad,
        &matmul_nn(&grad_k, rows, width, &parts.key.weight.data, width),
    );
    add(
        &mut grad,
        &matmul_nn(&grad_v, rows, width, &parts.value.weight.data, width),
    );
    grad
}

/// The gradient of the metric (the logit of `answer` minus `wrong`'s, at the last position) with respect
/// to every site of `run`. `base` is what the run was made with.
pub(crate) fn backward(
    model: &DenseModel,
    run: &Run,
    base: &[Option<LayerChange>],
    metric: &Metric<'_>,
) -> Result<Gradients> {
    let spec = &model.spec;
    let width = spec.hidden;
    let rows = run.last.len() / width;
    let eps = spec.eps;
    let mut wanted = model.unembedding_row(metric.answer).map_err(internal)?;
    if let Some(wrong) = metric.wrong {
        let other = model.unembedding_row(wrong).map_err(internal)?;
        for (value, other) in wanted.iter_mut().zip(&other) {
            *value -= other;
        }
    }
    // Only the last position is read.
    let mut grad = vec![0.0f32; rows * width];
    let last = (rows - 1) * width;
    grad[last..].copy_from_slice(&layer_norm_back(
        &run.last[last..],
        &wanted,
        &model.final_norm,
        eps,
    ));

    let layers = spec.layers;
    let mut out = Gradients {
        resid: vec![Vec::new(); layers],
        attn: vec![Vec::new(); layers],
        mlp: vec![Vec::new(); layers],
        mix: vec![Vec::new(); layers],
    };
    for index in (0..layers).rev() {
        let parts = &model.layers[index];
        let change = base.get(index).and_then(Option::as_ref);
        let x = &run.resid[index];
        // `grad` is the gradient of the stream leaving the layer: x + attn_out + mlp_out.
        out.mlp[index] = grad.clone();
        let mut grad_mlp = grad.clone();
        if let Some(change) = change {
            pull_back(&change.mlp, &mut grad_mlp, rows, width);
        }
        let read: Vec<f32> = if spec.parallel_residual {
            x.clone()
        } else {
            x.iter().zip(&run.attn[index]).map(|(a, b)| a + b).collect()
        };
        let normed = layer_norm(
            &read,
            width,
            &parts.mlp_norm.weight,
            &parts.mlp_norm.bias,
            eps,
        );
        let before = parts.mlp_up.apply(&normed, rows);
        let mut grad_hidden = matmul_nn(
            &grad_mlp,
            rows,
            width,
            &parts.mlp_down.weight.data,
            spec.inner,
        );
        grad_hidden
            .par_iter_mut()
            .zip(&before)
            .for_each(|(g, value)| *g *= slope(spec.activation, *value));
        let grad_normed = matmul_nn(
            &grad_hidden,
            rows,
            spec.inner,
            &parts.mlp_up.weight.data,
            width,
        );
        let grad_read = layer_norm_back(&read, &grad_normed, &parts.mlp_norm, eps);

        let mut grad_attn = grad.clone();
        if !spec.parallel_residual {
            add(&mut grad_attn, &grad_read);
        }
        add(&mut grad, &grad_read);
        out.attn[index] = grad_attn.clone();
        if let Some(change) = change {
            pull_back(&change.attn, &mut grad_attn, rows, width);
        }
        let mut grad_mix = matmul_nn(
            &grad_attn,
            rows,
            width,
            &parts.attention_out.weight.data,
            width,
        );
        out.mix[index] = grad_mix.clone();
        if let Some(change) = change {
            pull_back(&change.mix, &mut grad_mix, rows, width);
        }
        let normed = layer_norm(
            x,
            width,
            &parts.attention_norm.weight,
            &parts.attention_norm.bias,
            eps,
        );
        let grad_normed =
            attention_back(model, index, &normed, &run.weights[index], &grad_mix, rows);
        add(
            &mut grad,
            &layer_norm_back(x, &grad_normed, &parts.attention_norm, eps),
        );
        out.resid[index] = grad.clone();
        if let Some(change) = change {
            pull_back(&change.resid, &mut grad, rows, width);
        }
    }
    Ok(out)
}

/// Attribution patching: the grids of [`crate::dense::patch::sweep`], estimated from the target run's
/// gradient instead of measured.
pub fn estimate(
    model: &DenseModel,
    request: &PatchRequest,
    base: &[Option<LayerChange>],
) -> Result<PatchResult> {
    check(model, request)?;
    let spec = &model.spec;
    let rows = request.source.len();
    let width = spec.hidden;
    let head_size = spec.head_size();
    let metric = Metric {
        model,
        answer: request.answer,
        wrong: request.wrong,
    };
    let source = record(model, &request.source, base, &metric)?;
    let target = record(model, &request.target, base, &metric)?;
    let grads = backward(model, &target, base, &metric)?;
    // The first-order change of the metric when `range` of a site becomes the source's.
    let moved = |from: &[f32], to: &[f32], grad: &[f32], range: std::ops::Range<usize>| -> f32 {
        from[range.clone()]
            .iter()
            .zip(&to[range.clone()])
            .zip(&grad[range])
            .map(|((s, t), g)| (s - t) * g)
            .sum()
    };
    let mut grids = Vec::with_capacity(request.sites.len());
    for site in &request.sites {
        let columns = match site {
            PatchSite::Head => spec.heads,
            PatchSite::ResidPre | PatchSite::AttnOut | PatchSite::MlpOut => rows,
        };
        let mut values = Vec::with_capacity(spec.layers * columns);
        for layer in 0..spec.layers {
            for column in 0..columns {
                let row = column * width..(column + 1) * width;
                let change = match site {
                    PatchSite::ResidPre => moved(
                        &source.resid[layer],
                        &target.resid[layer],
                        &grads.resid[layer],
                        row,
                    ),
                    PatchSite::AttnOut => moved(
                        &source.attn[layer],
                        &target.attn[layer],
                        &grads.attn[layer],
                        row,
                    ),
                    PatchSite::MlpOut => moved(
                        &source.mlp[layer],
                        &target.mlp[layer],
                        &grads.mlp[layer],
                        row,
                    ),
                    PatchSite::Head => (0..rows)
                        .map(|position| {
                            let start = position * width + column * head_size;
                            moved(
                                &source.mix[layer],
                                &target.mix[layer],
                                &grads.mix[layer],
                                start..start + head_size,
                            )
                        })
                        .sum(),
                };
                values.push(target.metric + change);
            }
        }
        grids.push(PatchGrid {
            site: *site,
            rows: spec.layers as u32,
            columns: columns as u32,
            values,
        });
    }
    Ok(PatchResult {
        source_metric: source.metric,
        target_metric: target.metric,
        grids,
    })
}
