//! Interventions compiled for one request on a dense model: per layer, an ordered list of changes to each
//! point of the layer.
//!
//! A layer has four points that can be changed: the residual stream entering it, the heads' outputs before
//! the output projection mixes them (`mix`, head after head), what attention adds, and what the MLP adds.
//! Operations keep the order they were added in, because scaling, steering and patching do not commute.

use anyhow::{bail, Result};
use tl_api::{ActiveIntervention, Intervention, PassFilter, Site, SteerDirection};

/// One change to a point's activation, laid out `rows x width`.
#[derive(Debug, Clone)]
pub enum Op {
    /// Multiply dimensions `start..start + len` at every position.
    Scale {
        start: usize,
        len: usize,
        factor: f32,
    },
    /// Add a vector at every position.
    Add(Vec<f32>),
    /// Overwrite dimensions `start..start + values.len()` at one position of the sequence.
    Set {
        position: usize,
        start: usize,
        values: Vec<f32>,
    },
    /// Change how strongly a dictionary feature is present, at every position: with the feature's
    /// activation `a = relu(read . x + bias)`, add `gain * a * write`. A gain of -1 removes the feature.
    Feature {
        read: Vec<f32>,
        bias: f32,
        write: Vec<f32>,
        gain: f32,
    },
}

/// One feature of a dictionary, as an intervention needs it.
#[derive(Debug, Clone)]
pub struct FeaturePart {
    pub layer: usize,
    pub site: Site,
    /// What the feature reads: its activation is `relu(read . x + bias)`.
    pub read: Vec<f32>,
    pub bias: f32,
    /// What the feature writes, a unit vector in most dictionaries.
    pub write: Vec<f32>,
}

impl Op {
    /// Apply to `values`, the activations of sequence positions `offset..offset + rows`.
    fn apply(&self, values: &mut [f32], rows: usize, width: usize, offset: usize) {
        match self {
            Op::Scale { start, len, factor } => {
                for row in values.chunks_exact_mut(width) {
                    for value in &mut row[*start..*start + *len] {
                        *value *= factor;
                    }
                }
            }
            Op::Add(direction) => {
                for row in values.chunks_exact_mut(width) {
                    for (value, add) in row.iter_mut().zip(direction) {
                        *value += add;
                    }
                }
            }
            Op::Set {
                position,
                start,
                values: replacement,
            } => {
                if (offset..offset + rows).contains(position) {
                    let row = (position - offset) * width + start;
                    values[row..row + replacement.len()].copy_from_slice(replacement);
                }
            }
            Op::Feature {
                read,
                bias,
                write,
                gain,
            } => {
                for row in values.chunks_exact_mut(width) {
                    let activation =
                        read.iter().zip(row.iter()).map(|(r, v)| r * v).sum::<f32>() + bias;
                    if activation > 0.0 {
                        for (value, w) in row.iter_mut().zip(write) {
                            *value += gain * activation * w;
                        }
                    }
                }
            }
        }
    }

    /// Carry a gradient back through this operation: `grad` arrives as the gradient with respect to what
    /// the operation produced and leaves as the gradient with respect to what it read.
    fn pull_back(&self, grad: &mut [f32], rows: usize, width: usize, offset: usize) {
        match self {
            Op::Scale { .. } => self.apply(grad, rows, width, offset),
            // The engine refuses a backward pass while a feature change is active: the gradient through
            // one needs the activation it read, which a recorded run does not keep.
            Op::Add(_) | Op::Feature { .. } => {}
            Op::Set {
                position,
                start,
                values,
            } => {
                if (offset..offset + rows).contains(position) {
                    let row = (position - offset) * width + start;
                    grad[row..row + values.len()].fill(0.0);
                }
            }
        }
    }

    /// Whether this operation can change a number.
    fn changes_something(&self) -> bool {
        match self {
            Op::Scale { factor, len, .. } => *len > 0 && (*factor - 1.0).abs() > f32::EPSILON,
            Op::Add(direction) => direction.iter().any(|value| *value != 0.0),
            Op::Set { .. } => true,
            Op::Feature { gain, .. } => *gain != 0.0,
        }
    }
}

/// Everything that applies to one layer.
#[derive(Debug, Clone, Default)]
pub struct LayerChange {
    /// Changes to the residual stream entering the layer.
    pub resid: Vec<Op>,
    /// Changes to the heads' outputs, before the output projection.
    pub mix: Vec<Op>,
    /// Changes to what attention adds.
    pub attn: Vec<Op>,
    /// Changes to what the MLP adds.
    pub mlp: Vec<Op>,
}

fn apply(ops: &[Op], values: &mut [f32], rows: usize, width: usize, offset: usize) {
    for op in ops {
        op.apply(values, rows, width, offset);
    }
}

/// Carry a gradient back through `ops`, last operation first.
pub fn pull_back(ops: &[Op], grad: &mut [f32], rows: usize, width: usize) {
    for op in ops.iter().rev() {
        op.pull_back(grad, rows, width, 0);
    }
}

/// [`pull_back`] for the gradient at one sequence position.
pub fn pull_back_at(ops: &[Op], grad: &mut [f32], position: usize, width: usize) {
    for op in ops.iter().rev() {
        op.pull_back(grad, 1, width, position);
    }
}

impl LayerChange {
    pub fn apply_resid(&self, values: &mut [f32], rows: usize, width: usize, offset: usize) {
        apply(&self.resid, values, rows, width, offset);
    }

    pub fn apply_mix(&self, values: &mut [f32], rows: usize, width: usize, offset: usize) {
        apply(&self.mix, values, rows, width, offset);
    }

    pub fn apply_attn(&self, values: &mut [f32], rows: usize, width: usize, offset: usize) {
        apply(&self.attn, values, rows, width, offset);
    }

    pub fn apply_mlp(&self, values: &mut [f32], rows: usize, width: usize, offset: usize) {
        apply(&self.mlp, values, rows, width, offset);
    }

    fn ops(&self) -> impl Iterator<Item = &Op> {
        self.resid
            .iter()
            .chain(&self.mix)
            .chain(&self.attn)
            .chain(&self.mlp)
    }

    /// Whether something here changes the token at sequence `position`.
    pub fn touches(&self, position: usize) -> bool {
        self.ops().any(|op| match op {
            Op::Set { position: at, .. } => *at == position,
            other => other.changes_something(),
        })
    }
}

/// The sizes [`compile`] needs.
#[derive(Debug, Clone, Copy)]
pub struct Sizes {
    pub layers: usize,
    pub width: usize,
    pub head_size: usize,
}

/// Compile the active interventions into one entry per layer.
///
/// `unembedding_row` is the model's output row of a token, the direction a `Steer` towards it moves along.
pub fn compile(
    active: &[ActiveIntervention],
    sizes: Sizes,
    unembedding_row: &dyn Fn(u32) -> Result<Vec<f32>>,
    feature: &dyn Fn(&str, u32) -> Result<FeaturePart>,
) -> Result<Vec<Option<LayerChange>>> {
    let mut compiled: Vec<Option<LayerChange>> = vec![None; sizes.layers];
    for entry in active {
        // A feature change lives where its dictionary does.
        let on_feature = match &entry.intervention {
            Intervention::ScaleFeature {
                dictionary,
                feature: index,
                factor,
            } => Some((feature(dictionary, *index)?, Some(*factor - 1.0), 0.0)),
            Intervention::SteerFeature {
                dictionary,
                feature: index,
                scale,
            } => Some((feature(dictionary, *index)?, None, *scale)),
            _ => None,
        };
        if let Some((part, gain, scale)) = on_feature {
            if part.layer >= sizes.layers {
                continue;
            }
            let slot = compiled[part.layer].get_or_insert_with(LayerChange::default);
            let op = match gain {
                Some(gain) => Op::Feature {
                    read: part.read,
                    bias: part.bias,
                    write: part.write,
                    gain,
                },
                None => Op::Add(part.write.iter().map(|value| value * scale).collect()),
            };
            push(slot, part.site, op);
            continue;
        }
        let (layer, passes) = match &entry.intervention {
            Intervention::ScaleDim { layer, passes, .. }
            | Intervention::ScaleSublayer { layer, passes, .. }
            | Intervention::Steer { layer, passes, .. }
            | Intervention::ScaleHead { layer, passes, .. }
            | Intervention::Patch { layer, passes, .. } => (*layer as usize, passes),
            // A dense model has neither experts nor a loop; the engine refuses these when they are added.
            Intervention::AblateExpert { .. }
            | Intervention::LoopPasses { .. }
            | Intervention::ScaleFeature { .. }
            | Intervention::SteerFeature { .. } => continue,
        };
        // Every layer runs once, as pass 0.
        let selected = match passes {
            PassFilter::All => true,
            PassFilter::Only(list) => list.contains(&0),
        };
        if !selected || layer >= sizes.layers {
            continue;
        }
        let slot = compiled[layer].get_or_insert_with(LayerChange::default);
        let whole = |factor: f32| Op::Scale {
            start: 0,
            len: sizes.width,
            factor,
        };
        match &entry.intervention {
            Intervention::ScaleDim {
                site, dim, factor, ..
            } => push(
                slot,
                *site,
                Op::Scale {
                    start: *dim as usize,
                    len: 1,
                    factor: *factor,
                },
            ),
            Intervention::ScaleSublayer { site, factor, .. } => push(slot, *site, whole(*factor)),
            Intervention::Steer {
                site,
                direction,
                scale,
                ..
            } => {
                // The direction is a unit vector: a token's unembedding row is normalised, so the same
                // scale means the same strength for every token.
                let vector = match direction {
                    SteerDirection::Vector(vector) => vector.clone(),
                    SteerDirection::Token(id) => {
                        let row = unembedding_row(*id)?;
                        let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
                        if norm <= 0.0 || !norm.is_finite() {
                            bail!("token {id}'s unembedding row has no direction to steer along");
                        }
                        row.iter().map(|value| value / norm).collect()
                    }
                };
                if vector.len() != sizes.width {
                    bail!(
                        "a steering vector has {} entries, the residual stream is {} wide",
                        vector.len(),
                        sizes.width
                    );
                }
                push(
                    slot,
                    *site,
                    Op::Add(vector.iter().map(|value| value * scale).collect()),
                );
            }
            Intervention::ScaleHead { head, factor, .. } => slot.mix.push(Op::Scale {
                start: *head as usize * sizes.head_size,
                len: sizes.head_size,
                factor: *factor,
            }),
            Intervention::Patch {
                site,
                position,
                values,
                ..
            } => {
                if values.len() != sizes.width {
                    bail!(
                        "a patch has {} entries, the residual stream is {} wide",
                        values.len(),
                        sizes.width
                    );
                }
                push(
                    slot,
                    *site,
                    Op::Set {
                        position: *position as usize,
                        start: 0,
                        values: values.clone(),
                    },
                );
            }
            Intervention::AblateExpert { .. }
            | Intervention::LoopPasses { .. }
            | Intervention::ScaleFeature { .. }
            | Intervention::SteerFeature { .. } => {}
        }
    }
    Ok(compiled)
}

fn push(slot: &mut LayerChange, site: Site, op: Op) {
    match site {
        Site::ResidPre => slot.resid.push(op),
        Site::AttnOut => slot.attn.push(op),
        Site::MlpOut => slot.mlp.push(op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operations_compose_in_order_and_a_set_hits_one_position() {
        // Two positions of width 2, the second and third of a sequence.
        let mut values = vec![1.0f32, 2.0, 3.0, 4.0];
        let ops = [
            Op::Scale {
                start: 0,
                len: 2,
                factor: 2.0,
            },
            Op::Scale {
                start: 1,
                len: 1,
                factor: 0.5,
            },
            Op::Add(vec![0.0, 1.0]),
            Op::Set {
                position: 2,
                start: 0,
                values: vec![9.0, 8.0],
            },
            // A position this chunk does not hold is left alone.
            Op::Set {
                position: 0,
                start: 0,
                values: vec![7.0, 7.0],
            },
        ];
        apply(&ops, &mut values, 2, 2, 1);
        assert_eq!(values, vec![2.0, 3.0, 9.0, 8.0]);
    }

    #[test]
    fn a_head_scale_covers_that_head_only_and_marks_every_position() {
        let active = [ActiveIntervention {
            id: 1,
            intervention: Intervention::ScaleHead {
                layer: 1,
                head: 2,
                factor: 0.0,
                passes: PassFilter::All,
            },
        }];
        let sizes = Sizes {
            layers: 2,
            width: 8,
            head_size: 2,
        };
        let compiled =
            compile(&active, sizes, &|_| unreachable!(), &|_, _| unreachable!()).unwrap();
        assert!(compiled[0].is_none());
        let change = compiled[1].as_ref().unwrap();
        let mut mix = vec![1.0f32; 8];
        change.apply_mix(&mut mix, 1, 8, 0);
        assert_eq!(mix, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        assert!(change.touches(0) && change.touches(5));
    }

    #[test]
    fn a_patch_marks_its_position_only() {
        let active = [ActiveIntervention {
            id: 1,
            intervention: Intervention::Patch {
                layer: 0,
                site: Site::MlpOut,
                position: 3,
                values: vec![0.5; 4],
                passes: PassFilter::All,
            },
        }];
        let sizes = Sizes {
            layers: 1,
            width: 4,
            head_size: 2,
        };
        let compiled =
            compile(&active, sizes, &|_| unreachable!(), &|_, _| unreachable!()).unwrap();
        let change = compiled[0].as_ref().unwrap();
        assert!(change.touches(3) && !change.touches(2));
    }
}
