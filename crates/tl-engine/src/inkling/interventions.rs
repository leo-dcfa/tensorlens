//! Interventions compiled for one request: per visit, an ordered list of changes to each site.
//!
//! The API's interventions are named by layer and pass; a request runs a schedule of visits, so they are
//! compiled once per request into one [`VisitIntervention`] per visit. Operations keep the order they were
//! added in, because scaling and steering do not commute.

use anyhow::{bail, Result};
use tl_api::{ActiveIntervention, Intervention, PassFilter, Site, SteerDirection};

/// One change to a site's activation, applied position by position.
#[derive(Debug, Clone)]
pub enum SiteOp {
    /// Multiply the whole vector.
    Scale(f32),
    /// Multiply one dimension.
    ScaleDim(u32, f32),
    /// Add a vector (a steering direction already scaled).
    Add(Vec<f32>),
}

impl SiteOp {
    /// Apply this operation to `values`, laid out `rows x dim`.
    fn apply(&self, values: &mut [f32], rows: usize, dim: usize) {
        match self {
            SiteOp::Scale(factor) => {
                for value in values.iter_mut() {
                    *value *= factor;
                }
            }
            SiteOp::ScaleDim(index, factor) => {
                let index = *index as usize;
                if index < dim {
                    for row in 0..rows {
                        values[row * dim + index] *= factor;
                    }
                }
            }
            SiteOp::Add(direction) => {
                for row in 0..rows {
                    for (i, add) in direction.iter().enumerate().take(dim) {
                        values[row * dim + i] += add;
                    }
                }
            }
        }
    }
}

/// Everything that applies to one visit.
#[derive(Debug, Clone, Default)]
pub struct VisitIntervention {
    /// Changes to the residual stream entering the visit.
    pub resid: Vec<SiteOp>,
    /// Changes to the attention sublayer's contribution.
    pub attn: Vec<SiteOp>,
    /// Changes to the expert sublayer's contribution.
    pub mlp: Vec<SiteOp>,
    /// Experts the router may not pick at this visit.
    pub ablate: Vec<u16>,
    /// Whether anything here can change a number (a no-op filter or factor 1 is not an intervention).
    pub touched: bool,
}

impl VisitIntervention {
    /// Apply the residual-stream changes (no-op when empty).
    pub fn apply_resid(&self, values: &mut [f32], rows: usize, dim: usize) {
        for op in &self.resid {
            op.apply(values, rows, dim);
        }
    }

    /// Apply the attention-contribution changes.
    pub fn apply_attn(&self, values: &mut [f32], rows: usize, dim: usize) {
        for op in &self.attn {
            op.apply(values, rows, dim);
        }
    }

    /// Apply the expert-contribution changes.
    pub fn apply_mlp(&self, values: &mut [f32], rows: usize, dim: usize) {
        for op in &self.mlp {
            op.apply(values, rows, dim);
        }
    }
}

/// The number of loop passes an intervention list asks for, if any (the last one wins).
pub fn requested_passes(active: &[ActiveIntervention]) -> Option<u8> {
    active
        .iter()
        .rev()
        .find_map(|entry| match entry.intervention {
            Intervention::LoopPasses { passes } => Some(passes),
            _ => None,
        })
}

/// Whether `passes` selects a visit running loop pass `pass`.
fn pass_matches(passes: &PassFilter, pass: u8) -> bool {
    match passes {
        PassFilter::All => true,
        PassFilter::Only(list) => list.contains(&pass),
    }
}

/// Compile every active intervention into one entry per visit of `visits`/`passes`.
///
/// `visits[i]` is the layer the `i`th visit runs and `passes[i]` its loop pass.
///
/// `width` is the residual stream's width and `unembedding_row` the model's output row of a token, the
/// direction a `Steer` towards that token moves along.
pub fn compile(
    active: &[ActiveIntervention],
    width: usize,
    unembedding_row: &dyn Fn(u32) -> Result<Vec<f32>>,
    visits: &[usize],
    passes: &[u8],
) -> Result<Vec<Option<VisitIntervention>>> {
    let mut compiled: Vec<Option<VisitIntervention>> = vec![None; visits.len()];
    for entry in active {
        // LoopPasses is read from the same list by the caller; it changes the schedule, not a site. Head
        // scaling and patching belong to the dense models; this model's engine refuses them when added.
        if matches!(
            entry.intervention,
            Intervention::LoopPasses { .. }
                | Intervention::ScaleHead { .. }
                | Intervention::Patch { .. }
                | Intervention::ScaleFeature { .. }
                | Intervention::SteerFeature { .. }
        ) {
            continue;
        }
        for (visit, (&layer, &pass)) in visits.iter().zip(passes).enumerate() {
            let target = match &entry.intervention {
                Intervention::AblateExpert { layer: l, .. } => *l as usize == layer,
                Intervention::ScaleDim { layer: l, .. } => *l as usize == layer,
                Intervention::ScaleSublayer { layer: l, .. } => *l as usize == layer,
                Intervention::Steer { layer: l, .. } => *l as usize == layer,
                Intervention::LoopPasses { .. }
                | Intervention::ScaleHead { .. }
                | Intervention::Patch { .. }
                | Intervention::ScaleFeature { .. }
                | Intervention::SteerFeature { .. } => false,
            };
            if !target {
                continue;
            }
            let passes_filter = match &entry.intervention {
                Intervention::AblateExpert { passes, .. } => passes,
                Intervention::ScaleDim { passes, .. } => passes,
                Intervention::ScaleSublayer { passes, .. } => passes,
                Intervention::Steer { passes, .. } => passes,
                Intervention::LoopPasses { .. }
                | Intervention::ScaleHead { .. }
                | Intervention::Patch { .. }
                | Intervention::ScaleFeature { .. }
                | Intervention::SteerFeature { .. } => &PassFilter::All,
            };
            if !pass_matches(passes_filter, pass) {
                continue;
            }
            let slot = compiled[visit].get_or_insert_with(VisitIntervention::default);
            match &entry.intervention {
                Intervention::AblateExpert { expert, .. } => {
                    slot.ablate.push(*expert);
                    slot.touched = true;
                }
                Intervention::ScaleDim {
                    site, dim, factor, ..
                } => {
                    let op = SiteOp::ScaleDim(*dim, *factor);
                    push(slot, *site, op);
                    slot.touched |= (*factor - 1.0).abs() > f32::EPSILON;
                }
                Intervention::ScaleSublayer { site, factor, .. } => {
                    push(slot, *site, SiteOp::Scale(*factor));
                    slot.touched |= (*factor - 1.0).abs() > f32::EPSILON;
                }
                Intervention::Steer {
                    site,
                    direction,
                    scale,
                    ..
                } => {
                    // The direction is a *unit* vector: a token's unembedding row is normalised here, so
                    // the same scale means the same strength for every token, and `Token(id)` and the
                    // equivalent `Vector` produce the same change.
                    let vector = match direction {
                        SteerDirection::Vector(vector) => vector.clone(),
                        SteerDirection::Token(id) => {
                            let row = unembedding_row(*id)?;
                            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
                            if norm <= 0.0 || !norm.is_finite() {
                                bail!(
                                    "token {id}'s unembedding row has no direction to steer along"
                                );
                            }
                            row.iter().map(|value| value / norm).collect()
                        }
                    };
                    if vector.len() != width {
                        bail!(
                            "a steering vector has {} entries, the residual stream is {width} wide",
                            vector.len()
                        );
                    }
                    let scaled: Vec<f32> = vector.iter().map(|value| value * scale).collect();
                    push(slot, *site, SiteOp::Add(scaled));
                    slot.touched |= *scale != 0.0;
                }
                Intervention::LoopPasses { .. }
                | Intervention::ScaleHead { .. }
                | Intervention::Patch { .. }
                | Intervention::ScaleFeature { .. }
                | Intervention::SteerFeature { .. } => {}
            }
        }
    }
    Ok(compiled)
}

fn push(slot: &mut VisitIntervention, site: Site, op: SiteOp) {
    match site {
        Site::ResidPre => slot.resid.push(op),
        Site::AttnOut => slot.attn.push(op),
        Site::MlpOut => slot.mlp.push(op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active(id: u64, intervention: Intervention) -> ActiveIntervention {
        ActiveIntervention { id, intervention }
    }

    #[test]
    fn site_operations_compose_in_order() {
        let mut values = vec![1.0f32, 2.0, 3.0, 4.0];
        let ops = [
            SiteOp::Scale(2.0),
            SiteOp::ScaleDim(1, 0.5),
            SiteOp::Add(vec![0.0, 1.0, 0.0, 0.0]),
        ];
        for op in &ops {
            op.apply(&mut values, 2, 2);
        }
        assert_eq!(values, vec![2.0, 3.0, 6.0, 5.0]);
    }

    #[test]
    fn a_pass_filter_selects_the_visit() {
        assert!(pass_matches(&PassFilter::All, 0));
        assert!(pass_matches(&PassFilter::All, 2));
        assert!(pass_matches(&PassFilter::Only(vec![1]), 1));
        assert!(!pass_matches(&PassFilter::Only(vec![1]), 0));
    }

    #[test]
    fn the_last_loop_passes_intervention_wins() {
        let list = vec![
            active(1, Intervention::LoopPasses { passes: 1 }),
            active(2, Intervention::LoopPasses { passes: 2 }),
        ];
        assert_eq!(requested_passes(&list), Some(2));
        assert_eq!(requested_passes(&[]), None);
    }
}
