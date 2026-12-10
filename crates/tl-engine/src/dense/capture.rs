//! Batch activation capture: run many prompts and keep one activation of each.
//!
//! For every prompt, the activation of one site at its last token, at each chosen layer. Probes, steering
//! vectors built from data, and projections of a set of prompts all start from this array.

use rayon::prelude::*;
use tl_api::{Capture, CaptureRequest, EngineError, Result, Site};

use crate::dense::changes::LayerChange;
use crate::dense::model::DenseModel;
use crate::dense::patch::MAX_SWEEP_TOKENS;
use crate::request::internal;

/// The most prompts one capture reads.
pub const MAX_CAPTURE_PROMPTS: usize = 2048;
/// The most values one capture returns (1 GiB of f32).
pub const MAX_CAPTURE_VALUES: usize = 1 << 28;

fn invalid<T>(message: String) -> Result<T> {
    Err(EngineError::Invalid(message))
}

/// Run the capture. `base` is the active interventions, compiled: they apply to every run.
pub fn capture(
    model: &DenseModel,
    request: &CaptureRequest,
    base: &[Option<LayerChange>],
) -> Result<Capture> {
    let spec = &model.spec;
    if request.prompts.is_empty() {
        return invalid("give at least one prompt".to_string());
    }
    if request.prompts.len() > MAX_CAPTURE_PROMPTS {
        return invalid(format!(
            "a capture reads at most {MAX_CAPTURE_PROMPTS} prompts, this one has {}",
            request.prompts.len()
        ));
    }
    let most = MAX_SWEEP_TOKENS.min(spec.max_context);
    for (index, prompt) in request.prompts.iter().enumerate() {
        if prompt.is_empty() || prompt.len() > most {
            return invalid(format!(
                "prompt {index} has {} tokens; a captured prompt has between 1 and {most}",
                prompt.len()
            ));
        }
        if let Some(token) = prompt
            .iter()
            .find(|token| **token as usize >= spec.vocabulary)
        {
            return invalid(format!(
                "token {token} is out of range, the vocabulary has {} entries",
                spec.vocabulary
            ));
        }
    }
    let layers: Vec<u16> = if request.layers.is_empty() {
        (0..spec.layers as u16).collect()
    } else {
        request.layers.clone()
    };
    let mut seen = std::collections::HashSet::new();
    if let Some(layer) = layers.iter().find(|layer| !seen.insert(**layer)) {
        return invalid(format!("layer {layer} is named twice"));
    }
    if let Some(layer) = layers.iter().find(|layer| **layer as usize >= spec.layers) {
        return invalid(format!(
            "layer {layer} is out of range, the model has {} layers",
            spec.layers
        ));
    }
    let width = spec.hidden;
    let per_prompt = layers.len() * width;
    if request.prompts.len() * per_prompt > MAX_CAPTURE_VALUES {
        return invalid(format!(
            "{} prompts at {} layers of width {width} is more than a capture returns ({} values); \
             name fewer layers",
            request.prompts.len(),
            layers.len(),
            MAX_CAPTURE_VALUES
        ));
    }
    // Nothing after the last layer asked for is needed, but a run is one pass through all of them: cheap
    // next to holding every prompt's whole trace, so each prompt keeps only its own rows.
    let rows: Vec<Vec<f32>> = request
        .prompts
        .par_iter()
        .map(|prompt| -> Result<Vec<f32>> {
            let mut x = model.embed_sequence(prompt).map_err(internal)?;
            let mut state = model.new_state();
            let (visits, _) = model.run_layers(0, &mut x, prompt.len(), &mut state, base, true);
            let last = (prompt.len() - 1) * width;
            let mut kept = Vec::with_capacity(per_prompt);
            for layer in &layers {
                let visit = &visits[*layer as usize];
                let values = match request.site {
                    Site::ResidPre => &visit.resid_pre,
                    Site::AttnOut => &visit.attn_out,
                    Site::MlpOut => &visit.mlp_out,
                };
                kept.extend_from_slice(&values[last..last + width]);
            }
            Ok(kept)
        })
        .collect::<Result<_>>()?;
    Ok(Capture {
        prompts: request.prompts.len() as u32,
        layers,
        width: width as u32,
        values: rows.concat(),
    })
}
