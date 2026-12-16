//! Sparse autoencoders: a dictionary of features for one site of one layer.
//!
//! A site's activation mixes many things in every dimension. A sparse autoencoder trained on that site
//! rewrites it as a sum of a few directions out of many thousands, and each direction (a feature) tends to
//! stand for one thing. For an activation `x`:
//!
//! ```text
//! feature activations  f = relu(encoder (x - b_dec) + b_enc)
//! rebuilt activation   x ~ decoder^T f + b_dec
//! ```
//!
//! A dictionary is a folder holding `cfg.json` and `sae_weights.safetensors` in the SAELens layout
//! (`W_enc`, `W_dec`, `b_enc`, `b_dec`), under `sae/` in the model's folder. Dictionaries trained through
//! TransformerLens saw a stream with its mean over the dimensions removed at every position (that library
//! centres the weights that write to the stream), so the activation is centred the same way before it is
//! encoded, unless `cfg.json` says `"centre_input": false`.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use tl_api::{DictionaryInfo, FeatureExample, Site};

use crate::dense::changes::FeaturePart;
use crate::dense::model::DenseModel;
use crate::ops::Mat;
use crate::tokenizer::TokenizerFile;
use crate::weights::Safetensors;

/// The texts a feature's examples are drawn from.
const CORPUS: &str = include_str!("corpus.txt");
/// How many corpus texts each feature remembers.
const KEPT_EXAMPLES: usize = 12;

/// Per feature, the corpus texts it fires on most.
struct Index {
    /// Each text's tokens, with the model's end-of-text token in front as during training.
    texts: Vec<Vec<u32>>,
    /// Per feature, `(strongest activation in the text, text)`, strongest first.
    top: Vec<Vec<(f32, u32)>>,
}

pub struct Dictionary {
    pub name: String,
    pub layer: usize,
    pub site: Site,
    pub features: usize,
    width: usize,
    /// `features x width`: what each feature reads, with the centring folded in.
    read: Mat,
    /// The encoder bias with `-encoder b_dec` folded in.
    read_bias: Vec<f32>,
    /// `features x width`: what each feature writes.
    write: Vec<f32>,
    /// `b_dec`.
    offset: Vec<f32>,
    centre: bool,
    index: OnceLock<Index>,
}

/// The site and layer a TransformerLens hook name stands for.
fn hook(name: &str, layers: usize) -> Result<(usize, Site)> {
    let unknown = || anyhow!("hook point {name:?} is not a site this engine has");
    let rest = name.strip_prefix("blocks.").ok_or_else(unknown)?;
    let (layer, point) = rest.split_once('.').ok_or_else(unknown)?;
    let layer: usize = layer.parse().map_err(|_| unknown())?;
    let (layer, site) = match point {
        "hook_resid_pre" => (layer, Site::ResidPre),
        // The stream leaving a layer is the stream entering the next.
        "hook_resid_post" => (layer + 1, Site::ResidPre),
        "hook_attn_out" => (layer, Site::AttnOut),
        "hook_mlp_out" => (layer, Site::MlpOut),
        _ => return Err(unknown()),
    };
    if layer >= layers {
        bail!("hook point {name:?} is past the model's {layers} layers");
    }
    Ok((layer, site))
}

impl Dictionary {
    /// Load the dictionary in `folder` for a model of `layers` layers and a stream `width` wide.
    pub fn load(folder: &Path, layers: usize, width: usize) -> Result<Self> {
        let name = folder
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| anyhow!("{} has no name", folder.display()))?;
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(folder.join("cfg.json")).context("reading cfg.json")?,
        )
        .context("cfg.json is not JSON")?;
        let text = |key: &str| config.get(key).and_then(|value| value.as_str());
        let hook_name = text("hook_point")
            .or_else(|| text("hook_name"))
            .ok_or_else(|| anyhow!("cfg.json names no hook_point"))?;
        let (layer, site) = hook(hook_name, layers)?;
        if let Some(architecture) = text("architecture") {
            if architecture != "standard" {
                bail!(
                    "a {architecture} autoencoder is not supported, only the standard (ReLU) one"
                );
            }
        }
        if let Some(normalise) = text("normalize_activations") {
            if normalise != "none" {
                bail!("activation normalisation {normalise:?} is not supported");
            }
        }
        let flag = |key: &str, default: bool| {
            config
                .get(key)
                .and_then(|value| value.as_bool())
                .unwrap_or(default)
        };
        // A dictionary trained on TransformerLens activations read a stream whose mean over its
        // dimensions was removed, unless the model was loaded without that processing, which SAELens
        // records. `centre_input` overrides either.
        let trained_centred = config
            .get("model_from_pretrained_kwargs")
            .and_then(|kwargs| kwargs.get("center_writing_weights"))
            .and_then(|value| value.as_bool())
            .unwrap_or(true);
        let centre = flag("centre_input", trained_centred);
        let offset_input = flag("apply_b_dec_to_input", true);

        let file = Safetensors::open(folder.join("sae_weights.safetensors"))?;
        let shape = |name: &str| -> Result<Vec<usize>> {
            Ok(file
                .meta(name)
                .ok_or_else(|| anyhow!("the dictionary has no tensor {name}"))?
                .shape
                .clone())
        };
        let features = match shape("W_dec")?.as_slice() {
            [features, d_in] if *d_in == width => *features,
            other => bail!("W_dec has shape {other:?}, the stream is {width} wide"),
        };
        if shape("W_enc")? != [width, features] {
            bail!(
                "W_enc has shape {:?}, expected [{width}, {features}]",
                shape("W_enc")?
            );
        }
        let encoder = file.decode("W_enc")?;
        let write = file.decode("W_dec")?;
        let offset = file.decode("b_dec")?;
        let mut read_bias = file.decode("b_enc")?;
        if offset.len() != width || read_bias.len() != features {
            bail!("the dictionary's biases do not fit its weights");
        }
        // The encoder is stored `[width, features]`; turn it so that a feature's read direction is a row.
        let mut read = vec![0.0f32; features * width];
        read.par_chunks_mut(width)
            .enumerate()
            .for_each(|(feature, row)| {
                for (dim, value) in row.iter_mut().enumerate() {
                    *value = encoder[dim * features + feature];
                }
            });
        read.par_chunks_mut(width)
            .zip(read_bias.par_iter_mut())
            .for_each(|(row, bias)| {
                if offset_input {
                    *bias -= row.iter().zip(&offset).map(|(r, o)| r * o).sum::<f32>();
                }
                // Reading a centred activation is reading the activation with a row that sums to zero.
                if centre {
                    let mean = row.iter().sum::<f32>() / width as f32;
                    for value in row.iter_mut() {
                        *value -= mean;
                    }
                }
            });
        Ok(Self {
            name,
            layer,
            site,
            features,
            width,
            read: Mat::new(features, width, read),
            read_bias,
            write,
            offset,
            centre,
            index: OnceLock::new(),
        })
    }

    pub fn info(&self) -> DictionaryInfo {
        DictionaryInfo {
            name: self.name.clone(),
            layer: self.layer as u16,
            site: self.site,
            features: self.features as u32,
        }
    }

    /// Every feature's activation for `rows` activations of the site: `rows x features`.
    pub fn encode(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = self.read.matmul_nt(x, rows);
        out.par_chunks_mut(self.features).for_each(|row| {
            for (value, bias) in row.iter_mut().zip(&self.read_bias) {
                *value = (*value + bias).max(0.0);
            }
        });
        out
    }

    /// One feature's activation on each of `rows` activations.
    fn encode_one(&self, feature: usize, x: &[f32]) -> Vec<f32> {
        let read = self.read_row(feature);
        x.chunks_exact(self.width)
            .map(|row| {
                (read.iter().zip(row).map(|(r, v)| r * v).sum::<f32>() + self.read_bias[feature])
                    .max(0.0)
            })
            .collect()
    }

    fn read_row(&self, feature: usize) -> &[f32] {
        &self.read.data[feature * self.width..][..self.width]
    }

    pub fn write_row(&self, feature: usize) -> &[f32] {
        &self.write[feature * self.width..][..self.width]
    }

    /// The share of one activation that its features rebuild: 1 minus the squared error over the squared
    /// length of the activation (centred, when the dictionary reads it centred).
    pub fn explained(&self, x: &[f32], activations: &[f32]) -> f32 {
        let mut rebuilt = self.offset.clone();
        for (feature, activation) in activations.iter().enumerate() {
            if *activation > 0.0 {
                for (sum, w) in rebuilt.iter_mut().zip(self.write_row(feature)) {
                    *sum += activation * w;
                }
            }
        }
        let mean = if self.centre {
            x.iter().sum::<f32>() / self.width as f32
        } else {
            0.0
        };
        let (mut error, mut size) = (0.0f32, 0.0f32);
        for (value, rebuilt) in x.iter().zip(&rebuilt) {
            let value = value - mean;
            error += (value - rebuilt) * (value - rebuilt);
            size += value * value;
        }
        if size > 0.0 {
            1.0 - error / size
        } else {
            0.0
        }
    }

    /// What an intervention on one feature needs.
    pub fn part(&self, feature: u32) -> Result<FeaturePart> {
        let feature = feature as usize;
        if feature >= self.features {
            bail!(
                "feature {feature} is out of range, {} has {} features",
                self.name,
                self.features
            );
        }
        Ok(FeaturePart {
            layer: self.layer,
            site: self.site,
            read: self.read_row(feature).to_vec(),
            bias: self.read_bias[feature],
            write: self.write_row(feature).to_vec(),
        })
    }

    /// The site's activations for every token of a text, run on the plain model.
    fn site_of(&self, model: &DenseModel, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut x = model.embed_sequence(tokens)?;
        let mut state = model.new_state();
        let (mut visits, _) = model.run_layers(0, &mut x, tokens.len(), &mut state, &[], true);
        let visit = visits.swap_remove(self.layer);
        Ok(match self.site {
            Site::ResidPre => visit.resid_pre,
            Site::AttnOut => visit.attn_out,
            Site::MlpOut => visit.mlp_out,
        })
    }

    /// Read the corpus once and remember, for each feature, the texts it fires on most.
    fn index(&self, model: &DenseModel, tokenizer: &TokenizerFile) -> Result<&Index> {
        if let Some(index) = self.index.get() {
            return Ok(index);
        }
        let texts = corpus_texts(tokenizer, model.spec.eos, usize::MAX)?;
        // Per text, the features that fire on it with their strongest activation after the first token.
        let fired: Vec<Vec<(u32, f32)>> = texts
            .par_iter()
            .map(|tokens| -> Result<Vec<(u32, f32)>> {
                let site = self.site_of(model, tokens)?;
                let rows = tokens.len() - 1;
                let activations = self.encode(&site[self.width..], rows);
                let mut most = vec![0.0f32; self.features];
                for row in activations.chunks_exact(self.features) {
                    for (most, value) in most.iter_mut().zip(row) {
                        *most = most.max(*value);
                    }
                }
                Ok(most
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value > 0.0)
                    .map(|(feature, value)| (feature as u32, *value))
                    .collect())
            })
            .collect::<Result<_>>()?;
        let mut top: Vec<Vec<(f32, u32)>> = vec![Vec::new(); self.features];
        for (text, fired) in fired.iter().enumerate() {
            for (feature, value) in fired {
                top[*feature as usize].push((*value, text as u32));
            }
        }
        for list in &mut top {
            list.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            list.truncate(KEPT_EXAMPLES);
        }
        Ok(self.index.get_or_init(|| Index { texts, top }))
    }

    /// The corpus texts `feature` fires on most, each with the feature's activation on every token, and
    /// the number of texts in the corpus.
    pub fn examples(
        &self,
        model: &DenseModel,
        tokenizer: &TokenizerFile,
        feature: usize,
        top: usize,
    ) -> Result<(Vec<FeatureExample>, usize)> {
        let index = self.index(model, tokenizer)?;
        let mut examples = Vec::new();
        for (_, text) in index.top[feature].iter().take(top) {
            let tokens = &index.texts[*text as usize];
            let site = self.site_of(model, tokens)?;
            let activations = self.encode_one(feature, &site[self.width..]);
            // Without the end-of-text token in front.
            examples.push(FeatureExample {
                tokens: tokens[1..].to_vec(),
                activations,
            });
        }
        Ok((examples, index.texts.len()))
    }
}

/// The built-in corpus as token ids, each text behind the end-of-text token a text starts with, up to the
/// text that takes the count past `budget` tokens.
pub(crate) fn corpus_texts(
    tokenizer: &TokenizerFile,
    eos: u32,
    budget: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut texts = Vec::new();
    let mut count = 0usize;
    for line in CORPUS.lines().filter(|line| !line.trim().is_empty()) {
        if count >= budget {
            break;
        }
        let mut tokens = vec![eos];
        tokens.extend(tokenizer.encode(line)?);
        count += tokens.len();
        texts.push(tokens);
    }
    Ok(texts)
}

/// The dictionaries under `sae/` in a model's folder, by name. One that cannot be loaded is reported and
/// left out.
pub fn load_all(directory: &Path, layers: usize, width: usize) -> Vec<Dictionary> {
    let Ok(entries) = std::fs::read_dir(directory.join("sae")) else {
        return Vec::new();
    };
    let mut folders: Vec<_> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.join("cfg.json").is_file())
        .collect();
    folders.sort();
    let mut loaded = Vec::new();
    for folder in folders {
        match Dictionary::load(&folder, layers, width) {
            Ok(dictionary) => loaded.push(dictionary),
            Err(error) => tracing::warn!(
                "leaving out the dictionary in {}: {error:#}",
                folder.display()
            ),
        }
    }
    loaded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_names_map_to_sites() {
        assert_eq!(
            hook("blocks.8.hook_resid_pre", 12).unwrap(),
            (8, Site::ResidPre)
        );
        assert_eq!(
            hook("blocks.8.hook_resid_post", 12).unwrap(),
            (9, Site::ResidPre)
        );
        assert_eq!(
            hook("blocks.3.hook_mlp_out", 12).unwrap(),
            (3, Site::MlpOut)
        );
        assert!(hook("blocks.11.hook_resid_post", 12).is_err());
        assert!(hook("blocks.2.attn.hook_z", 12).is_err());
    }
}
