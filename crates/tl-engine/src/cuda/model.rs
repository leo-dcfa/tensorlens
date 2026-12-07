//! The Inkling 2 Mini forward pass on the GPU.
//!
//! This is the CPU reference (`inkling/model.rs`, `inkling/layer.rs`) step for step, with every tensor
//! in device memory and every step a kernel from `kernels.cu`. The routed experts stay in the 4- and
//! 8-bit form the checkpoint stores them in and are decoded inside the product, so the whole model
//! takes about 20 GB of device memory.
//!
//! Two things stay on the host because they are tiny and their exact behaviour matters: the embedding
//! lookup, and the choice of experts (the router's scores come back, the top-k with its tie-break is
//! the reference's own arithmetic, and the choice goes back as a list).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;

use crate::cuda::driver::{Arg, Buffer, Device, DevicePtr, Frame, Kernel, KernelCell, Module};
use crate::inkling::config::TextConfig;
use crate::inkling::interventions::{SiteOp, VisitIntervention};
use crate::inkling::layer::{LayerWeights, VisitRecord, VisitSublayers};
use crate::inkling::model::{ForwardOutput, ForwardPlan, Model};
use crate::inkling::sconv::ConvWeights;
use crate::ops::Mat;
use crate::quant::{f8_e4m3_to_f32, ue8m0_to_f32, ExpertFormat};

/// The kernel source compiled at start-up.
pub const KERNEL_SOURCE: &str = include_str!("kernels.cu");

/// Threads per block for kernels that reduce over a block (must match `TL_BLOCK`).
const BLOCK: u32 = 256;
/// Outputs per block for kernels that give each output one warp of 32 threads.
const WARPS: u32 = BLOCK / 32;
/// Input rows one warp of the matrix product handles (must match `TL_MATMUL_ROWS`).
const MATMUL_ROWS: usize = 8;
/// Logit-lens rows per vocabulary product: 96 rows of logits are 77 MB of scratch.
const LENS_PANEL: usize = 96;
/// The most tokens one forward reads: the launch grids and the attention scratch are sized for this.
pub const MAX_ROWS: usize = 256;
/// Threads per block for kernels with one long loop per thread.
const WIDE: u32 = 128;
/// The most AttnRes sources a read can see (must match `TL_MAX_SOURCES`).
const MAX_SOURCES: usize = 8;

/// The name of the kernel compiled into the engine.
pub const BUILTIN: &str = "builtin";

/// Whether `name` may name a replacement kernel (it becomes part of a file name).
fn valid_variant(name: &str) -> bool {
    !name.is_empty()
        && name != BUILTIN
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

fn blocks_for(count: usize, block: u32) -> u32 {
    count.div_ceil(block as usize) as u32
}

fn int(value: usize) -> Arg {
    Arg::Int(value as i32)
}

macro_rules! kernels {
    ($($field:ident => $name:literal),* $(,)?) => {
        /// Every kernel the forward pass launches. Each one is a slot: its kernel can be replaced while
        /// the engine runs.
        #[derive(Debug)]
        struct Kernels {
            $($field: KernelCell,)*
            module: Module,
        }

        /// `(slot name, kernel entry point)` for every slot, in source order.
        const SLOTS: &[(&str, &str)] = &[$((stringify!($field), $name),)*];

        impl Kernels {
            fn load(module: Module) -> Result<Self> {
                Ok(Self {
                    $($field: KernelCell::new(module.kernel($name)?),)*
                    module,
                })
            }

            fn cell(&self, slot: &str) -> Option<&KernelCell> {
                match slot {
                    $(stringify!($field) => Some(&self.$field),)*
                    _ => None,
                }
            }
        }
    };
}

kernels! {
    matmul_nt => "tl_matmul_nt",
    rms_norm => "tl_rms_norm",
    row_l2 => "tl_row_l2",
    top_k => "tl_top_k",
    add => "tl_add",
    scale => "tl_scale",
    scale_dim => "tl_scale_dim",
    add_vector => "tl_add_vector",
    sigmoid_in_place => "tl_sigmoid_in_place",
    mul_sigmoid => "tl_mul_sigmoid",
    soft_cap => "tl_soft_cap",
    gather_stream => "tl_gather_stream",
    concat2 => "tl_concat2",
    sconv => "tl_sconv",
    sconv_tail => "tl_sconv_tail",
    clip_heads => "tl_clip_heads",
    rel_profiles => "tl_rel_profiles",
    attention => "tl_attention",
    attn_res_read => "tl_attn_res_read",
    stack_bank => "tl_stack_bank",
    stock_messages => "tl_stock_messages",
    controller_blend => "tl_controller_blend",
    quant_nvfp4 => "tl_quant_nvfp4",
    quant_mxfp8 => "tl_quant_mxfp8",
    expert_gate_up => "tl_expert_gate_up",
    expert_down => "tl_expert_down",
}

/// A dense matrix in device memory, `[rows, cols]` row major.
#[derive(Debug)]
struct GpuMat {
    data: Buffer,
    rows: usize,
    cols: usize,
}

#[derive(Debug)]
struct GpuConv {
    weight: Buffer,
    dynamic: Option<GpuMat>,
    taps: usize,
    dim: usize,
    heads: usize,
    divisor: f32,
}

#[derive(Debug)]
struct GpuController {
    down: GpuMat,
    forget: GpuMat,
    gain: GpuMat,
}

#[derive(Debug)]
struct GpuExperts {
    router: GpuMat,
    gate_bias: Option<Vec<f32>>,
    format: ExpertFormat,
    gate_up_codes: Buffer,
    gate_up_scales: Buffer,
    down_codes: Buffer,
    down_scales: Buffer,
    gate_up_outer: Buffer,
    down_outer: Buffer,
    intermediate: usize,
    top_k: usize,
    route_scale: f32,
    gate_cap: f32,
    up_cap: f32,
}

#[derive(Debug)]
struct GpuLayer {
    index: usize,
    is_local: bool,
    is_boundary: bool,
    qkv_norm: [Buffer; 3],
    ffn_norm: Buffer,
    wq: GpuMat,
    wk: GpuMat,
    wv: GpuMat,
    wr: GpuMat,
    sink: GpuMat,
    gate: GpuMat,
    out: GpuMat,
    q_scale: Buffer,
    r_scale: Buffer,
    rel_basis: GpuMat,
    k_conv: GpuConv,
    v_conv: GpuConv,
    attn_conv: GpuConv,
    mlp_conv: GpuConv,
    experts: GpuExperts,
    controllers: Option<[GpuController; 4]>,
    attn_query: Option<(usize, Buffer)>,
    mlp_query: Buffer,
}

/// What one layer visit keeps between calls, in device memory.
#[derive(Debug)]
struct VisitState {
    /// Keys of every token read, `[position][kv head][dim]`.
    keys: Buffer,
    /// Values, in the same layout.
    values: Buffer,
    /// How many positions `keys` and `values` have room for.
    capacity: usize,
    /// Convolution tails: key, value, attention output, expert output.
    tails: [Buffer; 4],
}

/// The state of a whole sequence on the GPU.
#[derive(Debug)]
pub struct CudaState {
    visits: Vec<VisitState>,
    /// Number of tokens every visit has read.
    pub len: usize,
}

/// The model in device memory.
pub struct CudaModel {
    device: Arc<Device>,
    kernels: Kernels,
    layers: Vec<GpuLayer>,
    embed_norm: Buffer,
    final_norm: Buffer,
    unembed: GpuMat,
    message_queries: Buffer,
    output_query: Buffer,
    e4m3: Buffer,
    ue8m0: Buffer,
    text: TextConfig,
    /// Where replacement kernels are read from (`<slot>.<variant>.cu`), if anywhere.
    kernel_dir: Option<PathBuf>,
    /// The slots running a replacement: slot name to the variant's name and its compiled module.
    replaced: Mutex<HashMap<String, (String, Module)>>,
    /// Per-stage wall time, collected only when `TL_CUDA_PROFILE` is set (it waits for the GPU after
    /// every stage, which slows the forward pass down).
    #[allow(clippy::type_complexity)]
    profile: Option<Mutex<Vec<(&'static str, f64, u64)>>>,
    /// One forward at a time: the scratch pool and the kernel stream are shared.
    busy: Mutex<()>,
}

impl std::fmt::Debug for CudaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaModel")
            .field("device", &self.device.name())
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

fn upload_mat(device: &Arc<Device>, mat: &Mat) -> Result<GpuMat> {
    Ok(GpuMat {
        data: device.upload(&mat.data)?,
        rows: mat.rows,
        cols: mat.cols,
    })
}

fn upload_conv(device: &Arc<Device>, conv: &ConvWeights) -> Result<GpuConv> {
    let divisor = if conv.dynamic.is_some() {
        ((2 * conv.taps + 1) as f32).sqrt()
    } else {
        ((conv.taps + 1) as f32).sqrt()
    };
    Ok(GpuConv {
        weight: device.upload(&conv.weight)?,
        dynamic: conv
            .dynamic
            .as_ref()
            .map(|projection| upload_mat(device, projection))
            .transpose()?,
        taps: conv.taps,
        dim: conv.dim,
        heads: conv.heads.max(1),
        divisor,
    })
}

fn upload_bytes(device: &Arc<Device>, bytes: &[u8]) -> Result<Buffer> {
    let buffer = device.alloc(bytes.len())?;
    device.write(buffer.ptr(), bytes)?;
    Ok(buffer)
}

fn upload_layer(device: &Arc<Device>, model: &Model, layer: &LayerWeights) -> Result<GpuLayer> {
    let checkpoint = model.checkpoint();
    let moe = &layer.moe;
    let experts = GpuExperts {
        router: upload_mat(device, &moe.router)?,
        gate_bias: moe.gate_bias.clone(),
        format: moe.format,
        gate_up_codes: upload_bytes(device, checkpoint.bytes(&moe.gate_up.codes)?)?,
        gate_up_scales: upload_bytes(device, checkpoint.bytes(&moe.gate_up.scales)?)?,
        down_codes: upload_bytes(device, checkpoint.bytes(&moe.down.codes)?)?,
        down_scales: upload_bytes(device, checkpoint.bytes(&moe.down.scales)?)?,
        gate_up_outer: device.upload(&moe.gate_up_outer)?,
        down_outer: device.upload(&moe.down_outer)?,
        intermediate: moe.intermediate,
        top_k: moe.top_k,
        route_scale: moe.route_scale,
        gate_cap: moe.gate_cap,
        up_cap: moe.up_cap,
    };
    let attention = &layer.attention;
    let controllers = match &layer.controllers {
        Some(controllers) => {
            let mut uploaded = Vec::with_capacity(4);
            for controller in controllers {
                uploaded.push(GpuController {
                    down: upload_mat(device, &controller.down)?,
                    forget: upload_mat(device, &controller.forget)?,
                    gain: upload_mat(device, &controller.gain)?,
                });
            }
            Some(
                <[GpuController; 4]>::try_from(uploaded)
                    .map_err(|_| anyhow::anyhow!("a layer has four controllers"))?,
            )
        }
        None => None,
    };
    Ok(GpuLayer {
        index: layer.index,
        is_local: layer.is_local,
        is_boundary: layer.is_boundary,
        qkv_norm: [
            device.upload(&layer.qkv_norm[0])?,
            device.upload(&layer.qkv_norm[1])?,
            device.upload(&layer.qkv_norm[2])?,
        ],
        ffn_norm: device.upload(&layer.ffn_norm)?,
        wq: upload_mat(device, &attention.wq)?,
        wk: upload_mat(device, &attention.wk)?,
        wv: upload_mat(device, &attention.wv)?,
        wr: upload_mat(device, &attention.wr)?,
        sink: upload_mat(device, &attention.sink)?,
        gate: upload_mat(device, &attention.gate)?,
        out: upload_mat(device, &attention.out)?,
        q_scale: device.upload(&attention.q_scale)?,
        r_scale: device.upload(&attention.r_scale)?,
        rel_basis: upload_mat(device, &attention.rel_basis)?,
        k_conv: upload_conv(device, &layer.k_conv)?,
        v_conv: upload_conv(device, &layer.v_conv)?,
        attn_conv: upload_conv(device, &layer.attn_conv)?,
        mlp_conv: upload_conv(device, &layer.mlp_conv)?,
        experts,
        controllers,
        attn_query: match &layer.attn_query {
            Some((count, data)) => Some((*count, device.upload(data)?)),
            None => None,
        },
        mlp_query: device.upload(&layer.mlp_query)?,
    })
}

/// The routed experts of one row: `(expert, probability)`, strongest first, exactly as the reference
/// picks them (`MoeWeights::run`).
fn route_row(
    scores: &[f32],
    bias: Option<&[f32]>,
    ablated: &[u16],
    top_k: usize,
    route_scale: f32,
) -> Vec<(u16, f32)> {
    let mut ranking: Vec<(f32, usize)> = (0..scores.len())
        .filter(|expert| !ablated.contains(&(*expert as u16)))
        .map(|expert| {
            let bias = bias.map_or(0.0, |bias| bias.get(expert).copied().unwrap_or(0.0));
            (scores[expert] + bias, expert)
        })
        .collect();
    ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
    let chosen = &ranking[..top_k.min(ranking.len())];
    let sum: f32 = chosen
        .iter()
        .map(|(_, expert)| scores[*expert])
        .sum::<f32>();
    let normaliser = if sum != 0.0 { sum } else { 1.0 };
    chosen
        .iter()
        .map(|(_, expert)| (*expert as u16, scores[*expert] / normaliser * route_scale))
        .collect()
}

/// What one visit hands back to the forward loop.
struct VisitOutcome {
    experts: Vec<Vec<(u16, f32)>>,
    sublayers: Option<VisitSublayers>,
}

/// Where a traced visit writes its three sites and their norms.
#[derive(Clone, Copy)]
struct RecordSlots {
    resid: DevicePtr,
    attn: DevicePtr,
    mlp: DevicePtr,
    norms: DevicePtr,
}

impl CudaModel {
    /// Compile the kernels and copy `model`'s weights to GPU `ordinal`.
    pub fn load(model: &Model, ordinal: u32, kernel_dir: Option<PathBuf>) -> Result<Self> {
        let device = Device::open(ordinal)?;
        let module = device
            .compile("kernels.cu", KERNEL_SOURCE, false)
            .context("compiling the tensorlens kernels")?;
        let kernels = Kernels::load(module)?;
        let layers = model
            .layers()
            .iter()
            .map(|layer| {
                upload_layer(&device, model, layer)
                    .with_context(|| format!("copying layer {} to the GPU", layer.index))
            })
            .collect::<Result<Vec<_>>>()?;
        let e4m3: Vec<f32> = (0..=255u8).map(f8_e4m3_to_f32).collect();
        let ue8m0: Vec<f32> = (0..=255u8).map(ue8m0_to_f32).collect();
        let loaded = Self {
            kernels,
            layers,
            embed_norm: device.upload(model.embed_norm_weight())?,
            final_norm: device.upload(model.final_norm_weight())?,
            unembed: upload_mat(&device, model.unembed())?,
            message_queries: device.upload(model.message_queries())?,
            output_query: device.upload(model.output_query())?,
            e4m3: device.upload(&e4m3)?,
            ue8m0: device.upload(&ue8m0)?,
            text: model.config.text.clone(),
            kernel_dir,
            replaced: Mutex::new(HashMap::new()),
            profile: std::env::var_os("TL_CUDA_PROFILE").map(|_| Mutex::new(Vec::new())),
            busy: Mutex::new(()),
            device,
        };
        loaded.device.synchronize()?;
        Ok(loaded)
    }

    /// The replacement kernels on disk for `slot`: files named `<slot>.<variant>.cu` in the kernel folder.
    fn variants_on_disk(&self, slot: &str) -> Vec<String> {
        let Some(directory) = &self.kernel_dir else {
            return Vec::new();
        };
        let Ok(entries) = std::fs::read_dir(directory) else {
            return Vec::new();
        };
        let prefix = format!("{slot}.");
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter_map(|name| {
                let variant = name.strip_prefix(&prefix)?.strip_suffix(".cu")?;
                valid_variant(variant).then(|| variant.to_string())
            })
            .collect();
        names.sort();
        names
    }

    /// Every kernel slot: `(slot, active variant, available variants)`.
    ///
    /// `builtin` is the kernel compiled into the engine; the others are files in the kernel folder,
    /// listed fresh on every call so a file written while the engine runs shows up.
    pub fn kernel_slots(&self) -> Vec<(String, String, Vec<String>)> {
        let replaced = self.replaced.lock();
        SLOTS
            .iter()
            .map(|(slot, _)| {
                let active = replaced
                    .get(*slot)
                    .map_or_else(|| BUILTIN.to_string(), |(variant, _)| variant.clone());
                let mut available = vec![BUILTIN.to_string()];
                available.extend(self.variants_on_disk(slot));
                (slot.to_string(), active, available)
            })
            .collect()
    }

    /// Switch `slot` to `variant`: `builtin`, or a file `<slot>.<variant>.cu` in the kernel folder.
    ///
    /// The file is compiled now, so selecting a variant again after editing it picks up the edit. It is
    /// compiled after the engine's own kernel source, so it may use every helper defined there, and it
    /// must define the slot's entry point with the built-in kernel's exact parameters. The switch
    /// happens between forward passes.
    ///
    /// A replacement is trusted code running beside the weights. One that writes out of bounds can damage
    /// them, and one that faults leaves the GPU context unusable; either way the engine must be restarted.
    pub fn set_kernel(&self, slot: &str, variant: &str) -> Result<()> {
        let Some((_, entry)) = SLOTS.iter().find(|(name, _)| *name == slot) else {
            bail!("unknown kernel slot {slot:?}");
        };
        let kernels = &self.kernels;
        let cell = kernels
            .cell(slot)
            .ok_or_else(|| anyhow::anyhow!("unknown kernel slot {slot:?}"))?;
        let _busy = self.busy.lock();
        self.device.make_current()?;
        // Nothing may be queued while a kernel changes hands: wait first, so that every step after it
        // either fully happens or leaves the slot exactly as it was.
        self.device.synchronize()?;
        if variant == BUILTIN {
            cell.set(kernels.module.kernel(entry)?);
            self.replaced.lock().remove(slot);
            return Ok(());
        }
        if !valid_variant(variant) {
            bail!("a kernel variant's name is lower-case letters, digits, '-' and '_', got {variant:?}");
        }
        let Some(directory) = &self.kernel_dir else {
            bail!("kernel {slot:?} has no variant {variant:?}: the engine was started without a kernel folder");
        };
        let path = directory.join(format!("{slot}.{variant}.cu"));
        let user = std::fs::read_to_string(&path).with_context(|| {
            format!(
                "kernel {slot:?} has no variant {variant:?} ({})",
                path.display()
            )
        })?;
        // The engine's own source comes first with its entry point renamed out of the way, so the
        // replacement can use every helper and still define the entry point itself.
        let source = format!(
            "#define {entry} {entry}_builtin\n{KERNEL_SOURCE}\n#undef {entry}\n#line 1 \"{slot}.{variant}.cu\"\n{user}"
        );
        let module = self
            .device
            .compile(&format!("{slot}.{variant}.cu"), &source, false)?;
        let kernel = module
            .kernel(entry)
            .with_context(|| format!("{} must define `{entry}`", path.display()))?;
        // The module is stored before the slot points into it, and any module it replaces is dropped
        // only after the slot has moved on.
        let previous = self
            .replaced
            .lock()
            .insert(slot.to_string(), (variant.to_string(), module));
        cell.set(kernel);
        drop(previous);
        Ok(())
    }

    /// When profiling, wait for the GPU and charge the time since `since` to `stage`.
    fn stage(&self, stage: &'static str, since: &mut std::time::Instant) -> Result<()> {
        if let Some(profile) = &self.profile {
            self.device.synchronize()?;
            let seconds = since.elapsed().as_secs_f64();
            let mut profile = profile.lock();
            match profile.iter_mut().find(|(name, _, _)| *name == stage) {
                Some(entry) => {
                    entry.1 += seconds;
                    entry.2 += 1;
                }
                None => profile.push((stage, seconds, 1)),
            }
            *since = std::time::Instant::now();
        }
        Ok(())
    }

    /// The per-stage times collected so far (empty unless `TL_CUDA_PROFILE` is set), and a reset.
    pub fn take_profile(&self) -> Vec<(&'static str, f64, u64)> {
        self.profile
            .as_ref()
            .map(|profile| std::mem::take(&mut *profile.lock()))
            .unwrap_or_default()
    }

    /// The GPU's name.
    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    /// Free and total device memory, in bytes.
    pub fn memory(&self) -> Result<(usize, usize)> {
        self.device.make_current()?;
        self.device.memory()
    }

    /// Fresh state for a schedule with `visits` visits.
    pub fn new_state_for(&self, visits: usize) -> Result<CudaState> {
        self.device.make_current()?;
        let text = &self.text;
        let keep = text.sconv_kernel_size - 1;
        let kv_width = text.kv_width();
        let capacity = 256usize;
        let zeros = |count: usize| self.device.upload(&vec![0.0f32; count]);
        let mut states = Vec::with_capacity(visits);
        for _ in 0..visits {
            states.push(VisitState {
                keys: self.device.alloc(capacity * kv_width * 4)?,
                values: self.device.alloc(capacity * kv_width * 4)?,
                capacity,
                tails: [
                    zeros(keep * kv_width)?,
                    zeros(keep * kv_width)?,
                    zeros(keep * text.hidden_size)?,
                    zeros(keep * text.hidden_size)?,
                ],
            });
        }
        Ok(CudaState {
            visits: states,
            len: 0,
        })
    }

    fn launch(
        &self,
        kernel: Kernel,
        grid: (u32, u32),
        block: u32,
        arguments: &[Arg],
    ) -> Result<()> {
        self.device.launch(kernel, grid, block, arguments)
    }

    fn matmul(&self, out: DevicePtr, x: DevicePtr, w: &GpuMat, rows: usize) -> Result<()> {
        self.launch(
            self.kernels.matmul_nt.get(),
            (blocks_for(w.rows, WARPS), rows.div_ceil(MATMUL_ROWS) as u32),
            BLOCK,
            &[
                Arg::Ptr(out),
                Arg::Ptr(x),
                Arg::Ptr(w.data.ptr()),
                int(rows),
                int(w.cols),
                int(w.rows),
            ],
        )
    }

    /// `x * w^T` into fresh scratch.
    fn project(
        &self,
        frame: &mut Frame,
        x: DevicePtr,
        w: &GpuMat,
        rows: usize,
    ) -> Result<DevicePtr> {
        let out = frame.words(rows * w.rows)?;
        self.matmul(out, x, w, rows)?;
        Ok(out)
    }

    fn rms_norm(
        &self,
        out: DevicePtr,
        x: DevicePtr,
        gain: Option<DevicePtr>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        self.launch(
            self.kernels.rms_norm.get(),
            (rows as u32, 1),
            BLOCK,
            &[
                Arg::Ptr(out),
                Arg::Ptr(x),
                Arg::Ptr(gain.unwrap_or(0)),
                int(rows),
                int(dim),
                Arg::Float(self.text.rms_norm_eps),
            ],
        )
    }

    fn normed(
        &self,
        frame: &mut Frame,
        x: DevicePtr,
        gain: Option<DevicePtr>,
        rows: usize,
        dim: usize,
    ) -> Result<DevicePtr> {
        let out = frame.words(rows * dim)?;
        self.rms_norm(out, x, gain, rows, dim)?;
        Ok(out)
    }

    fn elementwise(&self, kernel: Kernel, count: usize, arguments: &[Arg]) -> Result<()> {
        self.launch(kernel, (blocks_for(count, BLOCK), 1), BLOCK, arguments)
    }

    fn copy_words(&self, dst: DevicePtr, src: DevicePtr, count: usize) -> Result<()> {
        self.device.copy(dst, src, count * 4)
    }

    /// Apply a site's operations in order, in place.
    fn apply_ops(
        &self,
        frame: &mut Frame,
        values: DevicePtr,
        ops: &[SiteOp],
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        for op in ops {
            match op {
                SiteOp::Scale(factor) => self.elementwise(
                    self.kernels.scale.get(),
                    rows * dim,
                    &[Arg::Ptr(values), int(rows * dim), Arg::Float(*factor)],
                )?,
                SiteOp::ScaleDim(index, factor) => {
                    if (*index as usize) < dim {
                        self.elementwise(
                            self.kernels.scale_dim.get(),
                            rows,
                            &[
                                Arg::Ptr(values),
                                int(rows),
                                int(dim),
                                Arg::Int(*index as i32),
                                Arg::Float(*factor),
                            ],
                        )?;
                    }
                }
                SiteOp::Add(direction) => {
                    let mut padded = direction.clone();
                    padded.resize(dim, 0.0);
                    let vector = frame.words(dim)?;
                    self.device.write(vector, bytemuck::cast_slice(&padded))?;
                    self.elementwise(
                        self.kernels.add_vector.get(),
                        rows * dim,
                        &[Arg::Ptr(values), Arg::Ptr(vector), int(rows), int(dim)],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// An AttnRes read of `blocks[..nblocks] + partial` with `count` queries, `[rows][count][dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_res_read(
        &self,
        frame: &mut Frame,
        blocks: DevicePtr,
        nblocks: usize,
        partial: DevicePtr,
        queries: DevicePtr,
        count: usize,
        rows: usize,
    ) -> Result<DevicePtr> {
        if nblocks + 1 > MAX_SOURCES {
            bail!(
                "an AttnRes read over {} sources is more than the kernel holds",
                nblocks + 1
            );
        }
        let dim = self.text.hidden_size;
        let out = frame.words(rows * count * dim)?;
        self.launch(
            self.kernels.attn_res_read.get(),
            ((rows * count) as u32, 1),
            BLOCK,
            &[
                Arg::Ptr(out),
                Arg::Ptr(blocks),
                Arg::Ptr(partial),
                Arg::Ptr(queries),
                int(count),
                int(rows),
                int(dim),
                int(nblocks),
                Arg::Float(self.text.rms_norm_eps),
                Arg::Int(i32::from(self.text.attn_res_normalize_values)),
            ],
        )?;
        Ok(out)
    }

    /// One stream of a `[rows][count][dim]` read as `[rows][dim]`.
    fn stream_of(
        &self,
        frame: &mut Frame,
        source: DevicePtr,
        count: usize,
        index: usize,
        rows: usize,
    ) -> Result<DevicePtr> {
        if count == 1 {
            return Ok(source);
        }
        let dim = self.text.hidden_size;
        let out = frame.words(rows * dim)?;
        self.elementwise(
            self.kernels.gather_stream.get(),
            rows * dim,
            &[
                Arg::Ptr(out),
                Arg::Ptr(source),
                int(rows),
                int(count),
                int(index),
                int(dim),
            ],
        )?;
        Ok(out)
    }

    /// Blend a loop message into a sublayer input (`Controller::apply`).
    fn blend(
        &self,
        frame: &mut Frame,
        controller: &GpuController,
        dest: DevicePtr,
        message: DevicePtr,
        rows: usize,
    ) -> Result<DevicePtr> {
        let dim = self.text.hidden_size;
        let dest_norm = self.normed(frame, dest, None, rows, dim)?;
        let message_norm = self.normed(frame, message, None, rows, dim)?;
        let mixed = frame.words(rows * 2 * dim)?;
        self.elementwise(
            self.kernels.concat2.get(),
            rows * dim,
            &[
                Arg::Ptr(mixed),
                Arg::Ptr(dest_norm),
                Arg::Ptr(message_norm),
                int(rows),
                int(dim),
            ],
        )?;
        let state = self.project(frame, mixed, &controller.down, rows)?;
        let forget = self.project(frame, state, &controller.forget, rows)?;
        let gain = self.project(frame, state, &controller.gain, rows)?;
        let out = frame.words(rows * dim)?;
        self.elementwise(
            self.kernels.controller_blend.get(),
            rows * dim,
            &[
                Arg::Ptr(out),
                Arg::Ptr(forget),
                Arg::Ptr(gain),
                Arg::Ptr(dest),
                Arg::Ptr(message),
                int(rows * dim),
            ],
        )?;
        Ok(out)
    }

    /// One short convolution over `rows` new rows, updating the tail (`sconv::convolve`).
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        frame: &mut Frame,
        out: DevicePtr,
        conv: &GpuConv,
        tail: &Buffer,
        x: DevicePtr,
        rows: usize,
        drive: Option<DevicePtr>,
    ) -> Result<()> {
        let change = match (&conv.dynamic, drive) {
            (Some(projection), Some(input)) => self.project(frame, input, projection, rows)?,
            (Some(_), None) => bail!("a dynamic convolution needs its projection input"),
            (None, _) => 0,
        };
        let keep = conv.taps - 1;
        self.launch(
            self.kernels.sconv.get(),
            (blocks_for(conv.dim, BLOCK), rows as u32),
            BLOCK,
            &[
                Arg::Ptr(out),
                Arg::Ptr(x),
                Arg::Ptr(tail.ptr()),
                Arg::Ptr(conv.weight.ptr()),
                Arg::Ptr(change),
                int(rows),
                int(conv.dim),
                int(conv.taps),
                int(conv.heads),
                Arg::Float(conv.divisor),
            ],
        )?;
        let next = frame.words(keep * conv.dim)?;
        self.launch(
            self.kernels.sconv_tail.get(),
            (blocks_for(conv.dim, BLOCK), keep as u32),
            BLOCK,
            &[
                Arg::Ptr(next),
                Arg::Ptr(x),
                Arg::Ptr(tail.ptr()),
                int(rows),
                int(conv.dim),
                int(keep),
            ],
        )?;
        self.copy_words(tail.ptr(), next, keep * conv.dim)
    }

    /// Make room for `needed` positions in a visit's key/value cache, keeping the `used` it holds.
    fn reserve(&self, state: &mut VisitState, used: usize, needed: usize) -> Result<()> {
        if needed <= state.capacity {
            return Ok(());
        }
        let kv_width = self.text.kv_width();
        let capacity = needed.next_power_of_two();
        let keys = self.device.alloc(capacity * kv_width * 4)?;
        let values = self.device.alloc(capacity * kv_width * 4)?;
        self.copy_words(keys.ptr(), state.keys.ptr(), used * kv_width)?;
        self.copy_words(values.ptr(), state.values.ptr(), used * kv_width)?;
        // The old buffers are freed when replaced; nothing queued may still be reading them.
        self.device.synchronize()?;
        state.keys = keys;
        state.values = values;
        state.capacity = capacity;
        Ok(())
    }

    /// One visit's attention (`attention::attention`).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        frame: &mut Frame,
        layer: &GpuLayer,
        state: &mut VisitState,
        q_in: DevicePtr,
        k_in: DevicePtr,
        v_in: DevicePtr,
        rows: usize,
        offset: usize,
    ) -> Result<DevicePtr> {
        let text = &self.text;
        let heads = text.num_attention_heads;
        let kv_heads = text.num_key_value_heads;
        let dim = text.head_dim;
        let d_rel = text.d_rel;
        let extent = text.rel_extent;
        let kv_width = kv_heads * dim;
        let q_lin = self.project(frame, q_in, &layer.wq, rows)?;
        let r_lin = self.project(frame, q_in, &layer.wr, rows)?;
        let sink_lin = self.project(frame, q_in, &layer.sink, rows)?;
        let gate_lin = self.project(frame, q_in, &layer.gate, rows)?;
        let k_lin = self.project(frame, k_in, &layer.wk, rows)?;
        let v_lin = self.project(frame, v_in, &layer.wv, rows)?;

        let k_conv = frame.words(rows * kv_width)?;
        let v_conv = frame.words(rows * kv_width)?;
        let [k_tail, v_tail, _, _] = &state.tails;
        self.convolve(
            frame,
            k_conv,
            &layer.k_conv,
            k_tail,
            k_lin,
            rows,
            Some(k_in),
        )?;
        self.convolve(
            frame,
            v_conv,
            &layer.v_conv,
            v_tail,
            v_lin,
            rows,
            Some(v_in),
        )?;

        let use_tau = !layer.is_local;
        let clip = |out: DevicePtr,
                    x: DevicePtr,
                    scale: DevicePtr,
                    groups: usize,
                    width: usize,
                    limit: f32,
                    tau: bool|
         -> Result<()> {
            self.launch(
                self.kernels.clip_heads.get(),
                ((rows * groups) as u32, 1),
                BLOCK,
                &[
                    Arg::Ptr(out),
                    Arg::Ptr(x),
                    Arg::Ptr(scale),
                    int(rows),
                    int(groups),
                    int(width),
                    Arg::Float(limit),
                    Arg::Int(i32::from(tau)),
                    Arg::Float(text.log_scaling_alpha),
                    Arg::Float(text.log_scaling_n_floor),
                    int(offset),
                ],
            )
        };
        let q = frame.words(rows * heads * dim)?;
        clip(
            q,
            q_lin,
            layer.q_scale.ptr(),
            heads,
            dim,
            text.qk_l2_clip_threshold,
            use_tau,
        )?;
        let rel = frame.words(rows * heads * d_rel)?;
        clip(
            rel,
            r_lin,
            layer.r_scale.ptr(),
            heads,
            d_rel,
            text.rel_l2_clip_threshold,
            use_tau,
        )?;
        let k = frame.words(rows * kv_width)?;
        clip(
            k,
            k_conv,
            0,
            kv_heads,
            dim,
            text.qk_l2_clip_threshold,
            false,
        )?;
        let v = if text.use_value_norm_no_gamma {
            self.normed(frame, v_conv, None, rows * kv_heads, dim)?
        } else {
            v_conv
        };
        let profiles = frame.words(rows * heads * extent)?;
        self.launch(
            self.kernels.rel_profiles.get(),
            (blocks_for(extent, BLOCK), (rows * heads) as u32),
            BLOCK,
            &[
                Arg::Ptr(profiles),
                Arg::Ptr(rel),
                Arg::Ptr(layer.rel_basis.data.ptr()),
                int(rows * heads),
                int(d_rel),
                int(extent),
            ],
        )?;

        // Append the new keys and values, then attend over the whole history.
        self.reserve(state, offset, offset + rows)?;
        let at = (offset * kv_width * 4) as u64;
        self.copy_words(state.keys.ptr() + at, k, rows * kv_width)?;
        self.copy_words(state.values.ptr() + at, v, rows * kv_width)?;
        let keys_len = offset + rows;
        let window = if layer.is_local {
            text.sliding_window_size
        } else {
            0
        };
        let scores = frame.words(rows * heads * keys_len)?;
        let attended = frame.words(rows * heads * dim)?;
        self.launch(
            self.kernels.attention.get(),
            ((rows * heads) as u32, 1),
            WIDE,
            &[
                Arg::Ptr(attended),
                Arg::Ptr(scores),
                Arg::Ptr(q),
                Arg::Ptr(profiles),
                Arg::Ptr(sink_lin),
                Arg::Ptr(state.keys.ptr()),
                Arg::Ptr(state.values.ptr()),
                int(rows),
                int(heads),
                int(kv_heads),
                int(dim),
                int(text.query_heads_per_kv()),
                int(keys_len),
                int(offset),
                int(window),
                int(extent),
                Arg::Float(1.0 / (dim as f32).sqrt()),
            ],
        )?;
        let width = heads * dim;
        let gated = frame.words(rows * width)?;
        self.elementwise(
            self.kernels.mul_sigmoid.get(),
            rows * width,
            &[
                Arg::Ptr(gated),
                Arg::Ptr(attended),
                Arg::Ptr(gate_lin),
                int(rows * width),
            ],
        )?;
        self.project(frame, gated, &layer.out, rows)
    }

    /// The routed experts (`MoeWeights::run`): returns the output `[rows][hidden]` and the routing.
    #[allow(clippy::type_complexity)]
    fn experts(
        &self,
        frame: &mut Frame,
        experts: &GpuExperts,
        x: DevicePtr,
        rows: usize,
        ablated: &[u16],
    ) -> Result<(DevicePtr, Vec<Vec<(u16, f32)>>)> {
        let hidden = self.text.hidden_size;
        let inter = experts.intermediate;
        let top_k = experts.top_k;
        let count = experts.router.rows;
        let scores = self.project(frame, x, &experts.router, rows)?;
        self.elementwise(
            self.kernels.sigmoid_in_place.get(),
            rows * count,
            &[Arg::Ptr(scores), int(rows * count)],
        )?;
        let mut clock = std::time::Instant::now();
        let scores: Vec<f32> = self.device.read(scores, rows * count)?;
        self.stage("  experts: router", &mut clock)?;
        let mut routed = Vec::with_capacity(rows);
        let mut pair_expert = vec![-1i32; rows * top_k];
        let mut pair_prob = vec![0.0f32; rows * top_k];
        for row in 0..rows {
            let hits = route_row(
                &scores[row * count..(row + 1) * count],
                experts.gate_bias.as_deref(),
                ablated,
                top_k,
                experts.route_scale,
            );
            // The reference adds a row's experts in ascending expert order; so does the kernel.
            let mut ordered = hits.clone();
            ordered.sort_by_key(|(expert, _)| *expert);
            for (slot, (expert, probability)) in ordered.iter().enumerate() {
                pair_expert[row * top_k + slot] = i32::from(*expert);
                pair_prob[row * top_k + slot] = *probability;
            }
            routed.push(hits);
        }
        let pairs = rows * top_k;
        let pair_expert_gpu = frame.words(pairs)?;
        let pair_prob_gpu = frame.words(pairs)?;
        self.device
            .write(pair_expert_gpu, bytemuck::cast_slice(&pair_expert))?;
        self.device
            .write(pair_prob_gpu, bytemuck::cast_slice(&pair_prob))?;
        let fp8 = experts.format == ExpertFormat::MxFp8;
        let quantiser = if fp8 {
            self.kernels.quant_mxfp8.get()
        } else {
            self.kernels.quant_nvfp4.get()
        };
        let quantise =
            |out: DevicePtr, outer: DevicePtr, x: DevicePtr, rows: usize, cols: usize| {
                self.launch(
                    quantiser,
                    (rows as u32, 1),
                    BLOCK,
                    &[
                        Arg::Ptr(out),
                        Arg::Ptr(outer),
                        Arg::Ptr(x),
                        int(rows),
                        int(cols),
                    ],
                )
            };
        let xq = frame.words(rows * hidden)?;
        let x_outer = frame.words(rows)?;
        self.stage("  experts: routing on host", &mut clock)?;
        quantise(xq, x_outer, x, rows, hidden)?;
        self.stage("  experts: quantise", &mut clock)?;
        let act = frame.words(pairs * inter)?;
        self.launch(
            self.kernels.expert_gate_up.get(),
            (blocks_for(inter, WARPS), pairs as u32),
            BLOCK,
            &[
                Arg::Ptr(act),
                Arg::Ptr(xq),
                Arg::Ptr(x_outer),
                Arg::Ptr(pair_expert_gpu),
                Arg::Ptr(experts.gate_up_codes.ptr()),
                Arg::Ptr(experts.gate_up_scales.ptr()),
                Arg::Ptr(experts.gate_up_outer.ptr()),
                Arg::Ptr(self.e4m3.ptr()),
                Arg::Ptr(self.ue8m0.ptr()),
                int(pairs),
                int(top_k),
                int(hidden),
                int(inter),
                Arg::Int(i32::from(fp8)),
                Arg::Float(experts.gate_cap),
                Arg::Float(experts.up_cap),
            ],
        )?;
        self.stage("  experts: gate/up", &mut clock)?;
        let act_q = frame.words(pairs * inter)?;
        let act_outer = frame.words(pairs)?;
        quantise(act_q, act_outer, act, pairs, inter)?;
        self.stage("  experts: quantise", &mut clock)?;
        let out = frame.words(rows * hidden)?;
        self.launch(
            self.kernels.expert_down.get(),
            (blocks_for(hidden, WARPS), rows as u32),
            BLOCK,
            &[
                Arg::Ptr(out),
                Arg::Ptr(act_q),
                Arg::Ptr(act_outer),
                Arg::Ptr(pair_expert_gpu),
                Arg::Ptr(pair_prob_gpu),
                Arg::Ptr(experts.down_codes.ptr()),
                Arg::Ptr(experts.down_scales.ptr()),
                Arg::Ptr(experts.down_outer.ptr()),
                Arg::Ptr(self.e4m3.ptr()),
                Arg::Ptr(self.ue8m0.ptr()),
                int(rows),
                int(top_k),
                int(hidden),
                int(inter),
                Arg::Int(i32::from(fp8)),
            ],
        )?;
        self.stage("  experts: down", &mut clock)?;
        Ok((out, routed))
    }

    /// One visit of one layer (`LayerWeights::forward`). Reads the stream at `x`, writes the next
    /// stream to `out`, and pushes onto the block stack when the layer closes a block.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        layer: &GpuLayer,
        state: &mut VisitState,
        x: DevicePtr,
        out: DevicePtr,
        blocks: DevicePtr,
        nblocks: &mut usize,
        message: Option<DevicePtr>,
        rows: usize,
        offset: usize,
        intervention: Option<&VisitIntervention>,
        slots: Option<RecordSlots>,
        record_sublayers: bool,
    ) -> Result<VisitOutcome> {
        let hidden = self.text.hidden_size;
        let n = rows * hidden;
        let mut frame = Frame::new(&self.device);
        let frame = &mut frame;

        // The stream entering the visit, after any `ResidPre` change.
        let resid_ops = intervention.map_or(&[][..], |i| i.resid.as_slice());
        let stream = match slots {
            Some(slots) => slots.resid,
            None if !resid_ops.is_empty() => frame.words(n)?,
            None => x,
        };
        if stream != x {
            self.copy_words(stream, x, n)?;
        }
        self.apply_ops(frame, stream, resid_ops, rows, hidden)?;

        // The attention input: an AttnRes read, or the stream itself on the first layer.
        let (count, read) = match &layer.attn_query {
            Some((count, query)) => (
                *count,
                self.attn_res_read(frame, blocks, *nblocks, stream, query.ptr(), *count, rows)?,
            ),
            None => (1, stream),
        };
        let mut clock = std::time::Instant::now();
        let mix = |frame: &mut Frame, index: usize, source: DevicePtr| -> Result<DevicePtr> {
            match (message, &layer.controllers) {
                (Some(message), Some(controllers)) => {
                    let stream = self.stream_of(frame, message, 4, index, rows)?;
                    self.blend(frame, &controllers[index], source, stream, rows)
                }
                _ => Ok(source),
            }
        };
        // A local layer reads one source and normalises all three branches with the same gain.
        let (k_index, v_index) = if layer.is_local { (0, 0) } else { (1, 2) };
        let q_source = self.stream_of(frame, read, count, 0, rows)?;
        let k_source = self.stream_of(frame, read, count, k_index.min(count - 1), rows)?;
        let v_source = self.stream_of(frame, read, count, v_index.min(count - 1), rows)?;
        let q_mixed = mix(frame, 0, q_source)?;
        let k_mixed = mix(frame, 1, k_source)?;
        let v_mixed = mix(frame, 2, v_source)?;
        let q_in = self.normed(frame, q_mixed, Some(layer.qkv_norm[0].ptr()), rows, hidden)?;
        let k_in = self.normed(frame, k_mixed, Some(layer.qkv_norm[1].ptr()), rows, hidden)?;
        let v_in = self.normed(frame, v_mixed, Some(layer.qkv_norm[2].ptr()), rows, hidden)?;
        self.stage("reads and norms", &mut clock)?;
        let attn = self.attention(frame, layer, state, q_in, k_in, v_in, rows, offset)?;
        self.stage("attention", &mut clock)?;

        // The attention contribution; on a boundary visit it becomes the new partial stream.
        let attn_out = match slots {
            Some(slots) => slots.attn,
            None => frame.words(n)?,
        };
        self.convolve(
            frame,
            attn_out,
            &layer.attn_conv,
            &state.tails[2],
            attn,
            rows,
            None,
        )?;
        if let Some(intervention) = intervention {
            self.apply_ops(frame, attn_out, &intervention.attn, rows, hidden)?;
        }
        let residual = if layer.is_boundary {
            if *nblocks + 2 > MAX_SOURCES {
                bail!(
                    "layer {} would close more blocks than a read can hold",
                    layer.index
                );
            }
            self.copy_words(blocks + (*nblocks * n * 4) as u64, stream, n)?;
            *nblocks += 1;
            attn_out
        } else {
            let residual = frame.words(n)?;
            self.elementwise(
                self.kernels.add.get(),
                n,
                &[
                    Arg::Ptr(residual),
                    Arg::Ptr(stream),
                    Arg::Ptr(attn_out),
                    int(n),
                ],
            )?;
            residual
        };

        // The expert input: an AttnRes read over the blocks and the residual, then the expert norm.
        let read = self.attn_res_read(
            frame,
            blocks,
            *nblocks,
            residual,
            layer.mlp_query.ptr(),
            1,
            rows,
        )?;
        let mixed = mix(frame, 3, read)?;
        let ffn_in = self.normed(frame, mixed, Some(layer.ffn_norm.ptr()), rows, hidden)?;
        self.stage("reads and norms", &mut clock)?;
        let ablated = intervention.map_or(&[][..], |i| i.ablate.as_slice());
        let (routed, experts) = self
            .experts(frame, &layer.experts, ffn_in, rows, ablated)
            .with_context(|| format!("layer {}'s experts", layer.index))?;
        self.stage("experts", &mut clock)?;
        let mlp_out = match slots {
            Some(slots) => slots.mlp,
            None => frame.words(n)?,
        };
        self.convolve(
            frame,
            mlp_out,
            &layer.mlp_conv,
            &state.tails[3],
            routed,
            rows,
            None,
        )?;
        if let Some(intervention) = intervention {
            self.apply_ops(frame, mlp_out, &intervention.mlp, rows, hidden)?;
        }
        self.elementwise(
            self.kernels.add.get(),
            n,
            &[Arg::Ptr(out), Arg::Ptr(residual), Arg::Ptr(mlp_out), int(n)],
        )?;
        if let Some(slots) = slots {
            for (index, values) in [stream, attn_out, mlp_out].into_iter().enumerate() {
                self.launch(
                    self.kernels.row_l2.get(),
                    (rows as u32, 1),
                    BLOCK,
                    &[
                        Arg::Ptr(slots.norms + (index * rows * 4) as u64),
                        Arg::Ptr(values),
                        int(rows),
                        int(hidden),
                    ],
                )?;
            }
        }
        self.stage("convolutions and joins", &mut clock)?;
        let sublayers = if record_sublayers {
            Some(VisitSublayers {
                attn: self.device.read(attn, n)?,
                resid_mid: self.device.read(residual, n)?,
                mlp_in: self.device.read(ffn_in, n)?,
                mlp: self.device.read(routed, n)?,
            })
        } else {
            None
        };
        Ok(VisitOutcome { experts, sublayers })
    }

    /// The logit lens of `count` residual vectors (`lens::lens`): the final norm, the unembedding, the
    /// soft cap, and the top `k` tokens of each with their probabilities over the whole vocabulary.
    pub fn lens(&self, residuals: &[f32], count: usize, k: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let _busy = self.busy.lock();
        self.device.make_current()?;
        let width = self.text.hidden_size;
        let vocabulary = self.unembed.rows;
        if residuals.len() != count * width {
            bail!(
                "the lens was given {} values, expected {count} x {width}",
                residuals.len()
            );
        }
        if k == 0 || k > vocabulary {
            bail!("a lens needs between 1 and {vocabulary} candidates");
        }
        let mut out = Vec::with_capacity(count);
        for start in (0..count).step_by(LENS_PANEL) {
            let rows = LENS_PANEL.min(count - start);
            let mut frame = Frame::new(&self.device);
            let input = frame.words(rows * width)?;
            self.device.write(
                input,
                bytemuck::cast_slice(&residuals[start * width..(start + rows) * width]),
            )?;
            let normed =
                self.normed(&mut frame, input, Some(self.final_norm.ptr()), rows, width)?;
            let logits = self.project(&mut frame, normed, &self.unembed, rows)?;
            if self.text.final_logit_softcapping != 0.0 {
                self.elementwise(
                    self.kernels.soft_cap.get(),
                    rows * vocabulary,
                    &[
                        Arg::Ptr(logits),
                        int(rows * vocabulary),
                        Arg::Float(self.text.final_logit_softcapping),
                    ],
                )?;
            }
            let ids = frame.words(rows * k)?;
            let probs = frame.words(rows * k)?;
            self.launch(
                self.kernels.top_k.get(),
                (rows as u32, 1),
                BLOCK,
                &[
                    Arg::Ptr(ids),
                    Arg::Ptr(probs),
                    Arg::Ptr(logits),
                    int(rows),
                    int(vocabulary),
                    int(k),
                ],
            )?;
            let ids: Vec<i32> = self.device.read(ids, rows * k)?;
            let probs: Vec<f32> = self.device.read(probs, rows * k)?;
            for row in 0..rows {
                out.push(
                    (0..k)
                        .filter(|pick| ids[row * k + pick] >= 0)
                        .map(|pick| (ids[row * k + pick] as u32, probs[row * k + pick]))
                        .collect(),
                );
            }
        }
        Ok(out)
    }

    /// Run `ids` with the model's own schedule and no interventions (`Model::forward_plain`).
    pub fn forward_plain(
        &self,
        host: &Model,
        ids: &[u32],
        state: &mut CudaState,
        capture: bool,
    ) -> Result<ForwardOutput> {
        let schedule = host.schedule();
        let plan = ForwardPlan {
            schedule: &schedule,
            interventions: &[],
            record: capture,
            record_sublayers: capture,
        };
        self.forward(host, ids, state, &plan)
    }

    /// Continue a prompt greedily for at most `max_new` tokens (`Model::greedy`).
    pub fn greedy(&self, host: &Model, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        let mut generated = Vec::with_capacity(max_new);
        if prompt.is_empty() {
            return Ok(generated);
        }
        let mut state = self.new_state_for(host.visit_order().len())?;
        // A long prompt is read in chunks; only the last chunk's logits pick the first token.
        let mut chunks = prompt.chunks(MAX_ROWS).peekable();
        let mut next: Vec<u32> = Vec::new();
        while let Some(chunk) = chunks.next() {
            if chunks.peek().is_some() {
                self.forward_plain(host, chunk, &mut state, false)?;
            } else {
                next = chunk.to_vec();
            }
        }
        for step in 0..=max_new {
            let output = self.forward_plain(host, &next, &mut state, false)?;
            let token = Model::argmax_last(&output.logits, next.len())?;
            if step == max_new {
                break;
            }
            generated.push(token);
            next = vec![token];
        }
        Ok(generated)
    }

    /// The routed experts' output of one layer for `rows` rows of `x`, with no conv and no residual: the
    /// same substitution seam as `Model::experts_output`.
    pub fn experts_output(&self, layer: usize, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let _busy = self.busy.lock();
        self.device.make_current()?;
        let hidden = self.text.hidden_size;
        if x.len() != rows * hidden {
            bail!("expert input does not have {rows} rows of width {hidden}");
        }
        let weights = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} does not exist"))?;
        let mut frame = Frame::new(&self.device);
        let input = frame.words(rows * hidden)?;
        self.device.write(input, bytemuck::cast_slice(x))?;
        let (out, _) = self.experts(&mut frame, &weights.experts, input, rows, &[])?;
        self.device.read(out, rows * hidden)
    }

    /// Run `ids` through the model, continuing the sequence `state` already holds (`Model::forward`).
    ///
    /// `host` is the CPU copy of the same model: it supplies the embedding rows.
    pub fn forward(
        &self,
        host: &Model,
        ids: &[u32],
        state: &mut CudaState,
        plan: &ForwardPlan<'_>,
    ) -> Result<ForwardOutput> {
        let _busy = self.busy.lock();
        self.device.make_current()?;
        let text = &self.text;
        let rows = ids.len();
        if rows == 0 {
            bail!("forward needs at least one token");
        }
        if rows > MAX_ROWS {
            bail!("one GPU forward reads at most {MAX_ROWS} tokens, got {rows}; read the prompt in chunks");
        }
        let visits = plan.schedule.len();
        if state.visits.len() != visits {
            bail!(
                "state has {} visits, this schedule runs {visits}",
                state.visits.len()
            );
        }
        let width = text.hidden_size;
        let n = rows * width;
        let offset = state.len;
        let mut frame = Frame::new(&self.device);
        let embedded = host.embed(ids)?;
        let embedded_gpu = frame.words(n)?;
        self.device
            .write(embedded_gpu, bytemuck::cast_slice(&embedded))?;
        let mut x = frame.words(n)?;
        let mut spare = frame.words(n)?;
        let entry = frame.words(n)?;
        let blocks = frame.words((MAX_SOURCES - 1) * n)?;
        let bank = frame.words(MAX_SOURCES * n)?;
        let (sites, norms) = if plan.record {
            (
                frame.words(visits * 3 * n)?,
                frame.words(visits * 3 * rows)?,
            )
        } else {
            (0, 0)
        };
        self.rms_norm(x, embedded_gpu, Some(self.embed_norm.ptr()), rows, width)?;

        let mut nblocks = 0usize;
        let mut entry_blocks: Option<usize> = None;
        let mut bank_sources: Option<usize> = None;
        let mut outcomes: Vec<(VisitOutcome, usize)> = Vec::with_capacity(visits);
        let start = text.loop_config.core_start;
        let end = text.loop_config.core_end;
        for (visit, &index) in plan.schedule.layers.iter().enumerate() {
            let mut visit_frame = Frame::new(&self.device);
            if index == start {
                if visit == start {
                    self.copy_words(entry, x, n)?;
                    entry_blocks = Some(nblocks);
                    bank_sources = None;
                } else {
                    let kept = entry_blocks
                        .ok_or_else(|| anyhow::anyhow!("the prelude stream was not recorded"))?;
                    let keep = kept + 1;
                    if keep > nblocks {
                        bail!("the loop restart at visit {visit} has no blocks to restore");
                    }
                    // The previous pass's blocks and its last stream become the message bank.
                    let prior = nblocks - keep;
                    let sources = prior + 1;
                    let stacked = visit_frame.words(sources * n)?;
                    self.elementwise(
                        self.kernels.stack_bank.get(),
                        sources * n,
                        &[
                            Arg::Ptr(stacked),
                            Arg::Ptr(blocks),
                            Arg::Ptr(x),
                            int(keep),
                            int(prior),
                            int(rows),
                            int(width),
                        ],
                    )?;
                    self.rms_norm(bank, stacked, None, rows * sources, width)?;
                    bank_sources = Some(sources);
                    self.copy_words(x, entry, n)?;
                    nblocks = kept;
                }
            }
            let message = match (bank_sources, index >= start && index < end) {
                (Some(sources), true) => {
                    let queries =
                        self.message_queries.ptr() + ((index - start) * 4 * width * 4) as u64;
                    let message = visit_frame.words(rows * 4 * width)?;
                    self.launch(
                        self.kernels.stock_messages.get(),
                        ((rows * 4) as u32, 1),
                        BLOCK,
                        &[
                            Arg::Ptr(message),
                            Arg::Ptr(queries),
                            Arg::Ptr(bank),
                            int(4),
                            int(rows),
                            int(sources),
                            int(width),
                        ],
                    )?;
                    Some(message)
                }
                _ => None,
            };
            let slots = plan.record.then(|| RecordSlots {
                resid: sites + ((visit * 3) * n * 4) as u64,
                attn: sites + ((visit * 3 + 1) * n * 4) as u64,
                mlp: sites + ((visit * 3 + 2) * n * 4) as u64,
                norms: norms + (visit * 3 * rows * 4) as u64,
            });
            let outcome = self.visit(
                &self.layers[index],
                &mut state.visits[visit],
                x,
                spare,
                blocks,
                &mut nblocks,
                message,
                rows,
                offset,
                plan.interventions.get(visit).and_then(Option::as_ref),
                slots,
                plan.record && plan.record_sublayers,
            )?;
            outcomes.push((outcome, nblocks));
            std::mem::swap(&mut x, &mut spare);
        }

        let mut clock = std::time::Instant::now();
        // The final read over the closed blocks and the last stream, the final norm, and the head.
        let read = self.attn_res_read(
            &mut frame,
            blocks,
            nblocks,
            x,
            self.output_query.ptr(),
            1,
            rows,
        )?;
        let hidden_gpu = self.normed(&mut frame, read, Some(self.final_norm.ptr()), rows, width)?;
        let logits_gpu = self.project(&mut frame, hidden_gpu, &self.unembed, rows)?;
        let vocabulary = self.unembed.rows;
        if text.final_logit_softcapping != 0.0 {
            self.elementwise(
                self.kernels.soft_cap.get(),
                rows * vocabulary,
                &[
                    Arg::Ptr(logits_gpu),
                    int(rows * vocabulary),
                    Arg::Float(text.final_logit_softcapping),
                ],
            )?;
        }
        self.stage("head", &mut clock)?;
        let hidden: Vec<f32> = self.device.read(hidden_gpu, n)?;
        let logits: Vec<f32> = self.device.read(logits_gpu, rows * vocabulary)?;
        self.stage("copy logits to host", &mut clock)?;
        let mut records = Vec::new();
        if plan.record {
            let sites: Vec<f32> = self.device.read(sites, visits * 3 * n)?;
            let norms: Vec<f32> = self.device.read(norms, visits * 3 * rows)?;
            for (visit, (outcome, closed_blocks)) in outcomes.into_iter().enumerate() {
                let site = |index: usize| sites[(visit * 3 + index) * n..][..n].to_vec();
                let norm = |index: usize| norms[(visit * 3 + index) * rows..][..rows].to_vec();
                let touched = plan
                    .interventions
                    .get(visit)
                    .and_then(Option::as_ref)
                    .is_some_and(|intervention| intervention.touched);
                records.push(VisitRecord {
                    resid_norm: norm(0),
                    attn_norm: norm(1),
                    mlp_norm: norm(2),
                    resid_pre: site(0),
                    attn_out: site(1),
                    mlp_out: site(2),
                    experts: outcome.experts,
                    intervened: vec![touched; rows],
                    closed_blocks,
                    sublayers: outcome.sublayers,
                });
            }
        }
        self.stage("copy trace to host", &mut clock)?;
        state.len += rows;
        Ok(ForwardOutput {
            hidden,
            logits,
            visits: records,
        })
    }
}
