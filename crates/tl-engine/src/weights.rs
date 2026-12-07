//! A read-only safetensors reader over `memmap2`, plus the bounded cache of decoded expert matrices.
//!
//! The checkpoint is 19.5 GB and must never be read into memory as a whole. The reader maps the file,
//! parses the JSON header into per-tensor byte ranges and hands out zero-copy slices; callers decode
//! the small tensors once and the routed experts per expert on demand.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::Value;

use crate::quant::{decode_dense, Format};

/// Where one tensor lives inside the mapped file.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// The tensor's name as written in the safetensors header.
    pub name: String,
    /// The storage format the bytes are in.
    pub format: Format,
    /// The logical element shape.
    pub shape: Vec<usize>,
    /// Start of the tensor's data, in bytes from the start of the file.
    pub offset: usize,
    /// Length of the tensor's data in bytes.
    pub len: usize,
}

impl TensorMeta {
    /// The number of logical elements.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Deserialize)]
struct RawMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// A memory-mapped safetensors file.
pub struct Safetensors {
    map: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl std::fmt::Debug for Safetensors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Safetensors")
            .field("tensors", &self.tensors.len())
            .field("data_start", &self.data_start)
            .finish()
    }
}

impl Safetensors {
    /// Map a safetensors file and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("opening safetensors file {}", path.display()))?;
        // SAFETY: mapping an existing file read-only; the file stays open for the duration of the
        // mapping's construction and the mapping itself is immutable.
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mapping safetensors file {}", path.display()))?;
        if map.len() < 8 {
            bail!("{} is too small to be a safetensors file", path.display());
        }
        let header_len = u64::from_le_bytes(map[..8].try_into().expect("eight bytes")) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("header length overflow"))?;
        if data_start > map.len() {
            bail!(
                "safetensors header of {} runs past the file",
                path.display()
            );
        }
        let header: Value = serde_json::from_slice(&map[8..data_start])
            .with_context(|| format!("parsing the header of {}", path.display()))?;
        let object = header
            .as_object()
            .ok_or_else(|| anyhow!("safetensors header is not a JSON object"))?;
        let mut tensors = HashMap::with_capacity(object.len());
        for (name, value) in object {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawMeta = serde_json::from_value(value.clone())
                .with_context(|| format!("parsing the entry for tensor {name}"))?;
            let format = Format::parse(&raw.dtype)
                .ok_or_else(|| anyhow!("tensor {name} has unsupported format {}", raw.dtype))?;
            let [begin, end] = raw.data_offsets;
            if end < begin {
                bail!("tensor {name} has an inverted byte range");
            }
            let offset = data_start
                .checked_add(begin)
                .ok_or_else(|| anyhow!("tensor {name}'s offset overflows"))?;
            let len = end - begin;
            let end_offset = offset
                .checked_add(len)
                .ok_or_else(|| anyhow!("tensor {name}'s byte range overflows"))?;
            if end_offset > map.len() {
                bail!("tensor {name} runs past the end of the file");
            }
            // The header's shape is the *stored* shape, so packed expert tensors (two 4-bit values per
            // byte, or one byte per e4m3 value) are covered by the same rule: bytes == elements * size.
            let elements = raw.shape.iter().try_fold(1usize, |acc, dim| {
                acc.checked_mul(*dim)
                    .ok_or_else(|| anyhow!("tensor {name}'s element count overflows"))
            })?;
            let expected = elements
                .checked_mul(format.size())
                .ok_or_else(|| anyhow!("tensor {name}'s byte size overflows"))?;
            if expected != len {
                bail!(
                    "tensor {name} declares {} elements of {} bytes ({expected} bytes) but has {len} bytes of data",
                    elements,
                    format.size()
                );
            }
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name: name.clone(),
                    format,
                    shape: raw.shape,
                    offset,
                    len,
                },
            );
        }
        Ok(Self {
            map,
            data_start,
            tensors,
        })
    }

    /// Metadata for a tensor, if the checkpoint has it.
    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// The raw stored bytes of a tensor.
    ///
    /// `open` already proved every byte range lies inside the file, so this cannot panic on a header
    /// that parsed.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let meta = self
            .meta(name)
            .ok_or_else(|| anyhow!("checkpoint has no tensor named {name}"))?;
        let end = meta
            .offset
            .checked_add(meta.len)
            .ok_or_else(|| anyhow!("tensor {name}'s byte range overflows"))?;
        self.map
            .get(meta.offset..end)
            .ok_or_else(|| anyhow!("tensor {name} runs past the end of the file"))
    }

    /// Decode a densely stored tensor to `f32`.
    pub fn decode(&self, name: &str) -> Result<Vec<f32>> {
        let meta = self
            .meta(name)
            .ok_or_else(|| anyhow!("checkpoint has no tensor named {name}"))?;
        decode_dense(self.bytes(name)?, meta.format, meta.elements())
            .with_context(|| format!("decoding tensor {name}"))
    }

    /// Every tensor name in the file.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|name| name.as_str())
    }

    /// Byte offset from the start of the file at which tensor data begins.
    pub fn data_start(&self) -> usize {
        self.data_start
    }
}

/// The two expert matrices of a layer visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertProjection {
    /// The fused gate and up projection, `[2 * intermediate, hidden]`.
    GateUp = 0,
    /// The down projection, `[hidden, intermediate]`.
    Down = 1,
}

impl ExpertProjection {
    /// The checkpoint name suffix of this projection's packed tensor.
    pub fn checkpoint_name(self) -> &'static str {
        match self {
            ExpertProjection::GateUp => "w13",
            ExpertProjection::Down => "w2",
        }
    }
}

/// Key of a decoded expert matrix: its layer, its projection and its expert index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    /// The layer whose weights hold the expert.
    pub layer: u16,
    /// Which of the layer's two expert matrices.
    pub projection: ExpertProjection,
    /// The routed expert's index.
    pub expert: u16,
}

struct CacheEntry {
    data: Arc<Vec<u16>>,
    last_used: u64,
}

/// A least-recently-used cache of decoded expert matrices, bounded by a byte budget.
///
/// An expert matrix is stored as `bf16` bit patterns: every quantised expert value is exactly
/// representable in `bf16` (its block scale and code together carry at most seven mantissa bits), so this
/// is lossless and half the bytes of `f32`.
///
/// Decoding a matrix costs a pass over its compressed bytes; keeping the hot ones decoded turns the
/// decode of every token into a lookup. The cache never holds more than the budget and evicts the
/// least recently used entry when a new one does not fit.
pub struct ExpertCache {
    budget: usize,
    used: usize,
    tick: u64,
    entries: HashMap<ExpertKey, CacheEntry>,
}

impl ExpertCache {
    /// Build a cache that holds at most `budget_bytes` of decoded `f32` weights.
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget: budget_bytes,
            used: 0,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    /// The configured budget, in bytes.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// How many bytes of decoded weights the cache currently holds.
    pub fn used(&self) -> usize {
        self.used
    }

    /// Look an expert matrix up, marking it as most recently used.
    pub fn get(&mut self, key: ExpertKey) -> Option<Arc<Vec<u16>>> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = tick;
        Some(Arc::clone(&entry.data))
    }

    /// Insert a decoded matrix, evicting older entries as needed.
    ///
    /// A matrix larger than the whole budget is not cached and is returned as is.
    pub fn insert(&mut self, key: ExpertKey, data: Arc<Vec<u16>>) -> Arc<Vec<u16>> {
        let bytes = data.len() * std::mem::size_of::<u16>();
        if bytes > self.budget {
            return data;
        }
        self.tick += 1;
        if let Some(old) = self.entries.remove(&key) {
            self.used -= old.data.len() * std::mem::size_of::<u16>();
        }
        while self.used + bytes > self.budget && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| *key)
                .expect("cache is not empty");
            if let Some(old) = self.entries.remove(&victim) {
                self.used -= old.data.len() * std::mem::size_of::<u16>();
            }
        }
        self.used += bytes;
        let tick = self.tick;
        self.entries.insert(
            key,
            CacheEntry {
                data: Arc::clone(&data),
                last_used: tick,
            },
        );
        data
    }
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("budget", &self.budget)
            .field("used", &self.used)
            .field("entries", &self.entries.len())
            .finish()
    }
}

/// A cache shared across the threads of one model.
pub type SharedExpertCache = Arc<Mutex<ExpertCache>>;

/// One checkpoint directory: every shard of a safetensors model, addressed by tensor name.
///
/// The checkpoint ships as a single shard; the index file is still read so that a split checkpoint
/// works without changing callers.
pub struct Checkpoint {
    shards: Vec<Safetensors>,
    index: HashMap<String, usize>,
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("shards", &self.shards.len())
            .field("tensors", &self.index.len())
            .finish()
    }
}

impl Checkpoint {
    /// Open a checkpoint directory, reading `model.safetensors.index.json` when it exists.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let index_path = directory.join("model.safetensors.index.json");
        let shard_names: Vec<String> = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let index: Value = serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            let map = index
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow!("{} has no weight_map", index_path.display()))?;
            let mut names: Vec<String> = map
                .values()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            names.sort();
            names.dedup();
            names
        } else {
            vec!["model.safetensors".to_string()]
        };
        if shard_names.is_empty() {
            bail!("{} names no safetensors shards", directory.display());
        }
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut index = HashMap::new();
        for name in &shard_names {
            let path = directory.join(name);
            let shard = Safetensors::open(&path)?;
            let shard_index = shards.len();
            for tensor in shard.names() {
                if index.insert(tensor.to_string(), shard_index).is_some() {
                    bail!("tensor {tensor} appears in more than one shard");
                }
            }
            shards.push(shard);
        }
        Ok(Self { shards, index })
    }

    /// Metadata for a tensor, if the checkpoint has it.
    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        let shard = *self.index.get(name)?;
        self.shards[shard].meta(name)
    }

    /// Whether the checkpoint holds a tensor of this name.
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// The raw stored bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        match self.index.get(name) {
            Some(shard) => self.shards[*shard].bytes(name),
            None => bail!("checkpoint has no tensor named {name}"),
        }
    }

    /// Decode a densely stored tensor to `f32`.
    pub fn decode(&self, name: &str) -> Result<Vec<f32>> {
        let meta = self
            .meta(name)
            .ok_or_else(|| anyhow!("checkpoint has no tensor named {name}"))?;
        decode_dense(self.bytes(name)?, meta.format, meta.elements())
            .with_context(|| format!("decoding tensor {name}"))
    }

    /// Every tensor name in the checkpoint.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(|name| name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(expert: u16) -> ExpertKey {
        ExpertKey {
            layer: 0,
            projection: ExpertProjection::GateUp,
            expert,
        }
    }

    #[test]
    fn cache_evicts_least_recently_used() {
        let mut cache = ExpertCache::new(2 * 8);
        cache.insert(key(0), Arc::new(vec![0u16; 4]));
        cache.insert(key(1), Arc::new(vec![1u16; 4]));
        // Touch expert 0 so expert 1 becomes the eviction candidate.
        assert!(cache.get(key(0)).is_some());
        cache.insert(key(2), Arc::new(vec![2u16; 4]));
        assert!(cache.get(key(0)).is_some());
        assert!(cache.get(key(1)).is_none());
        assert!(cache.get(key(2)).is_some());
        assert_eq!(cache.used(), 16);
    }

    #[test]
    fn oversized_entries_are_not_cached() {
        let mut cache = ExpertCache::new(4);
        let data = Arc::new(vec![0u16; 4]);
        cache.insert(key(0), Arc::clone(&data));
        assert!(cache.get(key(0)).is_none());
        assert_eq!(cache.used(), 0);
    }

    fn write_safetensors(header: &str, data: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crafted.safetensors");
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(data).unwrap();
        drop(file);
        (dir, path)
    }

    #[test]
    fn crafted_headers_are_rejected_rather_than_panicking() {
        let big = usize::MAX.to_string();
        let cases = [
            // A byte range whose end wraps.
            format!(r#"{{"w":{{"dtype":"U8","shape":[1],"data_offsets":[0,{big}]}}}}"#),
            // An element count whose product wraps.
            format!(r#"{{"w":{{"dtype":"U8","shape":[{big},2],"data_offsets":[0,1]}}}}"#),
            // A byte count whose product wraps.
            format!(r#"{{"w":{{"dtype":"F32","shape":[1],"data_offsets":[0,{big}]}}}}"#),
            // Shape and data length disagree.
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#.to_string(),
            // Inverted range.
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#.to_string(),
            // A range past the end of the file.
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#.to_string(),
            // An unknown dtype.
            r#"{"w":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#.to_string(),
            // Not a JSON object.
            "[1,2,3]".to_string(),
        ];
        for header in cases {
            let (_dir, path) = write_safetensors(&header, &[0u8; 4]);
            let error = Safetensors::open(&path).expect_err(&format!("accepted {header}"));
            assert!(!format!("{error:#}").is_empty());
        }
        // A header whose length runs past the file.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.safetensors");
        {
            use std::io::Write;
            let mut file = File::create(&path).unwrap();
            file.write_all(&(4096u64).to_le_bytes()).unwrap();
            file.write_all(b"{}").unwrap();
        }
        assert!(Safetensors::open(&path).is_err());
    }

    #[test]
    fn safetensors_reads_a_header() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.safetensors");
        let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&1.0f32.to_le_bytes()).unwrap();
        file.write_all(&2.0f32.to_le_bytes()).unwrap();
        drop(file);
        let tensors = Safetensors::open(&path).unwrap();
        assert_eq!(tensors.decode("w").unwrap(), vec![1.0, 2.0]);
        assert!(tensors.decode("missing").is_err());
    }
}
