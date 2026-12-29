#![forbid(unsafe_code)]

use crate::{mmap_read_only, FormatError, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024; // 128 MB anti-OOM header cap

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorDType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F8E4M3,
    F8E5M2,
    Bool,
}

impl SafetensorDType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "BOOL" => Ok(Self::Bool),
            other => Err(FormatError::Unsupported(format!("safetensors dtype {other}"))),
        }
    }

    pub fn elem_bytes(&self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: SafetensorDType,
    pub shape: Vec<usize>,
    pub shard_idx: usize,
    /// Byte offset inside the shard file (already includes header offset).
    pub file_offset: usize,
    pub nbytes: usize,
}

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct ShardedIndex {
    weight_map: BTreeMap<String, String>,
}

/// Bounds-checked zero-copy reader for single or sharded `.safetensors` models.
pub struct SafetensorsStore {
    pub root: PathBuf,
    shards: Vec<(PathBuf, Mmap)>,
    pub tensors: BTreeMap<String, TensorMeta>,
}

impl SafetensorsStore {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref();
        let (root, shard_paths) = if p.is_dir() {
            let idx_path = p.join("model.safetensors.index.json");
            if idx_path.exists() {
                let raw = std::fs::read(&idx_path)?;
                let idx: ShardedIndex = serde_json::from_slice(&raw)?;
                let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
                uniq.sort();
                uniq.dedup();
                let canon_root = std::fs::canonicalize(p)?;
                let mut paths = Vec::with_capacity(uniq.len());
                for rel in uniq {
                    // Strict path traversal & symlink-escape guard
                    let rel_path = Path::new(&rel);
                    if rel.is_empty()
                        || rel.contains('\0')
                        || rel.contains('\\')
                        || !rel_path.components().all(|c| matches!(c, std::path::Component::Normal(_)))
                    {
                        return Err(FormatError::BoundsViolation(format!("illegal shard path: {rel}")));
                    }
                    let joined = p.join(rel_path);
                    let canon_shard = std::fs::canonicalize(&joined)?;
                    if !canon_shard.starts_with(&canon_root) {
                        return Err(FormatError::BoundsViolation(format!(
                            "shard path escapes model directory: {rel}"
                        )));
                    }
                    paths.push(canon_shard);
                }
                (p.to_path_buf(), paths)
            } else {
                let single = p.join("model.safetensors");
                if !single.exists() {
                    return Err(FormatError::InvalidHeader(format!(
                        "no model.safetensors(.index.json) in {}",
                        p.display()
                    )));
                }
                (p.to_path_buf(), vec![single])
            }
        } else {
            (p.parent().unwrap_or(Path::new(".")).to_path_buf(), vec![p.to_path_buf()])
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = BTreeMap::new();

        for (shard_idx, sp) in shard_paths.into_iter().enumerate() {
            let file = File::open(&sp)?;
            let mmap = mmap_read_only(&file)?;
            let file_len = mmap.len();
            if file_len < 8 {
                return Err(FormatError::InvalidHeader("safetensors file < 8 bytes".into()));
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
            if hdr_len == 0 || hdr_len > MAX_HEADER_BYTES {
                return Err(FormatError::BoundsViolation(format!(
                    "header size {hdr_len} exceeds cap"
                )));
            }
            let data_start = 8usize
                .checked_add(usize::try_from(hdr_len).map_err(|_| FormatError::BoundsViolation("hdr overflow".into()))?)
                .ok_or_else(|| FormatError::BoundsViolation("data_start overflow".into()))?;
            if data_start > file_len {
                return Err(FormatError::BoundsViolation("header extends past EOF".into()));
            }

            let raw_map: BTreeMap<String, serde_json::Value> =
                serde_json::from_slice(&mmap[8..data_start])?;

            for (name, val) in raw_map {
                if name == "__metadata__" {
                    continue;
                }
                let info: RawTensorInfo = serde_json::from_value(val)?;
                let dtype = SafetensorDType::parse(&info.dtype)?;
                let [start, end] = info.data_offsets;
                if end < start {
                    return Err(FormatError::BoundsViolation(format!("reversed offsets in {name}")));
                }
                let nbytes_u64 = end - start;
                let nbytes = usize::try_from(nbytes_u64)
                    .map_err(|_| FormatError::BoundsViolation(format!("size overflow in {name}")))?;

                // Checked element count * elem_bytes == nbytes
                let mut elems: usize = 1;
                for &d in &info.shape {
                    elems = elems
                        .checked_mul(d)
                        .ok_or_else(|| FormatError::BoundsViolation(format!("shape overflow in {name}")))?;
                }
                let expected = elems
                    .checked_mul(dtype.elem_bytes())
                    .ok_or_else(|| FormatError::BoundsViolation(format!("byte count overflow in {name}")))?;
                if expected != nbytes {
                    return Err(FormatError::BoundsViolation(format!(
                        "tensor {name} shape expects {expected} B, header says {nbytes} B"
                    )));
                }

                let start_usize = usize::try_from(start)
                    .map_err(|_| FormatError::BoundsViolation(format!("offset overflow in {name}")))?;
                let file_offset = data_start
                    .checked_add(start_usize)
                    .ok_or_else(|| FormatError::BoundsViolation(format!("file_offset overflow in {name}")))?;
                let file_end = file_offset
                    .checked_add(nbytes)
                    .ok_or_else(|| FormatError::BoundsViolation(format!("file_end overflow in {name}")))?;
                if file_end > file_len {
                    return Err(FormatError::BoundsViolation(format!(
                        "tensor {name} exceeds shard EOF ({file_end} > {file_len})"
                    )));
                }

                tensors.insert(
                    name.clone(),
                    TensorMeta {
                        name,
                        dtype,
                        shape: info.shape,
                        shard_idx,
                        file_offset,
                        nbytes,
                    },
                );
            }
            shards.push((sp, mmap));
        }

        Ok(Self { root, shards, tensors })
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let meta = self.tensors.get(name)?;
        let (_, mmap) = &self.shards[meta.shard_idx];
        Some(&mmap[meta.file_offset..meta.file_offset + meta.nbytes])
    }

    pub fn shard_path(&self, shard_idx: usize) -> &Path {
        &self.shards[shard_idx].0
    }

    pub fn total_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.nbytes as u64).sum()
    }
}
