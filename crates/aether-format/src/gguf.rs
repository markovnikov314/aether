#![forbid(unsafe_code)]

use crate::{mmap_read_only, FormatError, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_PAIRS: u64 = 1_000_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_DEPTH: usize = 16;
const MAX_SKIP_ELEMS: u64 = 50_000_000;
const MAX_ALIGNMENT: usize = 65536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32, 1 => Self::F16, 2 => Self::Q4_0, 3 => Self::Q4_1,
            6 => Self::Q5_0, 7 => Self::Q5_1, 8 => Self::Q8_0, 9 => Self::Q8_1,
            10 => Self::Q2K, 11 => Self::Q3K, 12 => Self::Q4K, 13 => Self::Q5K,
            14 => Self::Q6K, 15 => Self::Q8K, 16 => Self::IQ2XXS, 17 => Self::IQ2XS,
            18 => Self::IQ3XXS, 19 => Self::IQ1S, 20 => Self::IQ4NL, 21 => Self::IQ3S,
            22 => Self::IQ2S, 23 => Self::IQ4XS, 24 => Self::I8, 25 => Self::I16,
            26 => Self::I32, 27 => Self::I64, 28 => Self::F64, 29 => Self::IQ1M,
            30 => Self::BF16, 34 => Self::TQ1_0, 35 => Self::TQ2_0, 39 => Self::MXFP4,
            other => Self::Unknown(other),
        }
    }

    /// (block_elems, block_bytes) for exact bounds checking
    pub fn block_layout(&self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ4NL => (32, 18),
            Self::IQ4XS => (256, 136),
            Self::IQ3S => (256, 110),
            Self::IQ3XXS => (256, 98),
            Self::IQ2S => (256, 82),
            Self::IQ2XS => (256, 74),
            Self::IQ2XXS => (256, 66),
            Self::IQ1S => (256, 50),
            Self::IQ1M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::MXFP4 => (32, 17),
            Self::Unknown(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayLen(u32, usize), // compact representation to avoid allocating huge vocab arrays unless needed
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub rel_offset: u64,
    pub nbytes: usize,
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    mmap: Mmap,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    skipped_elems: u64,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| FormatError::BoundsViolation("cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(FormatError::BoundsViolation("unexpected EOF in GGUF".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn i8(&mut self) -> Result<i8> { Ok(self.take(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())) }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_LEN {
            return Err(FormatError::BoundsViolation(format!("GGUF string len {len} exceeds cap")));
        }
        let bytes = self.take(len as usize)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_val(&mut self, vtype: u32, depth: usize) -> Result<()> {
        if depth > MAX_ARRAY_DEPTH {
            return Err(FormatError::BoundsViolation("GGUF nested array depth exceeds cap".into()));
        }
        match vtype {
            0 | 1 | 7 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4..=6 => { self.take(4)?; }
            10..=12 => { self.take(8)?; }
            8 => {
                let l = self.u64()?;
                if l > MAX_STRING_LEN {
                    return Err(FormatError::BoundsViolation("str cap".into()));
                }
                self.take(l as usize)?;
            }
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 10_000_000 {
                    return Err(FormatError::BoundsViolation("array len cap".into()));
                }
                self.skipped_elems = self.skipped_elems.saturating_add(n);
                if self.skipped_elems > MAX_SKIP_ELEMS {
                    return Err(FormatError::BoundsViolation("GGUF total skipped elements exceed cap".into()));
                }
                let fixed = match et {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2),
                    4..=6 => Some(4),
                    10..=12 => Some(8),
                    _ => None,
                };
                if let Some(sz) = fixed {
                    let bytes = (n as usize)
                        .checked_mul(sz)
                        .ok_or_else(|| FormatError::BoundsViolation("arr bytes overflow".into()))?;
                    self.take(bytes)?;
                } else {
                    for _ in 0..n {
                        self.skip_val(et, depth + 1)?;
                    }
                }
            }
            _ => return Err(FormatError::InvalidHeader(format!("unknown GGUF value type {vtype}"))),
        }
        Ok(())
    }

    fn value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 10_000_000 { return Err(FormatError::BoundsViolation("array len cap".into())); }
                // Fast-skip fixed-width arrays in O(1)
                let fixed = match et { 0 | 1 | 7 => Some(1usize), 2 | 3 => Some(2), 4..=6 => Some(4), 10..=12 => Some(8), _ => None };
                if let Some(sz) = fixed {
                    let bytes = (n as usize).checked_mul(sz).ok_or_else(|| FormatError::BoundsViolation("arr bytes overflow".into()))?;
                    self.take(bytes)?;
                } else {
                    self.skipped_elems = self.skipped_elems.saturating_add(n);
                    if self.skipped_elems > MAX_SKIP_ELEMS {
                        return Err(FormatError::BoundsViolation("GGUF total skipped elements exceed cap".into()));
                    }
                    for _ in 0..n { self.skip_val(et, 1)?; }
                }
                GgufValue::ArrayLen(et, n as usize)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            _ => return Err(FormatError::InvalidHeader(format!("unknown GGUF value type {vtype}"))),
        })
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = mmap_read_only(&file)?;
        let mut cur = Cursor { buf: &mmap, pos: 0, skipped_elems: 0 };

        if cur.take(4)? != GGUF_MAGIC {
            return Err(FormatError::InvalidHeader("bad GGUF magic".into()));
        }
        let version = cur.u32()?;
        if !(2..=3).contains(&version) {
            return Err(FormatError::Unsupported(format!("GGUF version {version}")));
        }
        let n_tensors = cur.u64()?;
        let n_kv = cur.u64()?;
        if n_tensors > MAX_TENSORS || n_kv > MAX_KV_PAIRS {
            return Err(FormatError::BoundsViolation("GGUF tensor/KV count exceeds cap".into()));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let k = cur.string()?;
            let vt = cur.u32()?;
            let v = cur.value(vt)?;
            metadata.insert(k, v);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(a)) if *a > 0 && a.is_power_of_two() && (*a as usize) <= MAX_ALIGNMENT => *a as usize,
            _ => 32,
        };

        let mut raw_tensors = Vec::with_capacity((n_tensors as usize).min(4096));
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let ndims = cur.u32()?;
            if ndims > 8 {
                return Err(FormatError::BoundsViolation(format!("tensor {name} ndims={ndims} > 8")));
            }
            let mut dims = Vec::with_capacity(ndims as usize);
            let mut elems: u64 = 1;
            for _ in 0..ndims {
                let d = cur.u64()?;
                elems = elems.checked_mul(d).ok_or_else(|| FormatError::BoundsViolation("tensor elems overflow".into()))?;
                dims.push(d);
            }
            let dtype = GgmlType::from_u32(cur.u32()?);
            let rel_offset = cur.u64()?;
            let nbytes = if let Some((be, bb)) = dtype.block_layout() {
                if !elems.is_multiple_of(be) {
                    return Err(FormatError::BoundsViolation(format!("tensor {name} elems {elems} not divisible by block {be}")));
                }
                let nb = (elems / be).checked_mul(bb).ok_or_else(|| FormatError::BoundsViolation("tensor nbytes overflow".into()))?;
                usize::try_from(nb).map_err(|_| FormatError::BoundsViolation("usize overflow".into()))?
            } else {
                0
            };
            raw_tensors.push(GgufTensorInfo { name, dims, dtype, rel_offset, nbytes });
        }

        let data_offset = cur
            .pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| FormatError::BoundsViolation("data_offset overflow".into()))?;
        let file_len = mmap.len();
        if data_offset > file_len {
            return Err(FormatError::BoundsViolation("GGUF data_offset exceeds EOF".into()));
        }
        let mut tensors = BTreeMap::new();
        for t in raw_tensors {
            let off = usize::try_from(t.rel_offset).map_err(|_| FormatError::BoundsViolation("rel_offset overflow".into()))?;
            let start = data_offset.checked_add(off).ok_or_else(|| FormatError::BoundsViolation("start overflow".into()))?;
            let end = start.checked_add(t.nbytes).ok_or_else(|| FormatError::BoundsViolation("end overflow".into()))?;
            if end > file_len {
                return Err(FormatError::BoundsViolation(format!("tensor {} exceeds EOF ({end} > {file_len})", t.name)));
            }
            tensors.insert(t.name.clone(), t);
        }

        Ok(Self { version, alignment, data_offset, metadata, tensors, mmap })
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        let start = self.data_offset + t.rel_offset as usize;
        Some(&self.mmap[start..start + t.nbytes])
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.nbytes as u64).sum()
    }
}
