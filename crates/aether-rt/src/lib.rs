//! Safe Rust runtime over the bare-metal Metal 4.1 execution engine (`libaether_metal_rt.a`).

pub mod ffi;
pub mod kv_cache;
pub mod models;
pub mod packed;
pub mod radix_cache;
pub mod spec_tree;

use ffi::{AetherBuffer, AetherContext, AetherDType, AetherDeviceInfo, AetherDispatchArg, AetherMemStats, AetherStatus, AetherTensor};
use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::Arc;
use thiserror::Error;

pub const DEFAULT_METALLIB_PATH: &str = env!("AETHER_METALLIB_PATH");

#[derive(Debug, Error)]
pub enum RtError {
    #[error("Metal 4.1 runtime error: {0:?}")]
    Metal(AetherStatus),
    #[error("format error: {0}")]
    Format(#[from] aether_format::FormatError),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, RtError>;

fn check(st: AetherStatus) -> Result<()> {
    if st == AetherStatus::Ok { Ok(()) } else { Err(RtError::Metal(st)) }
}

struct ContextInner {
    raw: *mut AetherContext,
}

// Metal 4 context synchronizes allocation & execution internally.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::aether_ctx_destroy(self.raw) };
        }
    }
}

#[derive(Clone)]
pub struct MetalContext {
    inner: Arc<ContextInner>,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub recommended_working_set_bytes: u64,
    pub hard_budget_bytes: u64,
    pub max_buffer_bytes: u64,
    pub max_threadgroup_memory_bytes: u32,
    pub supports_apple11: bool,
    pub supports_metal4: bool,
}

pub struct GpuBuffer {
    ctx: Arc<ContextInner>,
    raw: *mut AetherBuffer,
    len: usize,
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::aether_buf_free(self.ctx.raw, self.raw) };
        }
    }
}

impl GpuBuffer {
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn as_slice(&self) -> &[u8] {
        let p = unsafe { ffi::aether_buf_ptr(self.raw) } as *const u8;
        assert!(!p.is_null(), "GpuBuffer backing pointer is null");
        unsafe { std::slice::from_raw_parts(p, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let p = unsafe { ffi::aether_buf_ptr(self.raw) } as *mut u8;
        assert!(!p.is_null(), "GpuBuffer backing pointer is null");
        unsafe { std::slice::from_raw_parts_mut(p, self.len) }
    }

    pub fn copy_from_slice(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.len {
            return Err(RtError::InvalidArg(format!("src {} > buf {}", src.len(), self.len)));
        }
        self.as_mut_slice()[..src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn arg(&self, index: u32) -> AetherDispatchArg {
        AetherDispatchArg { index, buf: self.raw, tensor: ptr::null(), offset: 0 }
    }

    pub fn arg_offset(&self, index: u32, offset: u64) -> AetherDispatchArg {
        AetherDispatchArg { index, buf: self.raw, tensor: ptr::null(), offset }
    }
}

pub struct GpuTensor {
    ctx: Arc<ContextInner>,
    raw: *mut AetherTensor,
}

unsafe impl Send for GpuTensor {}
unsafe impl Sync for GpuTensor {}

impl Drop for GpuTensor {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::aether_tensor_free(self.ctx.raw, self.raw) };
        }
    }
}

impl GpuTensor {
    pub fn arg(&self, index: u32) -> AetherDispatchArg {
        AetherDispatchArg { index, buf: ptr::null(), tensor: self.raw, offset: 0 }
    }
}

impl MetalContext {
    pub fn resolve_metallib_path() -> String {
        if let Ok(env_path) = std::env::var("AETHER_METALLIB_PATH") {
            if !env_path.is_empty() && std::path::Path::new(&env_path).exists() {
                return env_path;
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let sibling = dir.join("aether_kernels.metallib");
                if sibling.exists() {
                    return sibling.to_string_lossy().into_owned();
                }
            }
        }
        DEFAULT_METALLIB_PATH.to_string()
    }

    pub fn new(budget_bytes: u64) -> Result<Self> {
        let path = Self::resolve_metallib_path();
        Self::with_metallib(&path, budget_bytes)
    }

    pub fn with_metallib(metallib_path: &str, budget_bytes: u64) -> Result<Self> {
        let cpath = CString::new(metallib_path)
            .map_err(|_| RtError::InvalidArg("NUL in metallib path".into()))?;
        let mut raw = ptr::null_mut();
        check(unsafe { ffi::aether_ctx_create(cpath.as_ptr(), budget_bytes, &mut raw) })?;
        Ok(Self { inner: Arc::new(ContextInner { raw }) })
    }

    pub fn device_info(&self) -> DeviceInfo {
        let mut raw = AetherDeviceInfo {
            name: [0; 128],
            recommended_working_set_bytes: 0,
            hard_budget_bytes: 0,
            max_buffer_bytes: 0,
            max_threadgroup_memory_bytes: 0,
            supports_apple11: false,
            supports_metal4: false,
        };
        unsafe { ffi::aether_ctx_device_info(self.inner.raw, &mut raw) };
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }.to_string_lossy().into_owned();
        DeviceInfo {
            name,
            recommended_working_set_bytes: raw.recommended_working_set_bytes,
            hard_budget_bytes: raw.hard_budget_bytes,
            max_buffer_bytes: raw.max_buffer_bytes,
            max_threadgroup_memory_bytes: raw.max_threadgroup_memory_bytes,
            supports_apple11: raw.supports_apple11,
            supports_metal4: raw.supports_metal4,
        }
    }

    pub fn mem_stats(&self) -> AetherMemStats {
        let mut s = AetherMemStats::default();
        unsafe { ffi::aether_ctx_mem_stats(self.inner.raw, &mut s) };
        s
    }

    pub fn alloc_buffer(&self, nbytes: usize) -> Result<GpuBuffer> {
        let mut raw = ptr::null_mut();
        check(unsafe { ffi::aether_buf_alloc(self.inner.raw, nbytes, &mut raw) })?;
        Ok(GpuBuffer { ctx: Arc::clone(&self.inner), raw, len: nbytes })
    }

    pub fn create_tensor_2d(&self, dtype: AetherDType, d0: i32, d1: i32, with_ue8m0_scales: bool) -> Result<GpuTensor> {
        let mut raw = ptr::null_mut();
        check(unsafe { ffi::aether_tensor_create_2d(self.inner.raw, dtype, d0, d1, with_ue8m0_scales, &mut raw) })?;
        Ok(GpuTensor { ctx: Arc::clone(&self.inner), raw })
    }

    pub fn commit_residency(&self) -> Result<()> {
        check(unsafe { ffi::aether_residency_commit(self.inner.raw) })
    }

    pub fn prewarm(&self, kernel_name: &str) -> Result<()> {
        let cname = CString::new(kernel_name).map_err(|_| RtError::InvalidArg("NUL in kernel name".into()))?;
        check(unsafe { ffi::aether_pso_prewarm(self.inner.raw, cname.as_ptr()) })
    }

    pub fn begin_pass(&self) -> Result<()> {
        check(unsafe { ffi::aether_cmd_begin(self.inner.raw) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch<P: bytemuck::Pod>(
        &self,
        kernel_name: &str,
        args: &[AetherDispatchArg],
        push: Option<(&P, u32)>,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        tg_mem_bytes: u32,
        barrier_after: bool,
    ) -> Result<()> {
        let cname = CString::new(kernel_name).map_err(|_| RtError::InvalidArg("NUL in kernel name".into()))?;
        let (push_ptr, push_len, push_idx) = match push {
            Some((val, idx)) => {
                let bytes = bytemuck::bytes_of(val);
                (bytes.as_ptr() as *const std::ffi::c_void, bytes.len() as u32, idx)
            }
            None => (ptr::null(), 0, 0),
        };
        check(unsafe {
            ffi::aether_cmd_dispatch(
                self.inner.raw,
                cname.as_ptr(),
                args.as_ptr(),
                args.len() as u32,
                push_ptr,
                push_len,
                push_idx,
                grid.0, grid.1, grid.2,
                tg.0, tg.1, tg.2,
                tg_mem_bytes,
                barrier_after,
            )
        })
    }

    pub fn commit_and_wait(&self) -> Result<f64> {
        let mut elapsed = 0.0f64;
        check(unsafe { ffi::aether_cmd_commit_and_wait(self.inner.raw, &mut elapsed) })?;
        Ok(elapsed)
    }

    pub fn commit_async(&self) -> Result<u64> {
        let mut ticket = 0u64;
        check(unsafe { ffi::aether_cmd_commit_async(self.inner.raw, &mut ticket) })?;
        Ok(ticket)
    }

    pub fn wait_ticket(&self, ticket: u64, timeout_ms: u64) -> Result<()> {
        check(unsafe { ffi::aether_cmd_wait_ticket(self.inner.raw, ticket, timeout_ms) })
    }
}
