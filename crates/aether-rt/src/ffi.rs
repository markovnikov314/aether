#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_void};

#[repr(C)]
pub struct AetherContext {
    _private: [u8; 0],
}
#[repr(C)]
pub struct AetherBuffer {
    _private: [u8; 0],
}
#[repr(C)]
pub struct AetherTensor {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AetherStatus {
    Ok = 0,
    ErrNoDevice = 1,
    ErrMetallib = 2,
    ErrPipeline = 3,
    ErrOomBudget = 4,
    ErrAlloc = 5,
    ErrInvalidArg = 6,
    ErrGpuTimeout = 7,
    ErrGpuFault = 8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AetherDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 3,
    U8 = 4,
    I32 = 5,
    U32 = 6,
    FP8E4M3 = 7,
    FP4E2M1 = 8,
    I4 = 9,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AetherDeviceInfo {
    pub name: [c_char; 128],
    pub recommended_working_set_bytes: u64,
    pub hard_budget_bytes: u64,
    pub max_buffer_bytes: u64,
    pub max_threadgroup_memory_bytes: u32,
    pub supports_apple11: bool,
    pub supports_metal4: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AetherMemStats {
    pub active_bytes: u64,
    pub peak_bytes: u64,
    pub budget_bytes: u64,
    pub alloc_count: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AetherDispatchArg {
    pub index: u32,
    pub buf: *const AetherBuffer,
    pub tensor: *const AetherTensor,
    pub offset: u64,
}

unsafe extern "C" {
    pub fn aether_ctx_create(
        metallib_path: *const c_char,
        budget_bytes: u64,
        out_ctx: *mut *mut AetherContext,
    ) -> AetherStatus;
    pub fn aether_ctx_destroy(ctx: *mut AetherContext);
    pub fn aether_ctx_device_info(ctx: *const AetherContext, out_info: *mut AetherDeviceInfo);
    pub fn aether_ctx_mem_stats(ctx: *const AetherContext, out_stats: *mut AetherMemStats);

    pub fn aether_buf_alloc(
        ctx: *mut AetherContext,
        nbytes: usize,
        out_buf: *mut *mut AetherBuffer,
    ) -> AetherStatus;
    pub fn aether_buf_wrap_nocopy(
        ctx: *mut AetherContext,
        page_aligned_ptr: *mut c_void,
        nbytes: usize,
        out_buf: *mut *mut AetherBuffer,
    ) -> AetherStatus;
    pub fn aether_buf_free(ctx: *mut AetherContext, buf: *mut AetherBuffer);
    pub fn aether_buf_ptr(buf: *mut AetherBuffer) -> *mut c_void;
    pub fn aether_buf_gpu_addr(buf: *const AetherBuffer) -> u64;
    pub fn aether_buf_len(buf: *const AetherBuffer) -> usize;

    pub fn aether_tensor_create_2d(
        ctx: *mut AetherContext,
        dtype: AetherDType,
        d0: i32,
        d1: i32,
        with_ue8m0_scales: bool,
        out_tensor: *mut *mut AetherTensor,
    ) -> AetherStatus;
    pub fn aether_tensor_free(ctx: *mut AetherContext, tensor: *mut AetherTensor);

    pub fn aether_residency_commit(ctx: *mut AetherContext) -> AetherStatus;
    pub fn aether_pso_prewarm(ctx: *mut AetherContext, kernel_name: *const c_char) -> AetherStatus;

    pub fn aether_cmd_begin(ctx: *mut AetherContext) -> AetherStatus;
    pub fn aether_cmd_dispatch(
        ctx: *mut AetherContext,
        kernel_name: *const c_char,
        args: *const AetherDispatchArg,
        num_args: u32,
        push_bytes: *const c_void,
        push_len: u32,
        push_index: u32,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
        tg_mem_bytes: u32,
        insert_barrier_after: bool,
    ) -> AetherStatus;
    pub fn aether_cmd_commit_and_wait(
        ctx: *mut AetherContext,
        out_elapsed_sec: *mut f64,
    ) -> AetherStatus;
    pub fn aether_cmd_commit_async(
        ctx: *mut AetherContext,
        out_ticket: *mut u64,
    ) -> AetherStatus;
    pub fn aether_cmd_wait_ticket(
        ctx: *mut AetherContext,
        ticket: u64,
        timeout_ms: u64,
    ) -> AetherStatus;
}
