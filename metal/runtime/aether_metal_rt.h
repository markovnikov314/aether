#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles crossing the minimal C-ABI boundary (zero ObjC exposure in Rust)
typedef struct AetherContext AetherContext;
typedef struct AetherBuffer  AetherBuffer;
typedef struct AetherTensor  AetherTensor;

typedef enum AetherStatus {
    AETHER_OK                  = 0,
    AETHER_ERR_NO_DEVICE       = 1,
    AETHER_ERR_METALLIB        = 2,
    AETHER_ERR_PIPELINE        = 3,
    AETHER_ERR_OOM_BUDGET      = 4,
    AETHER_ERR_ALLOC           = 5,
    AETHER_ERR_INVALID_ARG     = 6,
    AETHER_ERR_GPU_TIMEOUT     = 7,
    AETHER_ERR_GPU_FAULT       = 8,
} AetherStatus;

typedef enum AetherDType {
    AETHER_F32     = 0,
    AETHER_F16     = 1,
    AETHER_BF16    = 2,
    AETHER_I8      = 3,
    AETHER_U8      = 4,
    AETHER_I32     = 5,
    AETHER_U32     = 6,
    AETHER_FP8_E4M3 = 7,
    AETHER_FP4_E2M1 = 8,
    AETHER_I4      = 9,
} AetherDType;

typedef struct AetherDeviceInfo {
    char     name[128];
    uint64_t recommended_working_set_bytes;
    uint64_t hard_budget_bytes;
    uint64_t max_buffer_bytes;
    uint32_t max_threadgroup_memory_bytes;
    bool     supports_apple11;
    bool     supports_metal4;
} AetherDeviceInfo;

typedef struct AetherMemStats {
    uint64_t active_bytes;
    uint64_t peak_bytes;
    uint64_t budget_bytes;
    uint64_t alloc_count;
} AetherMemStats;

typedef struct AetherDispatchArg {
    uint32_t           index;
    const AetherBuffer* buf;     // if non-null, binds buf->gpuAddress + offset
    const AetherTensor* tensor;  // if non-null, binds tensor->gpuResourceID
    uint64_t           offset;
} AetherDispatchArg;

// Lifecycle
AetherStatus aether_ctx_create(const char* metallib_path, uint64_t budget_bytes, AetherContext** out_ctx);
void         aether_ctx_destroy(AetherContext* ctx);
void         aether_ctx_device_info(const AetherContext* ctx, AetherDeviceInfo* out_info);
void         aether_ctx_mem_stats(const AetherContext* ctx, AetherMemStats* out_stats);

// Zero-copy & managed buffer allocation (enforces hard GPU working-set watchdog!)
AetherStatus aether_buf_alloc(AetherContext* ctx, size_t nbytes, AetherBuffer** out_buf);
AetherStatus aether_buf_wrap_nocopy(AetherContext* ctx, void* page_aligned_ptr, size_t nbytes, AetherBuffer** out_buf);
void         aether_buf_free(AetherContext* ctx, AetherBuffer* buf);
void*        aether_buf_ptr(AetherBuffer* buf);
uint64_t     aether_buf_gpu_addr(const AetherBuffer* buf);
size_t       aether_buf_len(const AetherBuffer* buf);

// Native Metal 4.1 MTLTensor (optional UE8M0 block-32 scale plane for MXFP4 / MXINT4)
AetherStatus aether_tensor_create_2d(AetherContext* ctx, AetherDType dtype, int32_t d0, int32_t d1,
                                     bool with_ue8m0_scales, AetherTensor** out_tensor);
void         aether_tensor_free(AetherContext* ctx, AetherTensor* tensor);

// Residency management (call once after loading weights / allocating KV pool)
AetherStatus aether_residency_commit(AetherContext* ctx);

// Single-encoder Metal 4.1 command recording (zero heap allocations in hot loop!)
AetherStatus aether_cmd_begin(AetherContext* ctx);
AetherStatus aether_cmd_dispatch(
    AetherContext* ctx,
    const char* kernel_name,
    const AetherDispatchArg* args,
    uint32_t num_args,
    const void* push_bytes,
    uint32_t push_len,
    uint32_t push_index,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z,
    uint32_t tg_mem_bytes,
    bool insert_barrier_after);
AetherStatus aether_cmd_commit_and_wait(AetherContext* ctx, double* out_elapsed_sec);

// Fast cached pipeline lookup (pre-warms PSOs at startup so decode loop has 0 lookup latency)
AetherStatus aether_pso_prewarm(AetherContext* ctx, const char* kernel_name);

// Async double-buffered submit + explicit wait (for zero-bubble CPU/GPU overlap)
AetherStatus aether_cmd_commit_async(AetherContext* ctx, uint64_t* out_ticket);
AetherStatus aether_cmd_wait_ticket(AetherContext* ctx, uint64_t ticket, uint64_t timeout_ms);

#ifdef __cplusplus
}
#endif
