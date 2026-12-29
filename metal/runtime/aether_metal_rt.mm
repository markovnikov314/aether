#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "aether_metal_rt.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr uint32_t kMaxArgSlots = 24;
// Ring buffer for push-constants inside a single command buffer (256-byte aligned slots, 4 MB total -> 16,384 dispatches/pass)
static constexpr size_t kPushRingBytes = 4ULL * 1024 * 1024;
static constexpr size_t kPushAlign     = 256;

struct AetherBuffer {
    id<MTLBuffer> buf = nil;
    size_t        nbytes = 0;
    bool          nocopy = false;
};

struct AetherTensor {
    id<MTLTensor> tensor = nil;
    size_t        approx_bytes = 0;
};

struct AetherContext {
    id<MTLDevice>                 dev = nil;
    id<MTLLibrary>                lib = nil;
    id<MTL4CommandQueue>          q4 = nil;
    id<MTL4CommandAllocator>      alloc = nil;
    id<MTL4CommandBuffer>         cb4 = nil;
    id<MTL4ComputeCommandEncoder> enc = nil;
    id<MTL4ArgumentTable>         arg_table = nil;
    id<MTLResidencySet>           rset = nil;
    id<MTLSharedEvent>            event = nil;
    id<MTLBuffer>                 push_ring = nil;
    size_t                        push_cursor = 0;
    uint64_t                      next_ticket = 0;
    bool                          residency_dirty = true;
    bool                          in_cmd = false;

    uint64_t budget_bytes = 0;
    uint64_t active_bytes = 0;
    uint64_t peak_bytes   = 0;
    uint64_t alloc_count  = 0;

    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;
    std::mutex mu;
};

static MTLTensorDataType toMtlDType(AetherDType dt) {
    switch (dt) {
        case AETHER_F32:      return MTLTensorDataTypeFloat32;
        case AETHER_F16:      return MTLTensorDataTypeFloat16;
        case AETHER_BF16:     return MTLTensorDataTypeBFloat16;
        case AETHER_I8:       return MTLTensorDataTypeInt8;
        case AETHER_U8:       return MTLTensorDataTypeUInt8;
        case AETHER_I32:      return MTLTensorDataTypeInt32;
        case AETHER_U32:      return MTLTensorDataTypeUInt32;
        case AETHER_FP8_E4M3: return MTLTensorDataTypeMetalFloat8E4M3;
        case AETHER_FP4_E2M1: return MTLTensorDataTypeMetalFloat4E2M1;
        case AETHER_I4:       return MTLTensorDataTypeInt4;
    }
    return MTLTensorDataTypeFloat16;
}

static bool approxTensorBytes(AetherDType dt, int32_t d0, int32_t d1, bool with_scales, size_t* out_bytes) {
    if (d0 <= 0 || d1 <= 0) return false;
    uint64_t elems = (uint64_t)d0 * (uint64_t)d1;
    uint64_t data_bytes = 0;
    switch (dt) {
        case AETHER_F32: case AETHER_I32: case AETHER_U32:
            if (elems > UINT64_MAX / 4) return false;
            data_bytes = elems * 4;
            break;
        case AETHER_F16: case AETHER_BF16:
            if (elems > UINT64_MAX / 2) return false;
            data_bytes = elems * 2;
            break;
        case AETHER_I8: case AETHER_U8: case AETHER_FP8_E4M3:
            data_bytes = elems;
            break;
        case AETHER_FP4_E2M1: case AETHER_I4:
            data_bytes = (elems / 2) + (elems & 1);
            break;
    }
    if (with_scales) {
        uint64_t sc = elems / 32;
        if (sc > UINT64_MAX - data_bytes) return false;
        data_bytes += sc;
    }
    *out_bytes = (size_t)data_bytes;
    return true;
}

static id<MTLComputePipelineState> getOrCompilePSO(AetherContext* ctx, const char* name) {
    auto it = ctx->pso_cache.find(name);
    if (it != ctx->pso_cache.end()) return it->second;

    @autoreleasepool {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [ctx->lib newFunctionWithName:ns];
        if (!fn) {
            fprintf(stderr, "[aether-rt] missing Metal kernel: %s\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [ctx->dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[aether-rt] PSO compile error for %s: %s\n",
                    name, err ? err.localizedDescription.UTF8String : "unknown");
            return nil;
        }
        ctx->pso_cache.emplace(name, pso);
        return pso;
    }
}

AetherStatus aether_ctx_create(const char* metallib_path, uint64_t budget_bytes, AetherContext** out_ctx) {
    if (!metallib_path || !out_ctx) return AETHER_ERR_INVALID_ARG;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return AETHER_ERR_NO_DEVICE;

        if (![dev supportsFamily:MTLGPUFamilyMetal4]) {
            fprintf(stderr, "[aether-rt] device %s does not support Metal 4\n",
                    dev.name ? dev.name.UTF8String : "unknown");
            return AETHER_ERR_NO_DEVICE;
        }

        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            fprintf(stderr, "[aether-rt] metallib load failed (%s): %s\n",
                    metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
            return AETHER_ERR_METALLIB;
        }

        auto* ctx = new AetherContext();
        ctx->dev   = dev;
        ctx->lib   = lib;
        ctx->q4    = [dev newMTL4CommandQueue];
        ctx->alloc = [dev newCommandAllocator];
        ctx->cb4   = [dev newCommandBuffer];
        ctx->event = [dev newSharedEvent];
        if (!ctx->q4 || !ctx->alloc || !ctx->cb4 || !ctx->event) {
            delete ctx;
            return AETHER_ERR_ALLOC;
        }

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = kMaxArgSlots;
        ctx->arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!ctx->arg_table) { delete ctx; return AETHER_ERR_ALLOC; }

        MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
        rdesc.initialCapacity = 512;
        ctx->rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!ctx->rset) { delete ctx; return AETHER_ERR_ALLOC; }

        ctx->push_ring = [dev newBufferWithLength:kPushRingBytes options:MTLResourceStorageModeShared];
        if (!ctx->push_ring) { delete ctx; return AETHER_ERR_ALLOC; }
        [ctx->rset addAllocation:ctx->push_ring];
        [ctx->rset commit];
        [ctx->q4 addResidencySet:ctx->rset];
        ctx->residency_dirty = false;

        uint64_t rec = dev.recommendedMaxWorkingSetSize;
        // Default hard cap: 87.5% of recommended working set (~24.5 GB on 28 GB M6) so macOS never swaps
        uint64_t def_cap = (rec * 7) / 8;
        ctx->budget_bytes = (budget_bytes > 0 && budget_bytes < rec) ? budget_bytes : def_cap;

        *out_ctx = ctx;
        return AETHER_OK;
    }
}

void aether_ctx_destroy(AetherContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->rset && ctx->q4) {
            [ctx->q4 removeResidencySet:ctx->rset];
        }
        ctx->pso_cache.clear();
        delete ctx;
    }
}

void aether_ctx_device_info(const AetherContext* ctx, AetherDeviceInfo* out_info) {
    if (!ctx || !out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        strncpy(out_info->name, ctx->dev.name.UTF8String, sizeof(out_info->name) - 1);
        out_info->recommended_working_set_bytes = ctx->dev.recommendedMaxWorkingSetSize;
        out_info->hard_budget_bytes             = ctx->budget_bytes;
        out_info->max_buffer_bytes              = ctx->dev.maxBufferLength;
        out_info->max_threadgroup_memory_bytes  = (uint32_t)ctx->dev.maxThreadgroupMemoryLength;
        out_info->supports_apple11              = [ctx->dev supportsFamily:MTLGPUFamilyApple11];
        out_info->supports_metal4               = [ctx->dev supportsFamily:MTLGPUFamilyMetal4];
    }
}

void aether_ctx_mem_stats(const AetherContext* ctx, AetherMemStats* out_stats) {
    if (!ctx || !out_stats) return;
    std::lock_guard<std::mutex> lk(const_cast<AetherContext*>(ctx)->mu);
    out_stats->active_bytes = ctx->active_bytes;
    out_stats->peak_bytes   = ctx->peak_bytes;
    out_stats->budget_bytes = ctx->budget_bytes;
    out_stats->alloc_count  = ctx->alloc_count;
}

AetherStatus aether_buf_alloc(AetherContext* ctx, size_t nbytes, AetherBuffer** out_buf) {
    if (!ctx || !out_buf || nbytes == 0) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((uint64_t)nbytes > ctx->budget_bytes || ctx->active_bytes > ctx->budget_bytes - (uint64_t)nbytes) {
        fprintf(stderr, "[aether-rt] OOM watchdog blocked alloc of %.2f MB (active=%.2f MB, budget=%.2f MB)\n",
                nbytes / 1e6, ctx->active_bytes / 1e6, ctx->budget_bytes / 1e6);
        return AETHER_ERR_OOM_BUDGET;
    }
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!b) return AETHER_ERR_ALLOC;
        [ctx->rset addAllocation:b];
        ctx->residency_dirty = true;

        ctx->active_bytes += nbytes;
        if (ctx->active_bytes > ctx->peak_bytes) ctx->peak_bytes = ctx->active_bytes;
        ctx->alloc_count++;

        auto* ab = new AetherBuffer{b, nbytes, false};
        *out_buf = ab;
        return AETHER_OK;
    }
}

AetherStatus aether_buf_wrap_nocopy(AetherContext* ctx, void* page_aligned_ptr, size_t nbytes, AetherBuffer** out_buf) {
    if (!ctx || !page_aligned_ptr || !out_buf || nbytes == 0) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((uint64_t)nbytes > ctx->budget_bytes || ctx->active_bytes > ctx->budget_bytes - (uint64_t)nbytes) {
        return AETHER_ERR_OOM_BUDGET;
    }
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                      length:nbytes
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (!b) return AETHER_ERR_ALLOC;
        [ctx->rset addAllocation:b];
        ctx->residency_dirty = true;

        ctx->active_bytes += nbytes;
        if (ctx->active_bytes > ctx->peak_bytes) ctx->peak_bytes = ctx->active_bytes;
        ctx->alloc_count++;

        auto* ab = new AetherBuffer{b, nbytes, true};
        *out_buf = ab;
        return AETHER_OK;
    }
}

void aether_buf_free(AetherContext* ctx, AetherBuffer* buf) {
    if (!ctx || !buf) return;
    std::lock_guard<std::mutex> lk(ctx->mu);
    @autoreleasepool {
        if (buf->buf) {
            [ctx->rset removeAllocation:buf->buf];
            ctx->residency_dirty = true;
        }
        if (ctx->active_bytes >= buf->nbytes) ctx->active_bytes -= buf->nbytes;
        delete buf;
    }
}

void* aether_buf_ptr(AetherBuffer* buf) {
    return (buf && buf->buf) ? buf->buf.contents : nullptr;
}

uint64_t aether_buf_gpu_addr(const AetherBuffer* buf) {
    return (buf && buf->buf) ? buf->buf.gpuAddress : 0;
}

size_t aether_buf_len(const AetherBuffer* buf) {
    return buf ? buf->nbytes : 0;
}

AetherStatus aether_tensor_create_2d(AetherContext* ctx, AetherDType dtype, int32_t d0, int32_t d1,
                                     bool with_ue8m0_scales, AetherTensor** out_tensor) {
    if (!ctx || !out_tensor || d0 <= 0 || d1 <= 0) return AETHER_ERR_INVALID_ARG;
    size_t sz = 0;
    if (!approxTensorBytes(dtype, d0, d1, with_ue8m0_scales, &sz)) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if ((uint64_t)sz > ctx->budget_bytes || ctx->active_bytes > ctx->budget_bytes - (uint64_t)sz) return AETHER_ERR_OOM_BUDGET;
    @autoreleasepool {
        MTLTensorDescriptor* desc = [MTLTensorDescriptor new];
        NSInteger dims[2] = {d0, d1};
        desc.dimensions  = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
        desc.dataType    = toMtlDType(dtype);
        desc.usage       = MTLTensorUsageCompute;
        desc.storageMode = MTLStorageModeShared;
        if (with_ue8m0_scales) {
            MTLTensorAuxiliaryPlaneDescriptor* aux = [MTLTensorAuxiliaryPlaneDescriptor new];
            aux.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
            NSInteger bf[2] = {32, 1};
            aux.blockFactors = [[MTLTensorExtents alloc] initWithRank:2 values:bf];
            MTLTensorAuxiliaryPlaneDescriptorMap* map = [MTLTensorAuxiliaryPlaneDescriptorMap new];
            [map setDescriptor:aux forPlane:MTLTensorPlaneTypeScales];
            desc.auxiliaryPlanes = map;
        }
        NSError* err = nil;
        id<MTLTensor> t = [ctx->dev newTensorWithDescriptor:desc error:&err];
        if (!t) {
            fprintf(stderr, "[aether-rt] tensor create error: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return AETHER_ERR_ALLOC;
        }
        [ctx->rset addAllocation:t];
        ctx->residency_dirty = true;
        ctx->active_bytes += sz;
        if (ctx->active_bytes > ctx->peak_bytes) ctx->peak_bytes = ctx->active_bytes;
        ctx->alloc_count++;
        *out_tensor = new AetherTensor{t, sz};
        return AETHER_OK;
    }
}

void aether_tensor_free(AetherContext* ctx, AetherTensor* tensor) {
    if (!ctx || !tensor) return;
    std::lock_guard<std::mutex> lk(ctx->mu);
    @autoreleasepool {
        if (tensor->tensor) {
            [ctx->rset removeAllocation:tensor->tensor];
            ctx->residency_dirty = true;
        }
        if (ctx->active_bytes >= tensor->approx_bytes) ctx->active_bytes -= tensor->approx_bytes;
        delete tensor;
    }
}

AetherStatus aether_residency_commit(AetherContext* ctx) {
    if (!ctx) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    @autoreleasepool {
        if (ctx->residency_dirty) {
            [ctx->rset commit];
            ctx->residency_dirty = false;
        }
        return AETHER_OK;
    }
}

AetherStatus aether_pso_prewarm(AetherContext* ctx, const char* kernel_name) {
    if (!ctx || !kernel_name) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return getOrCompilePSO(ctx, kernel_name) ? AETHER_OK : AETHER_ERR_PIPELINE;
}

AetherStatus aether_cmd_begin(AetherContext* ctx) {
    if (!ctx) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (ctx->in_cmd) return AETHER_ERR_INVALID_ARG;
    if (ctx->residency_dirty) {
        [ctx->rset commit];
        ctx->residency_dirty = false;
    }
    [ctx->alloc reset];
    [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc];
    ctx->enc = [ctx->cb4 computeCommandEncoder];
    ctx->push_cursor = 0;
    ctx->in_cmd = true;
    return AETHER_OK;
}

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
    bool insert_barrier_after)
{
    if (!ctx || !kernel_name) return AETHER_ERR_INVALID_ARG;
    if (num_args > 0 && !args) return AETHER_ERR_INVALID_ARG;
    if (grid_x == 0 || grid_y == 0 || grid_z == 0 || tg_x == 0 || tg_y == 0 || tg_z == 0) {
        return AETHER_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (!ctx->in_cmd) return AETHER_ERR_INVALID_ARG;
    id<MTLComputePipelineState> pso = getOrCompilePSO(ctx, kernel_name);
    if (!pso) return AETHER_ERR_PIPELINE;

    for (uint32_t i = 0; i < num_args; ++i) {
        const auto& a = args[i];
        if (a.index >= kMaxArgSlots) return AETHER_ERR_INVALID_ARG;
        if (a.buf) {
            if (a.offset >= a.buf->nbytes) return AETHER_ERR_INVALID_ARG;
            [ctx->arg_table setAddress:(a.buf->buf.gpuAddress + a.offset) atIndex:a.index];
        } else if (a.tensor) {
            [ctx->arg_table setResource:a.tensor->tensor.gpuResourceID atBufferIndex:a.index];
        }
    }

    if (push_bytes && push_len > 0) {
        if (push_index >= kMaxArgSlots || push_len > kPushRingBytes) return AETHER_ERR_INVALID_ARG;
        size_t aligned = ((size_t)push_len + kPushAlign - 1) & ~(kPushAlign - 1);
        if (aligned > kPushRingBytes - ctx->push_cursor) return AETHER_ERR_ALLOC;
        uint8_t* dst = (uint8_t*)ctx->push_ring.contents + ctx->push_cursor;
        memcpy(dst, push_bytes, push_len);
        [ctx->arg_table setAddress:(ctx->push_ring.gpuAddress + ctx->push_cursor) atIndex:push_index];
        ctx->push_cursor += aligned;
    }

    [ctx->enc setComputePipelineState:pso];
    [ctx->enc setArgumentTable:ctx->arg_table];
    if (tg_mem_bytes > 0) {
        [ctx->enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
    }
    [ctx->enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
             threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    if (insert_barrier_after) {
        [ctx->enc barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
    }
    return AETHER_OK;
}

AetherStatus aether_cmd_commit_async(AetherContext* ctx, uint64_t* out_ticket) {
    if (!ctx || !out_ticket) return AETHER_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (!ctx->in_cmd) return AETHER_ERR_INVALID_ARG;
    [ctx->enc endEncoding];
    ctx->enc = nil;
    [ctx->cb4 endCommandBuffer];
    ctx->in_cmd = false;

    id<MTL4CommandBuffer> cbs[1] = {ctx->cb4};
    [ctx->q4 commit:cbs count:1];
    uint64_t ticket = ++ctx->next_ticket;
    [ctx->q4 signalEvent:ctx->event value:ticket];
    *out_ticket = ticket;
    return AETHER_OK;
}

AetherStatus aether_cmd_wait_ticket(AetherContext* ctx, uint64_t ticket, uint64_t timeout_ms) {
    if (!ctx) return AETHER_ERR_INVALID_ARG;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (ctx->event.signaledValue < ticket) {
        if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
            return AETHER_ERR_GPU_TIMEOUT;
        }
    }
    return AETHER_OK;
}

AetherStatus aether_cmd_commit_and_wait(AetherContext* ctx, double* out_elapsed_sec) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t ticket = 0;
    AetherStatus st = aether_cmd_commit_async(ctx, &ticket);
    if (st != AETHER_OK) return st;
    // Default 30s safety watchdog (chunked prefill & decode steps finish in <150ms)
    st = aether_cmd_wait_ticket(ctx, ticket, 30000);
    auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_sec) {
        *out_elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return st;
}
