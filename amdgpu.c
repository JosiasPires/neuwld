/* wld: amdgpu.c
 *
 * 2D acceleration on the SDMA 4.x engine of AMD GPUs, without Mesa, OpenGL,
 * Vulkan or GBM: fills are SDMA_PKT_CONSTANT_FILL packets and rectangle
 * copies are SDMA_PKT_COPY_LINEAR_SUBWIN packets, written into an indirect
 * buffer submitted through libdrm_amdgpu. Text stays on the existing CPU
 * path (default_draw_text), which works because every buffer here is a
 * linear, cached, CPU-mappable GTT buffer; blending uses the GFX9 compute
 * path described below when available and falls back to pixman otherwise.
 *
 * Packet layouts and IB rules come from (see test/sdma-test.c for the
 * isolated probe of the same encoders):
 *
 * - drivers/gpu/drm/amd/amdgpu/vega10_sdma_pkt_open.h
 *     SDMA_OP_* / SDMA_SUBOP_* (lines 26-62)
 *     SDMA_PKT_COPY_LINEAR_SUBWIN, SDMA_PKT_CONSTANT_FILL, SDMA_PKT_NOP
 * - drivers/gpu/drm/amd/amdgpu/sdma_v4_0.c
 *     sdma_v4_0_ring_emit_ib(): IB ends on an 8 DW boundary, base 32-byte
 *     aligned; emit_fill_buffer()/emit_copy_buffer() count = bytes - 1
 * - GPUOpen-Drivers/pal gfx10DmaCmdBuffer.cpp
 *     WriteFillMemoryCmd(): fillsize 2 (dword), count = bytes - 1
 *     WriteCopyImageLinearToLinearCmd(): elementsize = log2(4), row pitch
 *     and slice pitch in elements - 1, rect = w/h in elements - 1
 * - ROCm/ROCR-Runtime amd_blit_sdma.cpp: same, from the user-space side
 * - ROCm/hrx-system docs/reference/amd/gpu/sdma/{fill,rectangular-copy,
 *   ordering}.md: count-minus-one, overlap is not memmove, one-DWORD NOP
 *   drains dependent transfers
 * - aros-development-team/AROS#2138 amdgpu_2d.c: the same shape of driver
 *
 * Ordering: packet order alone does not complete dependent transfers
 * (ordering.md): SDMA transfers may overlap, so a transfer that reads what a
 * pending transfer writes, writes what a pending transfer writes (WAW) or
 * overwrites what a pending transfer still reads (WAR) gets a one-DWORD NOP
 * in front of it, which drains the pending transfers (as PAL/Mesa do at
 * transfer dependency boundaries).  The NOP also sits between the renderer's
 * fills/copies and the shadow->scanout copy at flush time.
 *
 * Scanout buffers (WLD_DRM_FLAG_SCANOUT) are placed where KMS can display
 * them without moving them every frame: GTT with CPU_GTT_USWC by default
 * (WLD_AMDGPU_SCANOUT=vram for VRAM + CPU_ACCESS_REQUIRED, =gtt for the old
 * cached placement).  Because those placements map write-combined on the
 * CPU, such a buffer renders into a cached GTT shadow: every fill, copy,
 * blend and map uses the shadow, buffer_damage()/fill/copy record the
 * touched region, and buffer_flush() copies only that damage from the shadow
 * to the scanout BO with SDMA (CPU memcpy when the engine is broken).
 *
 * Blend: on a GFX9 Renoir/gfx90c (family RV, external rev 0x91, compute
 * ring 9.0) wld_blend_region() queues DISPATCH_DIRECT packets of
 * shaders/blend_region.comp.s on the compute ring instead of mapping both
 * buffers and blending on the CPU, and wld_blend_scaled() queues
 * shaders/blend_scaled.comp.s (bilinear scaling with pixman's transform/
 * filter); any unsupported case falls back to the pixman CPU path.  The
 * compute path is on by default only on that GPU and WLD_AMDGPU_COMPUTE=0
 * disables it; other GPUs never use the shaders.
 * Every global load/store in the shader uses GLC=1|SLC=1 (L1/L2 bypass) so
 * compute is coherent with CPU writes to the cached GTT shadow and with
 * SDMA fills/copies without explicit cache flushes.  The SDMA and compute
 * rings are kept in program order: consecutive operations of one engine go
 * into that engine's IB (one submission per batch), switching engines
 * submits the open batch, and every submission depends on the previous one
 * through AMDGPU_CHUNK_ID_DEPENDENCIES; the compute and SDMA BOs (plus the
 * shader BO and any shadow BOs) go in the BO list.  Any unsupported format,
 * disabled or broken engine, timeout or small area falls back to the pixman
 * CPU path (wld_blend_region_cpu).  The compute path is on by default on a
 * supported GPU; WLD_AMDGPU_COMPUTE=0 disables it.
 *
 * Buffers are linear GTT buffers.  Export answers HANDLE, PRIME_FD,
 * MODIFIER and LAYOUT (one plane); import takes a PRIME fd or a
 * wld_dmabuf_attributes with DRM_FORMAT_MOD_LINEAR, which is the only
 * modifier context_query_modifiers() advertises.  Imported buffers are
 * mapped into our GPU address space, may carry an offset, and are waited to
 * idle before the engine or the CPU touches them.
 *
 * Fences: wait_fence(-1) probes support; wait_fence(fd) answers whether the
 * sync_file is already readable (composition is on the CPU, so that is the
 * only ordering that means anything -- callers defer on the descriptor and
 * retry); export_fence flushes, waits and returns -1 ("already completed").
 *
 * There is no read_pixels(): text stays on the CPU paths.
 */

#include "drm-private.h"
#include "drm.h"
#include "wld-private.h"

#include <amdgpu.h>
#include <amdgpu_drm.h>
#include <drm_fourcc.h>
#include <xf86drm.h>

#include "shaders/blend_region.bin.h"
#include "shaders/blend_scaled.bin.h"

#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* SDMA 4.x opcodes: vega10_sdma_pkt_open.h lines 26-62. */
#define SDMA_OP_NOP 0
#define SDMA_OP_COPY 1
#define SDMA_OP_CONST_FILL 11
#define SDMA_SUBOP_COPY_LINEAR_SUB_WIND 4

/* CONSTANT_FILL dword 0: fillsize at bits 31:30, 2 = dword fill (PAL
 * WriteFillMemoryCmd sets it; the count low two bits are then ignored). */
#define SDMA_CONST_FILL_DW (SDMA_OP_CONST_FILL | (2u << 30))

/* COPY_LINEAR_SUBWIN dword 0: op 1, sub_op 4, elementsize at bits 31:29,
 * 2 = log2(4 bytes) for 32-bit pixels. */
#define SDMA_COPY_SUBWIN \
	(SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR_SUB_WIND << 8) | (2u << 29))

/* SDMA 4.0 counts are 22 bits wide: 4 MiB - 1 bytes for a copy, 4 MiB - 4
 * for a dword fill (PAL GFX10 caps). */
#define FILL_MAX ((1u << 22) - 4u)

/* rect_x and rect_y are 14-bit element counts minus one. */
#define RECT_MAX 0x4000u

/* Indirect buffer: 64 KiB of packets, submitted as one chunk. */
#define IB_DWORDS (16 * 1024)
/* Solid-colour fill source cache.  One tile^2 contiguous BO per colour
 * (valid row pitch = tile pixels, >= every copy width) is filled once with
 * SDMA CONST_FILL; partial-width rectangles are covered by COPY_LINEAR_SUBWIN
 * blocks of at most tile x tile from that tile, instead of one CONST_FILL
 * packet per destination row.  A source pitch smaller than the copied width
 * is not a documented SDMA contract (ROCr requires X+width to fit the row).
 * The tile edge is selectable at runtime for measurement; 128, 256 and 512
 * are the supported values.  The last 16 colours are kept in an LRU cache;
 * evicting a tile first flushes and waits so no copy still reading it is
 * reused. */
#define SOLID_FILL_TILE_DEFAULT 256u
#define SOLID_FILL_MAX 16u
/* Buffers referenced by one submission (the IB itself is added separately). */
#define IB_BOS 64
#define FENCE_TIMEOUT_NS 2000000000ull

/*
 * GFX9 compute blend (Phase 3): PM4 register offsets and packet values come
 * from the kernel GFX9 headers and the IGT dispatch test, the same origin
 * documented in test/compute-test.c and shaders/README.md:
 *   mmCOMPUTE_* (gc_9_0_offset.h) minus the SH block base 0xc00
 *   COMPUTE_PGM_RSRC1/2 fields (gc_9_0_sh_mask.h)
 *   DISPATCH_DIRECT header 0xc0031502 and COMPUTE_SHADER_EN initiator 1
 *   (gfx_v9_0.c, amdgpu_ring_emit_dispatch_direct / dispatch initiator)
 * Shader ABI: s0:1 dst, s2:3 src, s4 dst_pitch, s5 src_pitch, s6 width,
 * s7 flags (bit0 src XRGB, bit1 dst XRGB), s16/s17 work-group X/Y;
 * PGM_RSRC1 0x000c0084 (20 VGPRs, 24 SGPRs, FLOAT_MODE 0xC0), PGM_RSRC2
 * 0x1a0 (USER_SGPR=16, TGID_X_EN, TGID_Y_EN).
 */
#define PKT3(op, count) \
	((3u << 30) | ((uint32_t)(count) << 16) | ((uint32_t)(op) << 8))
#define PKT3_COMPUTE(op, count) (PKT3(op, count) | (1u << 1))
#define PKT3_SET_SH_REG 0x76
#define PKT3_DISPATCH_DIRECT 0x15
#define PKT3_EVENT_WRITE 0x46
/* EVENT_TYPE(7) | EVENT_INDEX(4) = CS_PARTIAL_FLUSH: kernel
 * gfx_v9_0_do_edc_gpr_workarounds() (gfx_v9_0.c lines 4856-4857) writes
 * exactly this packet after every DISPATCH_DIRECT on compute_ring[0];
 * EVENT_TYPE/EVENT_INDEX shifts and EVENT_INDEX 4 for CS_PARTIAL_FLUSH are
 * in soc15d.h lines 295-296 and 311.  It waits for the compute waves to
 * finish before the next packet, which serializes overlapping dispatches
 * in the same IB. */
#define CS_PARTIAL_FLUSH_PACKET 0x00000407u
#define GFX_COMPUTE_NOP 0xffff1000u

#define REG_COMPUTE_START_X 0x204
#define REG_COMPUTE_NUM_THREAD_X 0x207
#define REG_COMPUTE_PGM_LO 0x20c
#define REG_COMPUTE_PGM_RSRC1 0x212
#define REG_COMPUTE_PGM_RSRC2 0x213
#define REG_COMPUTE_RESOURCE_LIMITS 0x215
#define REG_COMPUTE_STATIC_THREAD_MGMT_SE0 0x216
#define REG_COMPUTE_TMPRING_SIZE 0x218
#define REG_COMPUTE_USER_DATA_0 0x240

#define COMPUTE_THREADS_X 64
#define COMPUTE_USER_SGPR_COUNT 16
#define COMPUTE_PGM_RSRC1 0x000c0084u
/* blend_scaled uses v0..v72 -> 76 VGPRs with GFX9 granularity 4:
 * VGPRS = (76-1)/4 = 18; SGPRS=2 (24 SGPRs), FLOAT_MODE=0xC0. */
#define COMPUTE_SCALED_PGM_RSRC1 0x000c0092u
#define COMPUTE_PGM_RSRC2 \
	((COMPUTE_USER_SGPR_COUNT << 1) | (1u << 7) | (1u << 8))
/* Second shader sits at this offset in the shared shader BO (256-byte
 * aligned so COMPUTE_PGM_LO can address it). */
#define SCALED_SHADER_OFFSET 4096u
#define SHADER_BO_SIZE 8192u
#define COMPUTE_BLEND_FLAG_SRC_XRGB 1u
#define COMPUTE_BLEND_FLAG_DST_XRGB 2u
/* One blend dispatch plus its CS_PARTIAL_FLUSH is 59 dwords; reserve 64
 * (the IB is padded to 8 dwords on submission). */
#define COMPUTE_DISPATCH_DWORDS 64
/* Small areas stay on the CPU.  Phase 5 measurements (isolated benchmarks
 * plus foot/typing/overview scenes) set both thresholds to 128x128: larger
 * areas win on the compute ring, while routing small scaled/region calls to
 * the CPU avoids both the per-dispatch overhead and the forced GPU/CPU
 * synchronizations seen with 256x256/512x512 thresholds.  Env overrides
 * WLD_AMDGPU_MIN_PIXELS and WLD_AMDGPU_SCALED_MIN_PIXELS accept pixels or
 * WxH for development. */
#define COMPUTE_REGION_MIN_PIXELS 16384u
#define COMPUTE_SCALED_MIN_PIXELS 16384u

struct amdgpu_buffer;
struct solid_fill;

struct amdgpu_ib {
	amdgpu_bo_handle bo;
	amdgpu_va_handle va_handle;
	uint64_t va;
	uint32_t *map;
	/* Set when submitted and not yet waited for; the IB memory cannot be
	 * reused before that fence signals (the kernel reads user IBs in place). */
	bool in_flight;
	uint32_t ip_type;
	uint64_t seq_no;
};

enum amdgpu_batch {
	BATCH_NONE = 0,
	BATCH_SDMA,
	BATCH_COMPUTE,
};

enum amdgpu_fallback_reason {
	FALLBACK_SOURCE = 0,
	FALLBACK_COMPUTE_OFF,
	FALLBACK_BROKEN,
	FALLBACK_SAME,
	FALLBACK_FORMAT,
	FALLBACK_SMALL,
	FALLBACK_IB,
	FALLBACK_BATCH,
	FALLBACK_TRANSFORM,
	FALLBACK_COUNT,
};

struct amdgpu_fallback_stat {
	unsigned calls;
	uint64_t pixels;
};

struct amdgpu_ctx {
	struct wld_context base;
	int fd;
	amdgpu_device_handle dev;
	amdgpu_context_handle cs;
	/* Indirect buffers: SDMA and (when enabled) compute.  At most one batch
	 * is open at a time; context->ib points into the open batch's slot. */
	struct amdgpu_ib sib;
	struct amdgpu_ib cib;
	struct amdgpu_ib *batch_ib;
	enum amdgpu_batch batch_engine;
	uint32_t *ib;
	uint32_t ib_cdw;
	/* Last submitted fence across both rings; every new submission depends
	 * on it (AMDGPU_CHUNK_ID_DEPENDENCIES), preserving program order. */
	struct {
		bool valid;
		uint32_t ip_type;
		uint64_t seq_no;
	} last_fence;
	/* GFX9 compute blend. */
	bool compute_supported;
	bool compute_enabled;
	uint64_t compute_min_pixels;
	uint64_t compute_scaled_min_pixels;
	amdgpu_bo_handle shader_bo;
	amdgpu_va_handle shader_va_handle;
	uint64_t shader_va;
	uint64_t scaled_shader_va;
	struct amdgpu_buffer *bos[IB_BOS];
	unsigned nbos;
	struct solid_fill *solids[SOLID_FILL_MAX];
	uint32_t solid_tile;
	uint32_t solid_pitch;
	size_t solid_bytes;
	uint64_t solid_clock;
	/* Transfers queued since the last drain NOP (ordering.md): SDMA
	 * transfers may overlap, so a new transfer that depends on one of
	 * these needs a NOP first. */
	struct {
		uint64_t start, end;
		bool write;
	} pending[64];
	unsigned npending;
	/* Optional counters (WLD_AMDGPU_STATS=1), printed at destroy.
	 * Origin: 0 internal, 1 renderer flush, 2 export_fence, 3 buffer_map. */
	struct {
		unsigned calls[4], submits[4];
		uint64_t wait_ns[4];
		unsigned drains, fills, copies;
		unsigned solid_evictions;
		unsigned full_flushes, partial_flushes;
		uint64_t copy_bytes;
		unsigned sdma_submits, compute_submits;
		unsigned compute_dispatches;
		unsigned blend_calls, blend_gpu, blend_cpu;
		uint64_t blend_pixels;
		unsigned scaled_calls, scaled_gpu, scaled_cpu;
		uint64_t scaled_pixels;
		unsigned blend_switches, scaled_switches;
		uint64_t switch_wait_ns;
		struct amdgpu_fallback_stat blend_fb[FALLBACK_COUNT];
		struct amdgpu_fallback_stat scaled_fb[FALLBACK_COUNT];
		uint64_t blend_fb_total_pixels, scaled_fb_total_pixels;
		uint64_t blend_fb_max_pixels, scaled_fb_max_pixels;
		uint32_t blend_fb_src_format, blend_fb_dst_format;
		uint32_t scaled_fb_src_format, scaled_fb_dst_format;
	} stats;
	unsigned flush_origin;
	/* Syncobj the kernel attaches the job fence to (SYNCOBJ_OUT chunk);
	 * export_fence() hands out a sync_file for it and the wait happens
	 * later, in buffer_map() or the next submission. */
	uint32_t syncobj;
	bool submitted;
	/* Set when a submission failed or timed out: every later fill/copy
	 * takes the CPU path instead. */
	bool broken;
};

static bool context_wait(struct amdgpu_ctx *context);

struct amdgpu_renderer {
	struct wld_renderer base;
	struct amdgpu_ctx *context;
	struct amdgpu_buffer *target;
};

struct amdgpu_buffer {
	struct buffer base;
	struct amdgpu_ctx *context;
	struct wld_exporter exporter;
	struct wld_drm_layout layout;
	amdgpu_bo_handle bo;
	amdgpu_va_handle va_handle;
	uint64_t va;
	size_t size;
	uint32_t gem_handle;
	uint32_t offset;
	bool imported;
	/* Cached GTT shadow of a scanout buffer (see the header comment). */
	amdgpu_bo_handle shadow_bo;
	amdgpu_va_handle shadow_va_handle;
	uint64_t shadow_va;
	pixman_region32_t damage;
	bool has_shadow;
	bool damage_whole;
};

struct solid_fill {
	uint32_t color;
	uint64_t stamp;
	amdgpu_va_handle va_handle;
	uint64_t va;
	struct amdgpu_buffer buf;
};

#define BUFFER_IMPLEMENTS_FLUSH
#define BUFFER_IMPLEMENTS_DAMAGE
#include "interface/buffer.h"
#define CONTEXT_IMPLEMENTS_QUERY_MODIFIERS
#include "interface/context.h"
#define RENDERER_IMPLEMENTS_WAIT_FENCE
#define RENDERER_IMPLEMENTS_EXPORT_FENCE
#define RENDERER_IMPLEMENTS_BLEND
#define RENDERER_IMPLEMENTS_BLEND_SCALED
#include "interface/renderer.h"
#define DRM_DRIVER_NAME amdgpu
#define DRM_DRIVER_REQUIRES_PCI true
#include "interface/drm.h"
IMPL(amdgpu_ctx, wld_context)
IMPL(amdgpu_renderer, wld_renderer)
IMPL(amdgpu_buffer, wld_buffer)

static bool context_flush(struct amdgpu_ctx *context);
static bool context_submit(struct amdgpu_ctx *context);

static void
report(const char *what, int ret)
{
	fprintf(stderr, "wld: amdgpu: %s: %s (%d)\n", what, strerror(-ret),
	        ret);
}

/**** Buffers and GPU address space ****/

static bool
va_alloc(struct amdgpu_ctx *context, size_t size, uint64_t alignment,
         uint64_t *va, amdgpu_va_handle *va_handle)
{
	int ret;

	ret = amdgpu_va_range_alloc(context->dev, amdgpu_gpu_va_range_general,
	                            size, alignment, 0, va, va_handle, 0);
	if (ret) {
		report("amdgpu_va_range_alloc", ret);
		*va_handle = NULL;
		return false;
	}
	return true;
}

static bool
alloc_bo(struct amdgpu_ctx *context, size_t size, uint64_t alignment,
         uint32_t domains, uint64_t flags,
         amdgpu_bo_handle *bo, amdgpu_va_handle *va_handle, uint64_t *addr)
{
	struct amdgpu_bo_alloc_request request = { 0 };
	size_t rounded = (size + 4095) & ~(size_t)4095;
	uint64_t va = 0;
	int ret;

	if (!va_alloc(context, rounded, alignment, &va, va_handle))
		return false;

	/* Plain GTT (flags 0, no CPU_GTT_USWC) gives a cached CPU mapping,
	 * which the CPU render paths (blend, text, map) want.  Scanout
	 * buffers pass the placement KMS scans out of instead. */
	request.alloc_size = rounded;
	request.phys_alignment = alignment;
	request.preferred_heap = domains;
	request.flags = flags;
	ret = amdgpu_bo_alloc(context->dev, &request, bo);
	if (ret) {
		report("amdgpu_bo_alloc", ret);
		*bo = NULL;
		goto error_va;
	}

	ret = amdgpu_bo_va_op(*bo, 0, rounded, va,
	                      AMDGPU_VM_PAGE_READABLE |
	                      AMDGPU_VM_PAGE_WRITEABLE,
	                      AMDGPU_VA_OP_MAP);
	if (ret) {
		report("amdgpu_bo_va_op", ret);
		goto error_bo;
	}

	*addr = va;
	return true;

error_bo:
	amdgpu_bo_free(*bo);
	*bo = NULL;
error_va:
	amdgpu_va_range_free(*va_handle);
	*va_handle = NULL;
	return false;
}

static void
free_bo(amdgpu_bo_handle bo, amdgpu_va_handle va_handle, size_t size,
        uint64_t va)
{
	size_t rounded = (size + 4095) & ~(size_t)4095;

	amdgpu_bo_va_op(bo, 0, rounded, va, 0, AMDGPU_VA_OP_UNMAP);
	amdgpu_bo_free(bo);
	amdgpu_va_range_free(va_handle);
}

static bool
ib_slot_init(struct amdgpu_ctx *context, struct amdgpu_ib *slot,
             uint32_t ip_type)
{
	int ret;

	memset(slot, 0, sizeof(*slot));
	if (!alloc_bo(context, IB_DWORDS * sizeof(uint32_t), 4096,
	              AMDGPU_GEM_DOMAIN_GTT, 0,
	              &slot->bo, &slot->va_handle, &slot->va))
		return false;
	ret = amdgpu_bo_cpu_map(slot->bo, (void **)&slot->map);
	if (ret) {
		report("amdgpu_bo_cpu_map(ib)", ret);
		slot->map = NULL;
		free_bo(slot->bo, slot->va_handle,
		        IB_DWORDS * sizeof(uint32_t), slot->va);
		memset(slot, 0, sizeof(*slot));
		return false;
	}
	slot->ip_type = ip_type;
	return true;
}

static void
ib_slot_fini(struct amdgpu_ib *slot)
{
	if (slot->map)
		amdgpu_bo_cpu_unmap(slot->bo);
	if (slot->bo)
		free_bo(slot->bo, slot->va_handle,
		        IB_DWORDS * sizeof(uint32_t), slot->va);
	memset(slot, 0, sizeof(*slot));
}

static uint64_t
parse_min_pixels(const char *name, uint64_t def)
{
	const char *v = getenv(name);
	char *end;
	unsigned long long a, b;

	if (!v || !*v)
		return def;
	a = strtoull(v, &end, 0);
	if (end == v)
		return def;
	if (*end == 'x' || *end == 'X') {
		b = strtoull(end + 1, NULL, 0);
		if (a && b && a <= UINT64_MAX / b)
			return a * b;
		return def;
	}
	return a;
}

/* GFX9 compute blend: enabled by default on a supported GPU (GFX9 Renoir/
 * gfx90c with a compute ring); WLD_AMDGPU_COMPUTE=0 disables it.  Any failure
 * here leaves compute_enabled false, so blend calls take the pixman path. */
static void
compute_setup(struct amdgpu_ctx *context)
{
	const char *env = getenv("WLD_AMDGPU_COMPUTE");
	void *map = NULL;
	int ret;

	context->compute_enabled = false;
	context->compute_min_pixels = parse_min_pixels(
	    "WLD_AMDGPU_MIN_PIXELS", COMPUTE_REGION_MIN_PIXELS);
	context->compute_scaled_min_pixels = parse_min_pixels(
	    "WLD_AMDGPU_SCALED_MIN_PIXELS", COMPUTE_SCALED_MIN_PIXELS);
	if (!context->compute_supported) {
		fprintf(stderr, "wld: amdgpu: compute_setup: disabled "
		        "(compute_supported=false)\n");
		return;
	}
	if (env && strcmp(env, "0") == 0) {
		fprintf(stderr, "wld: amdgpu: compute_setup: disabled "
		        "(WLD_AMDGPU_COMPUTE=0)\n");
		return;
	}
	if (!ib_slot_init(context, &context->cib, AMDGPU_HW_IP_COMPUTE)) {
		fprintf(stderr, "wld: amdgpu: compute_setup: disabled "
		        "(compute IB allocation failed)\n");
		return;
	}
	if (!alloc_bo(context, SHADER_BO_SIZE, 4096, AMDGPU_GEM_DOMAIN_VRAM,
	              AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
	              &context->shader_bo, &context->shader_va_handle,
	              &context->shader_va)) {
		fprintf(stderr, "wld: amdgpu: compute_setup: disabled "
		        "(shader BO allocation failed)\n");
		ib_slot_fini(&context->cib);
		return;
	}
	ret = amdgpu_bo_cpu_map(context->shader_bo, &map);
	if (ret) {
		report("amdgpu_bo_cpu_map(shader)", ret);
		fprintf(stderr, "wld: amdgpu: compute_setup: disabled "
		        "(shader BO map failed: %d)\n", ret);
		free_bo(context->shader_bo, context->shader_va_handle,
		        SHADER_BO_SIZE, context->shader_va);
		context->shader_bo = NULL;
		context->shader_va_handle = NULL;
		ib_slot_fini(&context->cib);
		return;
	}
	memset(map, 0, SHADER_BO_SIZE);
	memcpy(map, blend_region_cs_code, sizeof(blend_region_cs_code));
	memcpy((uint8_t *)map + SCALED_SHADER_OFFSET, blend_scaled_cs_code,
	       sizeof(blend_scaled_cs_code));
	amdgpu_bo_cpu_unmap(context->shader_bo);
	context->scaled_shader_va = context->shader_va + SCALED_SHADER_OFFSET;
	context->compute_enabled = true;
	fprintf(stderr, "wld: amdgpu: compute_setup: enabled "
	        "(min_pixels=%llu scaled_min_pixels=%llu)\n",
	        (unsigned long long)context->compute_min_pixels,
	        (unsigned long long)context->compute_scaled_min_pixels);
}

/* Address of the pixels the renderer should use: the shadow for scanout
 * buffers, the BO itself otherwise (plus the import offset). */
static uint64_t
monotonic_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t
buffer_va(struct amdgpu_buffer *buffer)
{
	return (buffer->has_shadow ? buffer->shadow_va : buffer->va) +
	       buffer->offset;
}

/* Record a rectangle written into the shadow (by an SDMA fill/copy or a CPU
 * fallback); buffer_flush() copies exactly this damage to the scanout BO. */
static void
shadow_damage_rect(struct amdgpu_buffer *buffer, int32_t x, int32_t y,
                   uint32_t width, uint32_t height)
{
	pixman_region32_t rect;

	if (!buffer->has_shadow)
		return;
	pixman_region32_init_rect(&rect, x, y, width, height);
	pixman_region32_union(&buffer->damage, &buffer->damage, &rect);
	pixman_region32_fini(&rect);
	pixman_region32_intersect_rect(&buffer->damage, &buffer->damage, 0, 0,
	                               buffer->base.base.width,
	                               buffer->base.base.height);
}

/**** Export ****/

static bool
buffer_handle(struct amdgpu_buffer *buffer, uint32_t *handle)
{
	if (!buffer->gem_handle) {
		uint32_t gem;
		int ret;

		/* amdgpu_bo_export(kms) returns bo->handle, the BO's own GEM
		 * handle ("*shared_handle = bo->handle" in libdrm's
		 * amdgpu_bo.c).  It belongs to libdrm's BO: free_bo() (the
		 * VA unmap) and amdgpu_bo_free() use it, so it must not be
		 * closed here. */
		ret = amdgpu_bo_export(buffer->bo,
		                       amdgpu_bo_handle_type_kms, &gem);
		if (ret) {
			report("amdgpu_bo_export(kms)", ret);
			return false;
		}
		buffer->gem_handle = gem;
		buffer->layout.num_planes = 1;
		buffer->layout.handles[0] = gem;
		buffer->layout.pitches[0] = buffer->base.base.pitch;
		buffer->layout.offsets[0] = buffer->offset;
		buffer->layout.modifiers[0] = DRM_FORMAT_MOD_LINEAR;
	}
	*handle = buffer->gem_handle;
	return true;
}

static bool
export(struct wld_exporter *exporter, struct wld_buffer *base,
       uint32_t type, union wld_object *object)
{
	struct amdgpu_buffer *buffer = amdgpu_buffer(base);
	uint32_t handle;

	(void)exporter;
	switch (type) {
	case WLD_DRM_OBJECT_HANDLE:
		if (!buffer_handle(buffer, &handle))
			return false;
		object->u32 = handle;
		return true;
	case WLD_DRM_OBJECT_PRIME_FD:
		return amdgpu_bo_export(buffer->bo,
		                        amdgpu_bo_handle_type_dma_buf_fd,
		                        (uint32_t *)&object->i) == 0;
	case WLD_DRM_OBJECT_MODIFIER:
		object->u64 = DRM_FORMAT_MOD_LINEAR;
		return true;
	case WLD_DRM_OBJECT_LAYOUT:
		if (!buffer_handle(buffer, &handle))
			return false;
		object->ptr = &buffer->layout;
		return true;
	default:
		return false;
	}
}

/**** DRM driver ****/

bool
driver_device_supported(uint32_t vendor_id, uint32_t device_id)
{
	(void)device_id;
	return vendor_id == 0x1002;
}

struct wld_context *
driver_create_context(int drm_fd)
{
	struct amdgpu_ctx *context;
	struct drm_amdgpu_info_hw_ip hw_ip = { 0 };
	uint32_t major, minor;
	int ret;

	if (!(context = calloc(1, sizeof *context)))
		return NULL;
	context_initialize(&context->base, &wld_context_impl);
	context->fd = drm_fd;

	if (amdgpu_device_initialize(drm_fd, &major, &minor,
	                             &context->dev) != 0) {
		free(context);
		return NULL;
	}

	{
		struct amdgpu_gpu_info gpu_info = { 0 };
		struct drm_amdgpu_info_hw_ip comp_ip = { 0 };
		int gpu_ret, comp_ret;

		gpu_ret = amdgpu_query_gpu_info(context->dev, &gpu_info);
		comp_ret = amdgpu_query_hw_ip_info(context->dev,
		                                   AMDGPU_HW_IP_COMPUTE, 0,
		                                   &comp_ip);
		context->compute_supported =
		    gpu_info.family_id == AMDGPU_FAMILY_RV &&
		    gpu_info.chip_external_rev == 0x91 &&
		    comp_ip.hw_ip_version_major == 9 &&
		    comp_ip.hw_ip_version_minor == 0 &&
		    (comp_ip.available_rings & 1);
		fprintf(stderr, "wld: amdgpu: compute query: "
		        "query_gpu_info=%d query_compute_ip=%d "
		        "family=0x%x chip_external_rev=0x%x "
		        "compute=%u.%u rings=0x%x supported=%d\n",
		        gpu_ret, comp_ret, gpu_info.family_id,
		        gpu_info.chip_external_rev,
		        comp_ip.hw_ip_version_major,
		        comp_ip.hw_ip_version_minor,
		        comp_ip.available_rings, context->compute_supported);
	}

	ret = amdgpu_query_hw_ip_info(context->dev, AMDGPU_HW_IP_DMA, 0,
	                              &hw_ip);
	if (ret || hw_ip.hw_ip_version_major != 4 ||
	    !(hw_ip.available_rings & 1)) {
		/* Only SDMA 4.x packets are implemented here. Claiming a
		 * device we cannot drive would stop drm.c from trying the
		 * drivers behind us. */
		fprintf(stderr, "wld: amdgpu: SDMA %u.%u (rings %#x) is "
		        "not SDMA 4.x with a ring; not taking the device\n",
		        hw_ip.hw_ip_version_major, hw_ip.hw_ip_version_minor,
		        hw_ip.available_rings);
		goto error;
	}

	if ((ret = amdgpu_cs_ctx_create(context->dev, &context->cs))) {
		report("amdgpu_cs_ctx_create", ret);
		context->cs = NULL;
		goto error;
	}
	if (drmSyncobjCreate(drm_fd, 0, &context->syncobj) != 0) {
		fprintf(stderr, "wld: amdgpu: drmSyncobjCreate failed\n");
		goto error;
	}

	if (!ib_slot_init(context, &context->sib, AMDGPU_HW_IP_DMA))
		goto error;

	context->solid_tile = SOLID_FILL_TILE_DEFAULT;
	{
		const char *tile_env = getenv("WLD_AMDGPU_SOLID_TILE");

		if (tile_env) {
			char *end;
			unsigned long v = strtoul(tile_env, &end, 0);

			if (end != tile_env && !*end &&
			    (v == 128 || v == 256 || v == 512))
				context->solid_tile = (uint32_t)v;
		}
	}
	context->solid_pitch = context->solid_tile * 4u;
	context->solid_bytes = (size_t)context->solid_pitch * context->solid_tile;

	compute_setup(context);

	return &context->base;

error:
	if (context->syncobj)
		drmSyncobjDestroy(drm_fd, context->syncobj);
	ib_slot_fini(&context->cib);
	ib_slot_fini(&context->sib);
	if (context->cs)
		amdgpu_cs_ctx_free(context->cs);
	if (context->dev)
		amdgpu_device_deinitialize(context->dev);
	free(context);
	return NULL;
}

/**** Context ****/

struct wld_renderer *
context_create_renderer(struct wld_context *base)
{
	struct amdgpu_ctx *context = amdgpu_ctx(base);
	struct amdgpu_renderer *renderer;

	if (!(renderer = calloc(1, sizeof *renderer)))
		return NULL;

	renderer_initialize(&renderer->base, &wld_renderer_impl);
	renderer->context = context;

	return &renderer->base;
}

struct buffer *
context_create_buffer(struct wld_context *base,
                      uint32_t width, uint32_t height,
                      uint32_t format, uint32_t flags)
{
	struct amdgpu_ctx *context = amdgpu_ctx(base);
	struct amdgpu_buffer *buffer;
	uint32_t pitch, domains;
	uint64_t bo_flags;
	bool shadow = false;

	if (!buffer_dimensions_valid(width, height, format))
		return NULL;

	/* Linear, with the 256-byte pitch alignment KMS wants; the copy
	 * packet's pitch field (19 bits of elements) needs pitch/4 - 1 to
	 * fit too. */
	pitch = (width * 4u + 255u) & ~255u;
	if (pitch / 4 > 0x80000)
		return NULL;

	if (!(buffer = calloc(1, sizeof *buffer)))
		return NULL;
	pixman_region32_init(&buffer->damage);

	/*
	 * Scanout buffers have to sit where KMS can display them without
	 * moving them: amdgpu_display_supported_domains() allows VRAM, and
	 * GTT only with AMDGPU_GEM_CREATE_CPU_GTT_USWC.  Everything else
	 * stays in cached GTT.  Those placements map write-combined on the
	 * CPU, so they render through a cached GTT shadow (has_shadow).
	 * Default: GTT + CPU_GTT_USWC with a shadow; WLD_AMDGPU_SCANOUT=vram
	 * selects VRAM + CPU_ACCESS_REQUIRED (shadow too), =gtt the old
	 * cached placement without a shadow.
	 */
	domains = AMDGPU_GEM_DOMAIN_GTT;
	bo_flags = 0;
	if (flags & WLD_DRM_FLAG_SCANOUT) {
		const char *mode = getenv("WLD_AMDGPU_SCANOUT");

		if (mode && strcmp(mode, "vram") == 0) {
			domains = AMDGPU_GEM_DOMAIN_VRAM;
			bo_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
			shadow = true;
		} else if (mode && strcmp(mode, "gtt") == 0) {
			/* Old cached placement, no shadow. */
		} else {
			domains = AMDGPU_GEM_DOMAIN_GTT;
			bo_flags = AMDGPU_GEM_CREATE_CPU_GTT_USWC;
			shadow = true;
		}
	}

	buffer_initialize(&buffer->base, &wld_buffer_impl,
	                  width, height, format, pitch);
	buffer->context = context;
	if (!alloc_bo(context, (size_t)pitch * height, 4096,
	              domains, bo_flags,
	              &buffer->bo, &buffer->va_handle, &buffer->va)) {
		pixman_region32_fini(&buffer->damage);
		free(buffer);
		return NULL;
	}
	buffer->size = (size_t)pitch * height;
	if (shadow) {
		if (!alloc_bo(context, buffer->size, 4096,
		              AMDGPU_GEM_DOMAIN_GTT, 0,
		              &buffer->shadow_bo, &buffer->shadow_va_handle,
		              &buffer->shadow_va)) {
			free_bo(buffer->bo, buffer->va_handle, buffer->size,
			        buffer->va);
			pixman_region32_fini(&buffer->damage);
			free(buffer);
			return NULL;
		}
		buffer->has_shadow = true;
		buffer->damage_whole = true;
	}
	buffer->exporter.export = &export;
	wld_buffer_add_exporter(&buffer->base.base, &buffer->exporter);

	return &buffer->base;
}

struct buffer *
context_import_buffer(struct wld_context *base,
                      uint32_t type, union wld_object object,
                      uint32_t width, uint32_t height,
                      uint32_t format, uint32_t pitch)
{
	struct amdgpu_ctx *context = amdgpu_ctx(base);
	struct amdgpu_bo_import_result result = { 0 };
	struct amdgpu_buffer *buffer;
	struct wld_dmabuf_attributes *attributes;
	size_t map_size;
	uint32_t fd, offset = 0;
	uint64_t va;
	int ret;

	if (!buffer_layout_valid(width, height, format, pitch))
		return NULL;

	switch (type) {
	case WLD_DRM_OBJECT_PRIME_FD:
		fd = (uint32_t)object.i;
		break;
	case WLD_DRM_OBJECT_DMABUF:
		attributes = object.ptr;
		if (!attributes)
			return NULL;
		/* The only modifier context_query_modifiers() advertises. */
		if (attributes->modifier != DRM_FORMAT_MOD_LINEAR)
			return NULL;
		if (attributes->pitch != pitch || attributes->offset % 4)
			return NULL;
		offset = attributes->offset;
		fd = (uint32_t)attributes->fd;
		break;
	default:
		return NULL;
	}

	ret = amdgpu_bo_import(context->dev,
	                       amdgpu_bo_handle_type_dma_buf_fd, fd, &result);
	if (ret) {
		report("amdgpu_bo_import", ret);
		return NULL;
	}

	/* Map the whole buffer into our GPU address space; the pixels start
	 * at va + offset. */
	map_size = ((size_t)offset + (size_t)pitch * height + 4095) &
	           ~(size_t)4095;
	if (map_size > result.alloc_size) {
		fprintf(stderr, "wld: amdgpu: imported buffer is smaller than "
		        "%ux%u at pitch %u\n", width, height, pitch);
		goto error_bo;
	}
	if (!(buffer = calloc(1, sizeof *buffer)))
		goto error_bo;
	pixman_region32_init(&buffer->damage);
	if (!va_alloc(context, map_size, 4096, &va, &buffer->va_handle))
		goto error_buffer;
	ret = amdgpu_bo_va_op(result.buf_handle, 0, map_size, va,
	                      AMDGPU_VM_PAGE_READABLE |
	                      AMDGPU_VM_PAGE_WRITEABLE,
	                      AMDGPU_VA_OP_MAP);
	if (ret) {
		report("amdgpu_bo_va_op", ret);
		goto error_va;
	}

	buffer_initialize(&buffer->base, &wld_buffer_impl,
	                  width, height, format, pitch);
	buffer->context = context;
	buffer->bo = result.buf_handle;
	buffer->va = va;
	buffer->size = map_size;
	buffer->offset = offset;
	buffer->imported = true;
	buffer->exporter.export = &export;
	wld_buffer_add_exporter(&buffer->base.base, &buffer->exporter);
	return &buffer->base;

error_va:
	amdgpu_va_range_free(buffer->va_handle);
error_buffer:
	free(buffer);
error_bo:
	amdgpu_bo_free(result.buf_handle);
	return NULL;
}

int
context_query_modifiers(struct wld_context *base, uint32_t format,
                        uint64_t *modifiers, int max)
{
	(void)base;
	if (format != WLD_FORMAT_ARGB8888 && format != WLD_FORMAT_XRGB8888)
		return 0;
	if (max < 1)
		return 0;
	modifiers[0] = DRM_FORMAT_MOD_LINEAR;
	return 1;
}

void
context_destroy(struct wld_context *base)
{
struct amdgpu_ctx *context = amdgpu_ctx(base);

	if (context->submitted)
		context_wait(context);
	if (getenv("WLD_AMDGPU_STATS")) {
		unsigned o, subs = 0;
		uint64_t wait = 0;

		for (o = 0; o < 4; ++o) {
			subs += context->stats.submits[o];
			wait += context->stats.wait_ns[o];
		}
		fprintf(stderr, "wld: amdgpu stats: submits=%u "
		        "wait_ms=%.1f drains=%u fills=%u copies=%u solid_tile=%u solid_evictions=%u "
		        "flush_full=%u flush_partial=%u copy_mb=%.1f "
		        "| sdma/compute_submits=%u/%u compute_dispatches=%u "
		        "blend_calls=%u gpu=%u cpu=%u blend_mpx=%.2f "
		        "scaled_calls=%u scaled_gpu=%u scaled_cpu=%u scaled_mpx=%.2f "
		        "blend_switches=%u scaled_switches=%u switch_wait_ms=%.1f "
		        "| internal/rend/export/map: "
		        "submits=%u/%u/%u/%u calls=%u/%u/%u/%u "
		        "wait_ms=%.1f/%.1f/%.1f/%.1f\n",
		        subs, wait / 1e6,
		        context->stats.drains, context->stats.fills,
		        context->stats.copies, context->solid_tile,
		        context->stats.solid_evictions,
		        context->stats.full_flushes,
		        context->stats.partial_flushes,
		        context->stats.copy_bytes / (1024.0 * 1024.0),
		        context->stats.sdma_submits,
		        context->stats.compute_submits,
		        context->stats.compute_dispatches,
		        context->stats.blend_calls,
		        context->stats.blend_gpu,
		        context->stats.blend_cpu,
		        context->stats.blend_pixels / 1e6,
		        context->stats.scaled_calls,
		        context->stats.scaled_gpu,
		        context->stats.scaled_cpu,
		        context->stats.scaled_pixels / 1e6,
		        context->stats.blend_switches,
		        context->stats.scaled_switches,
		        context->stats.switch_wait_ns / 1e6,
		        context->stats.submits[0], context->stats.submits[1],
		        context->stats.submits[2], context->stats.submits[3],
		        context->stats.calls[0], context->stats.calls[1],
		        context->stats.calls[2], context->stats.calls[3],
		        context->stats.wait_ns[0] / 1e6,
		        context->stats.wait_ns[1] / 1e6,
		        context->stats.wait_ns[2] / 1e6,
		        context->stats.wait_ns[3] / 1e6);
		fprintf(stderr, "wld: amdgpu stats fallback: "
		        "blend(disabled=%u broken=%u source=%u same=%u format=%u small=%u ib=%u batch=%u) "
		        "scaled(disabled=%u broken=%u source=%u same=%u format=%u small=%u ib=%u batch=%u transform=%u) "
		        "pixels=%.2f/%.2f scaled_pixels=%.2f/%.2f "
		        "fmt=%#x->%#x scaled_fmt=%#x->%#x\n",
		        context->stats.blend_fb[FALLBACK_COMPUTE_OFF].calls,
		        context->stats.blend_fb[FALLBACK_BROKEN].calls,
		        context->stats.blend_fb[FALLBACK_SOURCE].calls,
		        context->stats.blend_fb[FALLBACK_SAME].calls,
		        context->stats.blend_fb[FALLBACK_FORMAT].calls,
		        context->stats.blend_fb[FALLBACK_SMALL].calls,
		        context->stats.blend_fb[FALLBACK_IB].calls,
		        context->stats.blend_fb[FALLBACK_BATCH].calls,
		        context->stats.scaled_fb[FALLBACK_COMPUTE_OFF].calls,
		        context->stats.scaled_fb[FALLBACK_BROKEN].calls,
		        context->stats.scaled_fb[FALLBACK_SOURCE].calls,
		        context->stats.scaled_fb[FALLBACK_SAME].calls,
		        context->stats.scaled_fb[FALLBACK_FORMAT].calls,
		        context->stats.scaled_fb[FALLBACK_SMALL].calls,
		        context->stats.scaled_fb[FALLBACK_IB].calls,
		        context->stats.scaled_fb[FALLBACK_BATCH].calls,
		        context->stats.scaled_fb[FALLBACK_TRANSFORM].calls,
		        context->stats.blend_fb_total_pixels / 1e6,
		        context->stats.blend_fb_max_pixels / 1e6,
		        context->stats.scaled_fb_total_pixels / 1e6,
		        context->stats.scaled_fb_max_pixels / 1e6,
		        context->stats.blend_fb_src_format,
		        context->stats.blend_fb_dst_format,
		        context->stats.scaled_fb_src_format,
		        context->stats.scaled_fb_dst_format);
	}
	if (context->shader_bo) {
		free_bo(context->shader_bo, context->shader_va_handle,
		        SHADER_BO_SIZE, context->shader_va);
	}
	for (unsigned i = 0; i < SOLID_FILL_MAX; ++i) {
		struct solid_fill *solid = context->solids[i];

		if (!solid)
			continue;
		free_bo(solid->buf.bo, solid->va_handle,
		        context->solid_bytes, solid->va);
		free(solid);
	}
	ib_slot_fini(&context->cib);
	ib_slot_fini(&context->sib);
	if (context->syncobj)
		drmSyncobjDestroy(context->fd, context->syncobj);
	if (context->cs)
		amdgpu_cs_ctx_free(context->cs);
	if (context->dev)
		amdgpu_device_deinitialize(context->dev);
	free(context);
}

/**** SDMA packets ****/

static bool
bo_queued(struct amdgpu_ctx *context, struct amdgpu_buffer *buffer)
{
	unsigned i;

	for (i = 0; i < context->nbos; ++i)
		if (context->bos[i] == buffer)
			return true;
	return false;
}

static void
bo_use(struct amdgpu_ctx *context, struct amdgpu_buffer *buffer)
{
	/* ib_reserve() makes room before calling us. */
	if (!bo_queued(context, buffer))
		context->bos[context->nbos++] = buffer;
}

static bool
range_overlaps(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1)
{
	return a0 < b1 && b0 < a1;
}

/*
 * Does a transfer reading [src, src_end) and writing [dst, dst_end) depend
 * on a transfer still pending since the last drain?  ordering.md: transfers
 * may overlap, so RAW (new read of a pending write), WAW (new write over a
 * pending write) and WAR (new write over a pending read) all need a NOP.
 * An empty source range (fills) passes src == src_end == 0.
 */
static bool
transfer_hazard(struct amdgpu_ctx *context,
                uint64_t src, uint64_t src_end,
                uint64_t dst, uint64_t dst_end)
{
	unsigned i;

	if (context->npending >= sizeof(context->pending) /
	                          sizeof(context->pending[0]))
		return true;
	for (i = 0; i < context->npending; ++i) {
		uint64_t s = context->pending[i].start;
		uint64_t e = context->pending[i].end;

		if (context->pending[i].write) {
			if ((src < src_end && range_overlaps(src, src_end, s, e)) ||
			    range_overlaps(dst, dst_end, s, e))
				return true;
		} else if (range_overlaps(dst, dst_end, s, e)) {
			return true;
		}
	}
	return false;
}

static void
transfer_note(struct amdgpu_ctx *context,
              uint64_t src, uint64_t src_end,
              uint64_t dst, uint64_t dst_end)
{
	unsigned max = sizeof(context->pending) / sizeof(context->pending[0]);

	if (src < src_end && context->npending < max) {
		context->pending[context->npending].start = src;
		context->pending[context->npending].end = src_end;
		context->pending[context->npending].write = false;
		context->npending++;
	}
	if (dst < dst_end && context->npending < max) {
		context->pending[context->npending].start = dst;
		context->pending[context->npending].end = dst_end;
		context->pending[context->npending].write = true;
		context->npending++;
	}
}

/* Wait for a slot's previous submission before overwriting its IB memory.
 * The kernel reads user IBs in place, so the memory cannot be reused while
 * a submitted job may still fetch from it. */
static bool
fence_wait_slot(struct amdgpu_ctx *context, struct amdgpu_ib *slot)
{
	struct amdgpu_cs_fence fence = { 0 };
	uint32_t expired = 0;
	int ret;

	if (!slot->in_flight)
		return true;
	fence.context = context->cs;
	fence.ip_type = slot->ip_type;
	fence.ip_instance = 0;
	fence.ring = 0;
	fence.fence = slot->seq_no;
	ret = amdgpu_cs_query_fence_status(&fence, FENCE_TIMEOUT_NS, 0,
	                                   &expired);
	if (ret || !expired) {
		fprintf(stderr, "wld: amdgpu: %s IB fence timed out; filling, "
		        "copying and blending on the CPU from now on\n",
		        slot->ip_type == AMDGPU_HW_IP_COMPUTE ? "compute" :
		                                                 "SDMA");
		context->broken = true;
		return false;
	}
	slot->in_flight = false;
	return true;
}

/*
 * Start (or keep) the open batch for `engine`.  Switching engines submits
 * the batch that was open, so the two rings execute in program order through
 * the submission dependency chain instead of interleaving out of order.
 */
static bool
batch_begin(struct amdgpu_ctx *context, enum amdgpu_batch engine)
{
	struct amdgpu_ib *slot;

	if (context->broken)
		return false;
	if (context->batch_engine == engine && context->batch_ib)
		return true;
	if (context->batch_ib) {
		if (context->ib_cdw && !context_submit(context))
			return false;
		context->batch_engine = BATCH_NONE;
		context->batch_ib = NULL;
		context->ib = NULL;
	}
	slot = engine == BATCH_COMPUTE ? &context->cib : &context->sib;
	if (!slot->bo) {
		context->broken = true;
		return false;
	}
	if (!fence_wait_slot(context, slot))
		return false;
	context->batch_engine = engine;
	context->batch_ib = slot;
	context->ib = slot->map;
	context->ib_cdw = 0;
	context->nbos = 0;
	context->npending = 0;
	return true;
}

/*
 * Make room for n dwords and register the buffers the packet references.
 * A flush drops the whole queue, the buffer list included, and the packet
 * that follows would be submitted without its buffers: so the buffers are
 * registered only after any flush made here.  dst is always referenced,
 * src is optional (fills pass NULL); with two free slots kept in IB_BOS
 * both fit after the flush without asking again.
 */
static bool
ib_reserve(struct amdgpu_ctx *context, uint32_t n,
           struct amdgpu_buffer *dst, struct amdgpu_buffer *src)
{
	if (!batch_begin(context, BATCH_SDMA))
		return false;
	if (context->ib_cdw + n > IB_DWORDS || context->nbos + 2 > IB_BOS) {
		if (!context_flush(context))
			return false;
		if (!batch_begin(context, BATCH_SDMA))
			return false;
	}
	if (context->ib_cdw + n > IB_DWORDS)
		return false;
	bo_use(context, dst);
	if (src)
		bo_use(context, src);
	return true;
}

/* SDMA_PKT_CONSTANT_FILL: 5 dwords, count = bytes - 1 (multiple of 4),
 * split at the 22-bit count limit. */
static bool
emit_fill_packet(struct amdgpu_ctx *context, struct amdgpu_buffer *buffer,
                 uint64_t dst, uint32_t bytes, uint32_t color)
{
	uint32_t *p;

	if (!ib_reserve(context, 5, buffer, NULL))
		return false;
	context->stats.fills++;
	p = context->ib + context->ib_cdw;
	p[0] = SDMA_CONST_FILL_DW;
	p[1] = (uint32_t)dst;
	p[2] = (uint32_t)(dst >> 32);
	p[3] = color;
	p[4] = bytes - 1;
	context->ib_cdw += 5;
	return true;
}

/*
 * Start one fill rectangle: the hazard is checked once for the whole
 * rectangle (bounding range [start, end)), not per row packet, so a partial
 * fill no longer adds one pending entry per row and drains the engine every
 * 64 rows.  Reserves the first packet plus room for a possible drain NOP.
 */
static bool
fill_rect_begin(struct amdgpu_ctx *context, struct amdgpu_buffer *buffer,
                uint64_t start, uint64_t end)
{
	if (!ib_reserve(context, 6, buffer, NULL))
		return false;
	if (transfer_hazard(context, 0, 0, start, end)) {
		/* One-DWORD NOP drains the pending transfers. */
		context->ib[context->ib_cdw++] = SDMA_OP_NOP;
		context->npending = 0;
		context->stats.drains++;
	}
	return true;
}

static bool
emit_fill(struct amdgpu_ctx *context, struct amdgpu_buffer *buffer,
          uint64_t dst, uint32_t bytes, uint32_t color)
{
	while (bytes) {
		uint32_t n = bytes > FILL_MAX ? FILL_MAX : bytes;

		if (!emit_fill_packet(context, buffer, dst, n, color))
			return false;
		dst += n;
		bytes -= n;
	}
	return true;
}

static struct solid_fill *
solid_fill_get(struct amdgpu_ctx *context, uint32_t color)
{
	struct solid_fill *solid = NULL;
	unsigned i, slot = SOLID_FILL_MAX;
	bool reuse = false;

	for (i = 0; i < SOLID_FILL_MAX; ++i) {
		solid = context->solids[i];
		if (solid && solid->color == color) {
			solid->stamp = ++context->solid_clock;
			return solid;
		}
	}
	for (i = 0; i < SOLID_FILL_MAX; ++i) {
		if (!context->solids[i]) {
			slot = i;
			break;
		}
	}
	if (slot == SOLID_FILL_MAX) {
		/* Cache full: pick the least recently used colour.  The tile
		 * may still be read by copies queued in the open IB or by an
		 * earlier submission, so drain and wait before refilling it;
		 * never reuse a tile while a copy still reads it. */
		slot = 0;
		for (i = 1; i < SOLID_FILL_MAX; ++i) {
			if (context->solids[i]->stamp <
			    context->solids[slot]->stamp)
				slot = i;
		}
		if (!context_flush(context))
			return NULL;
		solid = context->solids[slot];
		reuse = true;
		context->stats.solid_evictions++;
	} else {
		solid = calloc(1, sizeof(*solid));
		if (!solid)
			return NULL;
		if (!alloc_bo(context, context->solid_bytes, 4096,
		              AMDGPU_GEM_DOMAIN_GTT, 0,
		              &solid->buf.bo, &solid->va_handle, &solid->va)) {
			free(solid);
			return NULL;
		}
		solid->buf.va = solid->va;
		solid->buf.has_shadow = false;
		solid->buf.imported = false;
	}
	if (!emit_fill(context, &solid->buf, solid->va,
	               context->solid_bytes, color)) {
		if (!reuse) {
			free_bo(solid->buf.bo, solid->va_handle,
			        context->solid_bytes, solid->va);
			free(solid);
		}
		return NULL;
	}
	solid->color = color;
	solid->stamp = ++context->solid_clock;
	/* The first copy must not read the source before the fill retires. */
	transfer_note(context, 0, 0, solid->va,
	              solid->va + context->solid_bytes);
	if (!reuse)
		context->solids[slot] = solid;
	return solid;
}

/*
 * SDMA_PKT_COPY_LINEAR_SUBWIN: 13 dwords, elementsize 2 (4-byte elements).
 * src and dst are the addresses of the first copied pixel: the x/y offset
 * fields stay zero, as PAL and ROCr do, so only width/height need splitting.
 * The pitch fields are in elements minus one and the slice pitch is the
 * buffer's full depth pitch minus one (PAL writes it even for one layer).
 */
static bool
emit_rect(struct amdgpu_ctx *context,
          struct amdgpu_buffer *src_buffer,
          uint64_t src, uint32_t src_pitch, uint32_t src_height,
          struct amdgpu_buffer *dst_buffer,
          uint64_t dst, uint32_t dst_pitch, uint32_t dst_height,
          uint32_t width, uint32_t height)
{
	uint32_t sp = src_pitch / 4, dp = dst_pitch / 4;
	uint32_t bx, by, *p;

	if (!width || !height)
		return true;
	if (sp - 1 > 0x7ffff || dp - 1 > 0x7ffff)
		return false;
	if ((uint64_t)sp * src_height - 1 > 0x0fffffff ||
	    (uint64_t)dp * dst_height - 1 > 0x0fffffff)
		return false;

	for (by = 0; by < height; by += RECT_MAX) {
		uint32_t h = height - by > RECT_MAX ? RECT_MAX : height - by;

		for (bx = 0; bx < width; bx += RECT_MAX) {
			uint32_t w = width - bx > RECT_MAX
			             ? RECT_MAX : width - bx;
			uint64_t s = src + (uint64_t)by * src_pitch +
			             (uint64_t)bx * 4;
			uint64_t d = dst + (uint64_t)by * dst_pitch +
			             (uint64_t)bx * 4;
			uint64_t s_end = s + (uint64_t)(h - 1) * src_pitch +
			                 (uint64_t)w * 4;
			uint64_t d_end = d + (uint64_t)(h - 1) * dst_pitch +
			                 (uint64_t)w * 4;

			/* One extra dword in case a drain NOP is needed. */
			if (!ib_reserve(context, 14, dst_buffer,
			                src_buffer))
				return false;
			if (transfer_hazard(context, s, s_end, d, d_end)) {
				/* One-DWORD NOP drains the pending transfers. */
				context->ib[context->ib_cdw++] = SDMA_OP_NOP;
				context->npending = 0;
				context->stats.drains++;
			}
			context->stats.copies++;
			p = context->ib + context->ib_cdw;
			p[0] = SDMA_COPY_SUBWIN;
			p[1] = (uint32_t)s;
			p[2] = (uint32_t)(s >> 32);
			p[3] = 0; /* src_x | src_y << 16: in the base */
			p[4] = ((sp - 1) & 0x7ffff) << 13; /* src_z = 0 */
			p[5] = sp * src_height - 1;
			p[6] = (uint32_t)d;
			p[7] = (uint32_t)(d >> 32);
			p[8] = 0;
			p[9] = ((dp - 1) & 0x7ffff) << 13; /* dst_z = 0 */
			p[10] = dp * dst_height - 1;
			p[11] = (w - 1) | ((h - 1) << 16);
			p[12] = 0; /* depth 1, endian swaps 0 */
			context->ib_cdw += 13;
			transfer_note(context, s, s_end, d, d_end);
		}
	}
	return true;
}

/**** Submission ****/

/* WLD_AMDGPU_DUMP_IB=1: print the packet sequence of the first submits. */
static void
dump_ib(struct amdgpu_ctx *context)
{
	uint32_t i = 0, run = 0;
	char last = 0;

	while (i < context->ib_cdw) {
		uint32_t h = context->ib[i];
		char kind;
		uint32_t size;

		if (h == SDMA_CONST_FILL_DW) {
			kind = 'F';
			size = 5;
		} else if (h == SDMA_COPY_SUBWIN) {
			kind = 'C';
			size = 13;
		} else if (h == SDMA_OP_NOP) {
			kind = 'N';
			size = 1;
		} else {
			kind = '?';
			size = 1;
		}
		if (kind == last) {
			run++;
		} else {
			if (run)
				fprintf(stderr, "%c%u ", last, run);
			last = kind;
			run = 1;
		}
		i += size;
	}
	if (run)
		fprintf(stderr, "%c%u", last, run);
	fprintf(stderr, "\n");
}

static bool
context_submit(struct amdgpu_ctx *context)
{
	/* A scanout buffer with a shadow puts two BOs in the list. */
	amdgpu_bo_handle handles[IB_BOS * 2 + 2];
	struct drm_amdgpu_bo_list_entry entries[IB_BOS * 2 + 2];
	struct drm_amdgpu_cs_chunk_ib ib_chunk = { 0 };
	struct drm_amdgpu_cs_chunk_sem out_sem = { 0 };
	struct drm_amdgpu_cs_chunk_dep dep = { 0 };
	struct amdgpu_cs_fence dep_fence = { 0 };
	struct drm_amdgpu_cs_chunk chunks[3];
	struct amdgpu_ib *slot = context->batch_ib;
	bool compute = context->batch_engine == BATCH_COMPUTE;
	uint32_t bo_list = 0;
	uint64_t seq_no = 0;
	unsigned i, nhandles = 1, nchunks = 0;
	int ret;

	if (!slot || !context->ib_cdw)
		return true;

	/* An IB must end on an 8 DW boundary (sdma_v4_0_ring_emit_ib); the
	 * compute ring takes compute NOPs, SDMA the one-DWORD NOP. */
	while (context->ib_cdw & 7)
		context->ib[context->ib_cdw++] =
		    compute ? GFX_COMPUTE_NOP : SDMA_OP_NOP;

	if (!compute) {
		const char *d = getenv("WLD_AMDGPU_DUMP_IB");

		if (d) {
			unsigned first = (unsigned)strtoul(d, NULL, 10);
			unsigned n = 0, o;

			for (o = 0; o < 4; ++o)
				n += context->stats.submits[o];
			if (n >= first && n < first + 4) {
				fprintf(stderr, "wld: amdgpu ib#%u (%u dw): ",
				        n, context->ib_cdw);
				dump_ib(context);
			}
		}
	}

	handles[0] = slot->bo;
	if (compute)
		handles[nhandles++] = context->shader_bo;
	for (i = 0; i < context->nbos; ++i) {
		handles[nhandles++] = context->bos[i]->bo;
		if (context->bos[i]->has_shadow)
			handles[nhandles++] = context->bos[i]->shadow_bo;
	}

	/* dma-bufs imported from another process may still carry the
	 * exporter's implicit fences; the engine must not read them before
	 * those signal. Explicit sync (syncobjs) is handled by the caller
	 * deferring until the acquire fence is readable. */
	for (i = 0; i < context->nbos; ++i) {
		bool busy = false;

		if (!context->bos[i]->imported)
			continue;
		ret = amdgpu_bo_wait_for_idle(context->bos[i]->bo,
		                              FENCE_TIMEOUT_NS, &busy);
		if (ret || busy) {
			fprintf(stderr, "wld: amdgpu: imported buffer did "
			        "not become idle\n");
			goto error;
		}
	}

	/* Raw BO list: the SYNCOBJ_OUT chunk needs the raw submit path. */
	for (i = 0; i < nhandles; ++i) {
		uint32_t gem = 0;

		ret = amdgpu_bo_export(handles[i], amdgpu_bo_handle_type_kms,
		                       &gem);
		if (ret) {
			report("amdgpu_bo_export", ret);
			goto error;
		}
		entries[i].bo_handle = gem;
		entries[i].bo_priority = 0;
	}
	ret = amdgpu_bo_list_create_raw(context->dev, nhandles, entries,
	                                &bo_list);
	if (ret) {
		report("amdgpu_bo_list_create_raw", ret);
		goto error;
	}

	ib_chunk.va_start = slot->va;
	ib_chunk.ib_bytes = context->ib_cdw * 4;
	ib_chunk.ip_type = compute ? AMDGPU_HW_IP_COMPUTE : AMDGPU_HW_IP_DMA;
	ib_chunk.ip_instance = 0;
	ib_chunk.ring = 0;
	chunks[nchunks].chunk_id = AMDGPU_CHUNK_ID_IB;
	chunks[nchunks].length_dw = sizeof(ib_chunk) / 4;
	chunks[nchunks].chunk_data = (uint64_t)(uintptr_t)&ib_chunk;
	nchunks++;
	out_sem.handle = context->syncobj;
	chunks[nchunks].chunk_id = AMDGPU_CHUNK_ID_SYNCOBJ_OUT;
	chunks[nchunks].length_dw = sizeof(out_sem) / 4;
	chunks[nchunks].chunk_data = (uint64_t)(uintptr_t)&out_sem;
	nchunks++;
	if (context->last_fence.valid) {
		dep_fence.context = context->cs;
		dep_fence.ip_type = context->last_fence.ip_type;
		dep_fence.ip_instance = 0;
		dep_fence.ring = 0;
		dep_fence.fence = context->last_fence.seq_no;
		amdgpu_cs_chunk_fence_to_dep(&dep_fence, &dep);
		chunks[nchunks].chunk_id = AMDGPU_CHUNK_ID_DEPENDENCIES;
		chunks[nchunks].length_dw = sizeof(dep) / 4;
		chunks[nchunks].chunk_data = (uint64_t)(uintptr_t)&dep;
		nchunks++;
	}

	ret = amdgpu_cs_submit_raw2(context->dev, context->cs, bo_list, nchunks,
	                            chunks, &seq_no);
	amdgpu_bo_list_destroy_raw(context->dev, bo_list);
	if (ret) {
		report("amdgpu_cs_submit_raw2", ret);
		goto error;
	}

	context->stats.submits[context->flush_origin & 3]++;
	if (compute)
		context->stats.compute_submits++;
	else
		context->stats.sdma_submits++;
	context->last_fence.valid = true;
	context->last_fence.ip_type = ib_chunk.ip_type;
	context->last_fence.seq_no = seq_no;
	slot->in_flight = true;
	slot->ip_type = ib_chunk.ip_type;
	slot->seq_no = seq_no;
	context->submitted = true;
	context->batch_engine = BATCH_NONE;
	context->batch_ib = NULL;
	context->ib = NULL;
	context->ib_cdw = 0;
	context->nbos = 0;
	context->npending = 0;
	return true;

error:
	context->ib_cdw = 0;
	context->nbos = 0;
	context->npending = 0;
	context->batch_engine = BATCH_NONE;
	context->batch_ib = NULL;
	context->ib = NULL;
	context->broken = true;
	return false;
}

/* Wait for the last submission, if any. */
static bool
context_wait(struct amdgpu_ctx *context)
{
	uint64_t t0;
	int ret;

	if (!context->submitted)
		return true;
	t0 = monotonic_ns();
	/* drmSyncobjWait takes an absolute CLOCK_MONOTONIC deadline. */
	ret = drmSyncobjWait(context->fd, &context->syncobj, 1,
	                     (int64_t)(t0 + FENCE_TIMEOUT_NS), 0, NULL);
	context->stats.wait_ns[context->flush_origin & 3] +=
	    monotonic_ns() - t0;
	context->submitted = false;
	if (ret) {
		fprintf(stderr, "wld: amdgpu: GPU fence timed out; falling "
		        "back to the CPU from now on\n");
		context->broken = true;
		return false;
	}
	/* The chain of dependencies makes the latest fence cover every
	 * earlier submission on both rings. */
	context->last_fence.valid = false;
	context->sib.in_flight = false;
	context->cib.in_flight = false;
	return true;
}

/* Submit whatever is queued and wait until it is done (CPU access paths). */
static bool
context_flush(struct amdgpu_ctx *context)
{
	context->stats.calls[context->flush_origin & 3]++;
	if (context->broken) {
		context->ib_cdw = 0;
		context->nbos = 0;
		context->npending = 0;
		context->batch_engine = BATCH_NONE;
		context->batch_ib = NULL;
		context->ib = NULL;
		context->submitted = false;
		return false;
	}
	if (context->ib_cdw && !context_submit(context))
		return false;
	return context_wait(context);
}

/**** CPU fallbacks ****/

static void
cpu_fill(struct amdgpu_buffer *buffer, uint32_t color,
         int32_t x, int32_t y, uint32_t width, uint32_t height)
{
	uint32_t row;

	if (!wld_map(&buffer->base.base))
		return;
	for (row = 0; row < height; ++row) {
		uint32_t *p = (uint32_t *)((uint8_t *)buffer->base.base.map +
		                           (size_t)(y + row) * buffer->base.base.pitch +
		                           (size_t)x * 4);
		uint32_t col;

		for (col = 0; col < width; ++col)
			p[col] = color;
	}
	wld_unmap(&buffer->base.base);
}

/*
 * Row-wise copy on the mapped buffers. Rows go bottom-up when the
 * destination starts below the source, and memmove() covers the horizontal
 * overlap of a row; the on-engine copy is not a memmove (sdma/ordering.md).
 */
static void
cpu_copy(struct amdgpu_buffer *src, struct amdgpu_buffer *dst,
         int32_t src_x, int32_t src_y, int32_t dst_x, int32_t dst_y,
         uint32_t width, uint32_t height)
{
	bool same = src == dst;
	uint32_t pitch_s, pitch_d, row;

	if (!wld_map(&src->base.base))
		return;
	if (!same && !wld_map(&dst->base.base)) {
		wld_unmap(&src->base.base);
		return;
	}
	pitch_s = src->base.base.pitch;
	pitch_d = dst->base.base.pitch;
	if (same && dst_y > src_y) {
		for (row = height; row-- > 0;)
			memmove((uint8_t *)dst->base.base.map +
			        (size_t)(dst_y + row) * pitch_d + (size_t)dst_x * 4,
			        (uint8_t *)src->base.base.map +
			        (size_t)(src_y + row) * pitch_s + (size_t)src_x * 4,
			        (size_t)width * 4);
	} else {
		for (row = 0; row < height; ++row)
			memmove((uint8_t *)dst->base.base.map +
			        (size_t)(dst_y + row) * pitch_d + (size_t)dst_x * 4,
			        (uint8_t *)src->base.base.map +
			        (size_t)(src_y + row) * pitch_s + (size_t)src_x * 4,
			        (size_t)width * 4);
	}
	if (!same)
		wld_unmap(&dst->base.base);
	wld_unmap(&src->base.base);
}

/**** GFX9 compute blend ****/

static bool
compute_emit_sh_reg(struct amdgpu_ctx *context, uint32_t reg,
                    const uint32_t *values, unsigned count)
{
	uint32_t *p;

	if (context->ib_cdw + 2 + count > IB_DWORDS)
		return false;
	p = context->ib + context->ib_cdw;
	p[0] = PKT3_COMPUTE(PKT3_SET_SH_REG, count);
	p[1] = reg;
	memcpy(&p[2], values, count * sizeof(uint32_t));
	context->ib_cdw += 2 + count;
	return true;
}

static bool
compute_emit_sh_reg1(struct amdgpu_ctx *context, uint32_t reg, uint32_t value)
{
	return compute_emit_sh_reg(context, reg, &value, 1);
}

/* Append one DISPATCH_DIRECT (plus its COMPUTE_* register setup) for a
 * rectangle of w*h pixels.  The caller has reserved space and registered the
 * destination/source buffers in the batch's BO list. */
static bool
compute_dispatch_rect(struct amdgpu_ctx *context,
                      uint64_t dst_ptr, uint64_t src_ptr,
                      uint32_t dst_pitch, uint32_t src_pitch,
                      uint32_t w, uint32_t h, uint32_t flags)
{
	const uint32_t zeros[3] = { 0, 0, 0 };
	const uint32_t se[2] = { 0xffffffffu, 0xffffffffu };
	const uint32_t pgm[2] = {
		(uint32_t)(context->shader_va >> 8),
		(uint32_t)(context->shader_va >> 40),
	};
	const uint32_t threads[3] = { COMPUTE_THREADS_X, 1, 1 };
	uint32_t user[COMPUTE_USER_SGPR_COUNT] = { 0 };
	uint32_t *p;

	if (context->ib_cdw + COMPUTE_DISPATCH_DWORDS > IB_DWORDS)
		return false;
	user[0] = (uint32_t)dst_ptr;
	user[1] = (uint32_t)(dst_ptr >> 32);
	user[2] = (uint32_t)src_ptr;
	user[3] = (uint32_t)(src_ptr >> 32);
	user[4] = dst_pitch;
	user[5] = src_pitch;
	user[6] = w;
	user[7] = flags;

	if (!compute_emit_sh_reg(context, REG_COMPUTE_START_X, zeros, 3) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_TMPRING_SIZE, 0) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_STATIC_THREAD_MGMT_SE0,
	                         se, 2) ||
	    !compute_emit_sh_reg(context,
	                         REG_COMPUTE_STATIC_THREAD_MGMT_SE0 + 3, se, 2) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_PGM_LO, pgm, 2) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_PGM_RSRC1,
	                          COMPUTE_PGM_RSRC1) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_PGM_RSRC2,
	                          COMPUTE_PGM_RSRC2) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_NUM_THREAD_X, threads, 3) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_RESOURCE_LIMITS, 0) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_USER_DATA_0, user,
	                         COMPUTE_USER_SGPR_COUNT))
		return false;
	p = context->ib + context->ib_cdw;
	p[0] = PKT3_COMPUTE(PKT3_DISPATCH_DIRECT, 3);
	p[1] = (w + COMPUTE_THREADS_X - 1) / COMPUTE_THREADS_X;
	p[2] = h;
	p[3] = 1;
	p[4] = 1; /* COMPUTE_DISPATCH_INITIATOR.COMPUTE_SHADER_EN */
	p[5] = PKT3_COMPUTE(PKT3_EVENT_WRITE, 0);
	p[6] = CS_PARTIAL_FLUSH_PACKET;
	context->ib_cdw += 7;
	context->stats.compute_dispatches++;
	return true;
}

/* Append one scaled-blend DISPATCH_DIRECT (shaders/blend_scaled.comp.s).
 * The caller has reserved COMPUTE_DISPATCH_DWORDS and registered the
 * source/destination buffers.  x0/y0/sx/sy are the pixman 16.16 transform
 * values (see scaled_transform() in wld-private.h); x0/y0 are for the first
 * pixel of this clip rectangle. */
static bool
compute_dispatch_scaled(struct amdgpu_ctx *context,
                        uint64_t dst_ptr, uint64_t src_ptr,
                        uint32_t dst_pitch, uint32_t src_pitch,
                        uint32_t w, uint32_t h,
                        uint32_t src_w, uint32_t src_h,
                        uint32_t flags, int32_t x0, int32_t y0,
                        int32_t sx, int32_t sy)
{
	const uint32_t zeros[3] = { 0, 0, 0 };
	const uint32_t se[2] = { 0xffffffffu, 0xffffffffu };
	const uint32_t pgm[2] = {
		(uint32_t)(context->scaled_shader_va >> 8),
		(uint32_t)(context->scaled_shader_va >> 40),
	};
	const uint32_t threads[3] = { COMPUTE_THREADS_X, 1, 1 };
	uint32_t user[COMPUTE_USER_SGPR_COUNT] = { 0 };
	uint32_t *p;

	if (context->ib_cdw + COMPUTE_DISPATCH_DWORDS > IB_DWORDS)
		return false;
	user[0] = (uint32_t)dst_ptr;
	user[1] = (uint32_t)(dst_ptr >> 32);
	user[2] = (uint32_t)src_ptr;
	user[3] = (uint32_t)(src_ptr >> 32);
	user[4] = dst_pitch;
	user[5] = src_pitch;
	user[6] = w;
	user[7] = src_w;
	user[8] = src_h;
	user[9] = flags;
	user[10] = (uint32_t)x0;
	user[11] = (uint32_t)y0;
	user[12] = (uint32_t)sx;
	user[13] = (uint32_t)sy;

	if (!compute_emit_sh_reg(context, REG_COMPUTE_START_X, zeros, 3) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_TMPRING_SIZE, 0) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_STATIC_THREAD_MGMT_SE0,
	                         se, 2) ||
	    !compute_emit_sh_reg(context,
	                         REG_COMPUTE_STATIC_THREAD_MGMT_SE0 + 3, se, 2) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_PGM_LO, pgm, 2) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_PGM_RSRC1,
	                          COMPUTE_SCALED_PGM_RSRC1) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_PGM_RSRC2,
	                          COMPUTE_PGM_RSRC2) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_NUM_THREAD_X, threads, 3) ||
	    !compute_emit_sh_reg1(context, REG_COMPUTE_RESOURCE_LIMITS, 0) ||
	    !compute_emit_sh_reg(context, REG_COMPUTE_USER_DATA_0, user,
	                         COMPUTE_USER_SGPR_COUNT))
		return false;
	p = context->ib + context->ib_cdw;
	p[0] = PKT3_COMPUTE(PKT3_DISPATCH_DIRECT, 3);
	p[1] = (w + COMPUTE_THREADS_X - 1) / COMPUTE_THREADS_X;
	p[2] = h;
	p[3] = 1;
	p[4] = 1; /* COMPUTE_DISPATCH_INITIATOR.COMPUTE_SHADER_EN */
	p[5] = PKT3_COMPUTE(PKT3_EVENT_WRITE, 0);
	p[6] = CS_PARTIAL_FLUSH_PACKET;
	context->ib_cdw += 7;
	context->stats.compute_dispatches++;
	return true;
}

static bool
blend_format_supported(uint32_t format)
{
	return format == WLD_FORMAT_ARGB8888 || format == WLD_FORMAT_XRGB8888;
}

/* Build the destination-space clip of wld_blend_region(): translated region
 * intersected with the target bounds, the source bounds (pixman leaves
 * pixels whose source is outside the image untouched) and the renderer
 * clip.  Returns false when empty. */
static bool
blend_clip(struct wld_renderer *base, struct amdgpu_buffer *dst,
           struct amdgpu_buffer *src, int32_t dst_x, int32_t dst_y,
           pixman_region32_t *region, pixman_region32_t *clip)
{
	pixman_region32_init(clip);
	pixman_region32_copy(clip, region);
	pixman_region32_translate(clip, dst_x, dst_y);
	pixman_region32_intersect_rect(clip, clip, 0, 0,
	                               dst->base.base.width,
	                               dst->base.base.height);
	pixman_region32_intersect_rect(clip, clip, dst_x, dst_y,
	                               src->base.base.width,
	                               src->base.base.height);
	if (base->clip_enabled) {
		pixman_region32_t confinement;

		pixman_region32_init_with_extents(&confinement, &base->clip);
		pixman_region32_intersect(clip, clip, &confinement);
		pixman_region32_fini(&confinement);
	}
	if (!pixman_region32_not_empty(clip)) {
		pixman_region32_fini(clip);
		return false;
	}
	return true;
}

static uint64_t
region_pixels(const pixman_region32_t *region)
{
	int nrects, i;
	pixman_box32_t *rects = pixman_region32_rectangles(region, &nrects);
	uint64_t pixels = 0;

	for (i = 0; i < nrects; ++i)
		pixels += (uint64_t)(rects[i].x2 - rects[i].x1) *
		          (uint64_t)(rects[i].y2 - rects[i].y1);
	return pixels;
}

static void
renderer_blend_region(struct wld_renderer *base, struct buffer *src_base,
                      int32_t dst_x, int32_t dst_y,
                      pixman_region32_t *region)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);
	struct amdgpu_ctx *context = renderer->context;
	struct amdgpu_buffer *dst = renderer->target, *src;
	pixman_region32_t clip;
	pixman_box32_t *rects;
	int nrects;
	uint64_t dst_base_va, src_base_va, pixels = 0;
	uint32_t dst_pitch, src_pitch, flags, need;
	bool src_xrgb, dst_xrgb;
	enum amdgpu_fallback_reason reason = FALLBACK_SOURCE;
	int i;

	if (!dst || !region || !pixman_region32_not_empty(region))
		return;
	context->stats.blend_calls++;
	if (src_base->base.impl != &wld_buffer_impl) {
		reason = FALLBACK_SOURCE;
		goto cpu;
	}
	src = amdgpu_buffer(&src_base->base);
	if (!context->compute_enabled) {
		reason = FALLBACK_COMPUTE_OFF;
		goto cpu;
	}
	if (context->broken) {
		reason = FALLBACK_BROKEN;
		goto cpu;
	}
	if (src == dst) {
		reason = FALLBACK_SAME;
		goto cpu;
	}
	if (!blend_format_supported(dst->base.base.format) ||
	    !blend_format_supported(src->base.base.format)) {
		reason = FALLBACK_FORMAT;
		goto cpu;
	}
	if (!blend_clip(base, dst, src, dst_x, dst_y, region, &clip))
		return;
	rects = pixman_region32_rectangles(&clip, &nrects);
	for (i = 0; i < nrects; ++i)
		pixels += (uint64_t)(rects[i].x2 - rects[i].x1) *
		          (uint64_t)(rects[i].y2 - rects[i].y1);
	if (pixels < context->compute_min_pixels || nrects == 0) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_SMALL;
		goto cpu;
	}
	need = (uint32_t)nrects * COMPUTE_DISPATCH_DWORDS;
	if (!batch_begin(context, BATCH_COMPUTE)) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_BATCH;
		goto cpu;
	}
	if (context->ib_cdw + need > IB_DWORDS || context->nbos + 2 > IB_BOS) {
		/* Flush before queuing any pixel of this call so a failure can
		 * still fall back to the CPU without blending twice. */
		if (!context_flush(context) ||
		    !batch_begin(context, BATCH_COMPUTE)) {
			pixman_region32_fini(&clip);
			reason = FALLBACK_BATCH;
			goto cpu;
		}
	}
	if (context->ib_cdw + need > IB_DWORDS || context->nbos + 2 > IB_BOS) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_IB;
		goto cpu;
	}
	bo_use(context, dst);
	bo_use(context, src);

	dst_pitch = dst->base.base.pitch;
	src_pitch = src->base.base.pitch;
	dst_base_va = buffer_va(dst);
	src_base_va = buffer_va(src);
	src_xrgb = src->base.base.format == WLD_FORMAT_XRGB8888;
	dst_xrgb = dst->base.base.format == WLD_FORMAT_XRGB8888;
	flags = (src_xrgb ? COMPUTE_BLEND_FLAG_SRC_XRGB : 0) |
	        (dst_xrgb ? COMPUTE_BLEND_FLAG_DST_XRGB : 0);
	for (i = 0; i < nrects; ++i) {
		int32_t x = rects[i].x1, y = rects[i].y1;
		uint32_t w = (uint32_t)(rects[i].x2 - rects[i].x1);
		uint32_t h = (uint32_t)(rects[i].y2 - rects[i].y1);
		int32_t px = x - dst_x, py = y - dst_y;
		uint64_t dptr, sptr;

		if (px < 0 || py < 0 ||
		    (uint32_t)px + w > src->base.base.width ||
		    (uint32_t)py + h > src->base.base.height)
			continue;
		dptr = dst_base_va + (uint64_t)y * dst_pitch + (uint64_t)x * 4;
		sptr = src_base_va + (uint64_t)py * src_pitch +
		       (uint64_t)px * 4;
		if (!compute_dispatch_rect(context, dptr, sptr, dst_pitch,
		                           src_pitch, w, h, flags)) {
			/* Reserved space should make this impossible; if it
			 * happens, do not blend the same pixels again on the
			 * CPU. */
			fprintf(stderr, "wld: amdgpu: compute dispatch "
			        "overflow\n");
			context->broken = true;
			pixman_region32_fini(&clip);
			return;
		}
		shadow_damage_rect(dst, x, y, w, h);
		context->stats.blend_pixels += (uint64_t)w * h;
	}
	context->stats.blend_gpu++;
	pixman_region32_fini(&clip);
	return;

cpu:
	context->stats.blend_cpu++;
	{
		bool pending = context->ib_cdw > 0 || context->submitted;
		uint64_t w0 = context->stats.wait_ns[3];
		uint64_t fb_pixels = region_pixels(region);

		context->stats.blend_fb[reason].calls++;
		context->stats.blend_fb[reason].pixels += fb_pixels;
		context->stats.blend_fb_total_pixels += fb_pixels;
		if (fb_pixels > context->stats.blend_fb_max_pixels)
			context->stats.blend_fb_max_pixels = fb_pixels;
		context->stats.blend_fb_src_format = src_base->base.format;
		if (dst)
			context->stats.blend_fb_dst_format = dst->base.base.format;

		/* If a submission failed, make sure whatever did reach the GPU is
		 * done before pixman touches the same shadow memory. */
		if (context->broken && context->submitted)
			context_wait(context);
		wld_blend_region_cpu(base, &src_base->base, dst_x, dst_y, region);
		if (pending) {
			context->stats.blend_switches++;
			context->stats.switch_wait_ns +=
			    context->stats.wait_ns[3] - w0;
		}
	}
}


/* wld_blend_scaled() on the compute ring: bilinear scaling with pixman's
 * transform and filter (shaders/blend_scaled.comp.s), over the target.
 * Any unsupported case (format, engine disabled/broken, src==dst, transform
 * out of fixed-point range, too many clip rectangles) takes the pixman CPU
 * fallback wld_blend_scaled_cpu(). */
static void
renderer_blend_scaled(struct wld_renderer *base, struct buffer *src_base,
                      const struct wld_rect *dst_rect,
                      const struct wld_frect *src_rect)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);
	struct amdgpu_ctx *context = renderer->context;
	struct amdgpu_buffer *dst = renderer->target, *src;
	pixman_transform_t transform;
	pixman_region32_t clip;
	pixman_box32_t *rects;
	int nrects, i;
	uint64_t dst_va, src_va, pixels = 0;
	int64_t m00, m02, m11, m12;
	uint32_t dst_pitch, src_pitch, flags, need;
	bool src_xrgb, dst_xrgb, overflow = false;
	enum amdgpu_fallback_reason reason = FALLBACK_SOURCE;

	if (!dst || !dst_rect || !src_rect ||
	    !dst_rect->width || !dst_rect->height)
		return;
	context->stats.scaled_calls++;
	if (src_base->base.impl != &wld_buffer_impl) {
		reason = FALLBACK_SOURCE;
		goto cpu;
	}
	src = amdgpu_buffer(&src_base->base);
	if (!context->compute_enabled) {
		reason = FALLBACK_COMPUTE_OFF;
		goto cpu;
	}
	if (context->broken) {
		reason = FALLBACK_BROKEN;
		goto cpu;
	}
	if (src == dst) {
		reason = FALLBACK_SAME;
		goto cpu;
	}
	if (!blend_format_supported(dst->base.base.format) ||
	    !blend_format_supported(src->base.base.format)) {
		reason = FALLBACK_FORMAT;
		goto cpu;
	}
	if (!scaled_transform(&transform, dst_rect, src_rect)) {
		reason = FALLBACK_TRANSFORM;
		goto cpu;
	}
	m00 = transform.matrix[0][0];
	m02 = transform.matrix[0][2];
	m11 = transform.matrix[1][1];
	m12 = transform.matrix[1][2];

	pixman_region32_init_rect(&clip, dst_rect->x, dst_rect->y,
	                          dst_rect->width, dst_rect->height);
	pixman_region32_intersect_rect(&clip, &clip, 0, 0,
	                               dst->base.base.width,
	                               dst->base.base.height);
	if (base->clip_enabled) {
		pixman_region32_t confinement;

		pixman_region32_init_with_extents(&confinement, &base->clip);
		pixman_region32_intersect(&clip, &clip, &confinement);
		pixman_region32_fini(&confinement);
	}
	if (!pixman_region32_not_empty(&clip)) {
		pixman_region32_fini(&clip);
		return;
	}
	rects = pixman_region32_rectangles(&clip, &nrects);
	if (nrects <= 0) {
		pixman_region32_fini(&clip);
		return;
	}
	/* Check the 16.16 source coordinates fit the shader's 32-bit math. */
	for (i = 0; i < nrects && !overflow; ++i) {
		int64_t lx = (int64_t)rects[i].x1 - dst_rect->x;
		int64_t ly = (int64_t)rects[i].y1 - dst_rect->y;
		int64_t w = (int64_t)rects[i].x2 - rects[i].x1;
		int64_t h = (int64_t)rects[i].y2 - rects[i].y1;
		int64_t x0 = m00 * lx + m02 + ((m00 * 0x8000 + 0x8000) >> 16);
		int64_t y0 = m11 * ly + m12 + ((m11 * 0x8000 + 0x8000) >> 16);
		int64_t xlast = x0 + (w - 1) * m00;
		int64_t ylast = y0 + (h - 1) * m11;

		if (x0 < INT32_MIN || x0 > INT32_MAX ||
		    xlast < INT32_MIN || xlast > INT32_MAX ||
		    y0 < INT32_MIN || y0 > INT32_MAX ||
		    ylast < INT32_MIN || ylast > INT32_MAX)
			overflow = true;
		pixels += (uint64_t)w * (uint64_t)h;
	}
	if (overflow) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_TRANSFORM;
		goto cpu;
	}
	if (pixels < context->compute_scaled_min_pixels) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_SMALL;
		goto cpu;
	}
	if ((uint64_t)nrects * COMPUTE_DISPATCH_DWORDS > IB_DWORDS) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_IB;
		goto cpu;
	}
	need = (uint32_t)nrects * COMPUTE_DISPATCH_DWORDS;
	if (!batch_begin(context, BATCH_COMPUTE)) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_BATCH;
		goto cpu;
	}
	if (context->ib_cdw + need > IB_DWORDS || context->nbos + 2 > IB_BOS) {
		if (!context_flush(context) ||
		    !batch_begin(context, BATCH_COMPUTE)) {
			pixman_region32_fini(&clip);
			reason = FALLBACK_BATCH;
			goto cpu;
		}
	}
	if (context->ib_cdw + need > IB_DWORDS || context->nbos + 2 > IB_BOS) {
		pixman_region32_fini(&clip);
		reason = FALLBACK_IB;
		goto cpu;
	}
	bo_use(context, dst);
	bo_use(context, src);
	dst_pitch = dst->base.base.pitch;
	src_pitch = src->base.base.pitch;
	dst_va = buffer_va(dst);
	src_va = buffer_va(src);
	src_xrgb = src->base.base.format == WLD_FORMAT_XRGB8888;
	dst_xrgb = dst->base.base.format == WLD_FORMAT_XRGB8888;
	flags = (src_xrgb ? COMPUTE_BLEND_FLAG_SRC_XRGB : 0) |
	        (dst_xrgb ? COMPUTE_BLEND_FLAG_DST_XRGB : 0);
	for (i = 0; i < nrects; ++i) {
		int64_t lx = (int64_t)rects[i].x1 - dst_rect->x;
		int64_t ly = (int64_t)rects[i].y1 - dst_rect->y;
		int64_t x0 = m00 * lx + m02 + ((m00 * 0x8000 + 0x8000) >> 16);
		int64_t y0 = m11 * ly + m12 + ((m11 * 0x8000 + 0x8000) >> 16);
		uint32_t w = (uint32_t)(rects[i].x2 - rects[i].x1);
		uint32_t h = (uint32_t)(rects[i].y2 - rects[i].y1);
		uint64_t dptr = dst_va + (uint64_t)rects[i].y1 * dst_pitch +
		                (uint64_t)rects[i].x1 * 4;

		if (!compute_dispatch_scaled(context, dptr, src_va,
		                             dst_pitch, src_pitch, w, h,
		                             src->base.base.width,
		                             src->base.base.height, flags,
		                             (int32_t)x0, (int32_t)y0,
		                             (int32_t)m00, (int32_t)m11)) {
			fprintf(stderr, "wld: amdgpu: scaled dispatch "
			        "overflow\n");
			context->broken = true;
			pixman_region32_fini(&clip);
			return;
		}
		shadow_damage_rect(dst, rects[i].x1, rects[i].y1, w, h);
		context->stats.scaled_pixels += (uint64_t)w * h;
	}
	context->stats.scaled_gpu++;
	pixman_region32_fini(&clip);
	return;

cpu:
	context->stats.scaled_cpu++;
	{
		bool pending = context->ib_cdw > 0 || context->submitted;
		uint64_t w0 = context->stats.wait_ns[3];
		uint64_t fb_pixels = (uint64_t)dst_rect->width * dst_rect->height;

		context->stats.scaled_fb[reason].calls++;
		context->stats.scaled_fb[reason].pixels += fb_pixels;
		context->stats.scaled_fb_total_pixels += fb_pixels;
		if (fb_pixels > context->stats.scaled_fb_max_pixels)
			context->stats.scaled_fb_max_pixels = fb_pixels;
		context->stats.scaled_fb_src_format = src_base->base.format;
		if (dst)
			context->stats.scaled_fb_dst_format = dst->base.base.format;

		if (context->broken && context->submitted)
			context_wait(context);
		wld_blend_scaled_cpu(base, &src_base->base, dst_rect, src_rect);
		if (pending) {
			context->stats.scaled_switches++;
			context->stats.switch_wait_ns +=
			    context->stats.wait_ns[3] - w0;
		}
	}
}

/**** Renderer ****/

uint32_t
renderer_capabilities(struct wld_renderer *renderer, struct buffer *buffer)
{
	if (buffer->base.impl == &wld_buffer_impl)
		return WLD_CAPABILITY_READ | WLD_CAPABILITY_WRITE;
	return 0;
}

bool
renderer_set_target(struct wld_renderer *base, struct buffer *buffer)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);

	if (buffer && buffer->base.impl != &wld_buffer_impl)
		return false;

	renderer->target = buffer ? amdgpu_buffer(&buffer->base) : NULL;
	return true;
}

void
renderer_fill_rectangle(struct wld_renderer *base, uint32_t color,
                        int32_t x, int32_t y, uint32_t width, uint32_t height)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);
	struct amdgpu_ctx *context = renderer->context;
	struct amdgpu_buffer *dst = renderer->target;
	uint32_t pitch = dst->base.base.pitch;
	uint32_t row;
	bool ok = true;

	shadow_damage_rect(dst, x, y, width, height);
	if (!width || !height)
		return;
	if (context->broken) {
		cpu_fill(dst, color, x, y, width, height);
		return;
	}
	{
		uint64_t base = buffer_va(dst) + (uint64_t)y * pitch +
		                (uint64_t)x * 4;
		bool rows = x == 0 && width * 4 == pitch;
		uint64_t end = rows ? base + (uint64_t)height * pitch
		                    : base + (uint64_t)(height - 1) * pitch +
		                      (uint64_t)width * 4;
		uint32_t by, bx;
		struct solid_fill *solid = NULL;

		if (rows) {
			ok = fill_rect_begin(context, dst, base, end);
			if (ok) {
				/* Whole rows: one contiguous fill. */
				ok = emit_fill(context, dst, base,
				               pitch * height, color);
				transfer_note(context, 0, 0, base, end);
			}
		} else if (height >= 3 &&
		           (solid = solid_fill_get(context, color))) {
			/* Copy tile x tile blocks from the solid tile.  The source has
			 * a valid pitch (tile >= block width) and enough rows. */
			for (by = 0; by < height && ok; by += context->solid_tile) {
				uint32_t bh = height - by > context->solid_tile ?
				              context->solid_tile : height - by;

				for (bx = 0; bx < width && ok; bx += context->solid_tile) {
					uint32_t bw = width - bx > context->solid_tile ?
					              context->solid_tile : width - bx;

					ok = emit_rect(context, &solid->buf,
					               solid->va, context->solid_pitch,
					               context->solid_tile, dst,
					               base + (uint64_t)by * pitch +
					               (uint64_t)bx * 4,
					               pitch, dst->base.base.height,
					               bw, bh);
				}
			}
		} else {
			ok = fill_rect_begin(context, dst, base, end);
			if (ok) {
				for (row = 0; row < height && ok; ++row)
					ok = emit_fill_packet(context, dst,
					    base + (uint64_t)row * pitch,
					    width * 4, color);
				transfer_note(context, 0, 0, base, end);
			}
		}
	}
	if (!ok)
		cpu_fill(dst, color, x, y, width, height);
}

void
renderer_copy_rectangle(struct wld_renderer *base, struct buffer *src_base,
                        int32_t dst_x, int32_t dst_y,
                        int32_t src_x, int32_t src_y,
                        uint32_t width, uint32_t height)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);
	struct amdgpu_ctx *context = renderer->context;
	struct amdgpu_buffer *dst = renderer->target, *src;
	uint32_t src_pitch, dst_pitch;
	bool ok;

	if (src_base->base.impl != &wld_buffer_impl)
		return;
	src = amdgpu_buffer(&src_base->base);
	shadow_damage_rect(dst, dst_x, dst_y, width, height);

	if (src == dst) {
		if (src_x == dst_x && src_y == dst_y)
			return;
		/* Overlapping source and destination (a scroll): the engine
		 * copy is not a memmove. */
		if (src_x < dst_x + (int32_t)width &&
		    dst_x < src_x + (int32_t)width &&
		    src_y < dst_y + (int32_t)height &&
		    dst_y < src_y + (int32_t)height) {
			if (!context->broken)
				context_flush(context);
			cpu_copy(src, dst, src_x, src_y, dst_x, dst_y,
			         width, height);
			return;
		}
	}

	src_pitch = src->base.base.pitch;
	dst_pitch = dst->base.base.pitch;
	ok = !context->broken &&
	     emit_rect(context, src,
	               buffer_va(src) +
	               (uint64_t)src_y * src_pitch + (uint64_t)src_x * 4,
	               src_pitch, src->base.base.height,
	               dst,
	               buffer_va(dst) +
	               (uint64_t)dst_y * dst_pitch + (uint64_t)dst_x * 4,
	               dst_pitch, dst->base.base.height,
	               width, height);
	if (!ok)
		cpu_copy(src, dst, src_x, src_y, dst_x, dst_y, width, height);
}

void
renderer_draw_text(struct wld_renderer *base,
                   struct font *font, uint32_t color,
                   int32_t x, int32_t y, const char *text,
                   uint32_t length, struct wld_extents *extents)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);

	default_draw_text(base, &renderer->context->base, font, color, x, y,
	                  text, length, extents);
}

void
renderer_flush(struct wld_renderer *base)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);

	/*
	 * Queue only: the packets stay in the IB so the fills, copies and the
	 * shadow->scanout copy queued by buffer_flush() go out together in one
	 * submission, made by export_fence() (asynchronous, with a sync_file)
	 * or by the next CPU access (buffer_map flushes and waits).
	 */
	renderer->context->stats.calls[1]++;
}

/*
 * Negative fd: support probe. Our composition reads pixels on the CPU, so
 * the only fence this renderer can honour is one that has already
 * signalled; callers that get false defer on the descriptor in their event
 * loop and retry, which is how swc synchronizes with client fences.
 */
bool
renderer_wait_fence(struct wld_renderer *base, int fence_fd)
{
	struct pollfd pfd = { .fd = fence_fd, .events = POLLIN };
	int ret;

	(void)base;
	if (fence_fd < 0)
		return true;
	do {
		ret = poll(&pfd, 1, 0);
	} while (ret < 0 && errno == EINTR);
	return ret > 0 && (pfd.revents & POLLIN) &&
	       !(pfd.revents & (POLLERR | POLLNVAL));
}

int
renderer_export_fence(struct wld_renderer *base)
{
	struct amdgpu_renderer *renderer = amdgpu_renderer(base);
	struct amdgpu_ctx *context = renderer->context;
	int fd = -1, ret;

	context->stats.calls[2]++;
	if (context->broken)
		return -1;
	if (!context->ib_cdw) {
		if (!context->submitted)
			return -1;
		/* Already finished? A deadline of now is a non-blocking check. */
		if (drmSyncobjWait(context->fd, &context->syncobj, 1,
		                   (int64_t)monotonic_ns(), 0, NULL) == 0) {
			context->submitted = false;
			return -1;
		}
	}

	context->flush_origin = 2;
	if (context->ib_cdw && !context_submit(context)) {
		context->flush_origin = 0;
		return -1;
	}
	ret = drmSyncobjExportSyncFile(context->fd, context->syncobj, &fd);
	if (ret) {
		/* No sync_file: wait here so the frame still presents. */
		report("drmSyncobjExportSyncFile", ret);
		context_wait(context);
		context->flush_origin = 0;
		return -1;
	}
	context->flush_origin = 0;
	return fd;
}

void
renderer_destroy(struct wld_renderer *base)
{
	free(amdgpu_renderer(base));
}

/**** Buffer ****/

bool
buffer_map(struct buffer *base)
{
	struct amdgpu_buffer *buffer = amdgpu_buffer(&base->base);
	amdgpu_bo_handle bo = buffer->has_shadow ? buffer->shadow_bo
	                                         : buffer->bo;
	int ret;

	/* Complete queued GPU work before the CPU looks at the pixels. */
	if (!buffer->context->broken) {
		buffer->context->flush_origin = 3;
		context_flush(buffer->context);
		buffer->context->flush_origin = 0;
	}

	/* An imported dma-buf can still be written by its exporter. */
	if (buffer->imported) {
		bool busy = false;

		ret = amdgpu_bo_wait_for_idle(buffer->bo, FENCE_TIMEOUT_NS,
		                              &busy);
		if (ret || busy) {
			fprintf(stderr, "wld: amdgpu: imported buffer is not "
			        "idle for CPU access\n");
			return false;
		}
	}

	/* Keep the mapping once made: libdrm mmaps and munmaps on every
	 * map/unmap, and a fresh mapping faults in every page again when the
	 * next frame writes it (the shadow and the proxy are written each
	 * frame).  The mapping is dropped in buffer_destroy(). */
	if (!base->base.map) {
		ret = amdgpu_bo_cpu_map(bo, &base->base.map);
		if (ret) {
			base->base.map = NULL;
			report("amdgpu_bo_cpu_map", ret);
			return false;
		}
	}
	return true;
}

bool
buffer_unmap(struct buffer *base)
{
	/* The mapping stays until buffer_destroy(); see buffer_map(). */
	(void)base;
	return true;
}

/* CPU renderer fallbacks report what they wrote (interface/buffer.h). */
void
buffer_damage(struct buffer *base, pixman_region32_t *region)
{
	struct amdgpu_buffer *buffer = amdgpu_buffer(&base->base);

	if (!buffer->has_shadow)
		return;
	if (!region) {
		buffer->damage_whole = true;
		return;
	}
	pixman_region32_union(&buffer->damage, &buffer->damage, region);
	pixman_region32_intersect_rect(&buffer->damage, &buffer->damage, 0, 0,
	                               base->base.width, base->base.height);
}

/* Shadow -> scanout without the engine (broken or unencodable copy). */
static void
shadow_copy_cpu(struct amdgpu_buffer *buffer)
{
	uint32_t pitch = buffer->base.base.pitch;
	uint32_t height = buffer->base.base.height;
	uint8_t *src, *dst;
	int ret;

	ret = amdgpu_bo_cpu_map(buffer->shadow_bo, (void **)&src);
	if (ret) {
		report("amdgpu_bo_cpu_map(shadow)", ret);
		return;
	}
	ret = amdgpu_bo_cpu_map(buffer->bo, (void **)&dst);
	if (ret) {
		report("amdgpu_bo_cpu_map(scanout)", ret);
		amdgpu_bo_cpu_unmap(buffer->shadow_bo);
		return;
	}
	if (buffer->damage_whole) {
		memcpy(dst, src, (size_t)pitch * height);
	} else {
		pixman_box32_t *boxes;
		int n, i;

		boxes = pixman_region32_rectangles(&buffer->damage, &n);
		for (i = 0; i < n; ++i) {
			int32_t x1 = boxes[i].x1, y;
			size_t bytes = (size_t)(boxes[i].x2 - x1) * 4;

			for (y = boxes[i].y1; y < boxes[i].y2; ++y)
				memcpy(dst + (size_t)y * pitch + (size_t)x1 * 4,
				       src + (size_t)y * pitch + (size_t)x1 * 4,
				       bytes);
		}
	}
	amdgpu_bo_cpu_unmap(buffer->bo);
	amdgpu_bo_cpu_unmap(buffer->shadow_bo);
}

/*
 * End of wld_flush() for the renderer's target: everything the frame drew is
 * in the shadow, so copy the damage to the scanout BO now.  The copy packets
 * go through emit_rect(), so a one-DWORD NOP drains the fills and copies
 * queued before them (ordering.md) and the BOs are registered with the
 * submission.  They are submitted by the next context_flush() (export_fence,
 * wld_flush of the renderer, or buffer_map).
 */
void
buffer_flush(struct buffer *base)
{
	struct amdgpu_buffer *buffer = amdgpu_buffer(&base->base);
	struct amdgpu_ctx *context = buffer->context;
	uint32_t pitch = buffer->base.base.pitch;
	uint32_t height = buffer->base.base.height;
	uint32_t width = buffer->base.base.width;
	bool ok = true;

	if (!buffer->has_shadow)
		return;
	if (buffer->damage_whole) {
		context->stats.full_flushes++;
		context->stats.copy_bytes += (uint64_t)width * height * 4;
		ok = !context->broken &&
		     emit_rect(context, buffer, buffer->shadow_va, pitch, height,
		               buffer, buffer->va + buffer->offset, pitch, height,
		               width, height);
	} else if (pixman_region32_not_empty(&buffer->damage)) {
		pixman_box32_t *boxes;
		int n, i;

		context->stats.partial_flushes++;
		boxes = pixman_region32_rectangles(&buffer->damage, &n);
		for (i = 0; i < n && ok; ++i) {
			int32_t x1 = boxes[i].x1, y1 = boxes[i].y1;
			uint32_t w = boxes[i].x2 - x1, h = boxes[i].y2 - y1;
			uint64_t off = (uint64_t)y1 * pitch + (uint64_t)x1 * 4;

			context->stats.copy_bytes += (uint64_t)w * h * 4;
			ok = !context->broken &&
			     emit_rect(context, buffer,
			               buffer->shadow_va + off, pitch, height,
			               buffer,
			               buffer->va + buffer->offset + off,
			               pitch, height, w, h);
		}
	}
	if (!ok) {
		/* Broken engine: the scanout BO must still get the pixels, or
		 * the screen keeps showing stale content. */
		shadow_copy_cpu(buffer);
	}
	pixman_region32_clear(&buffer->damage);
	buffer->damage_whole = false;
}

void
buffer_destroy(struct buffer *base)
{
	struct amdgpu_buffer *buffer = amdgpu_buffer(&base->base);

	/* Queued packets may still reference this buffer: let the batch
	 * finish before the BO and its VA mapping go away. */
	if (!buffer->context->broken && bo_queued(buffer->context, buffer))
		context_flush(buffer->context);

	if (base->base.map)
		amdgpu_bo_cpu_unmap(buffer->has_shadow ? buffer->shadow_bo
		                                       : buffer->bo);
	if (buffer->has_shadow)
		free_bo(buffer->shadow_bo, buffer->shadow_va_handle,
		        buffer->size, buffer->shadow_va);
	pixman_region32_fini(&buffer->damage);
	free_bo(buffer->bo, buffer->va_handle, buffer->size, buffer->va);
	free(buffer);
}
