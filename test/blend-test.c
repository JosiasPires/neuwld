/* wld: blend-test.c
 *
 * Phase 2 of the GFX9 compute path: premultiplied ARGB OVER for one rectangle
 * executed by the GFX9 compute shader in shaders/blend_region.comp.s, compared
 * pixel by pixel (all bytes of the buffers, including padding and guard) with
 * pixman's PIXMAN_OP_OVER, using the same call shape as wld_blend_region():
 * square ARGB/XRGB formats, offsets, padded pitches, odd sizes, clip regions
 * (one and two rectangles, partially off-screen), alpha 0/0x80/0xff, and
 * arbitrary bytes to exercise the saturation path.
 *
 * Only libdrm_amdgpu and pixman are used (pixman is the reference, and is
 * what the CPU backend uses); no Mesa, LLVM, GL or Vulkan at runtime.  The
 * shader binary is generated at development time by shaders/assemble.sh.
 * Target: GFX9 Renoir/gfx90c (family RV, external rev 0x91, GC 9.0) with a
 * compute ring; other GPUs exit 77 (skip).
 *
 * Register/packet provenance: see shaders/README.md and test/compute-test.c
 * (kernel gc_9_0_offset.h/gc_9_0_sh_mask.h/gfx_v9_0.c, IGT amd_dispatch*,
 * Mesa radv_shader.c/radv_cmd_buffer.c, LLVM AMDGPUUsage, Vega 7nm ISA).
 * Shader ABI: s0:1 dst ptr, s2:3 src ptr, s4 dst_pitch, s5 src_pitch,
 * s6 width, s7 flags (bit0 src XRGB, bit1 dst XRGB), s16/s17 wgid X/Y;
 * PGM_RSRC1 0x000c0084 (VGPRS=4 -> 20 VGPRs, SGPRS=2 -> 24 SGPRs,
 * FLOAT_MODE=0xC0), PGM_RSRC2 0x1a0 (USER_SGPR=16, TGID_X_EN, TGID_Y_EN).
 *
 * Build (Chimera: apk add libdrm-devel pixman-devel):
 *   cc -O2 -Wall -Wextra -o blend-test test/blend-test.c \
 *      $(pkg-config --cflags --libs libdrm_amdgpu pixman-1)
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <amdgpu.h>
#include <amdgpu_drm.h>
#include <pixman.h>

#include "../shaders/blend_region.bin.h"

#define IB_MAX_DW 256
#define FENCE_TIMEOUT_NS 2000000000ull
#define GUARD_BYTES 256
#define MAX_CLIP 4

/* PM4 helpers; see compute-test.c for the provenance of each constant */
#define PKT3(op, count) \
	((3u << 30) | ((uint32_t)(count) << 16) | ((uint32_t)(op) << 8))
#define PKT3_COMPUTE(op, count) (PKT3(op, count) | (1u << 1))
#define PKT3_SET_SH_REG 0x76
#define PKT3_DISPATCH_DIRECT 0x15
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

#define THREADS_X 64
#define USER_SGPR_COUNT 16
#define PGM_RSRC1_BLEND 0x000c0084u
#define PGM_RSRC2_BLEND ((USER_SGPR_COUNT << 1) | (1u << 7) | (1u << 8))

#define FLAG_SRC_XRGB 1u
#define FLAG_DST_XRGB 2u

struct bo {
	amdgpu_bo_handle handle;
	amdgpu_va_handle va_handle;
	uint64_t va;
	size_t size;
	size_t alloc_size;
	void *map;
};

struct gpu {
	amdgpu_device_handle dev;
	amdgpu_context_handle ctx;
	struct bo shader;
	struct bo ib;
};

static size_t
round_page(size_t n)
{
	return (n + 4095) & ~(size_t)4095;
}

static int
bo_alloc(amdgpu_device_handle dev, struct bo *bo, size_t size, uint32_t heap,
         uint64_t flags)
{
	struct amdgpu_bo_alloc_request req = {
		.alloc_size = round_page(size),
		.phys_alignment = 4096,
		.preferred_heap = heap,
		.flags = flags,
	};
	uint64_t va;
	int r;

	memset(bo, 0, sizeof(*bo));
	bo->size = size;
	bo->alloc_size = req.alloc_size;
	r = amdgpu_bo_alloc(dev, &req, &bo->handle);
	if (r)
		return r;
	r = amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general,
	                          bo->alloc_size, 4096, 0, &va,
	                          &bo->va_handle, 0);
	if (r)
		return r;
	bo->va = va;
	r = amdgpu_bo_va_op(bo->handle, 0, bo->alloc_size, va, 0,
	                    AMDGPU_VA_OP_MAP);
	if (r)
		return r;
	r = amdgpu_bo_cpu_map(bo->handle, &bo->map);
	if (r)
		return r;
	return 0;
}

static void
bo_free(struct bo *bo)
{
	if (bo->map)
		amdgpu_bo_cpu_unmap(bo->handle);
	if (bo->handle) {
		if (bo->va_handle) {
			amdgpu_bo_va_op(bo->handle, 0, bo->alloc_size, bo->va,
			                0, AMDGPU_VA_OP_UNMAP);
			amdgpu_va_range_free(bo->va_handle);
		}
		amdgpu_bo_free(bo->handle);
	}
	memset(bo, 0, sizeof(*bo));
}

struct irect {
	int x, y, w, h;
};

struct case_cfg {
	const char *name;
	int sw, sh, src_pitch_px; /* source image and pitch in pixels */
	int dw, dh, dst_pitch_px; /* destination image and pitch in pixels */
	int dx, dy;               /* destination top-left of the draw rect */
	int sx, sy;               /* source top-left of the draw rect */
	int rw, rh;               /* draw rect size */
	int src_xrgb, dst_xrgb;
	int pattern;              /* 0 premultiplied, 1 all bytes random */
	int nclip;
	struct irect clip[MAX_CLIP];
};

static uint64_t rng_state = 0x243f6a8885a308d3ull;

static uint32_t
rnd(void)
{
	rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
	return (uint32_t)(rng_state >> 32);
}

/* Premultiplied source: alpha cycles 0, 0x80, 0xff and random; RGB <= alpha.
 * For XRGB the high byte is arbitrary (pixman ignores it for x8 sources, and
 * the x8 -> x8 SSE2 fast path copies the raw word). */
static uint32_t
gen_src(const struct case_cfg *c, int x, int y)
{
	uint32_t hi = rnd(), r, g, b;

	if (c->src_xrgb) {
		r = rnd() & 0xff;
		g = rnd() & 0xff;
		b = rnd() & 0xff;
		switch ((x + y * 3) & 3) {
		case 0: hi = 0x00000000; break;
		case 1: hi = 0x12000000; break;
		case 2: hi = 0xff000000; break;
		default: hi &= 0xff000000u; break;
		}
		return hi | (r << 16) | (g << 8) | b;
	}
	if (c->pattern == 1)
		return rnd();
	{
		uint32_t a;

		switch ((x + y * 3) & 3) {
		case 0: a = 0x00; break;
		case 1: a = 0x80; break;
		case 2: a = 0xff; break;
		default: a = rnd() & 0xff; break;
		}
		if (a == 0)
			return 0;
		r = rnd() % (a + 1);
		g = rnd() % (a + 1);
		b = rnd() % (a + 1);
		return (a << 24) | (r << 16) | (g << 8) | b;
	}
}

struct ib {
	uint32_t dw[IB_MAX_DW];
	unsigned cdw;
};

static void
emit(struct ib *ib, uint32_t v)
{
	if (ib->cdw < IB_MAX_DW)
		ib->dw[ib->cdw++] = v;
}

static void
emit_sh_reg(struct ib *ib, uint32_t reg, const uint32_t *values,
            unsigned count)
{
	emit(ib, PKT3_COMPUTE(PKT3_SET_SH_REG, count));
	emit(ib, reg);
	for (unsigned i = 0; i < count; ++i)
		emit(ib, values[i]);
}

static void
emit_sh_reg1(struct ib *ib, uint32_t reg, uint32_t value)
{
	emit_sh_reg(ib, reg, &value, 1);
}

/* One dispatch: block of (w, h) pixels starting at dst_ptr / src_ptr. */
static int
gpu_dispatch_rect(struct gpu *g, struct bo *dst, struct bo *src,
                  uint64_t dst_ptr, uint64_t src_ptr,
                  uint32_t dst_pitch, uint32_t src_pitch,
                  uint32_t w, uint32_t h, uint32_t flags)
{
	struct ib ib = { 0 };
	const uint32_t zeros[3] = { 0, 0, 0 };
	const uint32_t se[2] = { 0xffffffffu, 0xffffffffu };
	const uint32_t pgm[2] = {
		(uint32_t)(g->shader.va >> 8),
		(uint32_t)(g->shader.va >> 40),
	};
	const uint32_t threads[3] = { THREADS_X, 1, 1 };
	amdgpu_bo_list_handle bo_list = NULL;
	amdgpu_bo_handle resources[4];
	struct amdgpu_cs_request request = { 0 };
	struct amdgpu_cs_ib_info ib_info = { 0 };
	struct amdgpu_cs_fence fence = { 0 };
	uint32_t user[USER_SGPR_COUNT] = { 0 };
	uint32_t expired = 0;
	int r;

	if (w == 0 || h == 0)
		return 0;
	emit_sh_reg(&ib, REG_COMPUTE_START_X, zeros, 3);
	emit_sh_reg1(&ib, REG_COMPUTE_TMPRING_SIZE, 0);
	emit_sh_reg(&ib, REG_COMPUTE_STATIC_THREAD_MGMT_SE0, se, 2);
	emit_sh_reg(&ib, REG_COMPUTE_STATIC_THREAD_MGMT_SE0 + 3, se, 2);
	emit_sh_reg(&ib, REG_COMPUTE_PGM_LO, pgm, 2);
	emit_sh_reg1(&ib, REG_COMPUTE_PGM_RSRC1, PGM_RSRC1_BLEND);
	emit_sh_reg1(&ib, REG_COMPUTE_PGM_RSRC2, PGM_RSRC2_BLEND);
	emit_sh_reg(&ib, REG_COMPUTE_NUM_THREAD_X, threads, 3);
	emit_sh_reg1(&ib, REG_COMPUTE_RESOURCE_LIMITS, 0);

	user[0] = (uint32_t)dst_ptr;
	user[1] = (uint32_t)(dst_ptr >> 32);
	user[2] = (uint32_t)src_ptr;
	user[3] = (uint32_t)(src_ptr >> 32);
	user[4] = dst_pitch;
	user[5] = src_pitch;
	user[6] = w;
	user[7] = flags;
	emit_sh_reg(&ib, REG_COMPUTE_USER_DATA_0, user, USER_SGPR_COUNT);

	emit(&ib, PKT3_COMPUTE(PKT3_DISPATCH_DIRECT, 3));
	emit(&ib, (w + THREADS_X - 1) / THREADS_X);
	emit(&ib, h);
	emit(&ib, 1);
	emit(&ib, 1); /* COMPUTE_DISPATCH_INITIATOR.COMPUTE_SHADER_EN */
	while (ib.cdw & 7)
		emit(&ib, GFX_COMPUTE_NOP);
	memcpy(g->ib.map, ib.dw, ib.cdw * sizeof(uint32_t));

	resources[0] = g->shader.handle;
	resources[1] = src->handle;
	resources[2] = dst->handle;
	resources[3] = g->ib.handle;
	r = amdgpu_bo_list_create(g->dev, 4, resources, NULL, &bo_list);
	if (r)
		return r;
	ib_info.ib_mc_address = g->ib.va;
	ib_info.size = ib.cdw;
	request.ip_type = AMDGPU_HW_IP_COMPUTE;
	request.ring = 0;
	request.resources = bo_list;
	request.number_of_ibs = 1;
	request.ibs = &ib_info;
	r = amdgpu_cs_submit(g->ctx, 0, &request, 1);
	if (r) {
		amdgpu_bo_list_destroy(bo_list);
		return r;
	}
	fence.context = g->ctx;
	fence.ip_type = AMDGPU_HW_IP_COMPUTE;
	fence.ip_instance = 0;
	fence.ring = 0;
	fence.fence = request.seq_no;
	r = amdgpu_cs_query_fence_status(&fence, FENCE_TIMEOUT_NS, 0, &expired);
	amdgpu_bo_list_destroy(bo_list);
	if (r || !expired) {
		uint32_t hs = 0, hn = 0;

		amdgpu_cs_query_reset_state(g->ctx, &hs, &hn);
		printf("compute fence r=%d expired=%u reset=%u hangs=%u\n",
		       r, expired, hs, hn);
		return r ? r : -ETIMEDOUT;
	}
	return 0;
}

static int
run_case(struct gpu *g, const struct case_cfg *c, int verbose)
{
	const size_t src_pitch = (size_t)c->src_pitch_px * 4;
	const size_t dst_pitch = (size_t)c->dst_pitch_px * 4;
	const size_t src_total = src_pitch * (size_t)c->sh +
	                         GUARD_BYTES;
	const size_t dst_total = dst_pitch * (size_t)c->dh +
	                         GUARD_BYTES;
	struct bo src_bo = { 0 }, dst_bo = { 0 };
	uint8_t *src_host, *src_copy, *dst_ref, *dst_init;
	pixman_format_code_t sfmt = c->src_xrgb ? PIXMAN_x8r8g8b8 :
	                                              PIXMAN_a8r8g8b8;
	pixman_format_code_t dfmt = c->dst_xrgb ? PIXMAN_x8r8g8b8 :
	                                              PIXMAN_a8r8g8b8;
	pixman_image_t *si = NULL, *di = NULL;
	pixman_region32_t clip;
	uint32_t flags = (c->src_xrgb ? FLAG_SRC_XRGB : 0) |
	                 (c->dst_xrgb ? FLAG_DST_XRGB : 0);
	int status = 1;

	src_host = calloc(1, src_total);
	src_copy = calloc(1, src_total);
	dst_ref = calloc(1, dst_total);
	dst_init = calloc(1, dst_total);
	if (!src_host || !src_copy || !dst_ref || !dst_init) {
		printf("FAIL %s: out of memory\n", c->name);
		goto out;
	}
	/* source image + padding + guard */
	for (int y = 0; y < c->sh; ++y) {
		uint32_t *row = (uint32_t *)(src_host + (size_t)y * src_pitch);

		for (int x = 0; x < c->sw; ++x)
			row[x] = gen_src(c, x, y);
		for (int x = c->sw; x < c->src_pitch_px; ++x)
			row[x] = 0xa5a5a5a5u; /* pitch padding */
	}
	for (size_t i = src_pitch * (size_t)c->sh; i < src_total; ++i)
		src_host[i] = (uint8_t)(0x5a ^ (uint8_t)i);
	/* destination: pixels, pitch padding and guard random */
	for (size_t i = 0; i < dst_total; ++i)
		dst_init[i] = (uint8_t)rnd();
	memcpy(dst_ref, dst_init, dst_total);

	/* pixman reference, same shape as wld_blend_region() */
	pixman_region32_init(&clip);
	if (c->nclip == 0) {
		pixman_region32_init_rect(&clip, c->dx, c->dy, c->rw, c->rh);
	} else {
		for (int i = 0; i < c->nclip; ++i) {
			pixman_region32_t tmp;

			pixman_region32_init_rect(&tmp, c->clip[i].x,
			                          c->clip[i].y, c->clip[i].w,
			                          c->clip[i].h);
			pixman_region32_union(&clip, &clip, &tmp);
			pixman_region32_fini(&tmp);
		}
	}
	si = pixman_image_create_bits(sfmt, c->sw, c->sh, (uint32_t *)src_host,
	                              (int)src_pitch);
	di = pixman_image_create_bits(dfmt, c->dw, c->dh, (uint32_t *)dst_ref,
	                              (int)dst_pitch);
	if (!si || !di) {
		printf("FAIL %s: pixman image\n", c->name);
		pixman_region32_fini(&clip);
		goto out;
	}
	pixman_image_set_clip_region32(di, &clip);
	pixman_image_composite32(PIXMAN_OP_OVER, si, NULL, di,
	                         c->sx, c->sy, 0, 0, c->dx, c->dy,
	                         c->rw, c->rh);
	pixman_image_unref(si);
	pixman_image_unref(di);
	si = di = NULL;
	pixman_region32_fini(&clip);

	/* GPU copy */
	if (bo_alloc(g->dev, &src_bo, src_total, AMDGPU_GEM_DOMAIN_VRAM,
	             AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED) ||
	    bo_alloc(g->dev, &dst_bo, dst_total, AMDGPU_GEM_DOMAIN_VRAM,
	             AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED)) {
		printf("FAIL %s: BO alloc\n", c->name);
		goto out;
	}
	memset(src_bo.map, 0, src_bo.size);
	memcpy(src_bo.map, src_host, src_total);
	memset(dst_bo.map, 0, dst_bo.size);
	memcpy(dst_bo.map, dst_init, dst_total);
	memcpy(src_copy, src_host, src_total);

	/* Direct dispatch per clip rectangle (intersected with the draw rect
	 * and the destination bounds), the way wld_blend_region clips. */
	{
		pixman_region32_t region, draw;
		int nrects;
		pixman_box32_t *rects;

		pixman_region32_init(&region);
		if (c->nclip == 0) {
			pixman_region32_init_rect(&region, c->dx, c->dy,
			                          c->rw, c->rh);
		} else {
			for (int i = 0; i < c->nclip; ++i) {
				pixman_region32_t tmp;

				pixman_region32_init_rect(&tmp,
				                          c->clip[i].x,
				                          c->clip[i].y,
				                          c->clip[i].w,
				                          c->clip[i].h);
				pixman_region32_union(&region, &region,
				                      &tmp);
				pixman_region32_fini(&tmp);
			}
		}
		pixman_region32_init_rect(&draw, c->dx, c->dy, c->rw, c->rh);
		pixman_region32_intersect(&region, &region, &draw);
		pixman_region32_intersect_rect(&region, &region, 0, 0,
		                               c->dw, c->dh);
		rects = pixman_region32_rectangles(&region, &nrects);
		for (int i = 0; i < nrects; ++i) {
			int ex = rects[i].x1, ey = rects[i].y1;
			int ew = rects[i].x2 - rects[i].x1;
			int eh = rects[i].y2 - rects[i].y1;
			int px = c->sx + (ex - c->dx);
			int py = c->sy + (ey - c->dy);
			uint64_t dp = dst_bo.va + (uint64_t)ey * dst_pitch +
			              (uint64_t)ex * 4;
			uint64_t sp = src_bo.va + (uint64_t)py * src_pitch +
			              (uint64_t)px * 4;

			if (ew <= 0 || eh <= 0)
				continue;
			if (gpu_dispatch_rect(g, &dst_bo, &src_bo, dp, sp,
			                      (uint32_t)dst_pitch,
			                      (uint32_t)src_pitch,
			                      (uint32_t)ew, (uint32_t)eh,
			                      flags)) {
				printf("FAIL %s: dispatch rect %d,%d %dx%d\n",
				       c->name, ex, ey, ew, eh);
				pixman_region32_fini(&region);
				pixman_region32_fini(&draw);
				goto out;
			}
		}
		pixman_region32_fini(&region);
		pixman_region32_fini(&draw);
	}

	/* compare every byte of dst (pixels, padding, guard) and src */
	if (memcmp(src_copy, src_bo.map, src_total) != 0) {
		printf("FAIL %s: source buffer was modified\n", c->name);
		goto out;
	}
	{
		const uint8_t *got = dst_bo.map;
		size_t i;

		for (i = 0; i < dst_total; ++i) {
			if (got[i] != dst_ref[i]) {
				size_t px = i / 4;
				printf("FAIL %s: byte %zu (pixel %zu,%zu) "
				       "got %02x want %02x (word got %08x "
				       "want %08x)\n", c->name, i,
				       (px % (size_t)c->dst_pitch_px),
				       px / (size_t)c->dst_pitch_px,
				       got[i], dst_ref[i],
				       ((uint32_t *)got)[px],
				       ((uint32_t *)dst_ref)[px]);
				goto out;
			}
		}
	}
	if (verbose)
		printf("ok %s: %dx%d at (%d,%d) src (%d,%d) %s->%s, "
		       "pitch %d/%d px, clip rects %d\n", c->name,
		       c->rw, c->rh, c->dx, c->dy, c->sx, c->sy,
		       c->src_xrgb ? "XRGB" : "ARGB",
		       c->dst_xrgb ? "XRGB" : "ARGB",
		       c->src_pitch_px, c->dst_pitch_px, c->nclip);
	status = 0;
out:
	if (si)
		pixman_image_unref(si);
	if (di)
		pixman_image_unref(di);
	bo_free(&src_bo);
	bo_free(&dst_bo);
	free(src_host);
	free(src_copy);
	free(dst_ref);
	free(dst_init);
	return status;
}

static const struct case_cfg cases[] = {
	/* first: 1x1 (one active lane in a 64-thread wavefront) */
	{ "argb_argb_1x1", 4, 4, 5, 4, 4, 7, 1, 1, 2, 2, 1, 1,
	  0, 0, 0, 0, { { 0 } } },
	/* odd width < 64: partial workgroup; odd offsets and padded pitches */
	{ "argb_argb_63x17", 80, 28, 83, 96, 32, 101, 7, 4, 5, 6, 63, 17,
	  0, 0, 0, 0, { { 0 } } },
	{ "argb_xrgb_63x17", 80, 28, 83, 96, 32, 101, 7, 4, 5, 6, 63, 17,
	  0, 1, 0, 0, { { 0 } } },
	{ "xrgb_argb_63x17", 80, 28, 83, 96, 32, 101, 7, 4, 5, 6, 63, 17,
	  1, 0, 0, 0, { { 0 } } },
	{ "xrgb_xrgb_63x17", 80, 28, 83, 96, 32, 101, 7, 4, 5, 6, 63, 17,
	  1, 1, 0, 0, { { 0 } } },
	/* odd width crossing 64, 127 crossing two workgroups */
	{ "argb_argb_65x3", 70, 8, 71, 72, 8, 75, 3, 2, 4, 3, 65, 3,
	  0, 0, 0, 0, { { 0 } } },
	{ "argb_xrgb_127x2", 130, 6, 131, 132, 6, 133, 2, 1, 1, 2, 127, 2,
	  0, 1, 0, 0, { { 0 } } },
	/* rectangular clip inside the draw rect */
	{ "clip_rect_argb", 110, 50, 111, 120, 60, 127, 10, 5, 3, 4, 100, 40,
	  0, 0, 0, 1, { { 17, 8, 41, 19 } } },
	{ "clip_rect_xrgb", 110, 50, 111, 120, 60, 127, 10, 5, 3, 4, 100, 40,
	  1, 1, 0, 1, { { 17, 8, 41, 19 } } },
	/* two disjoint clip rectangles */
	{ "clip_two_argb", 110, 50, 113, 120, 60, 121, 5, 5, 2, 2, 100, 40,
	  0, 0, 0, 2, { { 10, 10, 20, 15 }, { 40, 25, 30, 10 } } },
	/* draw rect partially outside the destination (right and bottom) */
	{ "clip_offscreen_argb", 40, 25, 41, 40, 20, 43, 25, 12, 0, 0, 30, 15,
	  0, 0, 0, 0, { { 0 } } },
	/* extreme alphas with opaque part and all-bytes-random saturation */
	{ "alpha_extremes_argb", 70, 8, 79, 70, 8, 81, 0, 0, 0, 0, 64, 6,
	  0, 0, 0, 0, { { 0 } } },
	{ "alpha_extremes_xrgb", 70, 8, 79, 70, 8, 81, 0, 0, 0, 0, 64, 6,
	  0, 1, 0, 0, { { 0 } } },
	{ "random_all_argb", 100, 12, 103, 100, 12, 107, 2, 3, 1, 1, 97, 11,
	  0, 0, 1, 0, { { 0 } } },
	{ "random_all_xrgb", 100, 12, 103, 100, 12, 107, 2, 3, 1, 1, 97, 11,
	  0, 1, 1, 0, { { 0 } } },
};

int
main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : "/dev/dri/renderD128";
	const char *filter = argc > 2 ? argv[2] : NULL;
	struct gpu g = { 0 };
	struct amdgpu_gpu_info gi = { 0 };
	struct drm_amdgpu_info_hw_ip gfx = { 0 }, comp = { 0 };
	uint32_t major = 0, minor = 0;
	unsigned pass = 0, fail = 0;
	int fd, r;

	setvbuf(stdout, NULL, _IONBF, 0);
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s: %s\n", path, strerror(errno));
		return 77;
	}
	r = amdgpu_device_initialize(fd, &major, &minor, &g.dev);
	if (r) {
		printf("skip: amdgpu_device_initialize: %s\n", strerror(-r));
		close(fd);
		return 77;
	}
	amdgpu_query_gpu_info(g.dev, &gi);
	amdgpu_query_hw_ip_info(g.dev, AMDGPU_HW_IP_GFX, 0, &gfx);
	amdgpu_query_hw_ip_info(g.dev, AMDGPU_HW_IP_COMPUTE, 0, &comp);
	printf("amdgpu %u.%u family_id=%u chip_external_rev=%u(0x%x) "
	       "GFX %u.%u COMPUTE %u.%u rings=0x%x\n", major, minor,
	       gi.family_id, gi.chip_external_rev, gi.chip_external_rev,
	       gfx.hw_ip_version_major, gfx.hw_ip_version_minor,
	       comp.hw_ip_version_major, comp.hw_ip_version_minor,
	       comp.available_rings);
	if (gi.family_id != AMDGPU_FAMILY_RV ||
	    gi.chip_external_rev != 0x91 ||
	    comp.hw_ip_version_major != 9 || comp.hw_ip_version_minor != 0 ||
	    !(comp.available_rings & 1)) {
		printf("skip: not a GFX9 Renoir/gfx90c compute ring\n");
		amdgpu_device_deinitialize(g.dev);
		close(fd);
		return 77;
	}
	r = amdgpu_cs_ctx_create(g.dev, &g.ctx);
	if (r) {
		printf("FAIL: ctx_create: %s\n", strerror(-r));
		fail = 1;
		goto out;
	}
	r = bo_alloc(g.dev, &g.shader, 4096, AMDGPU_GEM_DOMAIN_VRAM,
	             AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
	if (r) {
		printf("FAIL: shader BO: %s\n", strerror(-r));
		fail = 1;
		goto out;
	}
	memset(g.shader.map, 0, g.shader.size);
	memcpy(g.shader.map, blend_region_cs_code,
	       sizeof(blend_region_cs_code));
	r = bo_alloc(g.dev, &g.ib, 4096, AMDGPU_GEM_DOMAIN_GTT, 0);
	if (r) {
		printf("FAIL: IB BO: %s\n", strerror(-r));
		fail = 1;
		goto out;
	}
	memset(g.ib.map, 0, g.ib.size);
	printf("shader %zu bytes (%zu dwords), %zu cases%s%s\n",
	       sizeof(blend_region_cs_code),
	       sizeof(blend_region_cs_code) / 4,
	       sizeof(cases) / sizeof(cases[0]),
	       filter ? ", filter " : "", filter ? filter : "");
	for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
		if (filter && !strstr(cases[i].name, filter))
			continue;
		if (run_case(&g, &cases[i], 1) == 0)
			++pass;
		else
			++fail;
	}
	if (pass + fail == 0) {
		printf("FAIL: no case matched filter\n");
		fail = 1;
	}
	printf("%u passed, %u failed\n", pass, fail);
out:
	bo_free(&g.shader);
	bo_free(&g.ib);
	if (g.ctx)
		amdgpu_cs_ctx_free(g.ctx);
	amdgpu_device_deinitialize(g.dev);
	close(fd);
	return fail ? 1 : 0;
}
