/* wld: sdma-test.c
 *
 * Phase 1 of the amdgpu 2D backend: a standalone probe that drives the SDMA
 * engine directly through libdrm_amdgpu, with packets written by hand, and
 * verifies every byte of the result on the CPU.  Nothing here uses Mesa,
 * OpenGL, Vulkan, GBM or LLVM: only libdrm_amdgpu and the kernel's amdgpu
 * driver.
 *
 * Build (Chimera: apk add libdrm-devel):
 *
 *   cc -O2 -Wall -Wextra -o sdma-test sdma-test.c \
 *       $(pkg-config --cflags --libs libdrm_amdgpu)
 *   ./sdma-test [/dev/dri/renderD128]
 *
 * It refuses to run on anything but SDMA 4.x, because every packet layout
 * below is copied from the SDMA 4 definitions.  Later generations moved
 * fields around (Mesa: the 19-bit row pitch at bit 13 is SDMA4.0 only;
 * thin., 2026).
 *
 * Sources for the packet layouts (their definitions, not guesses):
 *
 * - drivers/gpu/drm/amd/amdgpu/vega10_sdma_pkt_open.h (Linux):
 *     SDMA_OP_* / SDMA_SUBOP_*                     (lines 26-62)
 *     SDMA_PKT_COPY_LINEAR                         (lines 82-165)
 *     SDMA_PKT_COPY_LINEAR_SUBWIN                  (lines 516-672)
 *     SDMA_PKT_CONSTANT_FILL                       (lines 2327-2385)
 *     SDMA_PKT_NOP                                 (lines 2945-2972)
 *     SDMA_PKT_HEADER_OP / SUB_OP                  (lines 72-78)
 *
 * - drivers/gpu/drm/amd/amdgpu/sdma_v4_0.c (Linux):
 *     sdma_v4_0_emit_copy_buffer(): COPY_LINEAR is 7 dwords, count is
 *         byte_count - 1, dword 2 is the endian-swap parameter (0).
 *     sdma_v4_0_emit_fill_buffer(): CONST_FILL is 5 dwords, dst lo/hi, data,
 *         count = byte_count - 1.
 *     sdma_v4_0_ring_emit_ib(): an IB "must end on a 8 DW boundary" and "base
 *         must be 32 byte aligned" (the ring masks the address with
 *         0xffffffe0).  The DMA ring's commit alignment is 256 dwords
 *         (command-buffers.md table, SDMA 4.0/4.2/4.4.0 row).
 *
 * - GPUOpen-Drivers/pal gfx10DmaCmdBuffer.cpp:
 *     WriteFillMemoryCmd(): fillsize = 2 ("count is in dwords"; the low two
 *         bits of the count are ignored), count = bytes - 1 (GFX10/11
 *         spelling), per-packet cap (1 << 22) - 4.
 *     WriteCopyTypedBuffer() / WriteCopyImageLinearToLinearCmd():
 *         elementsize = log2(bytes per element) (2 for 32bpp), row pitch
 *         field = pitch in elements - 1, slice pitch field = slice pitch in
 *         elements - 1 (written even for a single layer), rect fields =
 *         width/height/depth in elements - 1; base addresses dword aligned.
 *
 * - ROCm/ROCR-Runtime amd_blit_sdma.cpp + sdma_registers.h:
 *     BuildFillCommand(): fillsize = 2, count = (dwords - 1) * 4 -- the same
 *     encoded value for multiple-of-4 lengths, since fillsize 2 means the low
 *     two count bits are ignored ("count is 1-based").
 *     BuildCopyRectCommand(): offsets/pitches/rect in elements, dword base.
 *
 * - ROCm/hrx-system docs/reference/amd/gpu/sdma/{copy,rectangular-copy,
 *   fill,ordering}.md: count-minus-one fields, the element-unit table, and
 *   that a copy is not a memmove: overlapping ranges are undefined, and a
 *   dependent transfer needs an explicit NOP drain ("COPY A -> B; NOP; COPY
 *   B -> C").
 *
 * - AROS aros-development-team/AROS PR 2138, workbench/hidds/amdgpu/
 *   amdgpu_2d.c: the same shape of 2D driver on SDMA >= 4 (fill rows with
 *   CONST_FILL, rectangles with COPY_LINEAR_SUBWIN, temp buffer + NOP for
 *   overlapping copies, 8-DW padding of the IB).
 *
 * Count fields, verified against the sources above:
 *   COPY_LINEAR   count = byte_count - 1, 22 bits on SDMA 4.0 (max 4 MiB)
 *   CONSTANT_FILL count = byte_count - 1 with fillsize 2, 22 bits on SDMA 4.0
 *                 (max 2^22 - 4 bytes; a 4-byte fill encodes 3 or 0)
 *   SUBWIN        no byte count: rect_x/rect_y/rect_z are element counts - 1
 *                 (14/14/11 bits in vega10_sdma_pkt_open.h; pitch 19 bits,
 *                 slice pitch 28 bits)
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>
#include <amdgpu.h>
#include <amdgpu_drm.h>

/* Opcodes and subopcodes: vega10_sdma_pkt_open.h lines 26-62. */
#define SDMA_OP_NOP 0
#define SDMA_OP_COPY 1
#define SDMA_OP_CONST_FILL 11
#define SDMA_SUBOP_COPY_LINEAR 0
#define SDMA_SUBOP_COPY_LINEAR_SUB_WIND 4

/* Header fields: SDMA_PKT_HEADER_OP / _SUB_OP (shift 0 / 8, mask 0xff). */
#define SDMA_HDR(op, sub) ((uint32_t)(op) | ((uint32_t)(sub) << 8))

/* CONSTANT_FILL: fillsize at shift 30, mask 0x3; 2 = dword fill. */
#define SDMA_FILL_DW (2u << 30)

/* Per-packet caps this file splits at.  SDMA 4.0 has a 22-bit count in both
 * packets; PAL GFX10 caps a fill at (1 << 22) - 4 bytes and a copy at
 * 1 << 22 bytes.  The copy cap here leaves a margin (2 MiB). */
#define COPY_MAX (1u << 21)
#define FILL_MAX ((1u << 22) - 4u)

struct gpu_bo {
	amdgpu_bo_handle handle;
	amdgpu_va_handle va_handle;
	uint64_t va;
	size_t size;
	void *map;
};

struct device {
	int fd;
	amdgpu_device_handle dev;
	amdgpu_context_handle ctx;
	struct gpu_bo ib;
	uint64_t timeout_ns;
};

struct ib {
	uint32_t *dw;
	uint32_t count;
	uint32_t capacity;
};

static bool
fails(const char *what, int ret)
{
	fprintf(stderr, "%s: %s (%d)\n", what, strerror(-ret), ret);
	return false;
}

/**** Buffers ****/

static void
bo_free(struct device *d, struct gpu_bo *b)
{
	if (b->map)
		amdgpu_bo_cpu_unmap(b->handle);
	if (b->handle) {
		amdgpu_bo_va_op(b->handle, 0, b->size, b->va, 0, AMDGPU_VA_OP_UNMAP);
		amdgpu_bo_free(b->handle);
	}
	if (b->va_handle)
		amdgpu_va_range_free(b->va_handle);
	(void)d;
	memset(b, 0, sizeof *b);
}

static bool
bo_alloc(struct device *d, struct gpu_bo *b, size_t size, uint64_t alignment)
{
	struct amdgpu_bo_alloc_request req = { 0 };
	int ret;

	memset(b, 0, sizeof *b);
	b->size = (size + 4095) & ~(size_t)4095;

	ret = amdgpu_va_range_alloc(d->dev, amdgpu_gpu_va_range_general,
	                            b->size, alignment, 0,
	                            &b->va, &b->va_handle, 0);
	if (ret)
		return fails("amdgpu_va_range_alloc", ret);
	if (b->va & 31) {
		fprintf(stderr, "VA %#" PRIx64 " is not 32-byte aligned\n", b->va);
		goto error_va;
	}

	/* GTT, no CPU_GTT_USWC: the mapping is cached, so the CPU can read the
	 * result back at memory speed instead of through write-combined memory. */
	req.alloc_size = b->size;
	req.phys_alignment = alignment ? alignment : 4096;
	req.preferred_heap = AMDGPU_GEM_DOMAIN_GTT;
	req.flags = 0;
	ret = amdgpu_bo_alloc(d->dev, &req, &b->handle);
	if (ret) {
		fails("amdgpu_bo_alloc", ret);
		b->handle = NULL;
		goto error_va;
	}

	ret = amdgpu_bo_va_op(b->handle, 0, b->size, b->va,
	                      AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE,
	                      AMDGPU_VA_OP_MAP);
	if (ret) {
		fails("amdgpu_bo_va_op", ret);
		goto error_bo;
	}

	ret = amdgpu_bo_cpu_map(b->handle, &b->map);
	if (ret) {
		fails("amdgpu_bo_cpu_map", ret);
		b->map = NULL;
		goto error_bo;
	}
	memset(b->map, 0, b->size);
	return true;

error_bo:
	amdgpu_bo_free(b->handle);
	b->handle = NULL;
error_va:
	amdgpu_va_range_free(b->va_handle);
	b->va_handle = NULL;
	return false;
}

/**** IB emission ****/

static bool
ib_room(struct ib *ib, uint32_t n)
{
	if (ib->count + n > ib->capacity) {
		fprintf(stderr, "IB overflow: %u + %u > %u\n",
		        ib->count, n, ib->capacity);
		return false;
	}
	return true;
}

/* One-dword NOP (opcode 0).  Used both as the drain between dependent
 * transfers and as IB padding (ordering.md: "one zero DWORD ... waits for
 * pending copies"; RADV pads with header-only NOPs). */
static void
ib_nop(struct ib *ib)
{
	ib->dw[ib->count++] = SDMA_OP_NOP;
}

static bool
ib_copy_linear(struct ib *ib, uint64_t src, uint64_t dst, uint32_t bytes)
{
	while (bytes) {
		uint32_t n = bytes > COPY_MAX ? COPY_MAX : bytes;
		uint32_t *p;

		if (!ib_room(ib, 7))
			return false;
		p = ib->dw + ib->count;
		/* SDMA_PKT_COPY_LINEAR, vega10_sdma_pkt_open.h: op dword 0,
		 * count dword 1, swap/parameter dword 2, src lo/hi 3/4,
		 * dst lo/hi 5/6.  Count is byte_count - 1. */
		p[0] = SDMA_HDR(SDMA_OP_COPY, SDMA_SUBOP_COPY_LINEAR);
		p[1] = n - 1;
		p[2] = 0;
		p[3] = (uint32_t)src;
		p[4] = (uint32_t)(src >> 32);
		p[5] = (uint32_t)dst;
		p[6] = (uint32_t)(dst >> 32);
		ib->count += 7;
		src += n;
		dst += n;
		bytes -= n;
	}
	return true;
}

static bool
ib_const_fill(struct ib *ib, uint64_t dst, uint32_t bytes, uint32_t value)
{
	if (bytes & 3) {
		fprintf(stderr, "const fill of %u bytes is not dword aligned\n",
		        bytes);
		return false;
	}
	while (bytes) {
		uint32_t n = bytes > FILL_MAX ? FILL_MAX : bytes;
		uint32_t *p;

		if (!ib_room(ib, 5))
			return false;
		p = ib->dw + ib->count;
		/* SDMA_PKT_CONSTANT_FILL, vega10_sdma_pkt_open.h: header with
		 * fillsize 2 at bits 31:30, dst lo/hi, pattern, count.  The
		 * count is written in bytes (byte_count - 1); fillsize 2
		 * ignores its low two bits. */
		p[0] = SDMA_HDR(SDMA_OP_CONST_FILL, 0) | SDMA_FILL_DW;
		p[1] = (uint32_t)dst;
		p[2] = (uint32_t)(dst >> 32);
		p[3] = value;
		p[4] = n - 1;
		ib->count += 5;
		dst += n;
		bytes -= n;
	}
	return true;
}

/*
 * SDMA_PKT_COPY_LINEAR_SUBWIN for 32bpp surfaces (elementsize 2 = log2(4)).
 * Pitches are in bytes here and in elements in the packet; the slice pitch is
 * the buffer's full depth pitch (pitch * height) as PAL writes it.
 */
static bool
ib_copy_rect(struct ib *ib, uint64_t src, uint32_t src_pitch,
             uint32_t src_x, uint32_t src_y, uint32_t src_height,
             uint64_t dst, uint32_t dst_pitch,
             uint32_t dst_x, uint32_t dst_y, uint32_t dst_height,
             uint32_t width, uint32_t height)
{
	uint32_t sp, dp, *p;

	if (!width || !height)
		return true;
	if ((src_pitch | dst_pitch) & 3) {
		fprintf(stderr, "rect pitch is not dword aligned\n");
		return false;
	}
	if (src_x > 0x3fff || src_y > 0x3fff || dst_x > 0x3fff ||
	    dst_y > 0x3fff || width > 0x4000 || height > 0x4000) {
		fprintf(stderr, "rect %ux%u at %u,%u -> %u,%u exceeds the "
		        "14-bit subwindow fields (needs tiling)\n",
		        width, height, src_x, src_y, dst_x, dst_y);
		return false;
	}
	sp = src_pitch / 4;
	dp = dst_pitch / 4;
	if (sp > 0x80000 || dp > 0x80000 ||
	    (uint64_t)sp * src_height > (1u << 28) ||
	    (uint64_t)dp * dst_height > (1u << 28)) {
		fprintf(stderr, "rect pitch %u/%u does not fit the fields\n",
		        sp, dp);
		return false;
	}
	if (!ib_room(ib, 13))
		return false;

	p = ib->dw + ib->count;
	p[0] = SDMA_HDR(SDMA_OP_COPY, SDMA_SUBOP_COPY_LINEAR_SUB_WIND) |
	       (2u << 29); /* elementsize = 2: 4-byte elements */
	p[1] = (uint32_t)src;
	p[2] = (uint32_t)(src >> 32);
	p[3] = (src_x & 0x3fff) | ((src_y & 0x3fff) << 16);
	p[4] = ((sp - 1) & 0x7ffff) << 13; /* src_z = 0 */
	p[5] = sp * src_height - 1;        /* slice pitch in elements */
	p[6] = (uint32_t)dst;
	p[7] = (uint32_t)(dst >> 32);
	p[8] = (dst_x & 0x3fff) | ((dst_y & 0x3fff) << 16);
	p[9] = ((dp - 1) & 0x7ffff) << 13; /* dst_z = 0 */
	p[10] = dp * dst_height - 1;
	p[11] = (width - 1) | ((height - 1) << 16);
	p[12] = 0; /* depth 1, swap 0 */
	ib->count += 13;
	return true;
}

/**** Submission ****/

static bool
ib_submit(struct device *d, struct ib *ib,
          const struct gpu_bo *const *bos, unsigned nbos)
{
	amdgpu_bo_handle handles[8];
	struct amdgpu_cs_ib_info csib = { 0 };
	struct amdgpu_cs_request req = { 0 };
	struct amdgpu_cs_fence fence = { 0 };
	amdgpu_bo_list_handle list = NULL;
	uint32_t expired = 0;
	unsigned i;
	int ret;

	if (nbos + 1 > sizeof handles / sizeof handles[0]) {
		fprintf(stderr, "too many buffers for the BO list\n");
		return false;
	}

	/* "IB packet must end on a 8 DW boundary" (sdma_v4_0_ring_emit_ib). */
	while (ib->count & 7)
		ib_nop(ib);

	handles[0] = d->ib.handle;
	for (i = 0; i < nbos; ++i)
		handles[i + 1] = bos[i]->handle;

	ret = amdgpu_bo_list_create(d->dev, nbos + 1, handles, NULL, &list);
	if (ret)
		return fails("amdgpu_bo_list_create", ret);

	csib.ib_mc_address = d->ib.va;
	csib.size = ib->count;
	req.ip_type = AMDGPU_HW_IP_DMA;
	req.ip_instance = 0;
	req.ring = 0;
	req.resources = list;
	req.number_of_ibs = 1;
	req.ibs = &csib;

	ret = amdgpu_cs_submit(d->ctx, 0, &req, 1);
	if (ret) {
		fails("amdgpu_cs_submit", ret);
		amdgpu_bo_list_destroy(list);
		return false;
	}

	fence.context = d->ctx;
	fence.ip_type = AMDGPU_HW_IP_DMA;
	fence.ip_instance = 0;
	fence.ring = 0;
	fence.fence = req.seq_no;
	ret = amdgpu_cs_query_fence_status(&fence, d->timeout_ns, 0, &expired);
	if (ret) {
		fails("amdgpu_cs_query_fence_status", ret);
		amdgpu_bo_list_destroy(list);
		return false;
	}
	amdgpu_bo_list_destroy(list);

	if (!expired) {
		fprintf(stderr, "fence did not signal within %" PRIu64 " ms\n",
		        d->timeout_ns / 1000000);
		return false;
	}
	return true;
}

/**** Verification ****/

static bool
check_memory(const char *what, const struct gpu_bo *bo, const void *expected,
             size_t size)
{
	const uint8_t *got = bo->map, *exp = expected;
	size_t off;

	if (memcmp(got, exp, size) == 0)
		return true;
	for (off = 0; off < size && got[off] == exp[off]; ++off)
		;
	fprintf(stderr, "%s: first mismatch at byte %zu (got %02x, expected "
	        "%02x)\n", what, off, got[off], exp[off]);
	return false;
}

static size_t
pixel_offset(uint32_t pitch, uint32_t x, uint32_t y)
{
	return (size_t)y * pitch + (size_t)x * 4;
}

static uint32_t
pattern_pixel(uint32_t x, uint32_t y)
{
	return 0xff000000u | (y << 16) | (x << 8) | ((x + y) & 0xff);
}

static void
paint_pixels(uint8_t *map, uint32_t pitch, uint32_t width, uint32_t height,
             uint8_t pad)
{
	uint32_t x, y;

	for (y = 0; y < height; ++y) {
		uint8_t *row = map + (size_t)y * pitch;
		for (x = 0; x < pitch / 4; ++x) {
			uint32_t v = x < width ? pattern_pixel(x, y)
			                       : (0xcc000000u | pad | (y << 8) | x);
			memcpy(row + (size_t)x * 4, &v, 4);
		}
	}
}

/**** Tests ****/

#define W 48
#define H 24
#define PITCH (W * 4 + 64) /* 256: pitch > width * 4 */
#define BUFSIZE (PITCH * H)

#define TW 24
#define TH 16
#define TPITCH (TW * 4)
#define TBUFSIZE (TPITCH * TH)

struct fixture {
	struct device d;
	struct gpu_bo src, dst, tmp;
	struct ib ib;
};

static bool
test_linear_copy(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	bool ok;

	paint_pixels(f->src.map, PITCH, W, H, 0xee);
	memset(f->dst.map, 0xa5, f->dst.size);

	f->ib.count = 0;
	if (!ib_copy_linear(&f->ib, f->src.va, f->dst.va, 4096))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->src, &f->dst }, 2))
		return false;

	memcpy(expected, f->src.map, 4096);
	memset(expected + 4096, 0xa5, sizeof expected - 4096);
	ok = check_memory("334 linear_copy", &f->dst, expected, sizeof expected);
	return ok;
}

static bool
test_copy_rect(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	uint32_t sx = 3, sy = 2, dx = 11, dy = 13, w = 21, h = 7;
	uint32_t x, y;

	paint_pixels(f->src.map, PITCH, W, H, 0xee);
	memset(f->dst.map, 0x5a, f->dst.size);

	f->ib.count = 0;
	if (!ib_copy_rect(&f->ib, f->src.va, PITCH, sx, sy, H,
	                  f->dst.va, PITCH, dx, dy, H, w, h))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->src, &f->dst }, 2))
		return false;

	memset(expected, 0x5a, sizeof expected);
	for (y = 0; y < h; ++y)
		memcpy(expected + pixel_offset(PITCH, dx, dy + y),
		       f->src.map + pixel_offset(PITCH, sx, sy + y), (size_t)w * 4);
	if (!check_memory("rect_copy", &f->dst, expected, sizeof expected))
		return false;
	for (y = 0; y < h; ++y)
		for (x = 0; x < w; ++x) {
			uint32_t *p = (uint32_t *)((uint8_t *)f->dst.map +
			                           pixel_offset(PITCH, dx + x, dy + y));
			if (*p != pattern_pixel(sx + x, sy + y)) {
				fprintf(stderr, "rect_copy: pixel %u,%u is %08x\n",
				        dx + x, dy + y, *p);
				return false;
			}
		}
	return true;
}

static bool
test_single_pixel(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	uint32_t sx = 45, sy = 23, dx = 0, dy = 0;

	paint_pixels(f->src.map, PITCH, W, H, 0xee);
	memset(f->dst.map, 0x5a, f->dst.size);

	f->ib.count = 0;
	if (!ib_copy_rect(&f->ib, f->src.va, PITCH, sx, sy, H,
	                  f->dst.va, PITCH, dx, dy, H, 1, 1))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->src, &f->dst }, 2))
		return false;

	memset(expected, 0x5a, sizeof expected);
	memcpy(expected + pixel_offset(PITCH, dx, dy),
	       f->src.map + pixel_offset(PITCH, sx, sy), 4);
	return check_memory("single_pixel", &f->dst, expected, sizeof expected);
}

static bool
test_fill_rect(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	uint32_t fx = 5, fy = 4, w = 17, h = 9, color = 0xdeadbeefu;
	uint32_t y;

	memset(f->dst.map, 0x5a, f->dst.size);

	f->ib.count = 0;
	for (y = 0; y < h; ++y) {
		if (!ib_const_fill(&f->ib,
		                   f->dst.va + pixel_offset(PITCH, fx, fy + y),
		                   w * 4, color))
			return false;
	}
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->dst }, 1))
		return false;

	memset(expected, 0x5a, sizeof expected);
	for (y = 0; y < h; ++y) {
		uint32_t x;
		for (x = 0; x < w; ++x)
			memcpy(expected + pixel_offset(PITCH, fx + x, fy + y),
			       &color, 4);
	}
	return check_memory("fill_rect", &f->dst, expected, sizeof expected);
}

static bool
test_fill_pixel_and_buffer(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	uint32_t color = 0x01020304u;
	size_t i;

	/* One pixel, then the whole buffer as a single fill packet. */
	memset(f->dst.map, 0x5a, f->dst.size);
	f->ib.count = 0;
	if (!ib_const_fill(&f->ib, f->dst.va + pixel_offset(PITCH, 47, 23), 4,
	                   color))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->dst }, 1))
		return false;
	memset(expected, 0x5a, sizeof expected);
	memcpy(expected + pixel_offset(PITCH, 47, 23), &color, 4);
	if (!check_memory("fill_pixel", &f->dst, expected, sizeof expected))
		return false;

	memset(f->dst.map, 0x5a, f->dst.size);
	f->ib.count = 0;
	if (!ib_const_fill(&f->ib, f->dst.va, BUFSIZE, color))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->dst }, 1))
		return false;
	for (i = 0; i < sizeof expected; i += 4)
		memcpy(expected + i, &color, 4);
	return check_memory("fill_buffer", &f->dst, expected, sizeof expected);
}

static bool
test_overlap_scroll(struct fixture *f)
{
	uint8_t expected[BUFSIZE];
	uint32_t sx = 4, sy = 2, dx = 2, dy = 6, w = 20, h = 12;
	uint32_t x, y;

	paint_pixels(f->dst.map, PITCH, W, H, 0xee);
	memcpy(expected, f->dst.map, BUFSIZE);

	f->ib.count = 0;
	/* dst -> tmp, drain, tmp -> dst (ordering.md: NOP between a transfer
	 * and the next read of its output). */
	if (!ib_copy_rect(&f->ib, f->dst.va, PITCH, sx, sy, H,
	                  f->tmp.va, TPITCH, 0, 0, TH, w, h))
		return false;
	ib_nop(&f->ib);
	if (!ib_copy_rect(&f->ib, f->tmp.va, TPITCH, 0, 0, TH,
	                  f->dst.va, PITCH, dx, dy, H, w, h))
		return false;
	if (!ib_submit(&f->d, &f->ib,
	               (const struct gpu_bo *[]){ &f->dst, &f->tmp }, 2))
		return false;

	/* memmove result: the destination rectangle holds what the source
	 * rectangle held before the copy, i.e. pattern_pixel(sx + i, sy + j). */
	for (y = 0; y < h; ++y)
		for (x = 0; x < w; ++x) {
			uint32_t v = pattern_pixel(sx + x, sy + y);
			memcpy(expected + pixel_offset(PITCH, dx + x, dy + y),
			       &v, 4);
		}
	return check_memory("overlap_scroll", &f->dst, expected, BUFSIZE);
}

static bool
test_source_preserved(struct fixture *f)
{
	uint8_t expected[BUFSIZE];

	paint_pixels(f->src.map, PITCH, W, H, 0xee);
	paint_pixels(f->dst.map, PITCH, W, H, 0x33);
	memcpy(expected, f->src.map, BUFSIZE);

	f->ib.count = 0;
	if (!ib_copy_rect(&f->ib, f->src.va, PITCH, 0, 0, H,
	                  f->dst.va, PITCH, 0, 0, H, W, H))
		return false;
	if (!ib_submit(&f->d, &f->ib, (const struct gpu_bo *[]){ &f->src, &f->dst }, 2))
		return false;
	return check_memory("source_preserved", &f->src, expected, sizeof expected);
}

static bool
run(struct fixture *f, const char *name, bool (*test)(struct fixture *))
{
	bool ok;

	printf("%-24s ", name);
	fflush(stdout);
	ok = test(f);
	printf("%s\n", ok ? "ok" : "FAILED");
	return ok;
}

int
main(int argc, char **argv)
{
	const char *path = "/dev/dri/renderD128";
	struct drm_amdgpu_info_hw_ip hwip = { 0 };
	struct drm_amdgpu_info_device info = { 0 };
	struct fixture f = { 0 };
	uint32_t maj, min;
	unsigned pass = 0, fail = 0;
	int ret;

	if (argc > 1)
		path = argv[1];
	f.d.fd = open(path, O_RDWR | O_CLOEXEC);
	if (f.d.fd < 0) {
		fprintf(stderr, "%s: %s\n", path, strerror(errno));
		return 1;
	}
	ret = amdgpu_device_initialize(f.d.fd, &maj, &min, &f.d.dev);
	if (ret) {
		fails("amdgpu_device_initialize", ret);
		return 1;
	}
	f.d.timeout_ns = 2000000000ull;

	ret = amdgpu_query_hw_ip_info(f.d.dev, AMDGPU_HW_IP_DMA, 0, &hwip);
	if (ret) {
		fails("amdgpu_query_hw_ip_info", ret);
		return 1;
	}
	if (amdgpu_query_info(f.d.dev, AMDGPU_INFO_DEV_INFO, sizeof info, &info))
		memset(&info, 0, sizeof info);

	printf("device %s: amdgpu %u.%u, device id %#06x, family %u\n", path,
	       maj, min, info.device_id, info.family);
	printf("SDMA %u.%u: rings %#x, ib_start_alignment %u, "
	       "ib_size_alignment %u\n",
	       hwip.hw_ip_version_major, hwip.hw_ip_version_minor,
	       hwip.available_rings, hwip.ib_start_alignment,
	       hwip.ib_size_alignment);
	if (hwip.hw_ip_version_major != 4) {
		fprintf(stderr, "this test encodes SDMA 4.x packets only "
		        "(vega10_sdma_pkt_open.h); got SDMA %u.%u\n",
		        hwip.hw_ip_version_major, hwip.hw_ip_version_minor);
		return 2;
	}
	if (!hwip.available_rings) {
		fprintf(stderr, "no SDMA ring available\n");
		return 2;
	}

	ret = amdgpu_cs_ctx_create(f.d.dev, &f.d.ctx);
	if (ret) {
		fails("amdgpu_cs_ctx_create", ret);
		return 1;
	}
	if (!bo_alloc(&f.d, &f.d.ib, 64 * 1024, 4096) ||
	    !bo_alloc(&f.d, &f.src, BUFSIZE, 4096) ||
	    !bo_alloc(&f.d, &f.dst, BUFSIZE, 4096) ||
	    !bo_alloc(&f.d, &f.tmp, TBUFSIZE, 4096))
		return 1;
	f.ib.dw = f.d.ib.map;
	f.ib.capacity = f.d.ib.size / 4;

	{
		struct { const char *name; bool (*fn)(struct fixture *); } tests[] = {
			{ "linear_copy", test_linear_copy },
			{ "copy_rect_offsets", test_copy_rect },
			{ "single_pixel", test_single_pixel },
			{ "fill_rect", test_fill_rect },
			{ "fill_pixel_and_buffer", test_fill_pixel_and_buffer },
			{ "overlap_scroll", test_overlap_scroll },
			{ "source_preserved", test_source_preserved },
		};
		unsigned i;
		for (i = 0; i < sizeof tests / sizeof tests[0]; ++i) {
			if (run(&f, tests[i].name, tests[i].fn))
				++pass;
			else
				++fail;
		}
	}

	printf("%u passed, %u failed\n", pass, fail);

	bo_free(&f.d, &f.tmp);
	bo_free(&f.d, &f.dst);
	bo_free(&f.d, &f.src);
	bo_free(&f.d, &f.d.ib);
	amdgpu_cs_ctx_free(f.d.ctx);
	amdgpu_device_deinitialize(f.d.dev);
	close(f.d.fd);
	return fail ? 1 : 0;
}
