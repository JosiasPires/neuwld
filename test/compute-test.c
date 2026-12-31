/* wld: compute-test.c
 *
 * Phase 1 of the GFX9 compute path: a minimal dispatch on the compute ring
 * that fills a buffer with one dword, using only libdrm_amdgpu and raw PM4
 * (no Mesa, LLVM, GL or Vulkan at runtime; the shader binary is generated at
 * development time by shaders/assemble.sh and embedded via fill.bin.h).
 *
 * Target: GFX IP 9.0 family RV (Renoir/Cezanne, gfx90c; PCI 0x164c, Mesa
 * CHIP_RENOIR) with a compute ring.  Any other GPU exits 77 (skip): the
 * shader instructions and register ABI are gfx90c-specific.
 *
 * Register and packet provenance (also in shaders/README.md):
 *
 * - Linux drivers/gpu/drm/amd/amdgpu/gc_9_0_offset.h:
 *     mmCOMPUTE_START_X/Y/Z  0x0e04..0x0e06   (SH offset - 0xc00 = 0x204..)
 *     mmCOMPUTE_NUM_THREAD_X/Y/Z 0x0e07..0x0e09 (0x207..0x209)
 *     mmCOMPUTE_PGM_LO/HI    0x0e0c..0x0e0d   (0x20c; address in 256B units)
 *     mmCOMPUTE_PGM_RSRC1/2  0x0e12..0x0e13   (0x212/0x213)
 *     mmCOMPUTE_RESOURCE_LIMITS 0x0e15        (0x215)
 *     mmCOMPUTE_STATIC_THREAD_MGMT_SE0..3 0x0e16..0x0e19 (0x216..0x219)
 *     mmCOMPUTE_TMPRING_SIZE 0x0e18           (0x218)
 *     mmCOMPUTE_USER_DATA_0..15 0x0e40..0x0e4f (0x240..0x24f)
 * - Linux gfx_v9_0.c: SET_SH_REG offset is mmCOMPUTE_* - PACKET3_SET_SH_REG_START
 *   (0xc00); PGM_LO/HI = gpu_addr >> 8 split into two dwords.
 * - IGT lib/amdgpu/amd_dispatch.c, amd_dispatch_helpers.c (MIT):
 *   PACKET3_COMPUTE bit 1; SET_SH_REG sequence; PGM_RSRC1 0x000C0041 with
 *   SGPRS=1 for 16 SGPRs (Mesa radv_shader.c S_00B228_SGPRS((n-1)/8));
 *   PGM_RSRC2 0x90 = USER_SGPR 8 | TGID_X_EN; DISPATCH_DIRECT x/y/z as
 *   workgroup counts and initiator=1 (COMPUTE_SHADER_EN);
 *   0xffff1000 NOP padding to an 8-dword boundary.
 * - LLVM AMDGPUUsage: COMPUTE_PGM_RSRC2 fields USER_SGPR_COUNT (bits 5:1),
 *   TGID_X_EN (bit 7); SGPR order (user SGPRs, then Work-Group Id X); v0
 *   work-item id; "Only allow 16 user SGPRs for compute on GFX9+".
 * - Mesa radv_cmd_buffer.c: PKT3_SHADER_TYPE_S(1) sets the same bit 1 on
 *   compute packets.
 * - Vega 7nm ISA: V_AND_B32_E32, V_LSHL_ADD_U32, V_LSHLREV_B32,
 *   V_MOV_B32_E32, GLOBAL_STORE_DWORDX4, S_WAITCNT, S_ENDPGM.
 *
 * Build (Chimera: apk add libdrm-devel):
 *   cc -O2 -Wall -Wextra -o compute-test test/compute-test.c \
 *      $(pkg-config --cflags --libs libdrm_amdgpu)
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <amdgpu.h>
#include <amdgpu_drm.h>

#include "../shaders/fill.bin.h"

#define IB_MAX_DW 256
#define DST_SIZE 16384 /* written by the dispatch: 16 groups * 64 * 16 bytes */
#define GUARD_SIZE 4096 /* bytes after DST_SIZE that must not be touched */
#define DST_TOTAL (DST_SIZE + GUARD_SIZE)
#define INIT_PATTERN 0x5a5a5a5au /* prefill so writes are visible */
#define FILL_VALUE 0xa5c3f00du
#define FENCE_TIMEOUT_NS 2000000000ull

/* PM4 type 3 header: type 3 in bits 31:30, count in 29:16, opcode in 15:8;
 * the compute bit (bit 1) is what IGT's PACKET3_COMPUTE and radv's
 * PKT3_SHADER_TYPE_S(1) set on shader packets. */
#define PKT3(op, count) \
	((3u << 30) | ((uint32_t)(count) << 16) | ((uint32_t)(op) << 8))
#define PKT3_COMPUTE(op, count) (PKT3(op, count) | (1u << 1))
#define PKT3_SET_SH_REG 0x76
#define PKT3_DISPATCH_DIRECT 0x15
#define GFX_COMPUTE_NOP 0xffff1000u /* IGT amd_PM4.h */

/* SH register offsets relative to PACKET3_SET_SH_REG_START (0xc00) */
#define REG_COMPUTE_START_X 0x204
#define REG_COMPUTE_NUM_THREAD_X 0x207
#define REG_COMPUTE_PGM_LO 0x20c
#define REG_COMPUTE_PGM_RSRC1 0x212
#define REG_COMPUTE_PGM_RSRC2 0x213
#define REG_COMPUTE_RESOURCE_LIMITS 0x215
#define REG_COMPUTE_STATIC_THREAD_MGMT_SE0 0x216
#define REG_COMPUTE_TMPRING_SIZE 0x218
#define REG_COMPUTE_USER_DATA_0 0x240

#define USER_SGPR_COUNT 16
/* VGPRS = 1 (8 VGPRs, granularity 4); SGPRS = 2 (24 SGPRs, (n-1)/8 for the
 * 17 SGPRs s0..s15 + Work-Group Id X); FLOAT_MODE = 0xC0 (IGT's gfx9 value) */
#define PGM_RSRC1_VALUE 0x000c0081u
/* USER_SGPR = 16 (bits 5:1), TGID_X_EN = 1 (bit 7) */
#define PGM_RSRC2_VALUE ((USER_SGPR_COUNT << 1) | (1u << 7))
#define THREADS_X 64

struct bo {
	amdgpu_bo_handle handle;
	amdgpu_va_handle va_handle;
	uint64_t va;
	size_t size;
	void *map;
};

static int
bo_alloc(amdgpu_device_handle dev, struct bo *bo, size_t size,
         uint32_t heap, uint64_t flags, int map)
{
	struct amdgpu_bo_alloc_request req = {
		.alloc_size = size,
		.phys_alignment = 4096,
		.preferred_heap = heap,
		.flags = flags,
	};
	uint64_t va;
	int r;

	memset(bo, 0, sizeof(*bo));
	bo->size = size;
	r = amdgpu_bo_alloc(dev, &req, &bo->handle);
	if (r)
		return r;
	r = amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general, size, 4096,
	                          0, &va, &bo->va_handle, 0);
	if (r)
		return r;
	bo->va = va;
	r = amdgpu_bo_va_op(bo->handle, 0, size, va, 0, AMDGPU_VA_OP_MAP);
	if (r)
		return r;
	if (map) {
		r = amdgpu_bo_cpu_map(bo->handle, &bo->map);
		if (r)
			return r;
	}
	return 0;
}

static void
bo_free(amdgpu_device_handle dev, struct bo *bo)
{
	(void)dev;
	if (bo->map)
		amdgpu_bo_cpu_unmap(bo->handle);
	if (bo->handle) {
		amdgpu_bo_va_op(bo->handle, 0, bo->size, bo->va, 0,
		                AMDGPU_VA_OP_UNMAP);
		amdgpu_va_range_free(bo->va_handle);
		amdgpu_bo_free(bo->handle);
	}
	memset(bo, 0, sizeof(*bo));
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
	emit(ib, reg); /* mmCOMPUTE_* - 0xc00 */
	for (unsigned i = 0; i < count; ++i)
		emit(ib, values[i]);
}

static void
emit_sh_reg1(struct ib *ib, uint32_t reg, uint32_t value)
{
	emit_sh_reg(ib, reg, &value, 1);
}

int
main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : "/dev/dri/renderD128";
	amdgpu_device_handle dev;
	amdgpu_context_handle ctx = NULL;
	amdgpu_bo_list_handle bo_list = NULL;
	struct bo shader = { 0 }, dst = { 0 }, ib_bo = { 0 };
	struct amdgpu_gpu_info gi = { 0 };
	struct drm_amdgpu_info_hw_ip gfx = { 0 }, comp = { 0 };
	struct amdgpu_cs_fence fence = { 0 };
	struct amdgpu_cs_request request = { 0 };
	struct amdgpu_cs_ib_info ib_info = { 0 };
	amdgpu_bo_handle resources[3];
	struct ib ib = { 0 };
	uint32_t major = 0, minor = 0, expired = 0;
	uint32_t dst_lo, dst_hi, fill = FILL_VALUE;
	int fd, r, failed = 0, verified = 0;

	setvbuf(stdout, NULL, _IONBF, 0);
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s: %s\n", path, strerror(errno));
		return 77;
	}
	r = amdgpu_device_initialize(fd, &major, &minor, &dev);
	if (r) {
		printf("skip: amdgpu_device_initialize: %s\n", strerror(-r));
		close(fd);
		return 77;
	}
	amdgpu_query_gpu_info(dev, &gi);
	amdgpu_query_hw_ip_info(dev, AMDGPU_HW_IP_GFX, 0, &gfx);
	amdgpu_query_hw_ip_info(dev, AMDGPU_HW_IP_COMPUTE, 0, &comp);
	printf("amdgpu %u.%u family_id=%u chip_external_rev=%u(0x%x) "
	       "GFX %u.%u rings=0x%x COMPUTE %u.%u rings=0x%x\n",
	       major, minor, gi.family_id, gi.chip_external_rev,
	       gi.chip_external_rev, gfx.hw_ip_version_major,
	       gfx.hw_ip_version_minor, gfx.available_rings,
	       comp.hw_ip_version_major, comp.hw_ip_version_minor,
	       comp.available_rings);

	/* gfx90c only: family RV (142), Renoir external rev 0x91, GC 9.0, and
	 * a compute ring.  Another generation must not run this shader. */
	if (gi.family_id != AMDGPU_FAMILY_RV ||
	    gi.chip_external_rev != 0x91 ||
	    comp.hw_ip_version_major != 9 || comp.hw_ip_version_minor != 0 ||
	    !(comp.available_rings & 1)) {
		printf("skip: not a GFX9 Renoir/gfx90c compute ring\n");
		amdgpu_device_deinitialize(dev);
		close(fd);
		return 77;
	}

	r = amdgpu_cs_ctx_create(dev, &ctx);
	if (r) {
		printf("FAIL: ctx_create: %s\n", strerror(-r));
		goto out;
	}

	/* program in VRAM (256-byte entry units, page aligned), data in VRAM
	 * with CPU access so the CPU can read it back, IB in GTT */
	r = bo_alloc(dev, &shader, 4096, AMDGPU_GEM_DOMAIN_VRAM,
	             AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED, 1);
	if (r) {
		printf("FAIL: shader BO: %s\n", strerror(-r));
		goto out;
	}
	memset(shader.map, 0, shader.size);
	memcpy(shader.map, fill_cs_code, sizeof(fill_cs_code));

	r = bo_alloc(dev, &dst, DST_TOTAL, AMDGPU_GEM_DOMAIN_VRAM,
	             AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED, 1);
	if (r) {
		printf("FAIL: dst BO: %s\n", strerror(-r));
		goto out;
	}
	/* prefill every byte (including the guard tail) with a pattern that
	 * differs from both zero and the fill value */
	for (size_t i = 0; i < dst.size; i += 4)
		memcpy((uint8_t *)dst.map + i, &(uint32_t){ INIT_PATTERN }, 4);

	r = bo_alloc(dev, &ib_bo, 4096, AMDGPU_GEM_DOMAIN_GTT, 0, 1);
	if (r) {
		printf("FAIL: IB BO: %s\n", strerror(-r));
		goto out;
	}
	memset(ib_bo.map, 0, ib_bo.size);

	/* PM4 as in IGT amdgpu_dispatch_init/write_cumask/write2hw/memset */
	{
		const uint32_t zeros[3] = { 0, 0, 0 };
		const uint32_t se[2] = { 0xffffffffu, 0xffffffffu };
		const uint32_t pgm[2] = {
			(uint32_t)(shader.va >> 8),
			(uint32_t)(shader.va >> 40),
		};
		const uint32_t threads[3] = { THREADS_X, 1, 1 };

		emit_sh_reg(&ib, REG_COMPUTE_START_X, zeros, 3);
		emit_sh_reg1(&ib, REG_COMPUTE_TMPRING_SIZE, 0);
		emit_sh_reg(&ib, REG_COMPUTE_STATIC_THREAD_MGMT_SE0, se, 2);
		emit_sh_reg(&ib, REG_COMPUTE_STATIC_THREAD_MGMT_SE0 + 3, se, 2);
		emit_sh_reg(&ib, REG_COMPUTE_PGM_LO, pgm, 2);
		emit_sh_reg1(&ib, REG_COMPUTE_PGM_RSRC1, PGM_RSRC1_VALUE);
		emit_sh_reg1(&ib, REG_COMPUTE_PGM_RSRC2, PGM_RSRC2_VALUE);
		emit_sh_reg(&ib, REG_COMPUTE_NUM_THREAD_X, threads, 3);
		emit_sh_reg1(&ib, REG_COMPUTE_RESOURCE_LIMITS, 0);
	}
	/* s0:1 = dst address, s2 = fill value, s3..s15 = 0 */
	{
		uint32_t user[USER_SGPR_COUNT] = { 0 };

		dst_lo = (uint32_t)dst.va;
		dst_hi = (uint32_t)(dst.va >> 32);
		user[0] = dst_lo;
		user[1] = dst_hi;
		user[2] = fill;
		emit_sh_reg(&ib, REG_COMPUTE_USER_DATA_0, user,
		            USER_SGPR_COUNT);
	}
	/* DISPATCH_DIRECT: dim_x workgroups, dim_y, dim_z, initiator;
	 * initiator bit 0 = COMPUTE_SHADER_EN (gc_9_0_sh_mask.h) */
	emit(&ib, PKT3_COMPUTE(PKT3_DISPATCH_DIRECT, 3));
	emit(&ib, DST_SIZE / (THREADS_X * 16));
	emit(&ib, 1);
	emit(&ib, 1);
	emit(&ib, 1);
	while (ib.cdw & 7)
		emit(&ib, GFX_COMPUTE_NOP);
	memcpy(ib_bo.map, ib.dw, ib.cdw * sizeof(uint32_t));

	resources[0] = shader.handle;
	resources[1] = dst.handle;
	resources[2] = ib_bo.handle;
	r = amdgpu_bo_list_create(dev, 3, resources, NULL, &bo_list);
	if (r) {
		printf("FAIL: bo_list: %s\n", strerror(-r));
		goto out;
	}
	ib_info.ib_mc_address = ib_bo.va;
	ib_info.size = ib.cdw;
	memset(&request, 0, sizeof(request));
	request.ip_type = AMDGPU_HW_IP_COMPUTE; /* compute queue */
	request.ring = 0;
	request.resources = bo_list;
	request.number_of_ibs = 1;
	request.ibs = &ib_info;
	r = amdgpu_cs_submit(ctx, 0, &request, 1);
	if (r) {
		printf("FAIL: cs_submit (compute): %s\n", strerror(-r));
		goto out;
	}
	fence.context = ctx;
	fence.ip_type = AMDGPU_HW_IP_COMPUTE;
	fence.ip_instance = 0;
	fence.ring = 0;
	fence.fence = request.seq_no;
	r = amdgpu_cs_query_fence_status(&fence, FENCE_TIMEOUT_NS, 0, &expired);
	if (r || !expired) {
		uint32_t hs = 0, hn = 0;

		amdgpu_cs_query_reset_state(ctx, &hs, &hn);
		printf("FAIL: fence timeout/error r=%d expired=%u reset=%u "
		       "hangs=%u\n", r, expired, hs, hn);
		failed = 1;
		goto out;
	}
	printf("compute IB: %u dwords, fence signaled within %llu ms\n",
	       ib.cdw, (unsigned long long)(FENCE_TIMEOUT_NS / 1000000));

	/* verify every byte written by the dispatch, then the guard tail */
	for (size_t i = 0; i < DST_SIZE && !failed; i += 4) {
		uint32_t v;

		memcpy(&v, (const uint8_t *)dst.map + i, 4);
		if (v != fill) {
			printf("FAIL: dst[%zu] = %08x, want %08x\n", i / 4, v,
			       fill);
			failed = 1;
		}
	}
	for (size_t i = DST_SIZE; i < DST_TOTAL && !failed; i += 4) {
		uint32_t v;

		memcpy(&v, (const uint8_t *)dst.map + i, 4);
		if (v != INIT_PATTERN) {
			printf("FAIL: guard[%zu] = %08x, want %08x "
			       "(write outside the area)\n", (i - DST_SIZE) / 4,
			       v, INIT_PATTERN);
			failed = 1;
		}
	}
	if (!failed) {
		printf("PASS: %u bytes = %08x via GFX9 compute ring; "
		       "%u guard bytes stayed %08x\n",
		       (unsigned)DST_SIZE, fill, (unsigned)GUARD_SIZE,
		       INIT_PATTERN);
		verified = 1;
	}
out:
	if (bo_list)
		amdgpu_bo_list_destroy(bo_list);
	if (ctx)
		amdgpu_cs_ctx_free(ctx);
	bo_free(dev, &shader);
	bo_free(dev, &dst);
	bo_free(dev, &ib_bo);
	amdgpu_device_deinitialize(dev);
	close(fd);
	return verified ? 0 : 1;
}
