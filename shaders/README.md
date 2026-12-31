# GFX9 compute shaders for the amdgpu backend

Development-time only: the `.comp.s` sources are assembled with LLVM's
`llvm-mc` (tested with 23.1.7) for `gfx90c`; the generated `.bin` (raw
`.text`, little-endian dwords) and `.bin.h` (byte array embedded by the C
code) are versioned next to the source.  Neither the library nor its tests
run or link LLVM, Mesa, GL or Vulkan: at runtime only `libdrm_amdgpu` and the
kernel's `amdgpu` driver are used.

Regenerate everything:

```sh
LLVM_MC=/path/to/llvm-mc LLVM_OBJCOPY=/path/to/llvm-objcopy sh shaders/assemble.sh
```

or, from a directory that has them in `PATH` (LLVM 23.1.7):

```sh
sh shaders/assemble.sh
```

## Target

Ryzen 7 5700U (Renoir/Lucienne, PCI 0x164c): `amdgpu_query_gpu_info()` reports
`family_id = 142` (`AMDGPU_FAMILY_RV`, Mesa `CHIP_RENOIR`), `chip_external_rev
= 0x91`; `amdgpu_query_hw_ip_info()` reports GFX IP 9.0 (`gfx_v9_0` in the
kernel) and SDMA 4.0 (`sdma_v4_0`).  LLVM's target for this GPU is `gfx90c`
and the kernel exposes four compute rings (`available_rings = 0xf`).  The
shader is only used on this family: any other GPU falls back to pixman.

## Packet and register provenance

Raw PM4 on the compute ring, as in IGT's `lib/amdgpu/amd_dispatch.c` (MIT)
and `amd_dispatch_helpers.c` (MIT), cross-checked against Linux
`drivers/gpu/drm/amd/amdgpu/gfx_v9_0.c` and Mesa's radv
(`src/amd/vulkan/radv_cmd_buffer.c`, `radv_shader.c`, MIT):

| Item | Value | Source |
| --- | --- | --- |
| `PACKET3_SET_SH_REG` | opcode `0x76`, count in bits 29:16, type 3 in 31:30, compute bit (`| 2`, `PKT3_SHADER_TYPE_S(1)` in radv) in bit 1 | IGT `amd_PM4.h` `PACKET3_COMPUTE()`; radv `radv_cmd_buffer.c` `PKT3_SHADER_TYPE_S(1)`; hrx-system `pm4/dispatch.md` ("PAL's SET_SH_REG builder uses opcode 0x76") |
| `PACKET3_DISPATCH_DIRECT` | opcode `0x15`, 3 payload dwords (x, y, z workgroup counts) + `COMPUTE_DISPATCH_INITIATOR` | IGT `amd_dispatch.c`; hrx-system `pm4/dispatch.md` (header `0xc0031502`, `COMPUTE_SHADER_EN` = bit 0); `gc_9_0_sh_mask.h` `COMPUTE_DISPATCH_INITIATOR__COMPUTE_SHADER_EN__SHIFT 0` |
| SH register offset | `mmCOMPUTE_* - 0xc00` (`PACKET3_SET_SH_REG_START`) | kernel `gfx_v9_0.c` `- PACKET3_SET_SH_REG_START`; IGT subtracts `0x2c00` from the `0x2e00` block (same 0xc00 delta) |
| `COMPUTE_START_X/Y/Z` | `0x0e04..0x0e06` -> SH `0x204..0x206`; clear to 0 | `gc_9_0_offset.h`; IGT `amdgpu_dispatch_init()` |
| `COMPUTE_TMPRING_SIZE` | `0x0e18` -> `0x218`; 0 (no scratch) | `gc_9_0_offset.h`; IGT `amdgpu_dispatch_init()` |
| `COMPUTE_STATIC_THREAD_MGMT_SE0..3` | `0x0e16..0x0e19` -> `0x216..0x219`; `0xffffffff` | `gc_9_0_offset.h`; IGT `amdgpu_dispatch_write_cumask()` (GFX9 branch) |
| `COMPUTE_PGM_LO/HI` | `0x0e0c..0x0e0d` -> `0x20c`; program entry in 256-byte units (`va >> 8`, low then high) | kernel `gfx_v9_0.c` `gpu_addr = ib->gpu_addr >> 8`; IGT `amdgpu_dispatch_write2hw()` |
| `COMPUTE_PGM_RSRC1` | `0x0e12` -> `0x212`; `0x000C0081`: VGPRS=1 (8 VGPRs, granularity 4), SGPRS=2 (24 SGPRs, `(n-1)/8`), FLOAT_MODE=0xC0 | `gc_9_0_sh_mask.h` field shifts; radv `radv_shader.c` `S_00B228_SGPRS((num_sgprs - 1) / 8)`; IGT `0x000C0041` (same with SGPRS=1) |
| `COMPUTE_PGM_RSRC2` | `0x0e13` -> `0x213`; `0xA0`: USER_SGPR=16 (bits 5:1), TGID_X_EN=1 (bit 7) | `gc_9_0_sh_mask.h`; LLVM AMDGPUUsage "Kernel Descriptor" `USER_SGPR_COUNT` / `ENABLE_SGPR_WORKGROUP_ID_X` |
| `COMPUTE_NUM_THREAD_X/Y/Z` | `0x0e07..0x0e09` -> `0x207..0x209`; 64, 1, 1 | `gc_9_0_offset.h`; IGT `amdgpu_dispatch_write2hw()` |
| `COMPUTE_RESOURCE_LIMITS` | `0x0e15` -> `0x215`; 0 | `gc_9_0_offset.h`; IGT `amd_dispatch.c` |
| `COMPUTE_USER_DATA_0..15` | `0x0e40..0x0e4f` -> `0x240..0x24f`; user SGPRs s0..s15 | `gc_9_0_offset.h`; LLVM AMDGPUUsage "Only allow 16 user SGPRs for compute on GFX9+"; IGT writes at `0x240`/`0x244` |
| `PACKET3_ACQUIRE_MEM` | opcode `0x58`, count 5, 7 dwords total; `CP_COHER_CNTL=0x28c40000`, size `0xffffffff/0xffffff`, base 0, poll `0x0a` | `soc15d.h` lines 392-423; kernel `gfx_v9_0_emit_mem_sync()` `gfx_v9_0.c` lines 5726-5741 and compute ring funcs lines 7772/7783 |


## blend_region.comp.s (Phase 2)

One thread per pixel, 64-thread workgroups, 2D grid (`x = wgid_x*64 + tid_x`,
`y = wgid_y`; lanes with `x >= width` are masked off with `s_and_b64 exec,
exec, vcc`).  User SGPRs: `s0:1` dst pointer, `s2:3` src pointer, `s4`
dst_pitch, `s5` src_pitch, `s6` width, `s7` flags (bit0 src XRGB, bit1 dst
XRGB), `s8..s15` zero; `s16`/`s17` are Work-Group Id X/Y
(`PGM_RSRC2 = 0x1a0`: USER_SGPR=16, TGID_X_EN, TGID_Y_EN).  `PGM_RSRC1 =
0x000c0084`: VGPRS=4 (20 VGPRs: v0..v16, granularity 4 from Mesa
`radv_shader_encode_vgprs`/`wave64_vgpr_encode_granularity=4`), SGPRS=2
(24 SGPRs for s0..s17 + VCC, `(n-1)/8`), FLOAT_MODE=0xC0.

The arithmetic is the exact pixman formula (pixman 0.46.4, MIT):

* `pixman-combine32.h`: `MUL_UN8(a,b) = (t + (t >> 8)) >> 8` with
  `t = a*b + 0x80`; `UN8_rb_MUL_UN8` does R/B (and A/G) together in 16-bit
  lanes; `UN8_rb_ADD_UN8_rb` saturates each byte to 255.
* `pixman-fast-path.c` `over()` and `fast_composite_over_8888_8888()`:
  `a_inv = ~src >> 24`, then `over(dst, a_inv, src)`; the same formula is
  used for `a8r8g8b8` and `x8r8g8b8` destinations (the fast path writes all
  32 bits, including the alpha byte read from the destination).
* `pixman-sse2.c` `sse2_composite_over_8888_8888` -> `pixman-combine32`
  rounding is identical (verified against the library for 800000 random
  (src, dst) pairs over the four format combinations: zero mismatches).
* XRGB source: with an ARGB destination pixman's general path converts the
  x8 source with alpha `0xff` (`pixman-access.c` `convert_pixel`: a_from_bits
  = 0 -> default ~0); with an XRGB destination the SSE2 fast path
  `PIXMAN_STD_FAST_PATH (OVER, x8r8g8b8, null, x8r8g8b8,
  sse2_composite_copy_area)` (`pixman-sse2.c:6215`) copies the raw 32-bit
  word, which is what the shader does (`flags` bit0+bit1).

Test: `test/blend-test.c` compares every byte of source, destination padding
and guard with pixman for ARGB/XRGB combinations, offsets, padded odd
pitches, odd sizes (1x1, 63x17, 65x3, 127x2), rectangular and two-rectangle
clip regions, a draw rect partially off-screen, alpha 0/0x80/0xff and
all-bytes-random inputs.


### Cache policy (Phase 3; changed after the isolated measurements)

The first Phase 3 version carried `glc slc` on every global load/store
(Vega 7nm ISA 8.1.10 GLC/SLC table: loads miss L1/L2, stores write through
L1 and miss L2), so compute bypassed L1/L2 and needed no explicit flush.
The isolated `test/blend-bench.c` measurements showed that path was slower
than pixman at 64x64 and added a separate compute submission per frame, so
the shader now uses the default cache policy and `amdgpu.c` brackets each
compute batch with `PACKET3_ACQUIRE_MEM` invalidation/writeback packets:

* Packet: `PACKET3_ACQUIRE_MEM` opcode `0x58`, count `5` (6 payload dwords),
  layout in `soc15d.h` lines 392-423 (`CP_COHER_CNTL`, `COHER_SIZE`,
  `COHER_SIZE_HI`, `COHER_BASE_LO`, `COHER_BASE_HI`, `POLL_INTERVAL`).
* Payload values and `CP_COHER_CNTL` bits: exactly
  `gfx_v9_0_emit_mem_sync()` in `gfx_v9_0.c` lines 5726-5741:
  `SH_ICACHE_ACTION_ENA(1)<<29 | SH_KCACHE_ACTION_ENA(1)<<27 |
  TC_ACTION_ENA(1)<<23 | TCL1_ACTION_ENA(1)<<22 |
  TC_WB_ACTION_ENA(1)<<18` = `0x28c40000`; `COHER_SIZE=0xffffffff`,
  `COHER_SIZE_HI=0xffffff`, `BASE=0`, `POLL_INTERVAL=0x0a`.
* The GFX9 compute ring exposes this helper as both `.emit_mem_sync` and
  `.emit_pipeline_sync` (`gfx_v9_0_ring_funcs_compute`, `gfx_v9_0.c` lines
  7772/7783); `emit_pipeline_sync` emits `CS_PARTIAL_FLUSH` followed by
  `emit_mem_sync`.  `amdgpu.c` emits the same sequence after every
  `DISPATCH_DIRECT` and one `ACQUIRE_MEM` at the start of each compute batch
  (before its first dispatch), so CPU/SDMA writes are invalidated before
  compute reads and compute writes are written back and invalidated before
  CPU/SDMA/next dispatch reads.
* Coherence is rechecked by `test/blend-test.c`, `test/compute-blend-test.c`
  (including the 70-source batching case and CPU-fallback run) and
  `test/amdgpu_backend_test.c`; `test/blend-bench.c` also compares the
  target checksum with the pixman path at every measured size (ARGB: full
  32 bits; XRGB destination: RGB masked with `0x00ffffff`).

### Backend integration (Phase 3)

Dispatches are serialized with a CS_PARTIAL_FLUSH event write after each
DISPATCH_DIRECT (`PKT3_EVENT_WRITE 0x46`, payload `0x00000407` =
`EVENT_TYPE(7)|EVENT_INDEX(4)`), the same sequence kernel
`gfx_v9_0_do_edc_gpr_workarounds()` writes on `compute_ring[0]`
(`gfx_v9_0.c:4856-4857`); `soc15d.h:295-296,311` gives the field shifts and
`EVENT_INDEX__CS_PARTIAL_FLUSH=4`.  Without it two overlapping dispatches in
one IB were observed to race (`many_sources` mismatch), because the command
processor may overlap dispatches.

`amdgpu.c` embeds `blend_region.bin.h` and, when the GPU is GFX9
Renoir/gfx90c (family RV, external rev 0x91, compute ring 9.0) and
`WLD_AMDGPU_COMPUTE=1`, queues one DISPATCH_DIRECT per clip rectangle on the
compute ring.  SDMA and compute batches are kept in program order: switching
engines submits the open IB, each submission carries
`AMDGPU_CHUNK_ID_DEPENDENCIES` for the previous one, and every BO used
(source, destination, shadow, shader and IB) is in the BO list.  The
shader stays off unless explicitly enabled until Phase 5; any unsupported
format, disabled/broken engine, timeout or small area takes
`wld_blend_region_cpu()` (pixman).

## Instruction and ABI provenance

* `v_and_b32_e32`, `v_lshl_add_u32`, `v_lshlrev_b32_e32`, `v_mov_b32_e32`,
  `global_store_dwordx4`, `s_waitcnt`, `s_endpgm`: Vega 7nm ISA (26 Nov 2019)
  chapters 12 (VALU) and 13 (GDS/GLOBAL); encodings produced by LLVM 23.1.7
  `llvm-mc -mcpu=gfx90c`.
* `v0` initial work-item id and SGPR order (user SGPRs first, then Work-Group
  Id X when `TGID_X_EN`): LLVM AMDGPUUsage "AMDGPU Initial Kernel Execution
  State" (Packed Work-Item ID Method; SGPR Register Set Up Order).

## Licences of the references

* Linux kernel `gc_9_0_offset.h`, `gc_9_0_sh_mask.h`, `gfx_v9_0.c`: AMD
  MIT-style permission notice in each file (the kernel as a whole is
  GPL-2.0; only the documented register/sequence facts are used here).
* IGT (`amd_dispatch.c`, `amd_dispatch_helpers.c`, `amd_shaders.c`,
  `amd_PM4.h`): MIT.
* Mesa (`radv_cmd_buffer.c`, `radv_shader.c`, `ac_gpu_info.c`): MIT.
* LLVM documentation and `llvm-mc`: Apache-2.0 WITH LLVM-exception
  (development-time assembler only).
* ROCm/hrx-system `docs/reference/amd/gpu/pm4/dispatch.md`: Apache-2.0.
* "Vega" 7nm Shader ISA (AMD, 26 Nov 2019): AMD reference document, cited
  only; no text or tables copied.
