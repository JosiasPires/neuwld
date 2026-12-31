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
| `COMPUTE_PGM_RSRC1` | `0x0e12` -> `0x212`; blend_region `0x000C0084`: VGPRS=4 (20 VGPRs, granularity 4), SGPRS=2 (24 SGPRs, `(n-1)/8`), FLOAT_MODE=0xC0; blend_scaled `0x000C0092`: VGPRS=18 (76 VGPRs for v0..v72), same SGPRS/FLOAT_MODE | `gc_9_0_sh_mask.h` field shifts; radv `radv_shader.c` `S_00B228_SGPRS((num_sgprs - 1) / 8)` and `radv_shader.h` `radv_shader_encode_vgprs` `(num_vgprs-1)/4`; IGT `0x000C0041` (same with SGPRS=1) |
| `COMPUTE_PGM_RSRC2` | `0x0e13` -> `0x213`; `0xA0`: USER_SGPR=16 (bits 5:1), TGID_X_EN=1 (bit 7) | `gc_9_0_sh_mask.h`; LLVM AMDGPUUsage "Kernel Descriptor" `USER_SGPR_COUNT` / `ENABLE_SGPR_WORKGROUP_ID_X` |
| `COMPUTE_NUM_THREAD_X/Y/Z` | `0x0e07..0x0e09` -> `0x207..0x209`; 64, 1, 1 | `gc_9_0_offset.h`; IGT `amdgpu_dispatch_write2hw()` |
| `COMPUTE_RESOURCE_LIMITS` | `0x0e15` -> `0x215`; 0 | `gc_9_0_offset.h`; IGT `amd_dispatch.c` |
| `COMPUTE_USER_DATA_0..15` | `0x0e40..0x0e4f` -> `0x240..0x24f`; user SGPRs s0..s15 | `gc_9_0_offset.h`; LLVM AMDGPUUsage "Only allow 16 user SGPRs for compute on GFX9+"; IGT writes at `0x240`/`0x244` |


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

## blend_scaled.comp.s (Phase 4)

Bilinear scaling with the exact transform/filter/coordinates of
`wld_blend_scaled()`'s pixman path (`scaled_transform()` in
`wld-private.h` and `pixman.c:renderer_blend_scaled`):

* Transform: `scale_x = src.width/dst.width`, `scale_y =
  src.height/dst.height`, `offset_x = src.x + scale_x/2 - 0.5`,
  `offset_y = src.y + scale_y/2 - 0.5`; fixed 16.16 via
  `pixman_double_to_fixed` (truncation, `pixman.h:132`).  For a clip
  rectangle, the shader starts at the local destination offset
  `lx = clip.x - dst.x`, `ly = clip.y - dst.y` and computes
  `x0 = sx*lx + tx + ((sx*0x8000 + 0x8000) >> 16)` (the affine
  `pixman_transform_point_31_16_3d` rounding, `pixman-matrix.c:338-385`),
  then `x_fixed = x0 + i*sx`, `y_fixed = y0 + j*sy`.
* Filter: `x1 = x_fixed - 0x8000`, `distx = (x1 >> 9) & 0x7f`,
  `sx1 = x1 >> 16`, `sx2 = sx1 + 1`; same for y (pixman
  `bits_image_fetch_pixel_bilinear_32`, `pixman-bits-image.c:97-143`, and
  `pixman_fixed_to_bilinear_weight` with `BILINEAR_INTERPOLATION_BITS=7`,
  `pixman-inlines.h:85-89`).  Bilinear weights use the 64-bit
  `bilinear_interpolation` formula (`pixman-inlines.h:129-172`):
  `dx=2*distx`, `dy=2*disty`, `w00=(256-dx)(256-dy)`,
  `w10=dx(256-dy)`, `w01=(256-dx)dy`, `w11=dx*dy`; each channel is
  `(tl*w00 + tr*w10 + bl*w01 + br*w11) >> 16`, done in 32-bit integer
  arithmetic (sums stay below 2^24).  Out-of-bounds samples are zero;
  in-bounds XRGB source samples get alpha `0xff` (pixman
  `bits_image_fetch_bilinear_no_repeat_8888` `top_mask`/`bottom_mask`,
  `pixman-fast-path.c:2487-2700`).  The resulting premultiplied pixel is
  composited with the same pixman `MUL_UN8` OVER formula as
  `blend_region.comp.s`.
* ABI: `s0:1` dst pointer, `s2:3` src pointer, `s4` dst pitch, `s5` src
  pitch, `s6` clip width, `s7` src width, `s8` src height, `s9` flags
  (bit0 src XRGB), `s10` x0, `s11` y0, `s12` sx, `s13` sy, `s14/s15`
  unused, `s16/s17` work-group X/Y.  One thread per destination pixel,
  64-thread workgroups, 2D grid; `COMPUTE_PGM_RSRC1 = 0x000c0092`
  (VGPRS=18 => 76 VGPRs for v0..v72, SGPRS=2, FLOAT_MODE=0xC0).
* Cache policy: `glc slc` on every global load/store, same as
  `blend_region.comp.s`.
* Test: `test/scaled-test.c` compares the target buffer with a direct
  pixman reference using the same transform/filter/clip; ARGB
  destinations compare all 32 bits, XRGB destinations compare RGB with
  mask `0x00ffffff`.  Cases cover up/down scaling, fractional source
  rectangles, target/renderer clipping, source edges, odd sizes, 1x1,
  all ARGB/XRGB source/destination combinations, and the
  `WLD_AMDGPU_COMPUTE=0` fallback.


### Cache policy (Phase 3)

Every `global_load_dword` / `global_store_dword` in `blend_region.comp.s`
carries `glc slc`.  Origin: Vega 7nm ISA section 8.1.10 ("GLC Bit
Explained") and the GLOBAL instruction field table (SLC bit 17: "System
level coherent: bypass L2 cache"; GLC bit 16: loads miss L1, stores are
write-through).  Loads miss L1 and L2, stores write through L1 and miss L2,
so the compute blend is coherent with CPU writes into the cached GTT shadow
and with SDMA fills/copies on the same memory without explicit cache
flushes.  `test/blend-test.c` was rerun after adding the modifiers with the
same zero-difference result.

**Rejected alternative (measured):** replacing `glc slc` with the default
cache policy plus `PACKET3_ACQUIRE_MEM` invalidation/writeback after every
dispatch (and one at the start of each compute batch) was also implemented
and tested.  The packet and payload are exactly kernel
`gfx_v9_0_emit_mem_sync()` (`gfx_v9_0.c` lines 5726-5741; `soc15d.h` lines
392-423): opcode `0x58`, count 5, `CP_COHER_CNTL=0x28c40000`
(`SH_ICACHE_ACTION_ENA<<29 | SH_KCACHE_ACTION_ENA<<27 | TC_ACTION_ENA<<23 |
TCL1_ACTION_ENA<<22 | TC_WB_ACTION_ENA<<18`), size `0xffffffff/0xffffff`,
base 0, poll interval `0x0a`; the GFX9 compute ring uses this helper as
`.emit_mem_sync`/`.emit_pipeline_sync` (`gfx_v9_0.c` lines 7772/7783).
All coherence tests passed (`blend_test` 15/15, `compute_blend_test` 14/14
compute + 12/12 fallback, `amdgpu_backend_test` 14/14, `amdgpu_dmabuf_test`
12/12), but `blend_bench` was not faster: at 64x64/256x256/800x600/1920x1080
ARGB the fence median was 72/96/270/1464 us versus 66/82/253/1191 us with
`glc slc`; the extra cache-flush packets cost more than the L1/L2 caching
saved.  The change was reverted and the `glc slc` policy kept.

### Backend integration (Phase 3)

Dispatches are serialized with a CS_PARTIAL_FLUSH event write after each
DISPATCH_DIRECT (`PKT3_EVENT_WRITE 0x46`, payload `0x00000407` =
`EVENT_TYPE(7)|EVENT_INDEX(4)`), the same sequence kernel
`gfx_v9_0_do_edc_gpr_workarounds()` writes on `compute_ring[0]`
(`gfx_v9_0.c:4856-4857`); `soc15d.h:295-296,311` gives the field shifts and
`EVENT_INDEX__CS_PARTIAL_FLUSH=4`.  Without it two overlapping dispatches in
one IB were observed to race (`many_sources` mismatch), because the command
processor may overlap dispatches.

`amdgpu.c` embeds `blend_region.bin.h` and, on GFX9 Renoir/gfx90c (family
RV, external rev 0x91, compute ring 9.0), queues one DISPATCH_DIRECT per clip
rectangle on the compute ring by default; `WLD_AMDGPU_COMPUTE=0` disables
it and other GPUs never use it.  SDMA and compute batches are kept in
program order: switching engines submits the open IB, each submission carries
`AMDGPU_CHUNK_ID_DEPENDENCIES` for the previous one, and every BO used
(source, destination, shadow, shader and IB) is in the BO list.  Any
unsupported format, disabled/broken engine, timeout or area under 128x128
takes `wld_blend_region_cpu()` (pixman); `blend_scaled` uses the same
default and a 128x128 minimum.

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
