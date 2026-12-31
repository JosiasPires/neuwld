; blend_region.comp.s -- Phase 2 of the GFX9 compute path: premultiplied
; ARGB OVER for one rectangle, pixel-identical to pixman's
; fast_composite_over_8888_8888 / pixman-sse2's composite_over.
;
; Target: GFX9 assembled for gfx90c (Renoir/Cezanne), 64 threads per
; workgroup, 2D grid: x = wgid_x*64 + tid_x, y = wgid_y.
; Register ABI (programmed via COMPUTE_USER_DATA_* and PGM_RSRC2):
;   s0:1  destination pointer of pixel (0,0) of the rectangle (64-bit VA)
;   s2:3  source pointer of pixel (0,0) of the rectangle (64-bit VA)
;   s4    destination pitch in bytes
;   s5    source pitch in bytes
;   s6    rectangle width in pixels
;   s7    flags: bit0 = source is XRGB8888, bit1 = destination is XRGB8888
;   s8..s15 unused (zero)
;   s16   workgroup id X, s17 workgroup id Y (TGID_X_EN | TGID_Y_EN)
;
; Pixel formula (pixman-combine32.h, MUL_UN8 + UN8_rb_ADD_UN8_rb):
;   a_inv = (~src >> 24) & 0xff
;   out_c = min(255, src_c + ((dst_c * a_inv + 0x80 + ((dst_c*a_inv + 0x80) >> 8)) >> 8))
; for the four bytes (A,R,G,B); R/B and A/G are done together in 16-bit
; lanes exactly like pixman's UN8_rb_MUL_UN8 / UN8_rb_ADD_UN8_rb.
; XRGB source: pixman treats an x8r8g8b8 source as opaque; with an
; x8r8g8b8 destination the SSE2 fast path sse2_composite_copy_area
; (pixman-sse2.c, PIXMAN_STD_FAST_PATH OVER x8r8g8b8 -> x8r8g8b8) copies
; the raw 32-bit word, while with an a8r8g8b8 destination the general
; path converts the source to alpha 0xff.  Both cases are reproduced.
;
; Instruction provenance: Vega 7nm ISA chapters 12/13 (VALU, GLOBAL, SOPP);
; encodings from LLVM 23.1.7 llvm-mc -mcpu=gfx90c.  See shaders/README.md.
;
; Cache policy: global loads/stores use the default cache policy (no GLC/SLC
; bypass) and amdgpu.c brackets every dispatch with ACQUIRE_MEM cache
; invalidation/writeback packets (SH_ICACHE/SH_KCACHE/TC/TCL1/TC_WB), the
; sequence kernel gfx_v9_0_emit_mem_sync() uses on the compute ring.  This
; keeps compute coherent with CPU writes to the cached GTT shadow and with
; SDMA fills/copies while letting L1/L2 cache the blend traffic.
	.text
	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx90c"

	; x = wgid_x * 64 + tid_x; lanes with x >= width are disabled
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshl_add_u32 v0, s16, 6, v0
	v_mov_b32_e32 v1, s6
	v_cmp_lt_u32_e32 vcc, v0, v1
	s_and_b64 exec, exec, vcc

	; byte offsets: dst = y*dst_pitch + x*4, src = y*src_pitch + x*4
	v_lshlrev_b32_e32 v2, 2, v0
	v_mov_b32_e32 v3, s17
	v_mul_lo_u32 v4, v3, s4
	v_add_u32_e32 v4, v4, v2
	v_mul_lo_u32 v5, v3, s5
	v_add_u32_e32 v5, v5, v2

	global_load_dword v6, v5, s[2:3] ; src pixel
	global_load_dword v7, v4, s[0:1] ; dst pixel
	s_waitcnt vmcnt(0)

	s_bitcmp1_b32 s7, 0                  ; source is XRGB?
	s_cbranch_scc1 .Lsrc_xrgb

	; --- ARGB source: over(s, d) ---
	v_not_b32_e32 v8, v6
	v_lshrrev_b32_e32 v8, 24, v8         ; a_inv = (~src >> 24) & 0xff

	; R/B pair: mul_un8(dst, a_inv)
	v_and_b32_e32 v9, 0x00ff00ff, v7
	v_mul_lo_u32 v9, v9, v8
	v_add_u32_e32 v9, 0x00800080, v9
	v_lshrrev_b32_e32 v10, 8, v9
	v_and_b32_e32 v10, 0x00ff00ff, v10
	v_add_u32_e32 v9, v9, v10
	v_lshrrev_b32_e32 v9, 8, v9
	v_and_b32_e32 v9, 0x00ff00ff, v9

	; A/G pair:  mul_un8(dst, a_inv)
	v_lshrrev_b32_e32 v11, 8, v7
	v_and_b32_e32 v11, 0x00ff00ff, v11
	v_mul_lo_u32 v11, v11, v8
	v_add_u32_e32 v11, 0x00800080, v11
	v_lshrrev_b32_e32 v12, 8, v11
	v_and_b32_e32 v12, 0x00ff00ff, v12
	v_add_u32_e32 v11, v11, v12
	v_lshrrev_b32_e32 v11, 8, v11
	v_and_b32_e32 v11, 0x00ff00ff, v11

	; saturating add of the source R/B pair
	v_and_b32_e32 v13, 0x00ff00ff, v6
	v_add_u32_e32 v9, v9, v13
	v_lshrrev_b32_e32 v14, 8, v9
	v_and_b32_e32 v14, 0x00010001, v14
	v_lshlrev_b32_e32 v15, 8, v14
	v_sub_u32_e32 v14, v15, v14
	v_or_b32_e32 v9, v9, v14
	v_and_b32_e32 v9, 0x00ff00ff, v9

	; saturating add of the source A/G pair
	v_lshrrev_b32_e32 v13, 8, v6
	v_and_b32_e32 v13, 0x00ff00ff, v13
	v_add_u32_e32 v11, v11, v13
	v_lshrrev_b32_e32 v14, 8, v11
	v_and_b32_e32 v14, 0x00010001, v14
	v_lshlrev_b32_e32 v15, 8, v14
	v_sub_u32_e32 v14, v15, v14
	v_or_b32_e32 v11, v11, v14
	v_and_b32_e32 v11, 0x00ff00ff, v11

	v_lshlrev_b32_e32 v11, 8, v11
	v_or_b32_e32 v16, v9, v11
	global_store_dword v4, v16, s[0:1]
	s_waitcnt vmcnt(0)
	s_endpgm

.Lsrc_xrgb:
	s_bitcmp1_b32 s7, 1                  ; destination is XRGB?
	s_cbranch_scc1 .Lcopy_raw
	v_or_b32_e32 v16, 0xff000000, v6
	global_store_dword v4, v16, s[0:1]
	s_waitcnt vmcnt(0)
	s_endpgm

.Lcopy_raw:
	global_store_dword v4, v6, s[0:1]
	s_waitcnt vmcnt(0)
	s_endpgm
