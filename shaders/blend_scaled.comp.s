; blend_scaled.comp.s -- GFX9 compute path for wld_blend_scaled():
; bilinear scaling with the same transform, filter and OVER arithmetic as
; pixman 0.46.4 (see shaders/README.md for provenance).
;
; Target gfx90c, 64-thread workgroups, 2D grid x = wgid_x*64+tid_x, y = wgid_y.
; User SGPR ABI (COMPUTE_USER_DATA_0..15):
;   s0:1  destination pointer of pixel (0,0) of this clip rectangle
;   s2:3  source pointer of pixel (0,0) of the source image
;   s4    destination pitch in bytes
;   s5    source pitch in bytes
;   s6    clip rectangle width in pixels
;   s7    source image width in pixels
;   s8    source image height in pixels
;   s9    flags: bit0 = source is XRGB8888
;   s10   source fixed x (16.16) for clip pixel i=0
;   s11   source fixed y (16.16) for clip pixel j=0
;   s12   transform scale x (16.16, positive)
;   s13   transform scale y (16.16, positive)
;   s14,s15 unused
;   s16,s17 work-group id X/Y (TGID_X_EN | TGID_Y_EN)
;
; Coordinates: x1 = x0 + i*sx; y1 = y0 + j*sy; sample coordinate x1-0x8000;
; sx1 = x1>>16, distx = (x1>>9)&0x7f (pixman_fixed_to_bilinear_weight with
; BILINEAR_INTERPOLATION_BITS=7, pixman-inlines.h); bilinear weights
; w00=(256-2dx)(256-2dy), w10=2dx(256-2dy), w01=(256-2dx)2dy, w11=2dx*2dy,
; each channel = (sum of sample*weight) >> 16 (pixman bilinear_interpolation,
; SIZEOF_LONG > 4 branch).  Out-of-bounds samples are 0; XRGB source samples
; inside the image get alpha 0xff.  The resulting premultiplied pixel is
; composited OVER the destination with the exact pixman MUL_UN8 formula.
;
; Cache policy: same as blend_region.comp.s: GLC=1|SLC=1 on every global
; access (coherent with CPU/SDMA without explicit flushes).
	.text
	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx90c"

	; local x = wgid_x*64 + tid_x; mask lanes x >= width
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshl_add_u32 v0, s16, 6, v0
	v_mov_b32_e32 v1, s6
	v_cmp_lt_u32_e32 vcc, v0, v1
	s_and_b64 exec, exec, vcc

	; local y = wgid_y
	v_mov_b32_e32 v2, s17

	; x_fixed = s10 + x*s12; y_fixed = s11 + y*s13
	v_mul_lo_u32 v3, v0, s12
	v_add_u32_e32 v3, s10, v3
	v_mul_lo_u32 v4, v2, s13
	v_add_u32_e32 v4, s11, v4

	; x1 = x_fixed - 0x8000; y1 = y_fixed - 0x8000
	v_add_u32_e32 v5, 0xffff8000, v3
	v_add_u32_e32 v6, 0xffff8000, v4

	; distx = (x1 >> 9) & 0x7f; disty = (y1 >> 9) & 0x7f
	v_ashrrev_i32_e32 v7, 9, v5
	v_and_b32_e32 v7, 0x7f, v7
	v_ashrrev_i32_e32 v8, 9, v6
	v_and_b32_e32 v8, 0x7f, v8

	; sx1 = x1 >> 16; sy1 = y1 >> 16; sx2 = sx1+1; sy2 = sy1+1
	v_ashrrev_i32_e32 v9, 16, v5
	v_ashrrev_i32_e32 v10, 16, v6
	v_add_u32_e32 v11, 1, v9
	v_add_u32_e32 v12, 1, v10

	; weights
	v_lshlrev_b32_e32 v13, 1, v7		; dx = 2*distx
	v_lshlrev_b32_e32 v14, 1, v8		; dy = 2*disty
	v_sub_u32_e32 v15, 0x100, v13		; nx = 256-dx
	v_sub_u32_e32 v16, 0x100, v14		; ny = 256-dy
	v_mul_lo_u32 v17, v15, v16		; w00
	v_mul_lo_u32 v18, v13, v16		; w10
	v_mul_lo_u32 v19, v15, v14		; w01
	v_mul_lo_u32 v20, v13, v14		; w11

	; constants and source bounds
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0xffffffff
	v_mov_b32_e32 v23, s7			; src_w
	v_mov_b32_e32 v24, s8			; src_h
	v_add_u32_e32 v25, 0xffffffff, v23	; src_w-1
	v_add_u32_e32 v26, 0xffffffff, v24	; src_h-1

	; clamp sample coordinates into the source image for the loads
	v_max_i32_e32 v27, 0, v9
	v_min_i32_e32 v27, v25, v27		; sx1c
	v_max_i32_e32 v28, 0, v11
	v_min_i32_e32 v28, v25, v28		; sx2c
	v_max_i32_e32 v29, 0, v10
	v_min_i32_e32 v29, v26, v29		; sy1c
	v_max_i32_e32 v30, 0, v12
	v_min_i32_e32 v30, v26, v30		; sy2c

	; validity masks: (uint)sx < src_w && (uint)sy < src_h
	v_cmp_lt_u32_e32 vcc, v9, v23
	v_cndmask_b32_e32 v31, v21, v22, vcc	; mx1
	v_cmp_lt_u32_e32 vcc, v11, v23
	v_cndmask_b32_e32 v32, v21, v22, vcc	; mx2
	v_cmp_lt_u32_e32 vcc, v10, v24
	v_cndmask_b32_e32 v33, v21, v22, vcc	; my1
	v_cmp_lt_u32_e32 vcc, v12, v24
	v_cndmask_b32_e32 v34, v21, v22, vcc	; my2
	v_and_b32_e32 v35, v31, v33		; mask_tl
	v_and_b32_e32 v36, v32, v33		; mask_tr
	v_and_b32_e32 v37, v31, v34		; mask_bl
	v_and_b32_e32 v38, v32, v34		; mask_br

	; byte offsets of the four samples
	v_lshlrev_b32_e32 v39, 2, v27
	v_lshlrev_b32_e32 v40, 2, v28
	v_mul_lo_u32 v41, v29, s5
	v_mul_lo_u32 v42, v30, s5
	v_add_u32_e32 v43, v39, v41		; tl offset
	v_add_u32_e32 v44, v40, v41		; tr offset
	v_add_u32_e32 v45, v39, v42		; bl offset
	v_add_u32_e32 v46, v40, v42		; br offset

	global_load_dword v47, v43, s[2:3] glc slc
	global_load_dword v48, v44, s[2:3] glc slc
	global_load_dword v49, v45, s[2:3] glc slc
	global_load_dword v50, v46, s[2:3] glc slc
	s_waitcnt vmcnt(0)

	; alpha 0xff for in-bounds XRGB source samples
	v_mov_b32_e32 v51, s9
	v_and_b32_e32 v51, 1, v51
	v_sub_u32_e32 v51, 0, v51
	v_lshlrev_b32_e32 v51, 24, v51		; 0xff000000 if src_xrgb else 0
	v_or_b32_e32 v47, v47, v51
	v_or_b32_e32 v48, v48, v51
	v_or_b32_e32 v49, v49, v51
	v_or_b32_e32 v50, v50, v51
	v_and_b32_e32 v47, v47, v35
	v_and_b32_e32 v48, v48, v36
	v_and_b32_e32 v49, v49, v37
	v_and_b32_e32 v50, v50, v38

	; bilinear: channel A
	v_lshrrev_b32_e32 v53, 24, v47
	v_lshrrev_b32_e32 v54, 24, v48
	v_lshrrev_b32_e32 v55, 24, v49
	v_lshrrev_b32_e32 v56, 24, v50
	v_mul_lo_u32 v53, v53, v17
	v_mul_lo_u32 v54, v54, v18
	v_mul_lo_u32 v55, v55, v19
	v_mul_lo_u32 v56, v56, v20
	v_add_u32_e32 v53, v53, v54
	v_add_u32_e32 v55, v55, v56
	v_add_u32_e32 v53, v53, v55
	v_lshrrev_b32_e32 v53, 16, v53
	v_lshlrev_b32_e32 v52, 24, v53

	; channel G
	v_lshrrev_b32_e32 v53, 8, v47
	v_and_b32_e32 v53, 0xff, v53
	v_lshrrev_b32_e32 v54, 8, v48
	v_and_b32_e32 v54, 0xff, v54
	v_lshrrev_b32_e32 v55, 8, v49
	v_and_b32_e32 v55, 0xff, v55
	v_lshrrev_b32_e32 v56, 8, v50
	v_and_b32_e32 v56, 0xff, v56
	v_mul_lo_u32 v53, v53, v17
	v_mul_lo_u32 v54, v54, v18
	v_mul_lo_u32 v55, v55, v19
	v_mul_lo_u32 v56, v56, v20
	v_add_u32_e32 v53, v53, v54
	v_add_u32_e32 v55, v55, v56
	v_add_u32_e32 v53, v53, v55
	v_lshrrev_b32_e32 v53, 16, v53
	v_lshlrev_b32_e32 v53, 8, v53
	v_or_b32_e32 v52, v52, v53

	; channel R
	v_lshrrev_b32_e32 v53, 16, v47
	v_and_b32_e32 v53, 0xff, v53
	v_lshrrev_b32_e32 v54, 16, v48
	v_and_b32_e32 v54, 0xff, v54
	v_lshrrev_b32_e32 v55, 16, v49
	v_and_b32_e32 v55, 0xff, v55
	v_lshrrev_b32_e32 v56, 16, v50
	v_and_b32_e32 v56, 0xff, v56
	v_mul_lo_u32 v53, v53, v17
	v_mul_lo_u32 v54, v54, v18
	v_mul_lo_u32 v55, v55, v19
	v_mul_lo_u32 v56, v56, v20
	v_add_u32_e32 v53, v53, v54
	v_add_u32_e32 v55, v55, v56
	v_add_u32_e32 v53, v53, v55
	v_lshrrev_b32_e32 v53, 16, v53
	v_lshlrev_b32_e32 v53, 16, v53
	v_or_b32_e32 v52, v52, v53

	; channel B
	v_and_b32_e32 v53, 0xff, v47
	v_and_b32_e32 v54, 0xff, v48
	v_and_b32_e32 v55, 0xff, v49
	v_and_b32_e32 v56, 0xff, v50
	v_mul_lo_u32 v53, v53, v17
	v_mul_lo_u32 v54, v54, v18
	v_mul_lo_u32 v55, v55, v19
	v_mul_lo_u32 v56, v56, v20
	v_add_u32_e32 v53, v53, v54
	v_add_u32_e32 v55, v55, v56
	v_add_u32_e32 v53, v53, v55
	v_lshrrev_b32_e32 v53, 16, v53
	v_or_b32_e32 v52, v52, v53

	; destination pixel
	v_lshlrev_b32_e32 v57, 2, v0
	v_mul_lo_u32 v58, v2, s4
	v_add_u32_e32 v57, v57, v58
	global_load_dword v58, v57, s[0:1] glc slc
	s_waitcnt vmcnt(0)

	; OVER: exact pixman MUL_UN8/UN8_rb_ADD_UN8_rb with src=v52, dst=v58
	v_not_b32_e32 v59, v52
	v_lshrrev_b32_e32 v59, 24, v59		; a_inv
	v_and_b32_e32 v60, 0x00ff00ff, v58
	v_mul_lo_u32 v60, v60, v59
	v_add_u32_e32 v60, 0x00800080, v60
	v_lshrrev_b32_e32 v61, 8, v60
	v_and_b32_e32 v61, 0x00ff00ff, v61
	v_add_u32_e32 v60, v60, v61
	v_lshrrev_b32_e32 v60, 8, v60
	v_and_b32_e32 v60, 0x00ff00ff, v60
	v_lshrrev_b32_e32 v62, 8, v58
	v_and_b32_e32 v62, 0x00ff00ff, v62
	v_mul_lo_u32 v62, v62, v59
	v_add_u32_e32 v62, 0x00800080, v62
	v_lshrrev_b32_e32 v63, 8, v62
	v_and_b32_e32 v63, 0x00ff00ff, v63
	v_add_u32_e32 v62, v62, v63
	v_lshrrev_b32_e32 v62, 8, v62
	v_and_b32_e32 v62, 0x00ff00ff, v62
	v_and_b32_e32 v64, 0x00ff00ff, v52
	v_add_u32_e32 v60, v60, v64
	v_lshrrev_b32_e32 v65, 8, v60
	v_and_b32_e32 v65, 0x00010001, v65
	v_lshlrev_b32_e32 v66, 8, v65
	v_sub_u32_e32 v65, v66, v65
	v_or_b32_e32 v60, v60, v65
	v_and_b32_e32 v60, 0x00ff00ff, v60
	v_lshrrev_b32_e32 v64, 8, v52
	v_and_b32_e32 v64, 0x00ff00ff, v64
	v_add_u32_e32 v62, v62, v64
	v_lshrrev_b32_e32 v65, 8, v62
	v_and_b32_e32 v65, 0x00010001, v65
	v_lshlrev_b32_e32 v66, 8, v65
	v_sub_u32_e32 v65, v66, v65
	v_or_b32_e32 v62, v62, v65
	v_and_b32_e32 v62, 0x00ff00ff, v62
	v_lshlrev_b32_e32 v62, 8, v62
	v_or_b32_e32 v72, v60, v62

	global_store_dword v57, v72, s[0:1] glc slc
	s_waitcnt vmcnt(0)
	s_endpgm
