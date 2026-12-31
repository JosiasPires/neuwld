; fill.comp.s -- Phase 1 of the GFX9 compute path: fill a buffer with one dword.
;
; Target: AMD GFX9, assembled for gfx90c (AMD Renoir/Cezanne, device 0x164c).
; The kernel driver is gfx_v9_0 with GC IP 9.0 and SDMA 4.0; Mesa identifies
; this GPU as CHIP_RENOIR (ac_gpu_info.c, FAMILY_RV) / gfx90c.
; Workgroup: 64 threads (COMPUTE_NUM_THREAD_X = 0x40), 1D grid.
; Register ABI (we program COMPUTE_PGM_RSRC2 and COMPUTE_USER_DATA_* directly):
;   s0:1  destination 64-bit virtual address (byte)
;   s2    fill dword
;   s3..s15 unused (zero)
;   s16   workgroup id X, first system SGPR after 16 user SGPRs
;         (PGM_RSRC2.USER_SGPR = 16, TGID_X_EN = 1)
;
; Instruction provenance (Vega 7nm ISA, 26 Nov 2019):
;   V_AND_B32_E32     VOP1 opcode 0x26  (p. "V_AND_B32")
;   V_LSHL_ADD_U32    VOP3 opcode 0x1fd, D.u = (S0.u << S1.u[4:0]) + S2.u
;   V_LSHLREV_B32     VOP1 opcode 0x18, D.u = S1.u << S0.u[4:0]
;   V_MOV_B32_E32     VOP1 opcode 0x01
;   GLOBAL_STORE_DWORDX4 GLOBAL opcode 0x1f (31), untyped buffer store 4 dwords
;   S_WAITCNT         SOPP opcode 0x0c
;   S_ENDPGM          SOPP opcode 0x01
; Register semantics: LLVM AMDGPUUsage "AMDGPU Initial Kernel Execution
; State" (v0 work-item id; SGPR Register Set Up Order: Work-Group Id X after
; the user SGPRs).  Encodings: LLVM 23.1.7 llvm-mc for gfx90c.
;
; Assemble (dev time only; see shaders/assemble.sh):
;   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx90c -filetype=obj -o fill.o fill.comp.s
;   llvm-objcopy -O binary --only-section=.text fill.o fill.bin
	.text
	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx90c"

	; v0 holds the work-item id; on GFX9 with packed IDs bits 9:0 are tid_x
	; (with unpacked IDs v0 is tid_x itself, so the mask is valid either way)
	v_and_b32_e32 v0, 0x3ff, v0
	; linear item = wgid_x * 64 + tid_x (s16 = Work-Group Id X)
	v_lshl_add_u32 v0, s16, 6, v0
	v_lshlrev_b32_e32 v0, 4, v0         ; byte offset = item * 16
	v_mov_b32_e32 v1, 0                 ; high 32 bits of the 64-bit address
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s2
	v_mov_b32_e32 v4, s2
	v_mov_b32_e32 v5, s2
	global_store_dwordx4 v0, v[2:5], s[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
