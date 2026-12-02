# A kernel reading and writing a data symbol through a pointer in .data:
# linked as a shared object, the pointer is an R_AMDGPU_RELATIVE64
# relocation and the s_getpc + rel32 pair resolves at link time (its high
# half a literal 0). Rebuilt by tools/emu_fixtures.sh.
	.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
	.amdhsa_code_object_version 5
	.text
	.globl	globals
	.p2align	8
	.type	globals,@function
globals:
	s_load_b64 s[2:3], s[0:1], 0x0
	s_getpc_b64 s[4:5]
	s_add_co_u32 s4, s4, table_ptr@rel32@lo+4
	s_add_co_ci_u32 s5, s5, table_ptr@rel32@hi+12
	s_load_b64 s[4:5], s[4:5], 0x0
	v_lshlrev_b32_e32 v1, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v2, v1, s[4:5]
	s_wait_loadcnt 0x0
	global_store_b32 v1, v2, s[2:3]
	v_mov_b32 v3, 0
	v_mov_b32 v4, 7
	global_store_b32 v3, v4, s[4:5] offset:128
	s_endpgm
.Lfunc_end0:
	.size	globals, .Lfunc_end0-globals

	.data
	.p2align	3
	.globl	table_ptr
	.protected	table_ptr
	.type	table_ptr,@object
	.size	table_ptr, 8
table_ptr:
	.quad	table
	.globl	table
	.protected	table
	.type	table,@object
	.p2align	4
table:
	.rept 33
	.long	0
	.endr
	.size	table, 132

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel globals
		.amdhsa_kernarg_size 8
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_wavefront_size32 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 8
		.amdhsa_float_denorm_mode_32 3
	.end_amdhsa_kernel
	.text
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space: global
        .offset: 0
        .size: 8
        .value_kind: global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 8
    .max_flat_workgroup_size: 64
    .name: globals
    .private_segment_fixed_size: 0
    .sgpr_count: 8
    .symbol: globals.kd
    .vgpr_count: 8
    .wavefront_size: 32
amdhsa.target: amdgcn-amd-amdhsa--gfx1201
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
