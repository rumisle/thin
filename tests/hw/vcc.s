// Does an RDNA 4 chip read the old vcc_lo? Counts for each lane how often it did, in 100,000 rounds.
//
//   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj -o chip.o vcc.s
//   ld.lld -shared -o chip.co chip.o
//
// Two kernels that differ in one wait. Launch one workgroup of 32, with a buffer of 32 u32.
// `waits` must leave zeros. What `loose`, with the wait LLVM gives, leaves is the answer.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.amdhsa_code_object_version 6

.macro kernel name, wait
.text
.globl \name
.p2align 8
.type \name,@function
\name:
  s_load_b64 s[2:3], s[0:1], 0
  v_and_b32_e32 v0, 0x3ff, v0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_mov_b32 s4, 100000
.L\name:
  // The old mask, no lane: written, done, and read by a VALU.
  v_cmp_ne_u32_e32 vcc_lo, v0, v0
  s_wait_alu depctr_va_vcc(0)
  v_cndmask_b32_e32 v3, 1, v2, vcc_lo
  // The new mask, every lane, and a write of the other half.
  v_cmp_eq_u32_e32 vcc_lo, v0, v0
  s_mov_b32 vcc_hi, s4
  s_wait_alu \wait
  v_cndmask_b32_e32 v3, 1, v2, vcc_lo
  v_add_nc_u32_e32 v1, v1, v3
  s_sub_u32 s4, s4, 1
  s_cmp_lg_u32 s4, 0
  s_cbranch_scc1 .L\name
  s_wait_kmcnt 0
  v_lshlrev_b32_e32 v0, 2, v0
  global_store_b32 v0, v1, s[2:3]
  s_endpgm
.size \name, .-\name

.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel \name
  .amdhsa_kernarg_size 8
  .amdhsa_user_sgpr_count 2
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_wavefront_size32 1
  .amdhsa_next_free_sgpr 8
  .amdhsa_next_free_vgpr 4
.end_amdhsa_kernel
.endm

kernel loose, depctr_sa_sdst(0)
kernel waits, "depctr_sa_sdst(0) depctr_va_vcc(0)"

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.target: amdgcn-amd-amdhsa--gfx1201
amdhsa.kernels:
  - .name: loose
    .symbol: loose.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 4
    .max_flat_workgroup_size: 32
    .args: [{.name: out, .address_space: global, .offset: 0, .size: 8, .value_kind: global_buffer}]
  - .name: waits
    .symbol: waits.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 4
    .max_flat_workgroup_size: 32
    .args: [{.name: out, .address_space: global, .offset: 0, .size: 8, .value_kind: global_buffer}]
...
.end_amdgpu_metadata
