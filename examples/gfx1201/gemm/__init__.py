"""The gfx1201 GEMM family (D = A W^T): skeletons, weight formats, epilogues and their host side.

Two skeletons (skinny for decode-sized M, dense past it), weight formats as parts, one cost model
for the planner. The user API: weight.pack (or a converter) and api.linear.
"""
