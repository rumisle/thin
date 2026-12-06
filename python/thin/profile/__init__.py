"""Hardware perf counters and SQ thread traces of a launch.

The device (device.py) runs a launch on a ROCm runtime queue of thin's own
(thin.runtime.hsa) with PM4 command buffers (pm4.py) around its dispatch, built from a target
family's register table and sequences (gfx12.py); drm.py queries the GPU's render node.
"""
