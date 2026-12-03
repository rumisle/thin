"""Two warnings about global buffers.

``buffer_range_short`` (``checks={"buffer_range": "report"}``): a buffer access past its
descriptor's num_records whose address still lies in the same allocation. Legal (a read gives
zero), but usually a size truncated or computed short.

``uninitialized_read`` on a fresh buffer (passed by size, named in ``unwritten``, or
``Memory.alloc(fresh=True)``): the first read of a byte nothing wrote since it was allocated."""

from __future__ import annotations

import numpy as np

from tests.test_emu_codeobject import build
from thin.emu.codeobject import CodeObject

ARGS2 = ((0, 8, "global_buffer"), (8, 8, "global_buffer"))
HEAD = (
    "\ts_load_dwordx4 s[4:7], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n\ts_waitcnt lgkmcnt(0)\n"
)


def _kernel(body, args=ARGS2, kernarg_size=16):
    co = CodeObject.read(
        build("k", body + "\ts_endpgm", target="gfx950", args=args, kernarg_size=kernarg_size)
    )
    return co.kernel("k")


def _raw(records):
    """s[8:11]: a raw descriptor of argument 0 with num_records bytes."""
    return (
        "\ts_mov_b32 s8, s4\n\ts_and_b32 s9, s5, 0xffff\n"
        f"\ts_mov_b32 s10, {records}\n\ts_mov_b32 s11, 0x00027000\n"
    )


def _kinds(run, kind):
    return [f for f in run.findings if f.kind == kind]


# lane l loads dword l of argument 0 and stores it to argument 1
LOAD = (
    "\tbuffer_load_dword v2, v1, s[8:11], 0 offen\n\ts_waitcnt vmcnt(0)\n"
    "\tglobal_store_dword v1, v2, s[6:7]\n\ts_waitcnt vmcnt(0)\n"
)
REPORT = {"buffer_range": "report"}


def test_a_read_past_num_records_inside_the_allocation_is_reported_once():
    x = np.arange(64, dtype=np.uint32) + 1  # 256 bytes, the descriptor covers 128
    out = np.zeros(64, np.uint32)
    run = _kernel(HEAD + _raw(128) + LOAD).launch(grid=1, block=64, args=[x, out], checks=REPORT)
    found = _kinds(run, "buffer_range_short")
    assert len(found) == 1
    f = found[0]
    assert "past the descriptor's num_records (128)" in f.message
    assert f.detail.offset == 128 and f.site.lanes == 1 << 32
    assert out[:32].tolist() == x[:32].tolist() and (out[32:] == 0).all()


def test_no_report_when_off_when_exact_or_past_the_allocation():
    x = np.arange(64, dtype=np.uint32)
    out = np.zeros(64, np.uint32)
    k = _kernel(HEAD + _raw(128) + LOAD)
    assert not _kinds(k.launch(grid=1, block=64, args=[x, out]), "buffer_range_short")
    exact = _kernel(HEAD + _raw(256) + LOAD)
    assert not _kinds(
        exact.launch(grid=1, block=64, args=[x, out], checks=REPORT), "buffer_range_short"
    )
    # x is 64 bytes: lanes 16.. are past num_records and past x's allocation too
    small = np.arange(16, dtype=np.uint32)
    run = _kernel(HEAD + _raw(64) + LOAD).launch(grid=1, block=64, args=[small, out], checks=REPORT)
    assert not _kinds(run, "buffer_range_short")


COPY = (  # out[l] = scratch[l] (argument 1 -> argument 0)
    "\tglobal_load_dword v2, v1, s[6:7]\n\ts_waitcnt vmcnt(0)\n"
    "\tglobal_store_dword v1, v2, s[4:5]\n\ts_waitcnt vmcnt(0)\n"
)


def test_reading_a_buffer_passed_by_size_is_an_uninitialized_read():
    out = np.zeros(64, np.uint32)
    run = _kernel(HEAD + COPY).launch(grid=1, block=64, args=[out, 256])
    found = _kinds(run, "uninitialized_read")
    assert len(found) == 1
    assert "that nothing wrote since the buffer was allocated" in found[0].message
    assert found[0].detail.bytes == 256


def test_what_the_kernel_stored_first_is_not_an_uninitialized_read():
    body = HEAD + "\tglobal_store_dword v1, v0, s[6:7]\n\ts_waitcnt vmcnt(0)\n" + COPY
    out = np.zeros(64, np.uint32)
    run = _kernel(body).launch(grid=1, block=64, args=[out, 256])
    assert not _kinds(run, "uninitialized_read")
    assert out.tolist() == list(range(64))


def test_an_atomic_into_an_output_named_unwritten_reads_it():
    body = HEAD + "\tglobal_atomic_add v1, v0, s[4:5]\n\ts_waitcnt vmcnt(0)\n"
    out = np.zeros(64, np.uint32)  # a zeroed output: fine
    k = _kernel(body)
    assert not _kinds(k.launch(grid=1, block=64, args=[out, None]), "uninitialized_read")
    run = k.launch(grid=1, block=64, args=[np.zeros(64, np.uint32), None], unwritten=["arg0", 0])
    found = _kinds(run, "uninitialized_read")
    assert len(found) == 1 and found[0].message.count("an atomic reads") == 1


def test_a_fresh_buffer_counts_host_writes():
    k = _kernel(HEAD + COPY)
    mem = k.co.memory
    b = mem.alloc("scratch", 256, fresh=True)
    b.write(0, np.arange(32, dtype=np.uint32))  # the first 128 bytes
    out = np.zeros(64, np.uint32)
    run = k.launch(grid=1, block=64, args=[out, b])
    found = _kinds(run, "uninitialized_read")
    assert len(found) == 1 and found[0].detail.offset == 128 and found[0].detail.bytes == 128


def test_a_descriptor_over_part_of_an_allocation_or_its_rounding_is_not_reported():
    out = np.zeros(64, np.uint32)
    # base 128 bytes into x (one expert's rows, a slice): masking past its range is on purpose
    body = HEAD + "\ts_add_u32 s4, s4, 0x80\n\ts_addc_u32 s5, s5, 0\n" + _raw(64) + LOAD
    x = np.arange(64, dtype=np.uint32)
    run = _kernel(body).launch(grid=1, block=64, args=[x, out], checks=REPORT)
    assert not _kinds(run, "buffer_range_short")
    # a 4-byte buffer is a 16-byte allocation: the rounding holds no data
    one = np.array([5], np.uint32)
    run = _kernel(HEAD + _raw(4) + LOAD).launch(grid=1, block=64, args=[one, out], checks=REPORT)
    assert not _kinds(run, "buffer_range_short")
