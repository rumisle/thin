"""Some instructions as a gfx1201 has them. ``python -m tests.emu.ops --chip`` runs all."""

from tests.emu import ops
from tests.emu.known import known


def test_as_the_chip():
    wrong = ops.beside_chip(
        "v_div_|v_fma_f|s_mul|ds_max|_tr_b64|v_subrev|s_load_b|v_dot2_|v_cndmask"
    )
    assert not {cause: wrong[cause][:3] for cause in wrong.keys() - known("ops")}
