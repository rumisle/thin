"""The gfx1201 GEMM family (D = A W^T): skeletons, weight formats, epilogues and their host side.

Two skeletons (skinny for decode-sized M, dense past it), weight formats as parts, one cost model
for the planner. The user API: weight.pack (or a converter) and api.linear.
"""


def grid_of(contract, args: dict) -> tuple:
    """The grid a kernel is written for: ceil(args[arg] / div) mul for each (arg, div, mul, cap).

    It is at most cap, if that is not 0. A contract may be a function of the arguments too. A
    smaller grid would leave a part of D unwritten.
    """
    if callable(contract):
        return tuple(contract(args))
    grid = [(-(-args[arg] // div) * mul, cap) for arg, div, mul, cap in contract]
    return tuple(min(g, cap) if cap else g for g, cap in grid)


PLANES = ("SA", "SB", "SZ", "H", "GS", "B2", "GRID", "DS", "BIAS", "R")
"""The family's pointers: a host leaves out those that its kernel does not take."""


def host_of(contract, names, check=None, derived=None):
    """The host of a kernel with these arguments, which launches its contract's grid.

    An argument given as None is not given. ``check(args)`` may refuse the call, and
    ``derived(args)`` gives the arguments that the caller does not name.
    """

    def host(bind, **given):
        args = {n: v for n, v in given.items() if v is not None and (n in names or n not in PLANES)}
        if check is not None:
            check(args)
        if derived is not None:
            args |= derived(args)
        return bind(grid_of(contract, args), args)

    return host


def fits(builder, **params) -> bool:
    """Whether a builder's kernel fits the registers."""
    import thin
    from thin.errors import AssignError

    try:
        thin.compile(builder, **params)
    except AssignError:
        return False
    return True
