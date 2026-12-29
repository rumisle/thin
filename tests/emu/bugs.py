"""Small kernels with a race, a missing wait and so on, and the right ones they come from.

    uv run python -m tests.emu.bugs [old|new] [part of a title] [--show]

``bugs.txt`` holds them.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

import numpy as np

from tests.emu.emulators import Emulator, Launch, Run
from tests.emu.objects import assemble

TEXT = Path(__file__).with_suffix(".txt")
TARGETS = "gfx1201", "gfx942", "gfx950"
CDNA = TARGETS[1:]
SPOILED = "spoiled"
"""No finding: what nobody wrote holds a pattern, so that the results are not those of `out`."""
WORDS = 1024
"""Of the buffer: 256 zeros, then 0, 1, 2 and so on."""

SIZE = "b32", "dword"
# What a word is in assembly, on gfx1201 and on CDNA. `{at}` is an offset and a scope.
WORD = {
    "load": ("global_load_b32 {}, {}, s[4:5]{at}", "global_load_dword {}, {}, s[4:5]{at}"),
    "load_64": ("global_load_b64 {}, {}, s[4:5]{at}", "global_load_dwordx2 {}, {}, s[4:5]{at}"),
    "load_128": ("global_load_b128 {}, {}, s[4:5]{at}", "global_load_dwordx4 {}, {}, s[4:5]{at}"),
    "store_64": ("global_store_b64 {}, {}, s[4:5]{at}", "global_store_dwordx2 {}, {}, s[4:5]{at}"),
    "store_128": (
        "global_store_b128 {}, {}, s[4:5]{at}",
        "global_store_dwordx4 {}, {}, s[4:5]{at}",
    ),
    "store": ("global_store_b32 {}, {}, s[4:5]{at}", "global_store_dword {}, {}, s[4:5]{at}"),
    "store_8": ("global_store_b8 {}, {}, s[4:5]{at}", "global_store_byte {}, {}, s[4:5]{at}"),
    "store_16": ("global_store_b16 {}, {}, s[4:5]{at}", "global_store_short {}, {}, s[4:5]{at}"),
    "add": ("global_atomic_add_u32 {}, {}, s[4:5]{at}", "global_atomic_add {}, {}, s[4:5]{at}"),
    "fetch_add": (
        "global_atomic_add_u32 {}, {}, {}, s[4:5]{at} th:TH_ATOMIC_RETURN",
        "global_atomic_add {}, {}, {}, s[4:5]{at} sc0",
    ),
    "fetch_max": (
        "global_atomic_max_u32 {}, {}, {}, s[4:5]{at} th:TH_ATOMIC_RETURN",
        "global_atomic_umax {}, {}, {}, s[4:5]{at} sc0",
    ),
    "fetch_cas": (
        "global_atomic_cmpswap_b32 {}, {}, {}, s[4:5]{at} th:TH_ATOMIC_RETURN",
        "global_atomic_cmpswap {}, {}, {}, s[4:5]{at} sc0",
    ),
    "sload": ("s_load_b32 {}, s[4:5], {}", "s_load_dword {}, s[4:5], {}"),
    "flat_load": ("flat_load_b32 {}, {}", "flat_load_dword {}, {}"),
    "flat_store": ("flat_store_b32 {}, {}", "flat_store_dword {}, {}"),
    "scratch_load": tuple(f"scratch_load_{x} {{}}, off, off offset:{{}}" for x in SIZE),
    "scratch_store": tuple(f"scratch_store_{x} off, {{1}}, off offset:{{0}}" for x in SIZE),
    "lds_load": ("ds_load_b32 {}, {}{at}", "ds_read_b32 {}, {}{at}"),
    "lds_store": ("ds_store_b32 {}, {}{at}", "ds_write_b32 {}, {}{at}"),
    "lds_store_8": ("ds_store_b8 {}, {}{at}", "ds_write_b8 {}, {}{at}"),
    "lds_store_16": ("ds_store_b16 {}, {}{at}", "ds_write_b16 {}, {}{at}"),
    "lds_store_128": ("ds_store_b128 {}, {}{at}", "ds_write_b128 {}, {}{at}"),
    "lds_add": ("ds_add_u32 {}, {}{at}",) * 2,
    "lds_fetch_add": ("ds_add_rtn_u32 {}, {}, {}{at}",) * 2,
    "barrier": ("s_barrier_signal -1\ns_barrier_wait -1", "s_barrier"),
    "release group": ("s_wait_loadcnt 0\ns_wait_storecnt 0", "s_waitcnt vmcnt(0)"),
    "release dev": (
        "s_wait_loadcnt 0\nglobal_wb scope:SCOPE_DEV\ns_wait_storecnt 0",
        "buffer_wbl2 sc1\ns_waitcnt vmcnt(0)",
    ),
    "release sys": (
        "s_wait_loadcnt 0\nglobal_wb scope:SCOPE_SYS\ns_wait_storecnt 0",
        "buffer_wbl2 sc0 sc1\ns_waitcnt vmcnt(0)",
    ),
    "acquire sys": ("global_inv scope:SCOPE_SYS", "buffer_inv sc0 sc1"),
    "acquire group": ("global_inv scope:SCOPE_SE", ""),
    "acquire dev": ("global_inv scope:SCOPE_DEV", "buffer_inv sc1"),
    "one": ("s_mov_b32 exec, 1", "s_mov_b64 exec, 1"),
    "all": ("s_mov_b32 exec, -1", "s_mov_b64 exec, -1"),
    "mask": ("s_and_b32 exec, exec, {}", "s_and_b64 exec, exec, {}"),
    "address": (  # v[8:9], of the lanes that `{1}` and `{2}` say
        "v_mov_b32 v9, s5\nv_add_u32 v8, {2}, {1}\nv_add_co_u32 v8, vcc, s4, v8\n"
        "s_wait_alu 0xfffd\nv_add_co_ci_u32 v9, vcc, 0, v9, vcc",
        "v_mov_b32 v9, s5\nv_add_u32 v8, {2}, {1}\nv_add_co_u32 v8, vcc, s4, v8\n"
        "s_nop 1\nv_addc_co_u32 v9, vcc, 0, v9, vcc",
    ),
    "describe": tuple(
        f"s_mov_b32 s8, s4\ns_and_b32 s9, s5, 0xffff\ns_mov_b32 s10, {{}}\ns_mov_b32 s11, {word}"
        for word in ("0x31004000", "0x20000")
    ),
    "buffer_load": (
        "buffer_load_b32 {}, {}, s[8:11], null offen",
        "buffer_load_dword {}, {}, s[8:11], 0 offen",
    ),
    # In lane 0 alone, whatever is on.
    "store_one": ("one\nstore {}, {}{more}\nall",) * 2,
    # Until the word there is not 0, or is this workgroup's number.
    "spin": (".L{n}:\nfetch_add v30, v10, v10, {}, dev\nagain {n} s_cbranch_scc1 0",) * 2,
    "spin_sys": (".L{n}:\nfetch_add v30, v10, v10, {}, sys\nagain {n} s_cbranch_scc1 0",) * 2,
    "spin_until": (
        ".L{n}:\nfetch_add v30, v10, v10, {0}, dev\nwait load\nv_readfirstlane_b32 s20, v30\n"
        "s_cmp_eq_u32 s20, {1}\ns_cbranch_scc0 .L{n}",
    )
    * 2,
    "when_group_loads": ("when group {}\nload v2, v10\nwait load\nend",) * 2,
    "when_wave_loads": ("when wave {}\nload v2, v10\nwait load\nend",) * 2,
    "when_wave_lds_loads": ("when wave {}\nlds_load v2, v10\nwait lds\nend",) * 2,
    "spin_load": (".L{n}:\nload v30, v10{more}\nagain {n} s_cbranch_scc1 0",) * 2,
    "turn": (".L{n}:\nfetch_add v30, v10, v10, {}, dev\nagain {n} s_cbranch_scc0 s7",) * 2,
    # v[20:21] or v[20:23] to `{0}`, or v[24:25] or v[24:27] from there until the last is not 0.
    "tell_64": ("store_64 {0}, v[20:21], dev",) * 2,
    "tell_128": ("store_128 {0}, v[20:23], dev",) * 2,
    "tell_halves": ("store_64 {0}, v[20:21], dev\nstore_64 {0}, v[22:23], 8, dev",) * 2,
    "hear_64": (
        ".L{n}:\nload_64 v[24:25], {0}, dev\nwait load\n"
        "v_mov_b32 v30, v25\nagain {n} s_cbranch_scc1 0",
    )
    * 2,
    "hear_128": (
        ".L{n}:\nload_128 v[24:27], {0}, dev\nwait load\n"
        "v_mov_b32 v30, v27\nagain {n} s_cbranch_scc1 0",
    )
    * 2,
    "hear_halves": (
        ".L{n}:\nload_64 v[24:25], {0}, dev\nload_64 v[26:27], {0}, 8, dev\nwait load\n"
        "v_mov_b32 v30, v27\nagain {n} s_cbranch_scc1 0",
    )
    * 2,
    # From 0 to 1, by the one who finds the 0.
    "take": (".L{n}:\nfetch_cas v30, v10, v[20:21], {}, dev\nagain {n} s_cbranch_scc0 0",) * 2,
    "again": ("wait load\nv_readfirstlane_b32 s20, v30\ns_cmp_eq_u32 s20, {2}\n{1} .L{0}",) * 2,
}
SCOPES = {
    "group": ("SCOPE_SE", "sc0"),
    "dev": ("SCOPE_DEV", "sc1"),
    "sys": ("SCOPE_SYS", "sc0 sc1"),
}
COUNTERS = {
    "load": ("s_wait_loadcnt {}", "s_waitcnt vmcnt({})"),
    "store": ("s_wait_storecnt {}", "s_waitcnt vmcnt({})"),
    "lds": ("s_wait_dscnt {}", "s_waitcnt lgkmcnt({})"),
    "scalar": ("s_wait_kmcnt {}", "s_waitcnt lgkmcnt({})"),
    "flat": ("s_wait_loadcnt {0}\ns_wait_dscnt {0}", "s_waitcnt vmcnt({0}) lgkmcnt({0})"),
}
# LLVM names these otherwise on RDNA 4, or for wave32.
RENAMED = {r"\bv_(add|sub)_u32\b": r"v_\1_nc_u32", r"\b(vcc|exec)\b": r"\1_lo"}

# v0 the lane in its workgroup, v1 its bytes, v3 7, v4 v1 in the wave beside, v6 and s7 the
# workgroup, v7 and s6 the wave, v10 0, v11 1, v12 9; s[4:5] the buffer.
START = """
{load} s[4:5], s[0:1], 0
wait scalar
s_mov_b32 s7, {group}
v_readfirstlane_b32 s6, v0
s_lshr_b32 s6, s6, {shift}
v_lshlrev_b32 v1, 2, v0
v_mov_b32 v3, 7
v_xor_b32 v4, {bytes}, v1
v_mov_b32 v6, s7
v_mov_b32 v7, s6
v_mov_b32 v10, 0
v_mov_b32 v11, 1
v_mov_b32 v12, 9
"""


class Assembler:
    """Turns a section's words into a target's assembly."""

    def __init__(self, target: str, ranks: int = 1):
        self.cdna = target in CDNA
        lanes = 64 if self.cdna else 32
        self.numbers = {"lanes": lanes, "bytes": 4 * lanes}
        self.labels, self.open = 0, []
        load, group = ("s_load_dwordx2", "s2") if self.cdna else ("s_load_b64", "ttmp9")
        start = START.format(load=load, group=group, shift=lanes.bit_length() - 1, bytes=4 * lanes)
        self.out = []
        self.lines(start)
        if ranks > 1:
            self.lines(
                f"{'s_load_dword' if self.cdna else 's_load_b32'} s12, s[0:1], 8\nwait scalar"
            )

    def lines(self, text: str) -> None:
        """Adds lines of words or of assembly."""
        for line in filter(None, (x.strip() for x in text.split("\n"))):
            self.line(line)

    def line(self, line: str) -> None:
        """Adds one."""
        if line.startswith("repeat "):
            _, times, line = line.split(" ", 2)
            for n in range(int(times)):
                self.numbers["n"] = n
                self.line(line)
            return
        line = re.sub(r"\{([^}]*)\}", lambda m: str(eval(m[1], {}, self.numbers)), line)
        name, _, rest = line.partition(" ")
        args = [a.strip() for a in re.split(r",\s*(?![^\[]*\])", rest)] if rest else []
        if name == "wait" and rest != "all":
            counter, _, left = rest.partition(" ")
            self.out.append(COUNTERS[counter][self.cdna].format(left or 0))
        elif name == "when":
            what, value = rest.split()
            self.labels += 1
            self.open.append((self.labels, self.labels))
            register = {"wave": "s6", "group": "s7", "rank": "s12"}.get(what, what)
            if register.startswith("v"):
                register = "s20"
                self.out.append(f"v_readfirstlane_b32 s20, {what}")
            self.out += [f"s_cmp_eq_u32 {register}, {value}", f"s_cbranch_scc0 .L{self.labels}"]
        elif name == "else":
            other, _ = self.open.pop()
            self.labels += 1
            self.open.append((self.labels, None))
            self.out += [f"s_branch .L{self.labels}", f".L{other}:"]
        elif name == "end":
            self.out.append(f".L{self.open.pop()[0]}:")
        elif name in WORD or line in WORD:
            self.word(line if line in WORD else name, args)
        else:
            for old, new in {} if self.cdna else RENAMED.items():
                line = re.sub(old, new, line)
            self.out.append(line)

    def word(self, name: str, args: list[str]) -> None:
        """Adds what a word of ours stands for."""
        text = WORD[name][self.cdna]
        n = len(set(re.findall(r"\{(\d?)\}", text)) - {""}) or text.count("{}")
        at, more = "", args[n:]
        for x in more:
            if x in SCOPES:
                at += f" scope:{SCOPES[x][0]}" if not self.cdna else ""
                # (On CDNA an atomic's scope is what is written back, but for the system's.)
                if self.cdna and name.startswith(("load", "store")):
                    at += f" {SCOPES[x][1]}"
                elif self.cdna and x == "sys":
                    at += " sc1"
            else:
                at += f" offset:{x}"
        self.labels += "{n}" in text
        more = "".join(f", {x}" for x in more)
        if name == "again":
            args = [rest for rest in " ".join(args).split()]
        self.lines(text.format(*args, at=at, more=more, n=self.labels))


@dataclasses.dataclass
class Bug:
    """One way to run a section."""

    title: str
    target: str
    change: str
    """What makes it wrong; nothing for the right one."""
    codes: set[str]
    """One of these must be found; none, and no finding may be."""
    lines: list[str]
    waves: int = 2
    groups: int = 1
    lds: int = 0
    private: int = 0
    ranks: int = 1
    words: dict[int, int] = dataclasses.field(default_factory=dict)
    """What the buffer holds after."""

    def __str__(self) -> str:
        return f"{self.target}, {self.title}{', ' + self.change if self.change else ''}"

    def launch(self, seed: int | None = None) -> Launch:
        """Its launch, on a buffer of its own."""
        out = np.concatenate([np.zeros(256, np.uint32), np.arange(WORDS - 256, dtype=np.uint32)])
        code = Assembler(self.target, self.ranks)
        code.lines("\n".join(self.lines))
        group = self.waves * code.numbers["lanes"]
        fields = {}
        if self.private:
            fields = {"private_segment_fixed_size": self.private, "enable_private_segment": 1}
        body = "\n".join([*code.out, "s_endpgm"])
        args = ("ptr", 4) if self.ranks > 1 else ("ptr",)
        image = assemble(self.target, body, args, lds=self.lds, **fields)
        return Launch(image, [out], self.groups, group, ranks=self.ranks, seed=seed)

    def judge(self, run: Run, old: bool = False) -> str:
        """What is wrong with what an emulator says; nothing if it is right."""
        if run.refused:
            return f"not run: {run.refused.text}"
        found = "; ".join(f"{f.code}: {f.text}" for f in run.findings) or "nothing"
        wrong = {k: v for k, v in self.words.items() if run.memory[0][k] != v}
        if self.codes == {SPOILED}:
            return "" if wrong and not run.findings else f"it must compute rubbish; found {found}"
        if self.codes:
            # (The old one calls a stale read a race.)
            also = {"global-race"} if old and "stale-read" in self.codes else set()
            right = (self.codes | also) & {f.code for f in run.findings}
            return "" if right else f"{' or '.join(sorted(self.codes))} is there, found {found}"
        if run.findings:
            return f"it is right, found {found}"
        return "; ".join(f"word {k} is {run.memory[0][k]}, not {v}" for k, v in wrong.items())


def read() -> list[Bug]:
    """Every section on every target of its, right and in each way wrong."""
    out = []
    for section in TEXT.read_text().split("\n== ")[1:]:
        title, *lines = section.strip().split("\n")
        given = lines.pop(0)[1:].split() if lines[0].startswith(":") else []
        targets = [t for t in TARGETS if t in given] or TARGETS
        for target in targets:
            numbers = {"lanes": 32 if target == "gfx1201" else 64}
            settings, words = {}, {}
            for name, _, value in (g.partition("=") for g in given if "=" in g):
                if name == "finds":
                    settings[name] = value
                    continue
                value = eval(value.strip("{}"), {}, numbers)
                if name.startswith("out"):
                    words[eval(name[4:-1].strip("{}"), {}, numbers)] = value
                else:
                    settings[name] = value
            out += _ways(title, target, [x for x in lines if x], settings | {"words": words})
    return out


def _ways(title: str, target: str, lines: list[str], settings: dict) -> list[Bug]:
    """The right kernel, then one for each mark."""
    right, marks = [], []
    for line in lines:
        line, _, mark = (x.strip() for x in line.partition("!"))
        added = line.startswith("+ ")
        if mark:
            codes, _, other = (x.strip() for x in mark.partition("->"))
            codes, *only = codes.split()
            only = [t for x in only for t in (CDNA if x == "cdna" else (x,))]
            if not only or target in only:
                name = f"with `{line[2:]}`" if added else f"without `{line}`"
                name = f"`{other}` for `{line}`" if other else name
                again = sum(name == m[4].partition(" (")[0] for m in marks)
                name += f" ({again + 1})" * bool(again)
                marks.append((len(right), added, line[2:] if added else other, codes, name))
        if not added:
            right.append(line)
    finds = {settings.pop("finds")} if "finds" in settings else set()
    out = [Bug(title, target, "", finds, right, **settings)]
    for at, added, new, codes, name in marks:
        wrong = [*right[:at], *([new] if new else []), *right[at if added else at + 1 :]]
        out.append(Bug(title, target, name, set(codes.split("|")), wrong, **settings))
    return out


def judged(emulator: str, bugs: list[Bug], seeds=(None,)) -> list[tuple[Bug, Run, str]]:
    """What is wrong with what is said of each, and with one seed only if so: a seed is another
    order of the waves, which a verdict must not depend on."""
    out = []
    with Emulator(emulator) as e:
        runs = [e.launches([b.launch(seed) for b in bugs]) for seed in seeds]
    for bug, *some in zip(bugs, *runs, strict=True):
        whys = [bug.judge(run, emulator == "old") for run in some]
        why = next(filter(None, whys), "")
        if why and not all(whys):
            bad = [seed for seed, x in zip(seeds, whys, strict=True) if x]
            why = f"with seed {', '.join(map(str, bad))} of {len(seeds)}: {why}"
        out.append((bug, some[0], why))
    return out


def main() -> int:
    """Runs them, and says what an emulator gets wrong."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("emulator", nargs="?", default="new", choices=["old", "new"])
    parser.add_argument("title", nargs="?", default="")
    parser.add_argument("--seeds", type=int, default=0, help="so many orders of the waves too")
    parser.add_argument("--show", action="store_true", help="the assembly, and what is found")
    given = parser.parse_args()
    bugs = [b for b in read() if given.title.lower() in str(b).lower()]
    if given.emulator == "old":
        bugs = [b for b in bugs if b.ranks == 1]
    wrong = 0
    for bug, run, why in judged(given.emulator, bugs, [None, *range(1, given.seeds + 1)]):
        wrong += bool(why)
        if why or given.show:
            print(f"{bug}\n    {why or 'as it must be'}")
        if given.show:
            code = Assembler(bug.target, bug.ranks)
            code.lines("\n".join(bug.lines))
            print(*(f"    | {x}" for x in code.out), sep="\n")
            print(*(f"    {f.code}: {f.text}" for f in run.findings), sep="\n")
    right = sum(not b.codes for b in bugs)
    print(f"{len(bugs)} kernels, {right} of them right: {wrong} judged wrongly")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
