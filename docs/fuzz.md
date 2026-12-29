# What the fuzzer found and nobody has worked on

`uv run tests/fuzz.py [seconds] [processes] [first seed]` compares this core with the old one. A seed belongs to one
target, `TARGETS[seed % 3]`, and gives the same program again while `tests/fuzz.py` stays as it was in `ec36248`.

## More VGPRs than the old core (2026-12-29)

About one program in 15,000, and always has been: 311 of 4,418,308 in two hours (288 of them take 3 more, 15 take 4, 5
take 5 and 3 take 7), then 34 of 455,964 in half an hour on a later `main`. All those below are of gfx1201, the first
that each run found of a number. Seed 15007266 gives the same 23 against 20 on every commit tried from
`df36f16` to `ec36248`.

| Seed | More |
|---|---|
| 11009724 | 3 |
| 11870244 | 4 |
| 13743627 | 5 |
| 13866795 | 7 |
| 15007266 | 3 |
| 15077121 | 7 |
| 15117525 | 4 |
| 15189339 | 5 |

## Accepted by this core alone

Nine programs whose only wait for a load is inside `b.loop(3, peel=1)`. That loop always runs, so they are right.
