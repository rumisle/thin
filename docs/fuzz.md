# What the fuzzer found and nobody has worked on

`uv run tests/fuzz.py [seconds] [processes] [first seed]` compares this core with the old one. A seed belongs to one
target, `TARGETS[seed % 3]`, and gives the same program again while `tests/fuzz.py` stays as it was in `ec36248`.

## More VGPRs than the old core (2026-12-29)

Eight programs of 4.4 million in two hours, then of half an hour more. All are of gfx1201.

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
