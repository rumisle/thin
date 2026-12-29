# What the fuzzer found and nobody has worked on

`uv run tests/fuzz.py [seconds] [processes] [first seed]` compares this core with the old one. A seed belongs to one
target, `TARGETS[seed % 3]`, and gives the same program again while `tests/fuzz.py` stays as it was in `ec36248`.

## More VGPRs than the old core (2026-12-29)

Of 4,418,308 programs in two hours 4, then of 455,964 in half an hour 34, of which 31 take 3 more: the first of
each number is below. The half hour found nothing else. All these are of gfx1201.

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
