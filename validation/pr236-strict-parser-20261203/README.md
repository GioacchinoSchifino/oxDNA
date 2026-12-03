# oxDNA PR #236 — isolated strict ANM parsing validation

Code-only follow-up: [600f7839](https://github.com/GioacchinoSchifino/oxDNA/commit/600f7839d888a14b6e9c2374b8c5a06d0fb4facf). Upstream tested: [0047339d](https://github.com/lorenzo-rovigatti/oxDNA/commit/0047339dd4907c2790468f24d4433840c268f248). Reference strict parser: `c71ebf1e343169bd878b0fb08b5e7adb5bee6e94`.

## Reproduce

From this directory, run `python3 run_compare.py` on Linux with GCC and/or Clang. It builds isolated probes and regenerates `results.json` and `directed_results.csv`. The six probe files and recorded `run.log` (five source files plus the log), and bundled parser header are identical by Git blob hash to the locally tested versions. The runner verifies the bundled parser hash before testing. With both compilers present it covers 16 build configurations and four rounding modes in the C locale. Outputs are classifications and exact binary64 bit patterns.

## Observed results

Original run: GCC 14.2 and Clang 17; 3,548 distinct context/token cases × 16 configurations × four rounding modes = 227,072 differential comparisons with the previous strict parser, zero candidate differences. 744 independent nearest-rounding expectations passed. See `run.log`. These counts include repetitions across configurations and modes.

| Input / context | Upstream 0047339d | Candidate strict mode |
| --- | --- | --- |
| `1e309`, nearest, fast-math | Returns infinity | Rejects |
| `1e39`, nearest, number=float | Returns infinity | Rejects |
| Cosine `1.00000001`, nearest, number=float | Rounds to 1 before bounds check | Rejects |
| `+1`, `.5`, `1.`, `001` | Rejects previously accepted decimal forms | Accepts |
| `1abc` | Rejects | Rejects |

The strict overload keeps the new one-argument lexical_cast unchanged, uses the vendored parser's C-locale libc conversion path, validates complete finite decimal tokens and range before narrowing, and preserves double precision in ANM. It depends on the vendored helper; if that dependency changes, rerun these tests. The one-argument path is intentionally not hardened for unrelated callers. The added overload may affect external code taking an untyped function address. No new CI workflow is proposed.

## Scope and limitations

The probes use actual function bodies and the copied ANM cosine bounds check, but substitute the engine's number alias and exception class. They are NOT full-engine or CUDA tests, do not exercise complete input-file parsing, and do not certify GPU behavior. Locale C only. Full-repository clone was blocked by DNS in the environment where the tests were run. Full CPU builds and integration/MD/CUDA regression tests of this exact candidate remain outstanding. Earlier engine runs on a different base do not count as validation here. Upstream's CPU quick and CUDA build checks passed, but were not run on this candidate.

This branch holds review evidence only; cherry-pick the code-only commit above rather than merging these validation artifacts. Source excerpts are subject to oxDNA's GPLv3 license (root `LICENSE`); the copied `fast_double_parser.h` retains its Apache 2.0 license (see `src/extern/fast_double_parser/LICENSE`).
