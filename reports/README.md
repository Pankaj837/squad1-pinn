# `reports/` — verification run output

Generated artefacts, not hand-written. Produced by `scripts/verify_end_to_end.py`, which runs the real
`squad1` code (not a mock) against the **synthetic** files in `data/`:

* `phase3_verification.md` — human-readable run log (one section per pipeline step, PASS/FAIL, timing, output)
* `phase3_verification.json` — the same data, machine-readable

`gpu_suite.json` is separate: the output of `squad1 gpu-suite` on an RTX 3050 Laptop GPU, summarised in `docs/VERIFICATION.md`.

Regenerate:
```bash
python scripts/generate_synthetic_data.py   # if data/ doesn't exist yet
python scripts/verify_end_to_end.py
```
The chat summary given after this work ("Phase 3 — Verification") is a condensed narrative of exactly the two
`phase3_verification` files — nothing in that summary was invented separately from what these scripts actually printed.
