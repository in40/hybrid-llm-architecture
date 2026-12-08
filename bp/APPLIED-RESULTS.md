# Applied track results (2026-12-07)

- dataset: 673 archive photos, human-verified (624 ok / 21 fixed / 28 skip incl E-errors); holdout = every 5th by sharpness, n=129, never trained on
- full-frame FT3 (6k steps, lr 2e-4): sys .884 dia .791 pulse .558 triple .535
- band models: dia .953, pulse .837 (alone)
- TTA combined v2 (fresh sys-band, wider pulse window 0.52-1.0): sys .992 dia .992 pulse .977 TRIPLE .961 (was .907)
- vs synthetic-only baseline triple .016 (57x); vs first fine-tune .816; vs TTA on old 49-holdout .898 (harder, larger holdout now)
- pipeline: bp_finetune.py -> bp_pulse.py --target {dia,pulse} --band ... -> bp_tta.py

## Diagnostic week (08.12)

- memorization curve A0 (bidir, lr1e-3, 3k steps): n=64 loss .0001/triple 1.0 | n=128 .383/.344 | n=256 1.238/0 | n=512 1.431/0 -> SHARP CLIFF, capacity not the explanation
- A0-param i=670 (16.361M): does NOT fit 10k at lr 3e-4 or 1e-3 (loss ~1.33, per-value 0) -> H1 (capacity) dead
- A1 lr 6e-4: pulse collapses (per-value [.94,.81,.06], triple .062 vs .938 @3e-4) -> per-arm lr selection confirmed
- real-247 symmetric: all A0 variants ~0; A1@6e-4 sys .146 (< .251 @3e-4)
- applied single-pass (no TTA): sys .884 dia .992 pulse .969 triple .853 (deploy-compatible; TTA dev .961 pending fresh-test confirmation)
- next: A0 stack audit (attention init/logit scale, patch-embed norm, 2x-budget slow-convergence test) — BLOCKER for RQ1 claims
