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

## Fresh one-shot test (08.12, batch 3, frozen pipeline)

- frame-level: sys .842 dia .908 pulse .483 TRIPLE .408 (49/120) — dev .961 was inflated by holdout adaptation (reviewer confirmed)
- composition: 120 frames = only 5 independent measurements (bursts 46/43/18/12/1) — effective n=5
- per-measurement frame-correct share: (122,81,90) 28% | (118,86,96) 47% | (132,94,87) 56% | (128,85,88) 50% | (118,66,96) 0% -> 3/5 measurements >=50%
- failure mode: pulse wrong SYSTEMATICALLY within a session (90->97 all session, 87->82) — band window by fixed bbox fractions misplaces on different framing; fix = row localization via projection profile (dev-cycle change, fresh test stays frozen)
- requirement for final §13 number: 30+ independent measurements (different times/people/devices), not more frames

## A0p 120k verdict (08.12 evening)

- A0p i=670, 120k steps (6x A1 budget): train loss 0.000 (memorized), val per-value [0.06, 0, 0], real-247 ~0.01
- 60k checkpoint: loss 0.507, val [0, 0.19, 0] — plateau broken but no generalization
- A0 pos-std 0.1: no effect (1.33); A0 i=1536 20k full-data: plateau (1.29) — earlier 'wide MLP fits' was 512-memorization only
- VERDICT for RQ1: not 'slow' — 'dense memorizes without generalizing'; hybrid converges AND generalizes at 20k; framing: convergence+generalization at matched compute, with identical regularization config caveat

## Batch 4 frozen fresh test (§13) — assembled 10.12

- 140 frames (morning archive 73 + afternoon 67, no exact dups), VLM-labeled + human-verified 140/140
- **44 independent measurements** (unique human-confirmed (sys,dia,pulse) triples; ≥30 target met)
- 1 frame unreadable (2026-12-10 14-48-20.jpg, no screen found) → skip; 139 scored frames
- 0 AM↔PM triple collisions (morning device-memory reads and afternoon measurements are disjoint)
- 15 triples have >1 frame (multi-angle shots of one measurement = within-measurement variance, counted as ONE coin)
- fresh_test.json (140 names) + fresh_test_dups.json frozen locally + on crawler; model untouched
- measurement counting rule (post-reviewer correction): independent = distinct on-screen VALUES, not time gaps
- final §13 number computed ONLY after night band retrain + stack hash freeze (11.12)
