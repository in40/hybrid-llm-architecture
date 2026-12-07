# Applied track results (2026-12-07)

- dataset: 673 archive photos, human-verified (624 ok / 21 fixed / 28 skip incl E-errors); holdout = every 5th by sharpness, n=129, never trained on
- full-frame FT3 (6k steps, lr 2e-4): sys .884 dia .791 pulse .558 triple .535
- band models: dia .953, pulse .837 (alone)
- TTA combined v2 (fresh sys-band, wider pulse window 0.52-1.0): sys .992 dia .992 pulse .977 TRIPLE .961 (was .907)
- vs synthetic-only baseline triple .016 (57x); vs first fine-tune .816; vs TTA on old 49-holdout .898 (harder, larger holdout now)
- pipeline: bp_finetune.py -> bp_pulse.py --target {dia,pulse} --band ... -> bp_tta.py
