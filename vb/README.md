# V-B — downstream benchmark (frozen)

Frozen before any A1 V-B scoring (freeze rule). Manifest: `vb_manifest.json`
(vb_final sha256 `3e0d46fb4767d3a2579ade5c9ec9aabb997be30e0f831c78d57fde38e87fd326`,
428 items, 8 cells = 4 tasks × 2 length buckets).

## Contents
- `vb_final.jsonl` — frozen benchmark (validated cards; fixed_gold applied where decision=fix)
- `vb_manifest.json` — freeze record: quotas, shortfall (obligations/long 49/50), double-annotation
  stats (73 pairs, first-pass κ=0.094, 15 disagreements adjudicated per QC guide, primary upheld)
- `decisions.jsonl` — append-only annotation log (who/when/decision/fixed_gold; last wins)
- `prescreen.jsonl` — LLM triage verdicts (advisory queue-sort only; never used for accept/reject)
- `validate_ui2.py` — validation web UI (2 logins, double-sample by id-hash, QC guide with all
  defect classes)
- `vb_freeze.py` — freeze: quota check, Cohen κ, sha256 manifest (`--allow-shortfall`, `--adjudication-note`)
- `vb_score.py` — frozen scorer: prompt `{span}\n\nВопрос: {q}\nОтвет:`, greedy, 96 new tokens;
  spans→token-F1 (SQuAD-style), bool/label→parsed match; prompts >1952 tokens left-truncated
  (question preserved), count recorded per run
- `vb_prescreen.py` — pre-screen tool (local flash-next; triage only)
- `vb_apply_fixes.py` — records the 4 chat-adjudicated fixes/re-decisions (audit trail)
- `scores/` — per-checkpoint results (6 files: A0/A1 × seeds 42/123/456)

## Result
A0 mean F1 = 0.0273, A1 mean F1 = 0.0329 → baseline ≤ 0.05 → registered veto criterion:
**uninformative** (155M base models answer by continuation, not instruction-following).
The veto neither triggered nor cleared; composite verdict unaffected (throughput fails independently).
