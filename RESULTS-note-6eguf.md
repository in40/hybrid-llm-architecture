# Results note — registration 6eguf (hybrid attention confirmatory, protocol v7)

**Date:** 2026-12-03 · **Arms:** A0 dense baseline vs A1 GDN 3:1 hybrid, 3 seeds (42/123/456), 155M, fp32 as registered.

## Primary outcome (BPB)

| | A0 | A1 | per-seed rel. gain |
|---|---|---|---|
| BPB clean | 0.9182 / 0.9184 / 0.9198 | 0.8963 / 0.8967 / 0.8984 | 2.385% / 2.363% / 2.327% |
| BPB masked | 1.0244 / 1.0242 / 1.0260 | 1.0015 / 1.0017 / 1.0040 | ~2.1–2.2% |

Mean paired relative gain **2.36%**, 95% CI **[2.28%, 2.43%]**, s_d = 0.00025 (n=3; expansion-to-n=5 criterion not triggered). BPB improvement: **supported**.

## Registered gate (composite)

| condition | result | pass |
|---|---|---|
| CI-lower(rel BPB) ≥ 1% | [2.28%, 2.43%] | ✅ |
| FLOPs within ±0.5% | residual −0.02% | ✅ |
| throughput ≥ 0.90× | **0.843×** (sustained symmetric, torch.compile both arms) | ❌ |
| VRAM ≤ 1.10× | 0.795× | ✅ |
| V-B veto | uninformative (see below) | ✅ (non-rejecting) |

**Composite verdict: H1 NOT supported** — the language-modeling gain is real and robust, but the GDN 3:1 arm fails the registered throughput floor (0.843× vs required ≥0.90×). Per protocol this is reported as-is; no gate was amended.

## V-B downstream veto

Benchmark frozen **before any A1 scoring** (sha256 `3e0d46fb4767d3a2579ade5c9ec9aabb997be30e0f831c78d57fde38e87fd326`, 428 items, 8 cells). Scoring: frozen scorer `vb_score.py` (greedy, 96 tokens, prompt `{span}\n\nВопрос: {q}\nОтвет:`; prompts >1952 tokens left-truncated, question preserved).

- A0 mean F1 = **0.0273** (per seed: 0.0332 / 0.0265 / 0.0220)
- A1 mean F1 = **0.0329** (per seed: 0.0306 / 0.0332 / 0.0348)
- Baseline mean F1 ≤ 0.05 → registered criterion marks the veto **uninformative**: 155M base models answer by text continuation, not instruction-following (exact-match ≈ 0). The instrument cannot detect a >2% degradation at this scale; veto neither triggered nor cleared.

### Documented deviations (V-B construction; no protocol amendment)
1. V-B assembled after primary BPB results were known (timing deviation, noted at freeze).
2. Cell quota: obligations/long 49/50 (source pool exhausted; shortfall recorded in manifest).
3. Double annotation 73 pairs, first-pass Cohen's κ = 0.094 (< 0.6 target): second annotator accepted 111/112 without applying the QC guide; all 15 disagreements (primary=reject) adjudicated per QC guide, primary upheld; no second wave (resource constraint). Recorded in `vb_manifest.json`.

## Files
`analysis_verdict.json` (machine verdict) · `vb/vb_manifest.json` + `vb_final.jsonl` (frozen benchmark) · `THROUGHPUT-FINDING-draft.md` (narrative) · code/data to be pushed to `in40/hybrid-llm-architecture`.
