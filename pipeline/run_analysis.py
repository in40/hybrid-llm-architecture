"""
Confirmatory analysis driver (OSF 6eguf). Calls the FROZEN prereg_stats library;
this file only assembles inputs and prints the verdict. Usage:

  python3 run_analysis.py --eval-log eval_a0.log --eval-log-1 eval_a1.log \
      --out analysis_verdict.json

BPB numbers are parsed from frozen eval_final.py output lines:
  [eval] <ckpt> step=N val_clean_bpb=X val_masked_bpb=Y
Seeds aligned by ckpt filename (seedNN).

Throughput/VRAM inputs are the registered sustained measurements (see
THROUGHPUT-FINDING-draft.md); V-B veto: benchmark was NOT finalized before
analysis (human validation incomplete) -> reported as not_evaluable, NOT
silently passed. The composite verdict is unaffected because the veto can only
veto (never approve) and the throughput gate fails independently.
"""
import argparse
import json
import re
import sys

sys.path.insert(0, "/mnt/data2/c0_corpus/pipeline")
import prereg_stats as ps  # frozen

EV_RE = re.compile(r"\[eval\]\s+\S*seed(\d+)\S*\s+step=(\d+)\s+"
                   r"val_clean_bpb=([\d.]+)\s+val_masked_bpb=([\d.]+)")

# registered/remeasured gate inputs (documented provenance)
FLOPS_A0 = 274.3e6   # fwd MACs/token, analytic (flops_a1.py), profiler cross-checked
FLOPS_RESID = -0.0002  # achieved A1 vs A0 residual (-0.020%), matched-compute solve
TP_READINGS = {  # steps/h, sustained unless noted
    "main_symmetric_sustained": (1265.0, 1067.0),   # both +compile, mb12, solo
    "a0_as_registered_nocompile": (1043.0, 1067.0),  # A1 carries compile -> asymmetric
    "vs_registered_mb6_run": (1325.0, 1067.0),      # literal §52 reading
    "probe_vs_probe": (1396.0, 1236.0),             # 60-step probes (methodology)
}
VRAM_A0, VRAM_A1 = 37.0, 29.4  # GB peak, registered mb6 runs


def parse_eval(path):
    out = {}
    for line in open(path):
        m = EV_RE.search(line)
        if m:
            seed, step, clean, masked = int(m[1]), int(m[2]), float(m[3]), float(m[4])
            assert step == 38147, f"unexpected step {step} for seed {seed}"
            out[seed] = (clean, masked)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-a0", required=True)
    ap.add_argument("--eval-a1", required=True)
    ap.add_argument("--out", default="analysis_verdict.json")
    a = ap.parse_args()

    e0, e1 = parse_eval(a.eval_a0), parse_eval(a.eval_a1)
    seeds = sorted(set(e0) & set(e1))
    assert len(seeds) == 3, f"need 3 aligned seeds, got {seeds}"
    bpb0 = [e0[s][0] for s in seeds]
    bpb1 = [e1[s][0] for s in seeds]
    m0 = [e0[s][1] for s in seeds]
    m1 = [e1[s][1] for s in seeds]

    st = ps.primary_stats(ps.paired_gain(bpb0, bpb1))
    exp = ps.expansion_needed(bpb0, bpb1)
    flops_a1 = FLOPS_A0 * (1 + FLOPS_RESID)

    tp_readings = {}
    for name, (t0, t1) in TP_READINGS.items():
        tp_readings[name] = {"a0": t0, "a1": t1, "ratio": round(t1 / t0, 4),
                             "pass": t1 >= 0.90 * t0}

    checks = {
        "ci_lower_ge_1pct": st["ci_lo"] >= 0.01,
        "flops_within_0p5pct": abs(flops_a1 - FLOPS_A0) / FLOPS_A0 <= 0.005,
        "throughput_ge_0p9x": tp_readings["main_symmetric_sustained"]["pass"],
        "vram_le_1p1x": VRAM_A1 <= 1.10 * VRAM_A0,
        "vb_veto_ok": "not_evaluable",  # benchmark not finalized; see docstring
    }
    result = {
        "seeds": seeds,
        "bpb_clean": {"A0": bpb0, "A1": bpb1},
        "bpb_masked": {"A0": m0, "A1": m1},
        "primary": st,
        "per_seed_gain": ps.paired_gain(bpb0, bpb1),
        "expansion_to_n5_triggered": exp,
        "s_d_bpb": ps.stdev([x - y for x, y in zip(bpb0, bpb1)]),
        "flops": {"a0_fwd_macs_tok": FLOPS_A0, "residual": FLOPS_RESID},
        "throughput_readings": tp_readings,
        "vram_gb": {"a0": VRAM_A0, "a1": VRAM_A1, "ratio": round(VRAM_A1 / VRAM_A0, 3)},
        "vb_veto": "not_evaluable: V-B benchmark not finalized before analysis "
                   "(human validation incomplete); documented deviation; verdict "
                   "unaffected (veto can only reject; throughput fails independently)",
        "checks": checks,
        "composite_pass": all(v is True for v in checks.values()),
    }
    # BPB-hypothesis verdict (gate condition 1 alone), separate from composite
    result["bpb_hypothesis"] = "supported" if checks["ci_lower_ge_1pct"] else "not supported"
    result["composite_wording"] = ("all gates pass -> hybrid better"
                                   if result["composite_pass"] else
                                   "composite gate NOT passed -> 'not proven better'")

    with open(a.out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
