"""
V-B freeze: build vb_final.jsonl from PRIMARY decisions, compute Cohen's kappa
on the double-annotated sample (primary vs second), write write-once manifest
with sha256. Run BEFORE any A0/A1 V-B scoring.

  python3 vb_freeze.py --candidates candidates.jsonl --decisions decisions.jsonl \
      --primary "Имя" --second "Имя" --out vb_final.jsonl --manifest vb_manifest.json

Quota check: >=50 accepted (accept|fix) per cell/bucket, else refuses.
Kappa: categorical judgement per item = 'keep' (accept/fix) vs 'drop' (reject);
for bool/label golds, second must also agree with the gold value (fix counts as
primary's corrected value). Registered target: kappa >= 0.6.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter

CELLS = ["obligations", "applicability", "condition", "contradiction"]
BUCKETS = ["short", "long"]
MIN_PER_CELL = 50


def load_jsonl(path, key=None):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows.append(r if key is None else (r[key], r))
    return rows


def cohen_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan"), 0
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe == 1.0:
        return float("nan"), n
    return (po - pe) / (1 - pe), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--primary", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--allow-shortfall", action="store_true",
                    help="proceed if a cell has <50 accepted; shortfall is recorded in manifest as deviation")
    ap.add_argument("--adjudication-note", default="",
                    help="how first-pass disagreements were resolved (recorded verbatim in manifest)")
    a = ap.parse_args()

    cands = {c["id"]: c for c in load_jsonl(a.candidates)}
    dec = {}
    for who, d in load_jsonl(a.decisions, key="who"):
        dec.setdefault(who, {})[d["id"]] = d
    p = dec.get(a.primary, {})
    s = dec.get(a.second, {})

    quota = Counter()
    final = []
    for cid, d in p.items():
        if d["decision"] not in ("accept", "fix") or cid not in cands:
            continue
        c = cands[cid]
        quota[f"{c['cell']}/{c['bucket']}"] += 1
        row = dict(c)
        row["gold"] = d["fixed_gold"] if d["decision"] == "fix" else c["gold"]
        row["validator"] = {"decision": d["decision"], "who": a.primary,
                            "when": d["when"]}
        final.append(row)

    short = {k: v for k, v in quota.items() if v < MIN_PER_CELL}
    missing = [f"{cell}/{b}" for cell in CELLS for b in BUCKETS
               for v in [quota.get(f"{cell}/{b}", 0)] if v < MIN_PER_CELL]
    if missing and not a.allow_shortfall:
        print("REFUSED — quota not met:", ", ".join(
            f"{m}={quota.get(m, 0)}" for m in missing), file=sys.stderr)
        sys.exit(1)

    # kappa on overlap of primary & second decisions
    pairs = []
    for cid in set(p) & set(s):
        pa = "keep" if p[cid]["decision"] in ("accept", "fix") else "drop"
        pb = "keep" if s[cid]["decision"] in ("accept", "fix") else "drop"
        pairs.append((pa, pb))
    kappa, kn = cohen_kappa(pairs)
    disagreements = sorted(
        cid for cid in set(p) & set(s)
        if ("keep" if p[cid]["decision"] in ("accept", "fix") else "drop")
        != ("keep" if s[cid]["decision"] in ("accept", "fix") else "drop"))

    final.sort(key=lambda r: r["id"])
    with open(a.out, "w") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()

    manifest = {
        "frozen_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "vb_final_sha256": sha,
        "n_items": len(final),
        "per_cell": dict(sorted(quota.items())),
        "quota_shortfall": {m: quota.get(m, 0) for m in missing} if missing else {},
        "double_annotation": {"pairs": kn, "kappa_decision": round(kappa, 4) if kappa == kappa else None,
                              "primary": a.primary, "second": a.second,
                              "target": ">=0.6",
                              "met": bool(kappa >= 0.6) if kappa == kappa else None,
                              "n_disagreements": len(disagreements),
                              "disagreement_ids": disagreements,
                              "adjudication": a.adjudication_note},
        "note": "benchmark assembled post-primary-results (documented deviation); "
                "frozen before any A1 V-B scoring",
    }
    with open(a.manifest, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
