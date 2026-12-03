"""
V-B scorer: run each FINAL checkpoint over frozen vb_final.jsonl, greedy decode,
score against gold. Write BEFORE any scoring (freeze rule). Deterministic.

Prompt template (fixed):  "{span}\n\nВопрос: {question}\nОтвет:"
Greedy, max_new=96.

Per-item score by gold type:
  spans  -> token-level F1 (SQuAD-style, multiset) of each gold span vs the
            generated continuation; item score = mean over gold spans.
  bool   -> 1.0 iff parsed answer (да/нет, истина/ложь, true/false, применимо/
            неприменимо, выполнено/не выполнено) equals gold value; else 0.
  label  -> 1.0 iff parsed "противоречит"/"не противоречит" equals gold.
mean F1 (veto input) = mean of per-item scores over ALL items; per-cell and
exact-match/accuracy reported alongside.

Usage (crawler):
  python3 vb_score.py --vb vb_final.jsonl --config pipeline/c0_config.yaml \
      --ckpt ckpt/c0_seed42_final.pt --out vb_scores_a0_s42.json
"""
import argparse
import json
import re
import unicodedata

ROOT = "/mnt/data2/c0_corpus"


def norm(s):
    s = s.lower().replace("ё", "е")
    s = "".join(c for c in unicodedata.normalize("NFKD", s)
                if not unicodedata.combining(c))
    s = re.sub(r"[^a-zа-я0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def toks(s):
    return norm(s).split()


def token_f1(ref, hyp):
    r, h = toks(ref), toks(hyp)
    if not r or not h:
        return 0.0
    from collections import Counter
    cr, ch = Counter(r), Counter(h)
    tp = sum(min(cr[k], ch[k]) for k in cr)
    if tp == 0:
        return 0.0
    p, rc = tp / len(h), tp / len(r)
    return 2 * p * rc / (p + rc)


def parse_bool(text):
    t = norm(text)
    if re.search(r"\bне выполнено|\bне применимо|\bнет\b|\bложь\b|\bfalse\b", t[:200]):
        return False
    if re.search(r"\bда\b|\bистина\b|\btrue\b|\bвыполнено\b|\bприменимо\b", t[:200]):
        return True
    return None


def parse_label(text):
    t = norm(text)
    if re.search(r"не противореч", t[:200]):
        return "consistent"
    if re.search(r"противореч", t[:200]):
        return "contradicts"
    return None


def score_item(gold, gen):
    gt = gold.get("type")
    if gt == "spans":
        vals = gold.get("value") or []
        if not vals:
            return 0.0, 0.0
        f1s = [token_f1(v, gen) for v in vals]
        em = 1.0 if all(norm(v) in norm(gen) for v in vals) else 0.0
        return sum(f1s) / len(f1s), em
    if gt == "bool":
        parsed = parse_bool(gen)
        return (1.0 if parsed == gold.get("value") else 0.0), 0.0
    if gt == "label":
        parsed = parse_label(gen)
        return (1.0 if parsed == gold.get("value") else 0.0), 0.0
    return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vb", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=96)
    a = ap.parse_args()

    import torch
    import yaml
    from tokenizers import Tokenizer
    from model_backend import LLaMA
    cfg = yaml.safe_load(open(a.config))
    tok = Tokenizer.from_file(f"{ROOT}/tokenizer_50k.json")
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    model = LLaMA(cfg).to("cuda")
    sd = ck["model"]
    # plain<->compiled bridge
    tgt_pref = any(k.startswith("_orig_mod.") for k in model.state_dict())
    src_pref = any(k.startswith("_orig_mod.") for k in sd)
    if tgt_pref and not src_pref:
        sd = {"_orig_mod." + k: v for k, v in sd.items()}
    elif src_pref and not tgt_pref:
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()

    items = [json.loads(l) for l in open(a.vb) if l.strip()]
    special = set(tok.token_to_id(t) for t in
                  ["<|endoftext|>", "", ""])
    ctx = int(cfg.get("context_length", 2048))
    max_prompt = ctx - a.max_new  # left-truncate fragment, keep question tail
    n_trunc = 0
    results = []
    for it in items:
        prompt = f"{it['span']}\n\nВопрос: {it['question']}\nОтвет:"
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) > max_prompt:
            ids = ids[-max_prompt:]
            n_trunc += 1
        cur = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            for _ in range(a.max_new):
                logits = model(cur)[0, -1]
                nxt = int(logits.argmax())
                if nxt in special:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=1)
        gen = tok.decode(cur[0, len(ids):].tolist(), skip_special_tokens=True)
        sc, em = score_item(it["gold"], gen)
        results.append({"id": it["id"], "cell": it["cell"], "bucket": it["bucket"],
                        "score": sc, "exact": em, "gen": gen[:300]})
        if len(results) % 50 == 0:
            print(f"[vb-score] {len(results)}/{len(items)}", flush=True)

    mean_f1 = sum(r["score"] for r in results) / len(results)
    per_cell = {}
    for r in results:
        per_cell.setdefault(f"{r['cell']}/{r['bucket']}", []).append(r["score"])
    out = {"ckpt": a.ckpt.split("/")[-1], "n": len(results),
           "n_prompt_truncated": n_trunc,
           "mean_f1": mean_f1,
           "exact_match": sum(r["exact"] for r in results) / len(results),
           "per_cell_mean_f1": {k: sum(v) / len(v) for k, v in sorted(per_cell.items())},
           "items": results}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("ckpt", "n", "mean_f1", "exact_match")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
