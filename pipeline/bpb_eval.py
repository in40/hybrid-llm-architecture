"""
BPB / BPC computation for C0 (TZ B1).

BPB = sum(NLL_nats) / (ln2 * total_bytes)   over NON-special target tokens.
BPC = sum(NLL_nats) / (ln2 * total_chars).
NFC-normalize text before counting bytes/chars.

This module does NOT run the model. It consumes per-token NLL (nats) produced by
a forward pass and the token->byte mapping from the tokenizer. clean vs masked
eval differ only in how the model pass is run (input token-dropout); the BPB math
is identical. Special/metadata tokens are excluded from BOTH numerator and
denominator (metadata guard B: metadata bytes not in BPB denominator).

Usage (with a real tokenizer + a nats file):
  python bpb_eval.py --tokenizer tokenizer.json \
      --nats nats.jsonl --report bpb.json
nats.jsonl: one doc per line: {"ids": [...], "nll_nats": [...]}  (same length)
"""

import json
import math
import unicodedata
import argparse
from pathlib import Path

LN2 = math.log(2.0)


def is_special(tokenizer, token_id: int) -> bool:
    try:
        return tokenizer.is_special_token(token_id)
    except Exception:
        # fallback: token string wrapped in <...>
        s = tokenizer.decode([token_id])
        return s.startswith("<") and s.endswith(">")


def token_bytes(tokenizer, token_id: int) -> int:
    s = unicodedata.normalize("NFC", tokenizer.decode([token_id]))
    return len(s.encode("utf-8"))


def token_chars(tokenizer, token_id: int) -> int:
    s = unicodedata.normalize("NFC", tokenizer.decode([token_id]))
    return len(s)


def bpb_from_doc(tokenizer, ids, nll_nats) -> dict:
    """Compute BPB/BPC for one doc, excluding special tokens."""
    assert len(ids) == len(nll_nats), "ids and nll_nats length mismatch"
    nats = 0.0
    nbytes = 0
    nchars = 0
    ntok = 0
    for tid, nl in zip(ids, nll_nats):
        if is_special(tokenizer, tid):
            continue
        nats += nl
        nbytes += token_bytes(tokenizer, tid)
        nchars += token_chars(tokenizer, tid)
        ntok += 1
    if nbytes == 0:
        return {"bpb": None, "bpc": None, "n_tokens": ntok,
                "n_bytes": 0, "n_chars": 0}
    return {
        "bpb": nats / (LN2 * nbytes),
        "bpc": nats / (LN2 * nchars) if nchars else None,
        "n_tokens": ntok,
        "n_bytes": nbytes,
        "n_chars": nchars,
        "total_nats": nats,
    }


def aggregate(doc_stats: list) -> dict:
    tot_nats = sum(d["total_nats"] for d in doc_stats if d.get("n_bytes"))
    tot_bytes = sum(d["n_bytes"] for d in doc_stats if d.get("n_bytes"))
    tot_chars = sum(d["n_chars"] for d in doc_stats if d.get("n_bytes"))
    return {
        "bpb": tot_nats / (LN2 * tot_bytes) if tot_bytes else None,
        "bpc": tot_nats / (LN2 * tot_chars) if tot_chars else None,
        "n_docs": len(doc_stats),
        "n_bytes": tot_bytes,
        "n_chars": tot_chars,
    }


def run(tokenizer_path, nats_path) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    docs = []
    with open(nats_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            docs.append(bpb_from_doc(tok, rec["ids"], rec["nll_nats"]))
    return aggregate(docs)


def _selftest():
    # Stub tokenizer: decode maps ids to fixed strings; specials flagged.
    class StubTok:
        MAP = {0: "<PAD>", 1: "Иван", 2: " ", 3: "Москва"}
        SPECIAL = {0}
        def decode(self, ids):
            return "".join(self.MAP[i] for i in ids)
        def is_special_token(self, tid):
            return tid in self.SPECIAL

    tok = StubTok()
    # doc: "Иван Москва" (skip <PAD>), nats chosen so BPB is hand-checkable
    ids = [0, 1, 2, 3]
    nats = [0.0, 4.0, 1.0, 5.0]  # PAD excluded
    d = bpb_from_doc(tok, ids, nats)
    # body bytes: "Иван"(8) + " "(1) + "Москва"(12) = 21 bytes (Cyrillic 2B/char)
    assert d["n_bytes"] == 21, d
    assert d["n_chars"] == 11, d
    assert abs(d["bpb"] - 10.0 / (LN2 * 21)) < 1e-9, d
    # PAD nats (0) and PAD bytes excluded -> total_nats = 4+1+5 = 10
    assert d["total_nats"] == 10.0, d
    print("[OK] bpb_eval self-test passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", help="tokenizer.json")
    p.add_argument("--nats", help="jsonl of {ids, nll_nats}")
    p.add_argument("--report", default=None)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test:
        _selftest()
    else:
        if not (a.tokenizer and a.nats):
            p.error("--tokenizer and --nats required unless --test")
        res = run(a.tokenizer, a.nats)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if a.report:
            Path(a.report).write_text(json.dumps(res, ensure_ascii=False, indent=2))
