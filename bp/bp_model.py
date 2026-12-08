"""BP-GDN model: A0 dense vs A1 GDN 3:1 at matched compute (config X).

d=384, 12L, 6H, vocab: 0-9 ' ' <bos> <eos> (13 tokens). Input: 384x384 gray
-> 16x16 patches -> 576 tokens + bos. Output: 'NNN NNN NN' (sys dia pulse,
space-separated, no leading zeros) -> up to 11 tokens. GDN reused from
6eguf gdn.py (chunked, triangular solver).
"""
import math
import sys

import torch
import torch.nn as as_nn
import torch.nn.functional as F

sys.path.insert(0, '/mnt/data2/c0_corpus/pipeline')  # crawler path for gdn.py
try:
    from gdn import GatedDeltaNet
except Exception:  # local fallback stub check only
    GatedDeltaNet = None


class RMSNorm(as_nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = as_nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w


class SwiGLU(as_nn.Module):
    def __init__(self, d, i):
        super().__init__()
        self.g = as_nn.Linear(d, i, bias=False)
        self.u = as_nn.Linear(d, i, bias=False)
        self.d = as_nn.Linear(i, d, bias=False)

    def forward(self, x):
        return self.d(F.silu(self.g(x)) * self.u(x))


class CausalAttn(as_nn.Module):
    """Image tokens: bidirectional (ViT-style); output tokens: causal over
    everything. Fair dense baseline: causal-only image attention is known to
    cripple dense vision models (GDN is recurrent-causal by nature)."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = as_nn.Linear(d, 3 * d, bias=False)
        self.o = as_nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        mask = _block_mask(T, x.device)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(o.transpose(1, 2).reshape(B, T, d))


_MASK_CACHE = {}
N_IMG = 576  # 384/16 squared — fixed by canonical input


def _block_mask(T, device):
    key = (T, str(device))
    if key not in _MASK_CACHE:
        n_img = N_IMG
        m = torch.zeros(T, T, dtype=torch.bool, device=device)
        m[:n_img, :n_img] = True          # image: bidirectional
        m[n_img:, :] = True               # output: sees all
        oh = torch.arange(n_img, T, device=device)
        m[n_img:, n_img:] = oh[:, None] >= oh[None, :]  # causal within output
        _MASK_CACHE[key] = m
    return _MASK_CACHE[key]


class Block(as_nn.Module):
    def __init__(self, d, h, i, kind, gdn_kw, drop=0.0):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.mix = (CausalAttn(d, h) if kind == 'attn'
                    else GatedDeltaNet(d, **gdn_kw))
        self.n2 = RMSNorm(d)
        self.ff = SwiGLU(d, i)
        self.do = as_nn.Dropout(drop)  # reg-sweep r6: residual-branch dropout, symmetric both arms

    def forward(self, x):
        x = x + self.do(self.mix(self.n1(x)))
        return x + self.do(self.ff(self.n2(x)))


class BPNet(as_nn.Module):
    """arm: 'A0' (all attn) or 'A1' (GDN 3:1, attn every 4th layer)."""

    def __init__(self, arm='A1', d=384, nl=12, nh=6, i=480,
                 vocab=13, img=384, patch=16, max_out=14, drop=0.0):
        super().__init__()
        self.psize = img // patch
        n_tok = self.psize ** 2
        self.n_img = n_tok
        self.patch = as_nn.Conv2d(1, d, patch, patch)
        self.pos = as_nn.Parameter(torch.zeros(1, n_tok + max_out, d))
        as_nn.init.normal_(self.pos, std=0.02)
        self.tok = as_nn.Embedding(vocab, d)
        as_nn.init.normal_(self.tok.weight, std=0.02)
        kinds = []
        for l in range(nl):
            if arm == 'A0':
                kinds.append('attn')
            else:  # A1: attn on layers 2,6,10 (0-indexed) -> 3:1
                kinds.append('attn' if l % 4 == 2 else 'gdn')
        gdn_kw = dict(n_heads=nh, expand_v=2.0, chunk_size=64,
                      mode='chunked', solver='triangular')
        if arm == 'A1':
            # GDN expands to 0.75d/1.5d internally; MLP width per matched config
            pass
        self.blocks = as_nn.ModuleList(
            [Block(d, nh, i, k, gdn_kw, drop) for k in kinds])
        self.nf = RMSNorm(d)
        self.head = as_nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied

    def forward(self, img, toks):
        """img [B,1,384,384]; toks [B,L] = shifted-right targets ([bos]+y[:-1]).
        Returns logits [B, L, vocab] at the token positions predicting y."""
        B = img.shape[0]
        x = self.patch(img).flatten(2).transpose(1, 2)  # B,576,d
        x = torch.cat([x, self.tok(toks)], 1) + self.pos[:, :x.shape[1] + toks.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.nf(x[:, self.n_img:]))  # logits [B,L,vocab]


# ---- tokenization: "135 89 76" -> digits(0-9)=0..9, space=10, eos=11, bos=12
def encode(target):
    t = [int(c) for c in target if c.isdigit()]
    # keep row boundaries: encode as digits + spaces
    out, spaces = [], 0
    for c in target:
        if c == ' ':
            out.append(10)
        else:
            out.append(int(c))
    return out + [11]


def decode(ids):
    out = []
    for i in ids:
        if i < 10:
            out.append(str(i))
        elif i == 10:
            out.append(' ')
        elif i == 11:
            break
    return ''.join(out)
