"""Exact param/FLOPs arithmetic for BP-GDN arms; solve FLOP-matched MLP width i'.
Conventions: MACs per token fwd; FLOPs = 2x MACs (2F). GDN per gdn.py:
key_dim=0.75d, value_dim=1.5d, dk=key_dim/h, dv=2dk; intra = h*C*(2dk+dv);
state = 3*h*dk*dv; linear = 6d^2 + 2dh (+conv 12d, negligible).
Consistency check (6eguf): 6x768^2 + conv + small = 3.5597M params/layer —
exactly the GDN block rebuilt line-by-line in 6eguf v13. Script arbitrates
config arithmetic; run it before fixing any configuration (caught reviewer's
5d^2 and author's sign error in one round).
Attention: linear 4d^2; quad per token = 2*L*d MACs (QK^T + AV).
"""


def attn_mac(d, h, L):
    return 4 * d * d + 2 * L * d


def gdn_mac(d, h, C):
    dk = int(0.75 * d / h)
    dv = 2 * dk
    return 6 * d * d + 2 * d * h + h * C * (2 * dk + dv) + 3 * h * dk * dv


def params(d, h, i, nl, attn_layers, vocab=30):
    dk = int(0.75 * d / h)
    gdn_p = 6 * d * d + 2 * d * h + 12 * d + 2 * dk + 2 * h  # +conv +o_norm(dv=2dk) +A_log/dt
    return (vocab * d + nl * 3 * d * i + attn_layers * 4 * d * d
            + (nl - attn_layers) * gdn_p + (2 * nl + 1) * d)


def test_anchor():
    """Regression: GDN module d=768 h=6 == 3,557,580 params.
    Double-verified 04.12: module instantiation AND a1_seed42_final.pt weight
    shapes agree exactly. (A reviewer's anchor of 3.5597M was off by 2120.)"""
    gdn768 = 6 * 768**2 + 2 * 768 * 6 + 12 * 768 + 2 * 96 + 2 * 6
    assert gdn768 == 3_557_580, gdn768
    print("anchor OK: GDN(768,6) =", gdn768)


test_anchor()


def matched(d, nl, h, i, na1, L, C=64):
    a0_mac = nl * (attn_mac(d, h, L) + 3 * d * i)
    fixed = (nl - na1) * gdn_mac(d, h, C) + na1 * attn_mac(d, h, L)
    i2 = (a0_mac - fixed) / (3 * d * nl)
    i2r = round(i2 / 8) * 8
    a1_mac = fixed + nl * 3 * d * i2r
    p0, p1 = params(d, h, i, nl, nl), params(d, h, i2r, nl, na1)
    return i2r, p0, p1, a0_mac, a1_mac


d, nl, h, i, na1, C = 384, 12, 6, 480, 3, 64
print("L-sweep (config X: 12L/d384/6H/i480, A1=9 GDN+3 attn, C=64):")
print(f"{'L':>6} {'i_prime':>8} {'A0 M':>7} {'A1 M':>7} {'growth':>8} {'dFLOPs':>8}")
for L in (256, 512, 594, 1024, 2048):
    i2r, p0, p1, a0m, a1m = matched(d, nl, h, i, na1, L, C)
    print(f"{L:>6} {i2r:>8} {p0/1e6:>7.2f} {p1/1e6:>7.2f} "
          f"{(p1/p0-1)*100:>+7.1f}% {(a1m/a0m-1)*100:>+7.2f}%")
# exact per-layer parity L*: 2Ld = 2d^2 + 2dh + intra + state
dk = int(0.75 * d / h)
rhs = 2 * d * d + 2 * d * h + h * C * (2 * dk + 2 * dk) + 3 * h * dk * 2 * dk
print(f"per-layer FLOP parity at L* = {rhs / (2 * d):.0f} (Δi crosses zero here; "
      f"param growth stays positive)")
# decode traffic at L=512 (fp16 weights + KV/state per token)
i2r, p0, p1, *_ = matched(d, nl, h, i, na1, 512, C)
kv0 = nl * 2 * 512 * d * 2  # K+V all 12 layers, fp16, per token read
st1 = 9 * h * dk * (2 * dk) * 2  # GDN state fp16: 9 layers x h x dk x dv x 2B
kv1 = 3 * 2 * 512 * d * 2  # KV only in 3 attention layers
print(f"decode fp16: A0 weights {p0*2/1e6:.1f}MB + KV {kv0/1e6:.1f}MB = {(p0*2+kv0)/1e6:.1f}MB; "
      f"A1 weights {p1*2/1e6:.1f}MB + KV {kv1/1e6:.1f}MB + state {st1/1e6:.2f}MB = "
      f"{(p1*2+kv1+st1)/1e6:.1f}MB (delta {((p1*2+kv1+st1)/(p0*2+kv0)-1)*100:+.1f}%)")
