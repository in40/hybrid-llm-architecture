"""gdn_fast: compile-friendly chunked gated delta rule (B1 kernel, iteration 1).

Same math as gdn.chunked(solver="triangular"), restructured:
  * all intra-chunk work (cumsum, decay matrices, UT matrix A, batched
    triangular solves) runs ONCE for all chunks as large batched ops;
  * linearity of the solve splits u = A^-1(b*v) - A^-1((b*eG*k)@S) = u0 - U@S,
    so the sequential inter-chunk scan contains only 4 big bmms + elementwise;
  * no cusolver call inside the loop, no ragged-chunk branches
    (falls back to reference when T % C != 0).

Numerics: identical in exact arithmetic; fp32 rounding differs by reordering
(gate D of caz3e covers this: |BPB(B1)-0.89713| <= 0.0055).
"""
import math
import torch


def chunked_fast(q, k, v, beta, g, chunk_size: int = 64, scale=None):
    q, k, v, beta, g = [t.float() for t in (q, k, v, beta, g)]
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    q = q * scale
    B, h, T, dk = q.shape
    dv = v.shape[-1]
    C = chunk_size
    if T % C != 0:
        from gdn import chunked  # ragged fallback: reference path
        return chunked(q, k, v, beta, g, chunk_size=C, solver="triangular")
    nC = T // C
    dev = q.device

    def rc(t):  # (B,h,T) -> (B,h,nC,C); (B,h,T,d) -> (B,h,nC,C,d)
        return t.reshape(B, h, nC, C, t.shape[3]) if t.dim() == 4 else \
               t.reshape(B, h, nC, C)

    qc, kc, vc = rc(q), rc(k), rc(v)
    bc, gc = rc(beta), rc(g)

    G = gc.cumsum(-1)                                    # (B,h,nC,C)
    eG = G.exp()
    tril_strict = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev), -1)
    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
    # clamp(max=0) BEFORE exp (same NaN-safety as reference; upper tri masked after)
    D = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp(max=0.0).exp()

    kk = torch.einsum("bhntk,bhnsk->bhnts", kc, kc)
    A = (bc.unsqueeze(-1) * kk * D).masked_fill(~tril_strict, 0.0)
    qk = (torch.einsum("bhntk,bhnsk->bhnts", qc, kc) * D).masked_fill(~tril, 0.0)

    # batched unitriangular solves over ALL chunks (2 cusolver calls total)
    u0 = torch.linalg.solve_triangular(A, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True)
    U = torch.linalg.solve_triangular(A, (bc * eG).unsqueeze(-1) * kc, upper=False, unitriangular=True)

    qe = qc * eG.unsqueeze(-1)
    kpw = kc * (G[..., -1].unsqueeze(-1) - G).exp().unsqueeze(-1)
    elast = G[..., -1].exp().view(B, h, nC, 1, 1)

    S = q.new_zeros(B, h, dk, dv)
    outs = []
    for c in range(nC):
        u = u0[:, :, c] - torch.matmul(U[:, :, c], S)             # (B,h,C,dv)
        outs.append(torch.matmul(qk[:, :, c], u) + torch.matmul(qe[:, :, c], S))
        S = elast[:, :, c] * S + torch.matmul(kpw[:, :, c].transpose(-1, -2), u)
    return torch.stack(outs, dim=2).reshape(B, h, T, dv)
