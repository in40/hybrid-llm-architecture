import re

txt = open("/root/llm/ab_compile_20261204_1905.log").read()
arms = {}
cur = None
for line in txt.splitlines():
    m = re.match(r"--- ([AB]):", line)
    if m:
        cur = m.group(1)
        arms[cur] = []
    m = re.match(r"\[calib\] step (\d+) loss=([\d.]+)", line)
    if m and cur:
        arms[cur].append((int(m.group(1)), float(m.group(2))))

for k in "AB":
    L = [l for _, l in arms[k]]
    dd = [abs(L[i+1]-L[i]) for i in range(len(L)-1)]
    print(f"arm {k}: step-to-step |Δloss| mean={sum(dd)/len(dd):.3f} max={max(dd):.3f}")
    print(f"  last 8 losses: {[f'{x:.4f}' for x in L[-8:]]}")
# sign structure of A-B
A = dict(arms["A"]); B = dict(arms["B"])
ds = [(s, A[s]-B[s]) for s in sorted(set(A) & set(B))]
neg = sum(1 for _, d in ds if d < 0)
print(f"A-B: {neg}/{len(ds)} negative; mean={sum(d for _,d in ds)/len(ds):+.4f}")
print(f"mean over steps>=50: {sum(d for s,d in ds if s>=50)/len([1 for s,_ in ds if s>=50]):+.4f}")
