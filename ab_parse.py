import re

txt = open("/root/llm/ab_compile_20261204_1905.log").read()
arms = {}
cur = None
for line in txt.splitlines():
    m = re.match(r"--- ([AB]):", line)
    if m:
        cur = m.group(1)
        arms[cur] = {}
    m = re.match(r"\[calib\] step (\d+) loss=([\d.]+)", line)
    if m and cur:
        arms[cur][int(m.group(1))] = float(m.group(2))

common = sorted(set(arms["A"]) & set(arms["B"]))
print(f"steps A={len(arms['A'])} B={len(arms['B'])} common={len(common)}")
diffs = [(s, arms["A"][s] - arms["B"][s]) for s in common]
peak = max(diffs, key=lambda x: abs(x[1]))
print(f"peak |dloss| = {abs(peak[1]):.2e} at step {peak[0]} (A={arms['A'][peak[0]]:.4f} B={arms['B'][peak[0]]:.4f})")
print("final: A=%.4f B=%.4f d=%.2e" % (arms["A"][common[-1]], arms["B"][common[-1]],
      arms["A"][common[-1]] - arms["B"][common[-1]]))
for s, d in diffs:
    print(f"  step {s:4d}  d={d:+.2e}")
