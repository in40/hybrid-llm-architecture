import json
from datetime import date

CAND = "/root/llm/vb/work/candidates_clean.jsonl"
DEC = "/root/llm/vb/work/decisions.jsonl"
WHO = "Основной валидатор"
TODAY = "2026-12-02"

cands = {c["id"]: c for c in map(json.loads, open(CAND))}

# --- 1. fix -005: оставить единственный решающий span
c = cands["VB-OBLI-consultant.ru-06844b5f-005"]
new_span = ('указываются одной строкой значение "NEW" и информация '
            "о фактической дате исполнения требований и обязательств по сделке")
assert new_span in c["span"], "span -005 не дословен!"
fix_005 = {"type": "spans", "value": [new_span]}

# --- 2. fix d54ae072-000: расширить span до всей строки 381-ФЗ (шапка в чанке есть)
c = cands["VB-APPL-consultant.ru-d54ae072-000"]
start = c["span"].index("1 Федеральный закон Об основах государственного регулирования")
end_marker = "Все виды экономической деятельности"
end = c["span"].index(end_marker, start) + len(end_marker)
wide = c["span"][start:end]
assert wide in c["span"] and "Некоммерческие организации" in wide and "Часть: 12, Статья: 9" in wide
fix_d54 = {"type": "bool", "value": True, "span": wide}
print("wide span len:", len(wide))

# --- 3. fix d2f7d801-000: contradicts -> consistent (spans те же)
c = cands["VB-CONT-consultant.ru-d2f7d801-000"]
fix_d2f = {"type": "label", "value": "consistent", "spans": c["gold"]["spans"]}

# --- 4. перерешение vk_privacy-000: accept
recs = [
    {"id": "VB-OBLI-consultant.ru-06844b5f-005", "decision": "fix", "fixed_gold": fix_005,
     "who": WHO, "when": TODAY, "note": "записано со слов валидатора в чате: убрать лишние spans"},
    {"id": "VB-APPL-consultant.ru-d54ae072-000", "decision": "fix", "fixed_gold": fix_d54,
     "who": WHO, "when": TODAY, "note": "записано со слов валидатора в чате: span расширен до всей строки 381-ФЗ"},
    {"id": "VB-CONT-consultant.ru-d2f7d801-000", "decision": "fix", "fixed_gold": fix_d2f,
     "who": WHO, "when": TODAY, "note": "записано со слов валидатора в чате: не противоречат -> consistent"},
    {"id": "VB-OBLI-vk_privacy-000", "decision": "accept", "fixed_gold": None,
     "who": WHO, "when": TODAY, "note": "перерешение по уточнённому гайду: активный субъект + срок в span"},
]
with open(DEC, "a") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("дописано решений:", len(recs))

# --- контроль квот (last wins)
dec = {}
for l in open(DEC):
    d = json.loads(l)
    if d["who"] == WHO:
        dec[d["id"]] = d
acc = {}
for cid, d in dec.items():
    if d["decision"] in ("accept", "fix"):
        c = cands.get(cid)
        if c:
            k = f"{c['cell']}/{c['bucket']}"
            acc[k] = acc.get(k, 0) + 1
for cell in ["applicability", "condition", "contradiction", "obligations"]:
    for b in ["short", "long"]:
        k = f"{cell}/{b}"
        print(f"{k:22} {acc.get(k,0)}/50")
