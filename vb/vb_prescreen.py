#!/usr/bin/env python3
"""V-B pre-screen: LLM triage of undecided cards BEFORE human validation.

Does NOT decide anything — only sorts the queue: verdict "pass" (card looks
clean) vs "suspect" (known defect classes detected, see guide). Human remains
the sole annotator; this is tooling, not annotation.

Model: local halogen-qwen3.8-flash-next (llama.cpp on fedora), NOT the 27B.
Resumable: appends to prescreen.jsonl, skips ids already present and ids the
primary annotator already decided.

Typical night run (cron 22:00):
  python3 /root/llm/vb/vb_prescreen.py --workers 3
"""
import argparse
import json
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://192.168.51.105:8081/v1/chat/completions"
MODEL = "halogen-qwen3.8-flash-next"

PROMPT_TMPL = """Ты — QC-валидатор карточек бенчмарка по юридическим текстам РФ. Карточка содержит: вопрос, gold-ответ и фрагмент документа. Оценивай ТОЛЬКО по этому фрагменту: оцениваемая модель не увидит ничего другого.

Дефекты (любой → verdict "suspect"):
1. Вопрос не самодостаточен: из него неясно, о каком акте/документе речь, или он оборван.
2. Тавтология: ответ выводится без фрагмента (X и не-X, логика, общеизвестное).
3. Утверждения, о которых спрашивает вопрос, нельзя проверить по фрагменту (их там нет, подменены похожими).
4. Gold span отсутствует во фрагменте дословно ИЛИ не доказывает ответ (решающее доказательство в другом месте).
5. Чанк таблицы без строки заголовков колонок: ответ зависит от неподписанной колонки (непонятно, что в ней — обязанные лица, получатели, что угодно) → suspect. Если смысл колонки восстанавливается по соседним ячейкам той же строки (вид контроля↔наименование органа, код↔расшифровка ОКВЭД) → допустимо.
6. Строка таблицы обрезана границей чанка: правые колонки (например список ОКВЭД) оборвались, а ответ зависит от невидимой части → suspect. Совпадения нужного кода в ДРУГИХ строках чанка не в счёт.
7. Фрагмент оборван посреди предложения и ответ находится в обрезанной части.
8. Gold-значение противоречит фрагменту (неверный ответ).
9. Мусор вместо текста: меню сайта, оглавление, карточка поиска; span взят из этого мусора.
10. Span склеен из разнесённых частей так, что не является связным утверждением фрагмента (в т.ч. сшит из двух соседних колонок таблицы).
11. Баннер "Документ не вступил в силу"/"Документ не применяется" относится к тому же документу, из которого вопрос берёт обязательство, а вопрос в настоящем времени → suspect (по тексту да, по юр.силе нет). Если баннер над перечнем-реестром, а вопрос про закон из перечня — не дефект.

Для contradiction-карточек (label contradicts/consistent): противоречие должно быть фактическим (два несовместимых утверждения обоих есть во фрагменте), а не логическим (X и «не X») и не «просто разные».

Ответь СТРОГО одним JSON без пояснений:
{"verdict": "pass" или "suspect", "defects": [номера пунктов], "note": "одно короткое предложение по-русски"}

ВОПРОС:
{question}

GOLD:
{gold}

ФРАГМЕНТ:
{span}
"""

LOCK = threading.Lock()


def call_model(prompt, timeout=300):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"]


def parse_verdict(text):
    m = re.search(r"\{.*\}", text, re.S)
    j = None
    if m:
        try:
            j = json.loads(m.group(0))
        except json.JSONDecodeError:
            j = None
    if j is None:  # truncated JSON — salvage by regex
        mv = re.search(r'"verdict"\s*:\s*"(pass|suspect)"', text)
        if not mv:
            return {"verdict": "error", "defects": [], "note": text[:120]}
        md = re.search(r'"defects"\s*:\s*\[([0-9,\s]*)\]', text)
        mn = re.search(r'"note"\s*:\s*"([^"]*)', text)
        return {"verdict": mv.group(1),
                "defects": [int(x) for x in re.findall(r"\d+", md.group(1))] if md else [],
                "note": (mn.group(1) if mn else "")[:200]}
    v = j.get("verdict")
    if v not in ("pass", "suspect"):
        return {"verdict": "error", "defects": [], "note": text[:120]}
    return {"verdict": v,
            "defects": [int(x) for x in j.get("defects", []) if str(x).isdigit()],
            "note": str(j.get("note", ""))[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="/root/llm/vb/work/candidates_clean.jsonl")
    ap.add_argument("--decisions", default="/root/llm/vb/work/decisions.jsonl")
    ap.add_argument("--out", default="/root/llm/vb/work/prescreen.jsonl")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated ids; bypasses decided-skip")
    args = ap.parse_args()

    cands = [json.loads(l) for l in open(args.candidates)]
    decided = set()
    try:
        for l in open(args.decisions):
            decided.add(json.loads(l)["id"])
    except FileNotFoundError:
        pass
    done = set()
    try:
        for l in open(args.out):
            done.add(json.loads(l)["id"])
    except FileNotFoundError:
        pass

    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        todo = [c for c in cands if c["id"] in want]
    else:
        todo = [c for c in cands if c["id"] not in decided and c["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"cards={len(cands)} decided={len(decided)} prescreened={len(done)} todo={len(todo)}",
          flush=True)

    out_f = open(args.out, "a")

    def work(c):
        gold = c["gold"] if isinstance(c["gold"], str) else json.dumps(c["gold"], ensure_ascii=False)
        prompt = (PROMPT_TMPL
                  .replace("{question}", c["question"])
                  .replace("{gold}", gold)
                  .replace("{span}", c["span"]))
        note = ""
        for attempt in range(3):
            try:
                res = parse_verdict(call_model(prompt))
            except Exception as e:  # noqa: BLE001
                res = {"verdict": "error", "defects": [], "note": f"exc:{e}"}
            if res["verdict"] != "error":
                break
            note = res["note"]
        row = {"id": c["id"], "cell": c["cell"], "bucket": c["bucket"], **res}
        with LOCK:
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
        print(f"{row['verdict']:8} {c['id']} {row.get('defects','')} {row.get('note','')[:80]}",
              flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    out_f.close()


if __name__ == "__main__":
    main()
