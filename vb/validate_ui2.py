"""
V-B validation UI v2 — two logins (primary validator + second annotator).

logins.json (next to this file):
  {"<key1>": {"name": "Имя Фамилия", "role": "primary"},
   "<key2>": {"name": "Имя Фамилия", "role": "second"}}

Run:  python3 validate_ui2.py --port 8078 --candidates candidates.jsonl
Open: http://host:8078/?key=<key>   (login links shown on /)

Roles:
  primary — full queue; quota counter (>=50 accepted per cell) counts THEIR decisions.
  second  — sees only the deterministic double-annotation sample
            (sha256(id) % 100 < DOUBLE_PCT), independent decisions.

Decisions: decisions.jsonl, append-only {id, decision, fixed_gold, who, when};
last decision per (id, who) wins. Independence: neither annotator sees the
other's decisions in the UI.
"""
import argparse
import hashlib
import json
import os
import re
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
DOUBLE_PCT = 15  # >= registered 10%; deterministic by id hash
MIN_PER_CELL = 50
CELLS = ["obligations", "applicability", "condition", "contradiction"]
STATE = {"items": [], "dec": {}}  # dec: who -> {id: rec}
LOGINS = {}


def is_double(item_id):
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 100 < DOUBLE_PCT


def load(cand_path, login_path):
    global LOGINS
    LOGINS = json.load(open(login_path))
    items = []
    if os.path.exists(cand_path):
        for line in open(cand_path):
            line = line.strip()
            if line:
                items.append(json.loads(line))
    dec = {}
    if os.path.exists("decisions.jsonl"):
        for line in open("decisions.jsonl"):
            try:
                d = json.loads(line)
                dec.setdefault(d["who"], {})[d["id"]] = d
            except Exception:
                pass
    STATE["items"], STATE["dec"] = items, dec
    pre = {}
    if os.path.exists("prescreen.jsonl"):
        for line in open("prescreen.jsonl"):
            try:
                d = json.loads(line)
                pre[d["id"]] = d
            except Exception:
                pass
    STATE["pre"] = pre


def save_decision(who, idx, decision, fixed_gold):
    it = STATE["items"][idx]
    rec = {"id": it["id"], "decision": decision, "fixed_gold": fixed_gold,
           "who": who, "when": date.today().isoformat()}
    with LOCK:
        with open("decisions.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    STATE["dec"].setdefault(who, {})[it["id"]] = rec


def highlight(text, spans):
    esc = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    for s in spans or []:
        if isinstance(s, str) and len(s) > 8:
            e = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            esc = esc.replace(e, f"<mark>{e}</mark>")
    return esc


def gold_spans(gold):
    v = (gold or {}).get("value")
    out = []
    if isinstance(v, list):
        out += [x for x in v if isinstance(x, str)]
    if isinstance(gold.get("span"), str):
        out.append(gold["span"])
    if isinstance(gold.get("spans"), list):
        out += [x for x in gold["spans"] if isinstance(x, str)]
    return out


def queue_for(who, cell, include_decided=False, show_closed=False):
    """Per-role queue: primary = all undecided-by-me; second = double-sample only.
    Cells that already reached the 50-accepted quota are hidden unless show_closed."""
    me = STATE["dec"].get(who, {})
    acc = counts_for(who)
    out = []
    for i, it in enumerate(STATE["items"]):
        if who_role(who) == "second" and not is_double(it["id"]):
            continue
        if cell and it["cell"] != cell:
            continue
        if not show_closed and acc.get(f"{it['cell']}/{it['bucket']}", 0) >= MIN_PER_CELL:
            continue
        d = me.get(it["id"])
        if d and not include_decided:
            continue
        row = {"idx": i, "id": it["id"], "cell": it["cell"],
               "bucket": it["bucket"], "source": it["source"]}
        p = STATE.get("pre", {}).get(it["id"])
        if p:
            row["pre"] = p["verdict"]
        if d:
            row["dec"] = d["decision"]
        out.append(row)
    # pre-screen triage: clean cards first, suspect last (advisory only)
    rank = {"pass": 0, "": 1, "error": 1, "suspect": 2}
    out.sort(key=lambda r: rank.get(r.get("pre", ""), 1))
    if include_decided:  # review mode: decided first, so they are visible
        out.sort(key=lambda r: 0 if r.get("dec") else 1)
    return out


def who_role(who):
    for k, v in LOGINS.items():
        if v["name"] == who:
            return v["role"]
    return "primary"


def counts_for(who):
    """Quota counter: primary role counts own accept/fix per cell/bucket."""
    counts = {}
    for it in STATE["items"]:
        d = STATE["dec"].get(who, {}).get(it["id"])
        if d and d["decision"] in ("accept", "fix"):
            k = f"{it['cell']}/{it['bucket']}"
            counts[k] = counts.get(k, 0) + 1
    return counts


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def _who(self):
        m = re.search(r"key=(\w+)", self.path)
        v = LOGINS.get(m.group(1)) if m else None
        return v["name"] if v else None

    def do_GET(self):
        self.path_only = self.path.split("?")[0]
        if self.path_only == "/" or self.path_only.startswith("/index"):
            who = self._who()
            if not who:
                links = "".join(
                    f'<li><a href="?key={k}">{v["name"]}</a> ({v["role"]})</li>'
                    for k, v in LOGINS.items())
                self._send(200, f"<meta charset='utf-8'><h3>V-B: выберите логин</h3><ul>{links}</ul>",
                           "text/html")
                return
            self._send(200, PAGE.replace("__WHO__", who), "text/html")
        elif self.path.startswith("/api/items"):
            who = self._who()
            if not who:
                self._send(403, "{}")
                return
            q = dict(re.findall(r"(\w+)=(\w*)", self.path.split("?")[-1]))
            items = queue_for(who, q.get("cell", ""),
                              include_decided=(q.get("show") == "decided"),
                              show_closed=(q.get("closed") == "1"))
            n_double = sum(1 for it in STATE["items"] if is_double(it["id"]))
            self._send(200, json.dumps({
                "items": items[:50], "counts": counts_for(who),
                "total": len(STATE["items"]), "role": who_role(who),
                "decided": len(STATE["dec"].get(who, {})), "double_pool": n_double},
                ensure_ascii=False))
        elif self.path_only.startswith("/api/item/"):
            idx = int(self.path_only.rsplit("/", 1)[-1])
            it = dict(STATE["items"][idx])
            it["pre"] = STATE.get("pre", {}).get(it["id"], {})
            it["html"] = highlight(it["span"], gold_spans(it.get("gold", {})))
            it.pop("text", None)
            self._send(200, json.dumps(it, ensure_ascii=False))
        else:
            self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        who = self._who()
        if not who:
            self._send(403, "{}")
            return
        if self.path.split("?")[0] == "/api/decide":
            idx = int(body["idx"])
            decision = body["decision"]
            fixed = None
            if decision == "fix":
                try:
                    fixed = json.loads(body["fixed_gold"])
                except Exception:
                    self._send(400, json.dumps({"error": "gold не валидный JSON"}))
                    return
            save_decision(who, idx, decision, fixed)
            self._send(200, "{}")
        else:
            self._send(404, "{}")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>V-B validation</title>
<style>
body{font-family:system-ui;max-width:1100px;margin:1em auto;padding:0 1em;background:#fafafa}
#bar{display:flex;gap:1em;align-items:center;flex-wrap:wrap;margin-bottom:1em}
button{padding:.5em 1em;font-size:1em;cursor:pointer;border-radius:6px;border:1px solid #bbb;background:#fff}
#accept{background:#d6f5d6}#reject{background:#fdd}#fixb{background:#fff3cd}
#span{background:#fff;border:1px solid #ddd;border-radius:8px;padding:1em;height:40vh;overflow:auto;white-space:pre-wrap}
mark{background:#ffe58a}
#q{font-size:1.15em;font-weight:600;margin:.6em 0}
#gold{background:#eef;border-radius:8px;padding:.8em;font-family:monospace;white-space:pre-wrap}
#fixarea{width:100%;height:9em;font-family:monospace;display:none}
.meta{color:#777;font-size:.85em}
.pill{background:#e6e6fa;border-radius:12px;padding:0 .6em;font-size:.85em}
#counts{font-size:.85em;color:#444}
kbd{background:#eee;border:1px solid #ccc;border-radius:4px;padding:0 .4em}
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:10}
#modal .box{background:#fff;max-width:820px;margin:4vh auto;padding:1.6em 2em;border-radius:12px;max-height:88vh;overflow:auto;line-height:1.45}
#modal h2{margin-top:0}#modal h3{margin:1em 0 .3em}
.good{background:#e6f6e6;border-left:4px solid #2a2;padding:.5em .8em;margin:.4em 0}
.bad{background:#fde3e3;border-left:4px solid #c33;padding:.5em .8em;margin:.4em 0}
.fix{background:#fff6dd;border-left:4px solid #ca0;padding:.5em .8em;margin:.4em 0}
.q{font-weight:600}.close{float:right;font-size:1.3em}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.3em .6em;font-size:.92em}
</style></head><body>
<div id="bar">
 <span class="pill">__WHO__</span><span class="pill" id="role"></span>
 <span class="pill" id="pos">–</span>
 <button onclick="help.style.display='block'" style="padding:.3em .8em">❓ Инструкция</button>
 <select id="cellf" onchange="loadList()"><option value="">все ячейки</option>
  <option>obligations</option><option>applicability</option><option>condition</option><option>contradiction</option></select>
 <button id="accept" onclick="decide('accept')">✔ Accept (A)</button>
 <button id="fixb" onclick="toggleFix()">✎ Fix (F)</button>
 <button id="reject" onclick="decide('reject')">✘ Reject (R)</button>
 <button onclick="nav(-1)">←</button><button onclick="nav(1)">→</button>
 <label style="font-size:.85em"><input type="checkbox" id="showdec" onchange="loadList()"> показывать решённые</label>
 <label style="font-size:.85em"><input type="checkbox" id="showclosed" onchange="loadList()"> показывать закрытые</label>
 <span id="counts"></span>
</div>
<div class="meta" id="meta"></div>
<div id="q"></div>
<div id="span">загрузка…</div>
<div id="gold"></div>
<textarea id="fixarea" spellcheck="false"></textarea>
<div id="modal"><div class="box">
<button class="close" onclick="closeHelp()">✕</button>
<h2>Как валидировать карточку</h2>
<p>Каждая карточка — это <b>фрагмент реального документа</b> (в белом окне, gold-цитаты подсвечены
жёлтым), <b>вопрос</b> к нему (жирным) и <b>gold</b> — эталонный ответ (синим, внизу).
Ваша задача — решить, годится ли эта пара «вопрос + gold» как задание для теста модели.
Вы <b>не решаете задачу сами</b> — вы проверяете, что задача составлена корректно.</p>

<h3>Проверьте три вещи — по порядку</h3>
<p><b>1. Самодостаточен ли вопрос?</b> Понятен ли он человеку, который видит ТОЛЬКО этот фрагмент
(без всего документа)? «Какие обязательства у сторон <i>этого договора</i>, если в тексте о них нет речи?» — нет.</p>
<p><b>2. Однозначен ли ответ?</b> Два внимательных читателя, каждый из которых прочитал только фрагмент,
должны дать <b>одинаковый</b> ответ. «Что обязан продавец?», когда в фрагменте пять разных обязательств
без уточнения — неопределённый вопрос.</p>
<p><b>3. Корректен ли gold?</b> а) цитаты <b>дословны</b> из фрагмента (не перефразированы, не оборваны
на середине слова/мысли); б) для bool/label — значение не перепутано (прочитайте фрагмент и проверьте
ответ своей головой); в) цитаты полные — покрывают ответ, не половину.</p>

<h3>Решение</h3>
<div class="good"><b>✔ Accept (A)</b> — все три проверки пройдены. Всё ок, оставляем как есть.</div>
<div class="fix"><b>✎ Fix (F)</b> — вопрос хороший, но gold слегка бракованный (оборвана цитата,
опечатка, перепутан bool). Нажмите F, отредактируйте JSON в поле (цитату возьмите дословно из
фрагмента — можно скопировать прямо из окна), <b>Ctrl+Enter</b> — сохранить.</div>
<div class="bad"><b>✘ Reject (R)</b> — вопрос непонятен/неоднозначен, или ответа в фрагменте нет,
или gold переделывать целиком. Не жалейте: <b>брак лучше, чем дыра в тесте</b>. Сомневаетесь — отклоняйте.</div>

<h3>Примеры по типам задач</h3>
<p><b>obligations</b> (gold = список цитат-обязательств):<br>
<span class="q">«В какой срок продавец обязан вернуть деньги покупателю?»</span><br>
<div class="good">✔ gold: ["Продавец обязан вернуть денежные средства покупателя в течение 10 рабочих дней со дня возвращения товара"] — дословно, срок один, ответ однозначен.</div>
<div class="bad">✘ вопрос «Что обязан продавец?» при нескольких обязательствах в фрагменте — неоднозначен.<br>
✘ gold-цитата «…в течение 10 рабочих» — оборвана.</div></p>
<p><b>applicability</b> (gold = да/нет + цитата правила):<br>
<span class="q">«Применимо ли правило фрагмента к ситуации: покупатель приобрёл товар для перепродажи?»</span><br>
<div class="good">✔ gold: {"value": false, "span": "Правило распространяется на товары, приобретаемые для личных, семейных нужд"} — ситуация в вопросе реалистична и НЕ содержит ответ.</div>
<div class="bad">✘ ситуация в вопросе уже цитирует правило («…а правило говорит „для личных нужд“, применимо ли?») — подсказка ответа.</div>
<div class="good">✔ <b>Ситуация может вносить детали, которых нет во фрагменте</b> (аренда, торговый центр,
любая бытовая обстановка) — в этом смысл задачи на применимость. Отсекаем только когда во фрагменте
нет правила, отвечающего на вопрос. Пример законной карточки: фрагмент «Из оборота изъяты участки,
занятые воинскими захоронениями» + вопрос «можно ли сдать такой участок в аренду под ТЦ?» →
ответ «нет» выводится из правила + значения слов «изъят из оборота» → <b>Accept</b>.</div></p>
<p><b>condition</b> (gold = выполнено/не выполнено условие + цитата):<br>
<span class="q">«Если пользователь уведомил об изменении реквизитов за 3 дня, считается ли условие исполненным?»</span><br>
<div class="good">✔ gold: {"value": false, "span": "если уведомление направлено не позднее чем за 5 рабочих дней"} — 3 &lt; 5, значит не исполнено; проверка арифметики обязательна!</div>
<div class="bad">✘ value: true при тех же данных — gold противоречит фрагменту → Fix (если цитата верная) или Reject.</div></p>
<p><b>contradiction</b> (gold = противоречат/не противоречат + две цитаты):<br>
<span class="q">«Противоречат ли утверждения: „доставка бесплатна при любом заказе“ и „при заказе до 1000 руб. доставка стоит 150 руб.“?»</span><br>
<div class="good">✔ gold: {"value": "contradicts", "spans": ["доставка бесплатна при любом заказе", "при заказе до 1000 руб. доставка стоит 150 руб."]}</div>
<div class="bad">✘ обе цитаты из разных несвязанных частей, противоречия нет, а value: contradicts.</div></p>

<h3>Словарь gold-значений (внутренняя лексика, модель её не видит)</h3>
<p><code>"contradicts"</code> = <b>противоречат</b> (одновременно истинными быть не могут) ·
<code>"consistent"</code> = <b>не противоречат</b> (могут быть истинны одновременно) ·
<code>"bool": true/false</code> = да/нет. Пугаться английских слов не нужно — проверяйте только,
что значение совпадает с вашим собственным ответом на вопрос.</p>
<p><b>Важно про contradiction:</b> «противоречат» ≠ «разные». Два утверждения о разных таблицах,
разных годах, разных лицах — обычно <b>consistent</b> (оба истинны одновременно). Противоречие —
только когда из одного следует «нет» другого. И если вы не поняли, <i>что именно вопрос считает
утверждениями</i>, — это непонятный вопрос → <b>Reject</b>, угадывать формулировку не нужно.</p>

<h3>Частые ситуации</h3>
<ul>
<li><b>Ответ требует знания вне фрагмента</b> — классический пример: «Вступает ли в силу закон,
если он принят ГД и одобрен СФ?» при gold-цитате «Принят ГД… Одобрен СФ…». В фрагменте только
штампы принятия, а порядка вступления в силу (подписание, опубликование) там нет — ответ нельзя
вывести из фрагмента → <b>Reject</b>.</li>
<li><b>Фрагмент — оглавление закона</b> (перечисление «Статья 1 … Статья 2 …» без текстов статей):
название статьи не доказывает её содержание — там может быть любой запрет или условие.
Пример брака: «Может ли собрание работников избрать представителя?» с gold-цитатой
«Статья 12.1 Собрание работников… избрание представителя» — это заголовок из оглавления,
нормы в нём нет → <b>Reject</b>.
<b>Но различайте:</b> если вопрос — <b>о структуре документа</b> («содержит ли документ
раздел VII и раздел VIII», «сколько глав»), то оглавление — как раз доказательство,
и такая карточка <b>законна</b> (ответ выводится из фрагмента полностью).</li>
<li><b>Фрагмент — шапка закона</b> («Список изменяющих документов», «в ред. ФЗ от…») — вопросы
из шапок почти всегда бракованные, см. пункт выше → <b>Reject</b>.</li>
<li><b>Баннер «Документ не вступил в силу» + правило вступления в самом тексте</b> — вопрос
«противоречат ли эти утверждения друг другу» с gold на обе цитаты — <b>Accept</b>: оба утверждения
истинны одновременно (документ ещё не вступил И вступит через N дней после опубликования).
См. различие: пункт меню ссылкой не является и утверждением не бывает — там Reject.</li>
<li><b>Значение в gold может быть переврано генератором</b> (особенно contradiction/bool).
Порядок: сначала <b>сами</b> ответьте на вопрос по фрагментам, потом сверяйте с gold.
Пример брака: «противоречат ли "не вступил в силу" и "зарегистрирован в Минюсте"?» с gold
<i>contradicts</i> — нет, совместимы (регистрация предшествует вступлению в силу).
Если вопрос и цитаты хороши, а значение неверно → <b>Fix</b> (поправить value), не Reject.</li>
<li><b>Цитата не обязана быть целым предложением</b> — gold должен полностью покрывать <i>ответ на
вопрос</i>, а не весь текст вокруг. Обрывок посреди предложения — брак только если отрезанная часть
нужна для ответа (например, вопрос про «с чем», а в gold не вошёл перечень «с указанием…»).
Вопрос «кто и в какой срок» + цитата «Банк не позднее рабочего дня… должен осуществить проверку…» —
полный ответ → <b>Accept</b>, даже если предложение продолжается дальше.</li>
<li><b>«Утратила силу» без понятного носителя</b> — из-за сплющенного форматирования
непонятно, к какой статье/главе относится пометка («…(статья 281, статья 282). - Утратила сила
Глава 28…») → <b>Reject</b>: два читателя разойдутся в привязке. Если пометка явно относится
к перечисленным статьям («Статья 271, статья 272, статья 273 Утратили силу») — это нормально.</li>
<li><b>Gold-цитата оборвана на середине предложения</b> (начинается со строчной буквы, нет
сказуемого/модальности: «размещение объектов… изъятых из оборота.» — это перечень, а не правило:
без вступления непонятно, «разрешено» это или «запрещено») → <b>Reject</b>. Исключение: если
модальность внутри самой цитаты есть («запрещается…», «обязан…») — цитата самодостаточна, норма.</li>
<li><b>Каждая gold-цитата обязана найтись во фрагменте целиком</b> (Ctrl+F мысленно). Если цитаты
там нет — генератор её сконструировал (частый приём в contradiction: «а если бы сумма была другая?»),
если в цитате многоточие «…» — она склеена из кусков. Оба случая → <b>Reject</b> (такое не починить
через Fix: переписывать gold — это авторство).</li>
<li><b>Каждая gold-цитата обязана найтись во фрагменте целиком</b> (Ctrl+F мысленно). Если цитаты
там нет — генератор её сконструировал (частый приём в contradiction: «а если бы сумма была другая?»),
если в цитате многоточие — она склеена из кусков. Оба случая → <b>Reject</b> (через Fix не чинится:
переписывать gold — это авторство).</li>
<li><b>«Должна/обязана?» там, где текст «рекомендует»</b> (методические рекомендации ЦБ и т.п.):
сила таких документов в реальной юриспруденции нас не волнует — смотрим только на фрагмент.
Если фрагмент назван «рекомендации» и глагол «рекомендуется» — обязанность НЕ установлена,
правильный ответ «нет». Gold=true при таком span — инверсия → <b>Fix на false</b>
(span остаётся: он и есть доказательство рекомендательного характера).</li>
<li><b>Обобщённый вопрос «какие действия обязаны…? / что указывается?» без указания формы, показателя или случая</b>:
фрагмент содержит десятки разнородных предписаний, gold выбирает из них произвольное подмножество —
два читателя составят разные списки → <b>Reject</b>. Fix не спасает (он правит только gold, а сломан вопрос).
Ср. с годным случаем: вопрос назван конкретный показатель+случай → лишний spans просто отбрасываются фиксом.</li>
<li><b>Информационное письмо: «действие ≠ обязанность».</b> Глаголы «Направляем», «Сообщаем»,
«Обращаем внимание» в письме описывают факт рассылки, а не норму: вопрос «кто <i>обязан</i> направлять/сообщать?»
из них не выводится → <b>Reject</b>. Двойной брак, если gold-span при этом вообще не называет действующее лицо
(«кто» живёт в шапке письма, а не в span) — карточка нерешаема в своей схеме.</li>
<li><b>Баннер «Документ не вступил в силу» / «Документ не применяется» относится к тому самому документу,
из которого вопрос берёт обязательство</b>, а вопрос задан в настоящем времени («обязана ли?», «применяется ли?»):
по тексту правила — да, по юридической силе — ещё нет/уже нет → <b>Reject</b> (два читателя разойдутся,
внимательная модель наказана за внимательность). Не путать: если баннер висит над перечнем-реестром,
а вопрос про сам закон из перечня — баннер не мешает, карточка годна.</li>
<li><b>Строка таблицы обрезана границей чанка</b>: строка началась, но её правые колонки
(например список ОКВЭД) не влезли и оборвались на середине. Если ответ зависит от
невидимой части (входит ли нужный код ОКВЭД в строку?) → <b>Reject</b>, даже если
название акта и его тема в чанке есть: название доказывает тематику, но не объём.
Совпадения нужного кода в <i>других</i> строках того же чанка не в счёт.</li>
<li><b>Чанк таблицы без строки заголовков колонок</b> (таблица началась в предыдущем чанке):
если ответ зависит от того, <i>что за колонка</i> («категории обязанных лиц» без подписи —
а вдруг там список получателей премий?) → <b>Reject</b>. Если строка читается и без шапки
(рядом стоят «вид контроля» и «наименование органа» — кто осуществляет, понятно из соседства) —
приемлемо. Сомнение «откуда знаю, что это за колонка» = верный признак Reject.</li>
<li><b>Элемент реестрового перечня без заголовка перечня</b>: пункт вида «Организация Х
(решение суда от ТАКОЙ-ТО даты)» не говорит, О ЧЁМ решение (о ликвидации? о запрете? об экстремизме?).
Вопросы «признана ли экстремистской / подлежит ли ликвидации» по такому пункту → <b>Reject</b>.
Вопросы «упоминается/включена ли Х в перечень» — законны (существо видно).</li>
<li><b>«Применимо ли правило из фрагмента…» без названия правила</b>, когда во фрагменте
нормы нет (перечни, реестры, таблицы) — вопрос ссылается на несуществующее правило → <b>Reject</b>.
Если правило во фрагменте есть и оно единственное — безымянность простительна (Accept/Fix по сути).</li>
<li><b>Ответ не требует фрагмента (тавтология)</b>: «вступает ли редакция, если она не вступила?»,
«противоречат ли 300 тысяч и 1 миллион?» — ответ выводится из формулировки вопроса, а утверждения
вопроса во фрагменте не проверяются (сфабрикованы/перевёрнуты) → <b>Reject</b>.
<b>Но различайте</b>: если ОБА утверждения вопроса проверяемы во фрагменте (пары «документ содержит
ссылку X / ссылку Y», «в документе есть раздел VII / раздел VIII»), карточка <b>валидна</b>:
задача модели — найти обе ссылки в тексте и убедиться, что обе на месте, даже если итоговое
«не противоречат» логически очевидно.</li>
<li><b>«Содержит ли ФРАГМЕНТ статью, описывающую X?», когда в фрагменте только строка оглавления
с названием статьи** — заголовок не описывает, значит ответ «нет» → <b>Fix на false</b>
(span-заголовок оставляем: он доказывает, что в фрагменте есть только название).
Не путать с «установлен ли раздел в ДОКУМЕНТЕ» — там оглавление доказывает и ответ «да».</li>
<li><b>Вопрос «кто обязан/должен», а в тексте только «могут/вправе»</b> (разрешение вместо обязанности):
obligation-вопрос с ложной посылкой, Fix не помогает (вопрос не правим) → <b>Reject</b>.
Для contradiction такие модальности нормальны — там сравниваются утверждения, а не ищется обязанность.</li>
<li><b>Gold — процессуальный нарратив, а не норма</b> («суд пришёл к выводу…», «судом установлено…»,
«исковые требования удовлетворены»): из описания казуса applicability-вопрос не строится —
получается тавтология «ситуация соответствует условию, при котором суд сделал вывод». → <b>Reject</b>.</li>
<li><b>«КонсультантПлюс: примечание…» в gold</b> — редакторская помета СПС не является нормой;
если ответ зависит от содержания, спрятанного за фразой «Полный текст… в коммерческой версии»
(нумерация абзацев, отсылки к невидимым пунктам) → <b>Reject</b>.</li>
<li><b>«Противоречит ли замена А на Б…»</b> — генератор склеил вопрос из инструкции правки
(«заменить словами А на Б»). Замена — действие, а не утверждение; старое и новое название —
последовательные состояния, они не противоречат. Вопрос бессмыслен → <b>Reject</b>.</li>
<li><b>Стилистически корявый, но однозначный вопрос — не брак</b> («Банк обязан ли направить…»
вместо «Обязан ли банк…»). Вопрос по правилам не редактируется (Fix меняет только gold), а
критерии — понятность и однозначность, не красота. Непонятный/двусмысленный вопрос → Reject;
просто неуклюжий → <b>Accept</b>.</li>
<li><b>Вопрос-шаблон</b> («Кто и что обязан ...?» с многоточием) → <b>Reject</b>.</li>
<li><b>Фрагмент — мусор/меню сайта</b> (навигация, «Вход в систему») → <b>Reject</b>, даже если gold выглядит прилично.</li>
<li><b>Цитата есть во фрагменте, но не подсвечена</b> — подсветка может не совпасть; сверяйте текстом, это не брак.</li>
<li><b>Несколько gold-цитат, одна из них лишняя</b> → Fix: удалите лишнюю из массива value.</li>
<li><b>Долго думаете (&gt;2 мин)</b> → Reject. Хорошая карточка понимается быстро.</li>
</ul>

<h3>Кнопки и клавиши</h3>
<p><kbd>A</kbd> принять · <kbd>R</kbd> отклонить · <kbd>F</kbd> править gold (сохранить <kbd>Ctrl+Enter</kbd>) ·
<kbd>←</kbd><kbd>→</kbd> листать без решения · <kbd>1</kbd>–<kbd>4</kbd> фильтр по типу задачи.
Сверху счётчик: сколько принято (Accept+Fix) в каждой ячейке; цель — <b>≥50 на каждую из 8 ячеек</b>.
Решения сохраняются автоматически, можно закрывать вкладку и возвращаться.</p>

<h3 id="second_note">Если вы второй аннотатор</h3>
<p>Вы видите только контрольную выборку карточек. Ваша задача — <b>независимо</b> повторить те же
три проверки. Не обсуждайте карточки с основным валидатором до завершения своей части — по ним
измеряется согласованность (κ). Ваше решение не «проверяет» его решение, а ставит рядом своё.</p>

<button style="background:#d6f5d6;margin-top:1em" onclick="closeHelp()">Понятно, за работу →</button>
</div></div>
<script>
const WHO=new URLSearchParams(location.search).get('key')||'';
const help=document.getElementById('modal');
function closeHelp(){help.style.display='none';localStorage.setItem('vb_help_seen','1');}
if(!localStorage.getItem('vb_help_seen'))help.style.display='block';
let list=[],cur=0;
async function loadList(){
 const c=document.getElementById('cellf').value;
 const sd=document.getElementById('showdec').checked;
 const sc=document.getElementById('showclosed').checked?'&closed=1':'';
 const r=await fetch('api/items?cell='+c+(sd?'&show=decided':'')+sc+'&key='+WHO);const d=await r.json();
 list=d.items;cur=0;
 document.getElementById('role').textContent=d.role==='second'?'второй аннотатор · выборка '+d.double_pool+' шт':'основной валидатор';
 document.getElementById('counts').textContent=
  Object.entries(d.counts).map(([k,v])=>k+' '+v+'/50').join(' | ')+
  ` | решено ${d.decided}/${d.total}`;
 show();
}
async function show(){
 if(!list.length){document.getElementById('span').textContent='Пусто — все решёте 🙂';
  document.getElementById('q').textContent='';document.getElementById('gold').textContent='';return;}
 cur=Math.max(0,Math.min(cur,list.length-1));
 const it=await (await fetch('api/item/'+list[cur].idx+'?key='+WHO)).json();
 document.getElementById('pos').textContent=(cur+1)+' / '+list.length;
 document.getElementById('meta').textContent=it.cell+' · '+it.bucket+' · '+it.source+' · '+it.tokens+' ток.'
  +(list[cur].dec?' · РЕШЕНО: '+list[cur].dec:'');
 const p=it.pre||{};
 if(p.verdict==='suspect')document.getElementById('meta').textContent+=' · ⚠ прескрин ['+(p.defects||[]).join(',')+']: '+p.note;
 document.getElementById('q').textContent=it.question;
 document.getElementById('span').innerHTML=it.html;
 document.getElementById('gold').textContent='gold: '+JSON.stringify(it.gold,null,1);
 document.getElementById('fixarea').style.display='none';
 document.getElementById('fixarea').value=JSON.stringify(it.gold,null,1);
}
async function decide(dec,fixed){
 if(!list.length)return;
 const it=list[cur];
 await fetch('api/decide?key='+WHO,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({idx:it.idx,decision:dec,fixed_gold:fixed})});
 if(document.getElementById('showdec').checked){list[cur].dec=dec;}else{list.splice(cur,1);}
 show();
 const r=await fetch('api/items?cell='+document.getElementById('cellf').value+'&key='+WHO);
 const d=await r.json();document.getElementById('counts').textContent=
  Object.entries(d.counts).map(([k,v])=>k+' '+v+'/50').join(' | ')+` | решено ${d.decided}/${d.total}`;
}
function toggleFix(){const t=document.getElementById('fixarea');
 t.style.display=t.style.display==='none'?'block':'none';t.focus();}
async function saveFix(){try{const g=JSON.parse(document.getElementById('fixarea').value);
 decide('fix',JSON.stringify(g));}catch(e){alert('JSON не валидный: '+e.message);}}
function nav(d){cur+=d;show();}
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='TEXTAREA'){if(e.key==='Enter'&&e.ctrlKey)saveFix();return;}
 if(e.key==='a'||e.key==='A'||e.key==='ф')decide('accept');
 if(e.key==='r'||e.key==='R'||e.key==='к')decide('reject');
 if(e.key==='f'||e.key==='F'||e.key==='а')toggleFix();
 if(e.key==='ArrowLeft')nav(-1);if(e.key==='ArrowRight')nav(1);
 const f=['1','2','3','4'];if(f.includes(e.key)){const s=document.getElementById('cellf');
  s.value=e.key==='1'?'obligations':e.key==='2'?'applicability':e.key==='3'?'condition':'contradiction';loadList();}
});
loadList();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8078)
    ap.add_argument("--candidates", default="candidates.jsonl")
    ap.add_argument("--logins", default="logins.json")
    a = ap.parse_args()
    load(a.candidates, a.logins)
    nd = sum(1 for it in STATE["items"] if is_double(it["id"]))
    print(f"[vb-ui2] {len(STATE['items'])} candidates, double-sample={nd}, "
          f"logins={len(LOGINS)}; http://0.0.0.0:{a.port}/")
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
