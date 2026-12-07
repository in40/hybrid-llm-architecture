"""Real-photo labeling server: VLM labels pre-filled, human verifies/corrects.

Serves on :8096. One photo at a time, three fields (sys/dia/pulse), keyboard
driven. Saves to data/labels_reviewed.json (idempotent, resumable).
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(BASE, 'data/orig_jpg')
OUT = os.path.join(BASE, 'data/labels_reviewed.json')

LAB = json.load(open(os.path.join(BASE, 'data/labels_archive.json')))
ITEMS = [r for r in LAB if r.get('bbox')]
try:
    REV = json.load(open(OUT))
except FileNotFoundError:
    REV = {}

PAGE = """<!doctype html><meta charset=utf-8><title>BP labels</title>
<style>
body{font-family:system-ui;background:#15161a;color:#e8e8ea;margin:0;
     display:flex;height:100vh;overflow:hidden}
#img{flex:1;object-fit:contain;background:#000;min-width:0}
#side{width:330px;padding:16px;display:flex;flex-direction:column;gap:10px}
.row{display:flex;align-items:center;gap:8px}
label{width:110px;color:#9aa}
input{width:90px;font-size:22px;padding:6px;background:#222;color:#fff;
      border:1px solid #444;border-radius:6px;text-align:center}
input:focus{border-color:#6af;outline:none}
.ok{border-color:#3c6 !important}
#pos{color:#889;font-size:13px}
button{font-size:16px;padding:8px;border-radius:6px;border:1px solid #555;
       background:#2a2d34;color:#fff;cursor:pointer}
#verdict{display:flex;gap:8px}
.acc{background:#173021;border-color:#3c6}
.rej{background:#3a1a1a;border-color:#c55}
#conf{color:#889;font-size:13px}
#file{color:#667;font-size:11px;word-break:break-all}
</style>
<img id=img>
<div id=side>
 <div id=pos></div>
 <div class=row><label>САД</label><input id=sys inputmode=numeric></div>
 <div class=row><label>ДАЗ</label><input id=dia inputmode=numeric></div>
 <div class=row><label>пульс</label><input id=pulse inputmode=numeric></div>
 <div id=conf></div>
 <div id=verdict>
  <button class=acc>Y — верно (1)</button>
  <button class=rej>X — правил (2)</button>
  <button id=skip>✗ нечитаемо (0)</button>
 </div>
 <div class=row><button id=prev>← пред (8)</button><button id=next>след (9)</button></div>
 <div id=file></div>
 <div style="color:#667;font-size:12px">В поле: цифры печатаются, Enter — принять и далее.
 Вне поля: 1/2/3 — фокус, 8/9 — листать, Enter — верно, 0 — нечитаемо</div>
</div>
<script>
let L=[], i=0, REV={};
async function boot(){
  L = await (await fetch('/list')).json();
  REV = await (await fetch('/reviewed')).json();
  const un = L.findIndex((r,ix)=>!REV[r.file]); show(un>=0?un:0);
}
function show(ix){
  i = Math.max(0, Math.min(L.length-1, ix));
  const r = L[i];
  img.src = '/img/'+r.file;
  const saved = REV[r.file];
  sys.value = saved ? saved.sys : (r.sys ?? '');
  dia.value = saved ? saved.dia : (r.dia ?? '');
  pulse.value = saved ? saved.pulse : (r.pulse ?? '');
  pos.textContent = `${i+1} / ${L.length}` + (saved?`  ✓ ${saved.verdict}`:'');
  conf.textContent = 'VLM conf: ' + (r.conf ?? '?');
  file.textContent = r.file;
  [sys,dia,pulse].forEach(e=>e.classList.toggle('ok', !!saved));
  if(!saved) sys.focus(); else next.focus();
}
async function save(verdict){
  const f = r0().file;  // capture BEFORE any await — else next1() shifts r0()
  if (verdict === 'skip') {
    await fetch('/save',{method:'POST',
      body:JSON.stringify({file:f,rec:{verdict:'skip'}})});
    REV[f] = {verdict:'skip'};
    return;
  }
  const rec = {sys:+sys.value, dia:+dia.value, pulse:+pulse.value,
               verdict, vlm:{sys:r0().sys,dia:r0().dia,pulse:r0().pulse},
               conf:r0().conf};
  await fetch('/save',{method:'POST',body:JSON.stringify({file:f,rec})});
  REV[f]=rec;
}
function r0(){return L[i]}
function next1(){ if(i<L.length-1) show(i+1); }
document.addEventListener('keydown',e=>{
  const inField = ['sys','dia','pulse'].includes(e.target.id);
  if (inField) {
    // typing digits must type digits; only Enter acts here
    if (e.key === 'Enter') {
      e.preventDefault();
      const v = (String(sys.value)==String(r0().sys) &&
                 String(dia.value)==String(r0().dia) &&
                 String(pulse.value)==String(r0().pulse)) ? 'ok' : 'fixed';
      save(v); next1();
    }
    return;
  }
  if(e.key==='1'){e.preventDefault();sys.focus();sys.select();}
  if(e.key==='2'){e.preventDefault();dia.focus();dia.select();}
  if(e.key==='3'){e.preventDefault();pulse.focus();pulse.select();}
  if(e.key==='8') show(i-1);
  if(e.key==='9') show(i+1);
  if(e.key==='Enter'||e.key==='y'||e.key==='Y'||e.key==='н'){
    e.preventDefault(); save('ok'); next1();}
  if(e.key==='x'||e.key==='X'||e.key==='ч'){ save('fixed'); next1();}
  if(e.key==='0'){ save('skip'); next1();}
});
document.querySelectorAll('input').forEach(inp=>inp.addEventListener('input',()=>{
  inp.classList.remove('ok');
}));
async function saveBtn(v){ await save(v); }
document.querySelector('.acc').onclick=async()=>{await saveBtn('ok');next1();};
document.querySelector('.rej').onclick=async()=>{await saveBtn('fixed');next1();};
skip.onclick=async()=>{await saveBtn('skip');next1();};
prev.onclick=()=>show(i-1); next.onclick=()=>show(i+1);
boot();
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype='application/json'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self._send(200, PAGE.encode(), 'text/html; charset=utf-8')
        elif self.path == '/list':
            keep = [{k: r.get(k) for k in ('file', 'sys', 'dia', 'pulse', 'conf')}
                    for r in ITEMS]
            self._send(200, json.dumps(keep).encode())
        elif self.path == '/reviewed':
            self._send(200, json.dumps(REV).encode())
        elif self.path.startswith('/img/'):
            from urllib.parse import unquote
            f = os.path.basename(unquote(self.path[5:]))
            p = os.path.join(IMG, f)
            if os.path.exists(p):
                self._send(200, open(p, 'rb').read(), 'image/jpeg')
            else:
                self._send(404, b'{}')
        else:
            self._send(404, b'{}')

    def do_POST(self):
        if self.path == '/save':
            n = int(self.headers['Content-Length'])
            d = json.loads(self.rfile.read(n))
            REV[d['file']] = d['rec']
            json.dump(REV, open(OUT, 'w'), ensure_ascii=False, indent=1)
            self._send(200, b'{"ok":1}')
        else:
            self._send(404, b'{}')


if __name__ == '__main__':
    print(f"serving {len(ITEMS)} photos, {len(REV)} already reviewed -> :8096")
    ThreadingHTTPServer(('0.0.0.0', 8096), H).serve_forever()
