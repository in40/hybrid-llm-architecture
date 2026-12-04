"""Batch-label archive photos via diary VLM API, then remove created records.

Writes labels_archive.json incrementally (resumable). Deletes each created
measurement id after capturing its label (diary stays as-is; import decision
is the user's).
"""
import json
import os
import time
import urllib.request
import uuid

BASE = "http://192.168.51.215:3080/bp-diary-web"
SRC = "data/orig/orig_jpg"
OUT = "data/labels_archive.json"


def post_photo(path):
    boundary = uuid.uuid4().hex
    data = open(path, 'rb').read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"photos\"; "
            f"filename=\"{os.path.basename(path)}\"\r\nContent-Type: image/jpeg"
            f"\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE}/api/measurements/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def delete_rec(rid):
    req = urllib.request.Request(f"{BASE}/api/measurements/{rid}", method="DELETE")
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:
        print("del fail", rid, e)


done = {}
if os.path.exists(OUT):
    done = {r['file']: r for r in json.load(open(OUT))}
files = sorted(os.listdir(SRC))
for i, fn in enumerate(files):
    if fn in done:
        continue
    try:
        res = post_photo(os.path.join(SRC, fn))["results"][0]
        rec = res.get("record") or {}
        lab = json.loads(rec.get("llm_raw") or "{}")
        row = {"file": fn, "id": rec.get("id"), "sys": rec.get("systolic"),
               "dia": rec.get("diastolic"), "pulse": rec.get("pulse"),
               "conf": rec.get("confidence"), "bbox": lab.get("bbox"),
               "status": res.get("status")}
        if rec.get("id"):
            delete_rec(rec["id"])
        done[fn] = row
        json.dump(list(done.values()), open(OUT, "w"), ensure_ascii=False, indent=1)
        print(f"{i+1}/{len(files)} {fn}: {row['sys']}/{row['dia']}/{row['pulse']} "
              f"conf={row['conf']}")
    except Exception as e:
        print(f"{i+1}/{len(files)} FAIL {fn}: {e}")
    time.sleep(0.3)
print("labeled:", len(done), "of", len(files))
