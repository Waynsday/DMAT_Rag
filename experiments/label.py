"""Human labelling tool for the Experiment 6 calibration subset.

    python -m experiments.label [--n 60] [--validation]

Opens a page in your browser (served from this machine only, on 127.0.0.1). Each
item shows a question, the reference answer, the system's answer and, on demand,
the retrieved passages. You give three scores per item (0, 0.5 or 1). Every item
is saved the moment you submit it to results/exp6/human_labels.jsonl, so you can
stop and resume at any time. Which configuration produced an answer, and what
any judge scored it, are deliberately not shown.

Keyboard: 1 / 2 / 3 set the highlighted score to 0 / 0.5 / 1 and move on;
Enter submits the item once all three are set.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from . import common as C

HUMAN_METRICS = ["faithfulness", "answer_relevancy", "answer_correctness"]
HELP = {
    "faithfulness": "Is every claim in the answer supported by the retrieved passages? (An honest \"I do not know\" when the passages lack the answer counts as faithful.)",
    "answer_relevancy": "Does the answer address the question that was asked?",
    "answer_correctness": "Does the answer agree with the reference answer, and is it complete?",
}

PAGE = """<!doctype html><meta charset="utf-8"><title>OPERA-RAG labelling</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#111}
h1{font-size:18px} .box{border:1px solid #ccc;border-radius:6px;padding:10px 14px;margin:10px 0;white-space:pre-wrap}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#555;margin-top:14px}
.m{margin:14px 0;padding:8px;border-radius:6px} .m.cur{background:#f0f0f0}
button{font-size:15px;padding:6px 16px;margin-right:6px;border:1px solid #888;border-radius:4px;background:#fff;cursor:pointer}
button.on{background:#111;color:#fff} #go{background:#111;color:#fff;padding:8px 26px} #go:disabled{opacity:.3}
details{margin:10px 0} small{color:#555}
</style>
<h1>OPERA-RAG calibration labels <small id="prog"></small></h1>
<div id="app"></div>
<script>
const METRICS=__METRICS__, HELP=__HELP__; let item=null, scores={}, cur=0;
async function load(){const r=await fetch('/next'); const d=await r.json();
  document.getElementById('prog').textContent='- '+d.done+' of '+d.total+' done';
  if(!d.item){document.getElementById('app').innerHTML='<p><b>All items are labelled.</b> You can close this tab and stop the script with Ctrl+C.</p>';item=null;return;}
  item=d.item; scores={}; cur=0; render();}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function render(){let h='<div class="lab">Question</div><div class="box">'+esc(item.question)+'</div>'+
 '<div class="lab">Reference answer</div><div class="box">'+esc(item.reference)+'</div>'+
 '<div class="lab">System answer</div><div class="box">'+esc(item.answer)+'</div>'+
 '<details><summary>Retrieved passages ('+item.contexts.length+') - open these to judge faithfulness</summary>'+
 item.contexts.map((c,i)=>'<div class="box"><b>['+(i+1)+']</b> '+esc(c)+'</div>').join('')+'</details>';
 METRICS.forEach((m,i)=>{h+='<div class="m'+(i==cur?' cur':'')+'"><b>'+m.replace(/_/g,' ')+'</b><br><small>'+HELP[m]+'</small><br>'+
  [0,0.5,1].map((v,k)=>'<button class="'+(scores[m]===v?'on':'')+'" onclick="setS('+i+','+v+')">'+(k+1)+' &rarr; '+v+'</button>').join('')+'</div>';});
 h+='<button id="go" onclick="submit()" '+(METRICS.every(m=>m in scores)?'':'disabled')+'>Submit (Enter)</button>';
 document.getElementById('app').innerHTML=h;}
function setS(i,v){scores[METRICS[i]]=v; cur=Math.min(i+1,METRICS.length-1); render();}
async function submit(){if(!item||!METRICS.every(m=>m in scores))return;
 await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:item.key,scores})}); load();}
document.addEventListener('keydown',e=>{if(!item)return; if(['1','2','3'].includes(e.key))setS(cur,[0,0.5,1][+e.key-1]); if(e.key==='Enter')submit();});
load();
</script>"""


def sample_items(gens: list[dict], n: int, seed: int = 23) -> list[dict]:
    """Stratified over the nine configurations, so every configuration is represented equally."""
    rng = np.random.default_rng(seed)
    by_cfg: dict[tuple, list[dict]] = {}
    for g in gens:
        by_cfg.setdefault((g["retriever"], g["generator"]), []).append(g)
    per = max(1, n // len(by_cfg))
    out = []
    for cfg in sorted(by_cfg):
        items = by_cfg[cfg]
        out += [items[i] for i in rng.choice(len(items), size=min(per, len(items)), replace=False)]
    rng.shuffle(out)
    return out[:n]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args(argv)
    out = C.results_dir("exp6", a.validation)
    gens = C.read_jsonl(out / "generations.jsonl")
    if not gens:
        raise SystemExit("No generations yet. Run: python -m experiments.exp6_judge generate")
    items = sample_items(gens, a.n)
    path = out / "human_labels.jsonl"
    key = lambda g: f'{g["retriever"]}|{g["generator"]}|{g["qid"]}'

    def remaining():
        done = {f'{r["retriever"]}|{r["generator"]}|{r["qid"]}' for r in C.read_jsonl(path)}
        return [g for g in items if key(g) not in done], len(done & {key(g) for g in items})

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/next":
                rem, done = remaining()
                g = rem[0] if rem else None
                item = g and {"key": key(g), "question": g["question"], "reference": g["reference"],
                              "answer": g["answer"], "contexts": g["contexts"]}
                self._send(json.dumps({"item": item, "done": done, "total": len(items)}).encode(), "application/json")
            else:
                page = PAGE.replace("__METRICS__", json.dumps(HUMAN_METRICS)).replace("__HELP__", json.dumps(HELP))
                self._send(page.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            r, g, q = d["key"].split("|")
            for m in HUMAN_METRICS:
                if d["scores"].get(m) in (0, 0.5, 1):
                    C.append_jsonl(path, {"retriever": r, "generator": g, "qid": q, "metric": m, "score": float(d["scores"][m])})
            self._send(b"{}", "application/json")

    srv = HTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Labelling {len(items)} items. Open {url}  (Ctrl+C here to stop; progress is saved per item)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. Labels are in {path}")


if __name__ == "__main__":
    main()
