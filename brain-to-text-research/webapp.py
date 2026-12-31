"""Local NeuroBridge MVP web interface. Runs on localhost; no external service required."""
from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from intentcore.audit import AuditLog
from intentcore.observation import observation_from_concepts
from intentcore.pipeline import IntentCore
from intentcore.planner import TemplatePlanner
from intentcore.policy import Policy
from intentcore.profile import EXAMPLE_PROFILE
from intentcore.tools import default_tools
from intentcore.vocab import default_vocabulary

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
AUDIT = ROOT / "logs" / "neurobridge.jsonl"

HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroBridge — Neural to AI Interface</title><style>
:root{color-scheme:dark;--bg:#080d18;--panel:#101a2b;--line:#23334d;--muted:#9aabc4;--text:#edf4ff;--a:#8bd5ff;--green:#9ce6c0}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0%,#173253 0,transparent 38%),var(--bg);color:var(--text);font:15px/1.5 Inter,ui-sans-serif,system-ui,sans-serif}
main{max-width:1050px;margin:48px auto;padding:0 22px}.top{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-bottom:30px}.brand{font-weight:750;letter-spacing:.08em;color:var(--a)}h1{font-size:clamp(30px,5vw,48px);line-height:1.05;margin:10px 0 14px;letter-spacing:-.04em}.sub{color:var(--muted);max-width:680px}.pill{border:1px solid #31506e;color:var(--green);padding:7px 12px;border-radius:999px;font-size:12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:28px}.card{background:linear-gradient(145deg,#121e31,#0e1727);border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:0 18px 50px #0003}.card h2{font-size:18px;margin:0 0 6px}.muted{color:var(--muted);font-size:13px}.field{margin-top:17px}label{display:block;font-size:13px;color:#c5d4e8;margin-bottom:7px}select,input{width:100%;background:#091321;color:var(--text);border:1px solid #2b3c55;border-radius:10px;padding:12px;font:inherit}button{border:0;border-radius:11px;padding:12px 18px;background:var(--a);color:#06111c;font-weight:750;cursor:pointer;margin-top:20px}button:hover{filter:brightness(1.08)}.result{margin-top:18px;white-space:pre-wrap;background:#07111e;border:1px solid var(--line);border-radius:12px;padding:16px;min-height:95px;color:#d9e8fa}.wide{grid-column:1/-1}.notice{border-left:3px solid #d4aa62;padding:10px 13px;background:#241d12;color:#e9d8b8;border-radius:0 9px 9px 0;font-size:13px;margin-top:20px}.hidden{display:none}.footer{margin:24px 2px;color:#71849f;font-size:12px}@media(max-width:720px){.grid{grid-template-columns:1fr}.top{align-items:flex-start;flex-direction:column}}
</style></head><body><main>
<div class="top"><div class="brand">NEUROBRIDGE / RESEARCH MVP</div><div class="pill">LOCAL · PRIVATE · DRAFT-ONLY</div></div>
<h1>Think it. Shape it.<br>Let AI help build it.</h1><p class="sub">A first working interface connecting structured intent, an AI planning layer and safe local outputs. For now, inputs are selected manually; live neural decoding is not connected.</p>
<div class="grid"><section class="card"><h2>01 / Define an intention</h2><p class="muted">Choose what you want the system to help create.</p>
<div class="field"><label for="task">I want to</label><select id="task"><option value="email">Create an email draft</option><option value="game">Design a game concept</option><option value="reservation">Prepare a reservation request</option></select></div>
<div id="email" class="task-fields"><div class="field"><label>Recipient</label><select data-slot="recipient"><option>professor</option><option>boss</option><option>friend</option><option>family</option></select></div><div class="field"><label>Purpose</label><select data-slot="purpose"><option>thanks</option><option>extension</option><option>meeting</option><option>leave</option><option>apology</option></select></div><div class="field"><label>Context (optional)</label><select data-slot="state"><option value="">No extra context</option><option>sick</option><option>bored</option><option>tired</option><option>stressed</option></select></div></div>
<div id="game" class="task-fields hidden"><div class="field"><label>Players</label><select data-slot="players"><option>one</option><option>two</option><option>group</option></select></div><div class="field"><label>Theme</label><select data-slot="theme"><option>adventure</option><option>mystery</option><option>fighting</option><option>comedy</option></select></div><div class="field"><label>Mode (optional)</label><select data-slot="mode"><option value="">Not specified</option><option>scripted</option><option>improvise</option></select></div></div>
<div id="reservation" class="task-fields hidden"><div class="field"><label>Venue</label><select data-slot="venue"><option>restaurant</option><option>cafe</option><option>cinema</option></select></div><div class="field"><label>When</label><select data-slot="when"><option>today</option><option>tomorrow</option><option>weekend</option></select></div></div>
<button id="build">Build my draft →</button></section>
<section class="card"><h2>02 / AI output</h2><p class="muted">The intent engine validates the request and generates a local draft.</p><div id="status" class="pill" style="display:inline-block;margin-top:14px">WAITING FOR INPUT</div><div id="result" class="result">Your generated output will appear here.</div><p class="muted" id="saved"></p></section>
<section class="card wide"><h2>03 / Neural interface status</h2><p class="muted">The architecture is prepared for calibrated decoder output, but this MVP does not claim to read thoughts.</p><div class="notice">Neural decoding: NOT CONNECTED · Current input: user-selected concepts · Synthetic or simulated inputs are not treated as real neural evidence. Any future decoder must pass session-specific calibration before its output can reach the intent engine.</div></section></div>
<div class="footer">NeuroBridge research prototype · Runs locally on your computer · Generated emails are saved as drafts and never sent.</div></main>
<script>
const task=document.getElementById('task');function show(){document.querySelectorAll('.task-fields').forEach(x=>x.classList.add('hidden'));document.getElementById(task.value).classList.remove('hidden')}task.addEventListener('change',show);show();
document.getElementById('build').addEventListener('click',async()=>{const concepts={task:task.value};document.querySelectorAll('#'+task.value+' [data-slot]').forEach(el=>{if(el.value)concepts[el.dataset.slot]=el.value});const btn=document.getElementById('build');btn.disabled=true;btn.textContent='Building…';document.getElementById('status').textContent='PROCESSING';document.getElementById('result').textContent='Validating intent and generating output…';try{const r=await fetch('/api/build',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({concepts})});const d=await r.json();if(!r.ok)throw new Error(d.error||'Request failed');document.getElementById('status').textContent=d.status.toUpperCase().replaceAll('_',' ');document.getElementById('result').textContent=d.preview||d.message;document.getElementById('saved').textContent=d.path?'Saved locally: '+d.path:''}catch(e){document.getElementById('status').textContent='ERROR';document.getElementById('result').textContent=e.message}finally{btn.disabled=false;btn.textContent='Build my draft →'}});
</script></body></html>'''


def build(concepts: dict) -> dict:
    if not isinstance(concepts, dict):
        raise ValueError("concepts must be an object")
    vocab = default_vocabulary()
    obs = observation_from_concepts(vocab, concepts, source="manual")
    core = IntentCore(vocab, None, TemplatePlanner(), Policy(), default_tools(OUT), EXAMPLE_PROFILE, AuditLog(AUDIT))
    outcome = core.run(obs)
    return {"status": outcome.status.value, "message": outcome.message,
            "preview": outcome.artifact.preview if outcome.artifact else outcome.message,
            "path": outcome.artifact.path if outcome.artifact else None,
            "task": outcome.task}

class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status); self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
        elif self.path == "/health": self._send(200, b'{"ok":true}', "application/json")
        else: self._send(404, b"Not found", "text/plain")
    def do_POST(self):
        if urlparse(self.path).path != "/api/build": self._send(404,b'{"error":"Not found"}',"application/json"); return
        try:
            n=int(self.headers.get("Content-Length","0"))
            if n > 20000: raise ValueError("Request too large")
            payload=json.loads(self.rfile.read(n))
            result=build(payload.get("concepts",{}))
            self._send(200,json.dumps(result).encode(),"application/json")
        except Exception as exc:
            self._send(400,json.dumps({"error":str(exc)}).encode(),"application/json")
    def log_message(self, fmt, *args): print("[NeuroBridge]", fmt % args)

def main():
    host, port = "127.0.0.1", 8765
    print(f"NeuroBridge is running at http://{host}:{port}")
    print("Press Ctrl+C to stop. Outputs are saved in ./artifacts")
    ThreadingHTTPServer((host,port),Handler).serve_forever()

if __name__ == "__main__": main()
