"""Serve the local research workbench. AI drafting is opt-in."""
import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent / "dashboard"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

def draft_email(concepts, model):
    prompt = ("Draft an email using only the supplied concepts. "
              "Use placeholders for missing details. Ask for clarification if intent is unclear. "
              "Return a draft only.\nConcepts: " + ", ".join(concepts))
    data = json.dumps({"model": model, "input": prompt}).encode()
    req = urllib.request.Request("https://api.openai.com/v1/responses", data=data,
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        body = json.load(response)
    return "\n".join(c["text"] for o in body.get("output", [])
                     for c in o.get("content", []) if c.get("type") == "output_text")

class Handler(SimpleHTTPRequestHandler):
    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            self.reply(200, {"configured": bool(os.environ.get("OPENAI_API_KEY")), "model": MODEL})
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/api/draft":
            self.reply(404, {"error": "Unknown endpoint."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError()
            body = json.loads(self.rfile.read(length))
            concepts = body["concepts"]
            if not isinstance(concepts, list) or not 1 <= len(concepts) <= 12:
                raise ValueError()
            if any(not isinstance(c, str) or not 1 <= len(c.strip()) <= 80 for c in concepts):
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            self.reply(400, {"error": "Provide one to twelve short concepts."})
            return
        if not os.environ.get("OPENAI_API_KEY"):
            self.reply(503, {"error": "OPENAI_API_KEY is not configured."})
            return
        try:
            draft = draft_email(concepts, MODEL)
            if not draft.strip():
                raise ValueError("Empty response")
            self.reply(200, {"draft": draft})
        except Exception:
            self.reply(502, {"error": "The drafting provider could not complete the request. Check your API configuration."})

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT)))
    print(f"NeuroDraft: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
