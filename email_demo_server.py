"""Local research workbench for simulated instructions and recorded-text replay."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from email_pipeline import LocalDrafter, process
from evaluate_email import corrupt
import random

ROOT = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/info":
            self.reply(200, {"backend": "local_model" if self.server.drafter else "template",
                             "recorded_trials": len(self.server.recorded)})
        elif self.path == "/api/metrics":
            self.reply(200, self.server.metrics)
        else:
            if self.path == "/":
                self.path = "/email.html"
            super().do_GET()

    def do_POST(self):
        if self.path != "/api/preview":
            self.reply(404, {"error": "Unknown endpoint"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(size))
            source = body.get("source", "typed")
            if source == "recorded":
                index = int(body["trial"])
                if not 0 <= index < len(self.server.recorded):
                    raise ValueError("Invalid recorded trial")
                text = self.server.recorded[index]
            elif source == "typed":
                text = body["text"]
            else:
                raise ValueError("Unknown source")
            rate = float(body.get("rate", 0))
            if not 0 <= rate <= .5 or not isinstance(text, str) or not 1 <= len(text) <= 1000:
                raise ValueError("Invalid instruction or noise rate")
            noisy = corrupt(text, rate, random.Random(int(body.get("seed", 0))))
            result = process(noisy, self.server.drafter) if noisy.strip() else {
                "input": "", "status": "clarify", "reasons": ["No words remain"], "draft": None, "fields": {}}
            result.update(original=text, source=source, corruption_probability=rate)
            self.reply(200, result)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})
        except Exception:
            self.reply(500, {"error": "Local drafting failed"})


def make_server(port=8766, drafter=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT/"dashboard")))
    server.drafter = drafter
    report = json.loads((ROOT/"results/refined_resume/evaluation.json").read_text())
    server.recorded = [r["prediction"] for r in report["examples"]]
    server.metrics = json.loads((ROOT/"results/email_sim/evaluation.json").read_text())["rates"]
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--model", type=Path, help="Optional local instruction model")
    args = p.parse_args()
    server = make_server(args.port, LocalDrafter(args.model) if args.model else None)
    print(f"Email workbench at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
