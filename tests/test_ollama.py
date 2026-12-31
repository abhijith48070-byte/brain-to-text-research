import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from intentcore.cli import make_planner
from intentcore.errors import LLMError
from intentcore.llm import OllamaClient, _extract_json
from intentcore.planner import LLMPlanner
from intentcore.profile import EXAMPLE_PROFILE

GOOD = {"subject": "Leave request", "body": "Dear Ms. Rao,\n\nI would like leave for [dates of leave].",
        "missing": ["dates of leave"], "assumptions": []}


class FakeOllama(ThreadingHTTPServer):
    def __init__(self, reply):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.server.seen = (self.path, json.loads(self.rfile.read(length)))
                status, body = self.server.reply
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *a):
                pass
        super().__init__(("127.0.0.1", 0), Handler)
        self.reply, self.seen = reply, None
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class OllamaClientTests(unittest.TestCase):
    def serve(self, reply):
        server = FakeOllama(reply)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_request_shape_and_parsed_reply(self):
        server = self.serve((200, {"message": {"role": "assistant", "content": json.dumps(GOOD)}}))
        client = OllamaClient(model="m1", host=server.url)
        out = client.complete_json(system="SYS", user="USER", schema={"type": "object"}, name="email_plan")
        self.assertEqual(out, GOOD)
        path, body = server.seen
        self.assertEqual(path, "/api/chat")
        self.assertEqual((body["model"], body["stream"], body["format"]), ("m1", False, {"type": "object"}))
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertIn("SYS", body["messages"][0]["content"])
        self.assertEqual(body["messages"][1]["content"], "USER")

    def test_thinking_blocks_and_surrounding_text_are_tolerated(self):
        wrapped = "<think>let me think</think>\nHere you go: " + json.dumps(GOOD) + "\nHope that helps."
        server = self.serve((200, {"message": {"content": wrapped}}))
        out = OllamaClient(model="m", host=server.url).complete_json(system="s", user="u", schema={}, name="n")
        self.assertEqual(out, GOOD)

    def test_failures_become_llm_errors(self):
        for reply, fragment in [((404, {"error": "model not found"}), "ollama pull m"),
                                ((200, {"message": {"content": ""}}), "empty"),
                                ((200, {"message": {"content": "no json here"}}), "JSON"),
                                ((200, {"message": {"content": "[1, 2]"}}), "JSON")]:
            server = self.serve(reply)
            with self.assertRaises(LLMError) as ctx:
                OllamaClient(model="m", host=server.url).complete_json(system="s", user="u", schema={}, name="n")
            self.assertIn(fragment, str(ctx.exception))

    def test_unreachable_server_is_an_llm_error(self):
        server = FakeOllama((200, {}))
        url = server.url
        server.shutdown()
        server.server_close()
        with self.assertRaises(LLMError) as ctx:
            OllamaClient(host=url, timeout=2).complete_json(system="s", user="u", schema={}, name="n")
        self.assertIn("Is it running", str(ctx.exception))

    def test_host_without_scheme_and_env_defaults(self):
        self.assertEqual(OllamaClient(host="127.0.0.1:11434").host, "http://127.0.0.1:11434")
        self.assertEqual(OllamaClient().model, OllamaClient.DEFAULT_MODEL)

    def test_planner_uses_a_local_model_and_still_enforces_grounding(self):
        server = self.serve((200, {"message": {"content": json.dumps(GOOD)}}))
        planner = LLMPlanner(OllamaClient(model="m", host=server.url))
        out = planner.plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertEqual(out.generator, "llm")
        bad = dict(GOOD, body="Dear Ms. Rao,\n\nI have a fever and will be back on 3 June.")
        server.reply = (200, {"message": {"content": json.dumps(bad)}})
        out = planner.plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertEqual(out.generator, "template_fallback")

    def test_provider_selection(self):
        from types import SimpleNamespace as NS
        self.assertEqual(type(make_planner(NS(provider=None, llm=False, model=None))).__name__, "TemplatePlanner")
        p = make_planner(NS(provider="ollama", llm=False, model="gemma3:4b"))
        self.assertIsInstance(p.client, OllamaClient)
        self.assertEqual(p.client.model, "gemma3:4b")
        self.assertEqual(type(make_planner(NS(provider=None, llm=True, model=None)).client).__name__, "AnthropicClient")

    def test_extract_json(self):
        self.assertEqual(_extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(_extract_json('noise {"a": 1} noise'), {"a": 1})


if __name__ == "__main__":
    unittest.main()
