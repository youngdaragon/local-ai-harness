"""A loopback stand-in for the Ollama HTTP API used by unit tests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

from local_ai_harness.providers.transports import MODELS, TASK_MODELS


class FakeOllama:
    """Serve /api/tags and /api/ps from lists and answer POSTs with a callable.

    `reply(path, body)` returns a dict to send as JSON, an int HTTP status, or (status, dict) for an
    error status with a JSON body.
    Every POST is recorded in `calls` as (path, body).
    """

    def __init__(self, test, *, tags=(), loaded=(), reply=None):
        self.calls = []
        self.loaded = list(loaded)
        self.unload_works = True
        self.ps_status = None
        digests = {**MODELS, **TASK_MODELS}
        self.tags = [{"name": name, "digest": digests.get(name, "0" * 64)} for name in tags]
        self.reply = reply or (lambda path, body: {"model": body.get("model"), "done": True,
                                                    "done_reason": "unload"})
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def respond(self, value):
                if type(value) is int:
                    self.send_error(value)
                    return
                status, value = value if isinstance(value, tuple) else (200, value)
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/ps":
                    self.respond(fake.ps_status or {"models": fake.loaded})
                else:
                    self.respond({"models": fake.tags})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append((self.path, body))
                if (fake.unload_works and body.get("keep_alive") == 0 and not body.get("prompt")
                        and not body.get("messages")):
                    fake.loaded = [entry for entry in fake.loaded if entry.get("name") != body.get("model")]
                self.respond(fake.reply(self.path, body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        Thread(target=self.server.serve_forever, daemon=True).start()
        test.addCleanup(self.server.server_close)
        test.addCleanup(self.server.shutdown)
