"""Small, closed Cloudflare Tunnel origin. Never expose the resident admin listener."""
import hashlib
import hmac
import http.client
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LIMIT = 524288
MODELS = "/v1/models"
CHAT = "/v1/chat/completions"


def unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key")
    return value


# Tool declarations are accepted for text-only OpenCode compatibility.
# Unknown generation controls must not silently disappear in the proxy.
OPTIONS = ("n", "stream", "stream_options", "max_tokens",
           "max_completion_tokens", "temperature", "top_p")
ALLOWED = frozenset(("model", "messages", "user", "tools", "tool_choice", "parallel_tool_calls", *OPTIONS))


def project(raw, operator):
    obj = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    if (not isinstance(obj, dict) or obj.get("model") != "mio"
            or obj.get("tool_choice") not in (None, "none", "auto")
            or not ALLOWED.issuperset(obj)):
        raise ValueError("text model only")
    messages = obj.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 160:
        raise ValueError("messages")
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        raise ValueError("final user text required")
    # No system prompt, prior turns, client tools, paths or arbitrary subject references.
    subject = operator
    if obj.get("user") is not None:
        if not isinstance(obj["user"], str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,60}", obj["user"]):
            raise ValueError("user")
        subject = "api-" + obj["user"]
    out = {"user": subject, "messages": [{"role": "user", "content": last["content"]}]}
    for field in ("model", *OPTIONS):
        if field in obj:
            out[field] = obj[field]
    return json.dumps(out, allow_nan=False, ensure_ascii=False).encode()


class Edge(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, code, content_type, body):
        self.send_response_only(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Connection", "close")
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        error = {"message": message, "type": "invalid_request_error" if code < 500 else "server_error"}
        self.send_body(code, "application/json", json.dumps({"error": error}).encode())

    def authorized(self):
        tokens = self.headers.get_all("Authorization", [])
        if len(tokens) != 1 or not tokens[0].startswith("Bearer "):
            return False
        digest = hashlib.sha256(tokens[0][7:].encode()).digest()
        return hmac.compare_digest(digest, self.server.digest)

    def forward(self):
        self.close_connection = True
        if (self.command, self.path) not in (("GET", MODELS), ("POST", CHAT)):
            return self.fail(404, "Unknown route")
        if not self.authorized():
            return self.fail(401, "Bearer key required")
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.backend, timeout=105)
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if (len(lengths) > 1 or any(k in self.headers for k in
                    ("Transfer-Encoding", "Content-Encoding", "Origin", "Upgrade", "Expect"))):
                raise ValueError("header")
            body = None
            if self.path == CHAT:
                if (self.headers.get_content_type() != "application/json" or not lengths
                        or not re.fullmatch(r"[0-9]{1,6}", lengths[0])
                        or not 1 <= int(lengths[0]) <= LIMIT):
                    raise ValueError("content")
                raw = self.rfile.read(int(lengths[0]))
                if len(raw) != int(lengths[0]):
                    raise ValueError("short request")
                body = project(raw, self.server.operator)
            elif lengths and lengths != ["0"]:
                raise ValueError("GET body")
            upstream.request(self.command, self.path, body, {"Content-Type": "application/json"})
            result = upstream.getresponse()
            raw = result.read(2097153)
            if result.status == 400:
                return self.fail(400, "Use a final text message with model mio")
            if result.status != 200 or len(raw) > 2097152:
                raise OSError("unavailable")
            if self.path == MODELS:
                rows = [m for m in json.loads(raw)["data"] if m["id"] == "mio"]
                if len(rows) != 1:
                    raise OSError("unavailable")
                raw = json.dumps({"object": "list", "data": rows}).encode()
            mime = result.getheader("Content-Type", "").split(";")[0]
            if mime not in ("application/json", "text/event-stream"):
                raise OSError("bad type")
            self.send_body(200, mime + "; charset=utf-8", raw)
        except (ValueError, KeyError, TypeError, RecursionError):
            self.fail(400, "Invalid text request")
        except (http.client.HTTPException, OSError):
            self.fail(503, "Mio unavailable. Do not automatically resend.")
        finally:
            upstream.close()

    do_GET = do_POST = forward


class Origin(ThreadingHTTPServer):
    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(12)
        return conn, addr

    def handle_error(self, *args):
        # Do not send tracebacks with request information to journald.
        pass


if __name__ == "__main__":
    cfg = Path(sys.argv[1])
    with Origin(("127.0.0.1", 7860), Edge) as server:
        server.digest = bytes.fromhex((cfg / "api.sha256").read_text().strip())
        server.operator = json.loads((cfg / "resident.json").read_bytes())["social"]["operator_subject"]
        if len(server.digest) != 32 or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", server.operator):
            raise ValueError("missing private configuration")
        server.backend = 18763
        server.serve_forever()
