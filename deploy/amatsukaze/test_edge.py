import hashlib
import http.client
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from edge import CHAT, MODELS, Edge, Origin


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.received.append((dict(self.headers), None))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"mio"},{"id":"kamimusuhi"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append((dict(self.headers), body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b"data: [DONE]\n\n")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = HTTPServer(("127.0.0.1", 0), Stub)
        cls.origin = Origin(("127.0.0.1", 0), Edge)
        cls.origin.operator = "owner"
        cls.origin.backend = cls.backend.server_port
        cls.origin.digest = hashlib.sha256(b"test").digest()
        for server in [cls.backend, cls.origin]:
            threading.Thread(target=server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for server in [cls.origin, cls.backend]:
            server.shutdown()
            server.server_close()

    def setUp(self):
        self.backend.received = []

    def request(self, path, data=None, key="test", extra=()):
        c = http.client.HTTPConnection("127.0.0.1", self.origin.server_port, timeout=3)
        c.putrequest("POST" if data else "GET", path)
        if key:
            c.putheader("Authorization", "Bearer " + key)
        if data:
            c.putheader("Content-Type", "application/json")
            c.putheader("Content-Length", len(data))
        for k, v in extra:
            c.putheader(k, v)
        c.endheaders(data)
        r = c.getresponse()
        value = r.status, r.read()
        c.close()
        return value

    def test_auth_and_scope(self):
        for key in ["bad", None]:
            self.assertEqual(self.request(MODELS, key=key)[0], 401)
        self.assertEqual(self.request(MODELS, extra=[("Authorization", "Bearer test")])[0], 401)
        for path in ["/", "/status", "/v1/mio", "/v1/social", "/v1/models?all"]:
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.backend.received, [])
        code, data = self.request(MODELS)
        self.assertEqual((code, json.loads(data)["data"]), (200, [{"id": "mio"}]))
        self.assertNotIn("Authorization", self.backend.received[0][0])

    def test_no_external_dispatch(self):
        for data in [b'{"model":"kamimusuhi","messages":[{"role":"user","content":"a"}]}',
                     b'{"model":"a","model":"mio","messages":[{"role":"user","content":"a"}]}',
                     b'{"model":"mio","messages":[]}', b'{"model":"mio","tool_choice":"required"}']:
            self.assertEqual(self.request(CHAT, data)[0], 400)
        for key, value in [("Origin", "https://example.org"), ("Content-Length", "2"),
                           ("Transfer-Encoding", "chunked")]:
            self.assertEqual(self.request(CHAT, b"{}", extra=[(key, value)])[0], 400)
        self.assertEqual(self.backend.received, [])

    def test_unsupported_controls_do_not_reach_the_individual(self):
        msg = dict(content="test", role="user")
        for key, value in [("stop", ["x"]), ("logprobs", True), ("seed", 42)]:
            raw = json.dumps({"model": "mio", "messages": [msg], key: value}).encode()
            self.assertEqual(self.request(CHAT, raw)[0], 400)
        self.assertEqual(self.backend.received, [])

    def test_opencode(self):
        msg = dict(content="test", role="user")
        request = dict(model="mio", messages=[dict(role="system", content="omit"), msg],
                       tools=[dict(name="omit")], stream=True, stream_options=dict(include_usage=True))
        for user, expected in [(None, "owner"), ("other", "api-other")]:
            raw = json.dumps(dict(request, user=user)).encode()
            self.assertEqual(self.request(CHAT, raw), (200, b"data: [DONE]\n\n"))
            headers, row = self.backend.received[-1]
            self.assertNotIn("Authorization", headers)
            self.assertEqual(row, dict(user=expected, model="mio", messages=[msg],
                                       stream=True, stream_options=dict(include_usage=True)))


if __name__ == "__main__":
    unittest.main()
