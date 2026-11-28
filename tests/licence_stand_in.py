"""A stand-in for the licence relay, on this computer, for the tests.

It answers the five requests of the relay contract the plugin uses
(utils/licence.py, utils/model_manager.py) with the same JSON as the real
service, from a table of keys held in memory:

    POST /v1/activate    {"key", "instance_name"}
    POST /v1/validate    {"key", "instance_id"}
    POST /v1/deactivate  {"key", "instance_id"}
    POST /v1/download    {"key", "instance_id", "model"}
    GET  /v1/models/<model>?token=...

Refusals carry ``{"ok": false, "code", "message"}`` with the codes
invalid_key, wrong_product, disabled, expired, limit_reached,
instance_unknown, unknown_model, not_entitled, bad_request, bad_token.

    relay = StandInRelay()
    relay.add_key("KEY-1", limit=1, entitlements=["railway"])
    relay.add_model("litept_l_rail_5cm", b"...", entitlement="railway")
    base = relay.start()          # "http://127.0.0.1:<port>"
    ...
    relay.stop()
"""
import hashlib
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MESSAGES = {
    "invalid_key": "This licence key is not known. Check that it was copied in full.",
    "wrong_product": "This key belongs to another product.",
    "disabled": "This licence was disabled by its issuer.",
    "expired": "This licence has reached its end date.",
    "limit_reached": "This key is already active on its maximum number of computers. Remove it "
                     "from one of them first (Licence > Remove from this computer).",
    "instance_unknown": "This computer is no longer registered for this key. Activate the key again.",
    "unknown_model": "This model is not distributed by the licence service.",
    "not_entitled": "This licence does not cover this model.",
    "bad_request": "The request is incomplete.",
    "bad_token": "The download link is no longer valid.",
}


class StandInRelay:
    TOKEN_SECONDS = 600

    def __init__(self):
        self.keys = {}
        self.models = {}
        self.tokens = {}
        self.requests = []          # (method, path) of everything received
        self._server = None
        self._thread = None
        self.base = ""

    # ---- test set-up ---------------------------------------------------
    def add_key(self, key, limit=2, entitlements=("railway", "power_lines"), holder="Test Holder",
                expires_at=None, status="active", product_ok=True):
        self.keys[key] = {"limit": int(limit), "entitlements": list(entitlements), "holder": holder,
                          "expires_at": expires_at, "status": status, "product_ok": product_ok,
                          "instances": {}}

    def add_model(self, model_id, content: bytes, entitlement):
        self.models[model_id] = {"content": content, "entitlement": entitlement}

    # ---- the contract --------------------------------------------------
    @staticmethod
    def refuse(code):
        return {"ok": False, "code": code, "message": MESSAGES[code]}

    def _usable(self, key):
        record = self.keys.get(key)
        if record is None:
            return None, self.refuse("invalid_key")
        if not record["product_ok"]:
            return None, self.refuse("wrong_product")
        if record["status"] == "disabled":
            return None, self.refuse("disabled")
        if record["status"] == "expired" or (
                record["expires_at"] is not None and time.time() >= record["expires_at"]):
            return None, self.refuse("expired")
        return record, None

    def _granted(self, record):
        return {"ok": True, "expires_at": record["expires_at"],
                "entitlements": list(record["entitlements"]), "holder": record["holder"]}

    def handle(self, path, body):
        key = str(body.get("key") or "")
        if not key:
            return self.refuse("bad_request")
        record, refusal = self._usable(key)
        if refusal:
            return refusal
        instance = str(body.get("instance_id") or "")
        if path == "/v1/activate":
            if len(record["instances"]) >= record["limit"]:
                return self.refuse("limit_reached")
            instance = uuid.uuid4().hex
            record["instances"][instance] = str(body.get("instance_name") or "")
            return dict(self._granted(record), instance_id=instance)
        if instance not in record["instances"]:
            return self.refuse("instance_unknown")
        if path == "/v1/validate":
            return self._granted(record)
        if path == "/v1/deactivate":
            del record["instances"][instance]
            return {"ok": True}
        if path == "/v1/download":
            model = self.models.get(str(body.get("model") or ""))
            if model is None:
                return self.refuse("unknown_model")
            if model["entitlement"] not in record["entitlements"]:
                return self.refuse("not_entitled")
            token = uuid.uuid4().hex
            self.tokens[token] = (str(body["model"]), time.time() + self.TOKEN_SECONDS)
            return {"ok": True, "url": f"{self.base}/v1/models/{body['model']}?token={token}",
                    "sha256": hashlib.sha256(model["content"]).hexdigest(),
                    "size": len(model["content"])}
        return self.refuse("bad_request")

    def content_for(self, model_id, token):
        granted = self.tokens.get(token)
        if granted is None or granted[0] != model_id or time.time() >= granted[1]:
            return None
        return self.models[model_id]["content"]

    # ---- the server ----------------------------------------------------
    def start(self) -> str:
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):      # quiet
                return

            def _send(self, status, payload, content_type="application/json"):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # noqa: N802
                relay.requests.append(("POST", self.path))
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                except ValueError:
                    body = {}
                answer = relay.handle(urlparse(self.path).path, body if isinstance(body, dict) else {})
                self._send(200 if answer.get("ok") else 403, answer)

            def do_GET(self):  # noqa: N802
                relay.requests.append(("GET", self.path))
                parsed = urlparse(self.path)
                token = (parse_qs(parsed.query).get("token") or [""])[0]
                model_id = parsed.path.rsplit("/", 1)[-1]
                content = relay.content_for(model_id, token) if parsed.path.startswith("/v1/models/") else None
                if content is None:
                    self._send(403, relay.refuse("bad_token"))
                else:
                    self._send(200, content, "application/octet-stream")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
