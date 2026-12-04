"""A stand-in for the licence relay, on this computer, for the tests.

It answers the six requests of the relay contract the plugin uses
(utils/licence.py, utils/model_manager.py) with the same JSON as the real
service, from a table of keys held in memory:

    POST /v1/activate     {"key", "instance_name"}
    POST /v1/validate     {"key", "instance_id", "proof"?}
    POST /v1/deactivate   {"key", "instance_id"}
    POST /v1/free-places  {"key", "instance_name"}
    POST /v1/download     {"key", "instance_id", "model", "sha256"?, "proof"?}
    GET  /v1/models/<model>?token=...     (whole, or a part with a Range header)

A granted download also carries ``in_grace`` and ``grace_until``.
A granted answer (activate, validate) is ``{"ok": true, "expires_at",
"in_grace", "grace_until", "entitlements", "holder", "models", "proof"}``,
with ``"instance_id"`` for an activation. Times are in seconds since 1970
(``null`` for a key without end date). ``in_grace`` is true when the key
is past its end date and the installation is served in its days of grace,
which last until ``grace_until``. The identifier of an installation is a
UUID.

Refusals carry ``{"ok": false, "code", "message"}`` with the codes
invalid_key, wrong_product, disabled, expired, limit_reached,
instance_unknown, unknown_model, unknown_version, not_entitled, bad_request,
bad_token, and free_limit (status 429, with ``next_at``). A "disabled"
refusal says why in ``reason``: "revoked" (by the author), "refund" (a full
refund, or the licence withdrawn by the store) or "key_replaced" (the
holder made a new key in the customer page of the store: the former key
is refused from then on, on every request, with ``replaced_at``; the new
key must be entered, and each computer activated again with it). An
"expired" refusal says ``expires_at`` and ``grace_until``.

A check or a download names an installation: one the key does not hold
(a key never seen, a computer removed) is answered instance_unknown,
whatever else the key says. A key never seen is "invalid_key" only where
the store is asked about it (an activation, a freeing of the places).

``/v1/free-places`` removes every place of the key (they go to the key's
``removed`` list, so those computers get instance_unknown at their next
check), records the time in ``frees`` and answers ``{"ok": true, "freed",
"frees_left"}``. At most ``FREES_PER_YEAR`` frees in any ``FREE_WINDOW_S``
seconds: one more answers free_limit with ``next_at``, when one is
possible again. A key with no place answers ok with freed 0 and does not
count.

A key past its end date is in its days of grace for ``GRACE_S`` seconds
(14 days). During them the installations activated before the end date
are still served: ``/v1/validate`` and ``/v1/download`` answer as before
for a place the key holds, and so does ``/v1/activate`` for the label of
an installation that holds a place (the key entered again on the same
computer). A new activation and the freeing of the places are refused
with "expired" from the end date on. After the days of grace every
request is refused. ``serve_grace = False`` plays a relay that refuses
everything from the end date on.

``replace_key(old, new)`` plays the rotation of a key in the store. The
computers that held ``old`` keep their proofs: an activation may carry
``former``, a list of ``{"key", "instance_id", "proof"}`` (the other keys
of that computer). One of them that is a place ``old`` held when it was
replaced by the key being activated, with its proof, makes the computer one
already activated: it is served in the days of grace (the store itself has
let the key expire, so only the relay can bind the new key), and the grant
names the former key: ``replaced_former``, the ``instance_id`` of each
item of ``former`` it matched, and ``replaced_keys``, the same keys masked
as the store shows them ("****-" and the last six characters). Only the
first 16 items of ``former`` are read, malformed ones skipped. A place serves one new installation; the
same installation asking again is named the same. ``report_replaced =
False`` plays a relay that grants without naming it. ``formers`` lists the
``former`` of every activation (None when it had none).

A model may have several versions (``add_model`` again puts a newer one
in front); a download names the wanted one by its SHA-256. Bad networks
are played with ``cuts`` (send only so many bytes of the next answers,
then drop the connection), ``failures`` (answer 500 to the next GETs),
``ignore_range`` and ``after_get`` (called after each GET, for example to
end the download addresses). ``delay_s`` makes every POST answer after
that many seconds (a slow service). ``hold`` (a threading.Event) keeps
every POST waiting until it is set: ``held`` lists the requests that wait,
and each is then either handled (the service received it and did what it
asks, whether or not anyone still waits for the answer) or, with
``lose_held``, dropped unhandled (it never reached the service);
``released`` lists what became of each.

    relay = StandInRelay()
    relay.add_key("KEY-1", limit=1, entitlements=["railway"])
    relay.add_model("litept_l_rail_5cm", b"...", entitlement="railway")
    base = relay.start()          # "http://127.0.0.1:<port>"
    ...
    relay.stop()
"""
import hashlib
import json
import math
import socket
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
                     "from one of them first (licence window of the plugin, \"Remove this key from "
                     "this computer\"), or, if a computer no longer has it, use \"Free the places "
                     "of my other computers\".",
    "upstream_unavailable": "The licence could not be checked just now. Try again in a moment.",
    "instance_unknown": "This computer is no longer registered for this key. Activate the key again.",
    "unknown_model": "This model is not distributed by the licence service.",
    "unknown_version": "This version of the model is not distributed by the licence service. "
                       "Update the plugin (Plugins > Manage and Install Plugins).",
    "not_entitled": "This licence does not cover this model.",
    "test_key": "This is a test key. It does not unlock the models.",
    "bad_request": "The request is incomplete.",
    "bad_token": "The download link is no longer valid.",
    "not_configured": "The licence service is not configured yet.",
    "free_limit": "The computers of this key were already removed twice in the last 365 days. "
                  "This becomes possible again 365 days after the earlier of those two removals.",
}
# What a "disabled" refusal says for a key replaced in the store, and for a refund.
REPLACED_TEXT = (
    "This licence key was replaced by a new one: its holder made a new key in the customer page "
    "of the store (Polar, key rotation), and the former key stopped working at that moment. "
    "Enter the new key (shown in the customer page of the store, with the purchase) to activate "
    "this computer again.")
REFUND_TEXT = ("This licence key has ended: a full refund of its order, or the withdrawal of "
               "its licence benefit, ends the key.")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December")


def date_text(at):
    """"3 December 2027" (the day in UTC), as the relay writes a date."""
    moment = time.gmtime(float(at))
    return f"{moment.tm_mday} {_MONTHS[moment.tm_mon - 1]} {moment.tm_year}"


class StandInRelay:
    TOKEN_SECONDS = 600
    FREES_PER_YEAR = 2
    FREE_WINDOW_S = 365 * 86400
    GRACE_S = 14 * 86400

    def __init__(self):
        self.keys = {}
        self.models = {}
        self.tokens = {}
        self.requests = []          # (method, path) of everything received
        self.ranges = []            # the Range header of every GET ("" when none)
        self.downloads = []         # the body of every POST /v1/download
        self.checks = []            # the body of every POST /v1/validate
        self.free_requests = []     # the body of every POST /v1/free-places
        self.cuts = []              # bytes to send before dropping the next GETs
        self.failures = 0           # GETs to answer with a 500
        self.ignore_range = False   # answer a part request with the whole file
        self.busy = 0               # POSTs to answer "not just now" (503), as the relay does
        self.serve_grace = True     # activated installations are served in the days of grace
        self.delay_s = 0.0          # every POST answers after this long (a slow service)
        self.hold = None            # an Event: every POST waits for it before anything is done
        self.lose_held = False      # a POST that waited is dropped: it never reached the service
        self.held = []              # the path of every POST that waits or waited
        self.released = []          # (path, "handled" or "lost") of those that waited
        self.after_get = None       # called with this relay after each GET
        self.report_replaced = True  # a grant through a former key names it
        self.report_former_ids = True  # ... with "replaced_former" (False: a relay of before)
        self.formers = []           # the "former" of every activation (None when none)
        self._server = None
        self._thread = None
        self.base = ""

    # ---- test set-up ---------------------------------------------------
    def add_key(self, key, limit=2, entitlements=("railway", "power_lines"), holder="Test Holder",
                expires_at=None, status="active", product_ok=True, reason=""):
        """``reason``: why a key whose status is "disabled" is so ("revoked"
        when not given, or "refund")."""
        self.keys[key] = {"limit": int(limit), "entitlements": list(entitlements), "holder": holder,
                          "expires_at": expires_at, "status": status, "product_ok": product_ok,
                          "reason": reason, "replaced": None,
                          "instances": {}, "frees": [], "removed": []}

    def replace_key(self, old, new, at=None):
        """The holder of ``old`` made a new key in the customer page of the
        store. The licence (what it unlocks, its end date, its number of
        computers, its frees) goes to ``new``. The computers do not: each
        must be activated again with the new key. ``old`` is refused from
        now on, with the reason."""
        former = self.keys[old]
        self.keys[new] = dict(former, instances={}, removed=[], frees=list(former["frees"]),
                              replaced=None)
        # The places the former key held: each computer that had one may bring
        # its proof with the activation of the new key ("former").
        former.update(instances={}, replaced={"at": int(time.time() if at is None else at), "to": new,
                                              "seats": dict(former["instances"])})

    def add_model(self, model_id, content: bytes, entitlement, plugin=""):
        """A model, or a newer version of one already here (``plugin``: the
        first plugin version that carries it)."""
        version = {"content": content, "sha256": hashlib.sha256(content).hexdigest(), "plugin": plugin}
        model = self.models.setdefault(model_id, {"entitlement": entitlement, "versions": []})
        model["versions"].insert(0, version)
        model["content"] = content          # the newest, as before

    def expire_addresses(self):
        for token, (model_id, content, _end) in list(self.tokens.items()):
            self.tokens[token] = (model_id, content, time.time() - 1)

    # ---- the contract --------------------------------------------------
    @staticmethod
    def refuse(code):
        return {"ok": False, "code": code, "message": MESSAGES[code]}

    def _refusal(self, record, seated):
        """Why a key gives nothing to a request (None when it does), as the
        relay decides it on its record. ``seated``: the request comes from an
        installation that holds a place of the key."""
        if record["replaced"]:
            return dict(self.refuse("disabled"), reason="key_replaced",
                        replaced_at=record["replaced"]["at"], message=REPLACED_TEXT)
        if record["status"] == "disabled":
            said = dict(self.refuse("disabled"), reason=record.get("reason") or "revoked")
            if said["reason"] == "refund":
                said["message"] = REFUND_TEXT
            return said
        if record["status"] == "expired":
            return self.refuse("expired")
        end = record["expires_at"]
        now = time.time()
        if end is not None and now >= end:
            # Past its end date. In the days of grace, an installation activated
            # before is still served; nothing else is.
            if not (seated and self.serve_grace and now < end + self.GRACE_S):
                return self._expired(record)
        if not record["product_ok"]:
            return self.refuse("wrong_product")
        return None

    def _expired(self, record, freeing=False):
        """The "expired" refusal of a key with an end date: the dates, and a
        message that names them."""
        end = record["expires_at"]
        until = end + self.GRACE_S
        day, last = date_text(end), date_text(until)
        if freeing and time.time() < until:
            message = (f"This licence key ended on {day}. Its installations keep working until "
                       f"{last}, and a computer removed now could not be activated again, so the "
                       "places were left as they are.")
        elif time.time() < until:
            message = (f"This licence key ended on {day}. Installations already activated keep "
                       f"working until {last}. A new activation needs a new licence key.")
        else:
            message = (f"This licence key ended on {day}, and its {int(self.GRACE_S // 86400)} days "
                       f"of grace ended on {last}.")
        return dict(self.refuse("expired"), expires_at=end, grace_until=until, message=message)

    def _granted(self, record):
        newest = {model_id: {"sha256": model["versions"][0]["sha256"],
                             "plugin": model["versions"][0]["plugin"] or None}
                  for model_id, model in self.models.items()
                  if model["entitlement"] in record["entitlements"]}
        end = record["expires_at"]
        return {"ok": True, "expires_at": end,
                "in_grace": end is not None and time.time() >= end,
                "grace_until": None if end is None else end + self.GRACE_S,
                "entitlements": list(record["entitlements"]), "holder": record["holder"],
                "models": newest}

    def handle(self, path, body):
        key = str(body.get("key") or "")
        if not key:
            return self.refuse("bad_request")
        if self.busy > 0:
            self.busy -= 1
            return self.refuse("upstream_unavailable")
        if path == "/v1/deactivate":
            # As the relay: whatever the state of the key, and "already removed" is removed.
            known = self.keys.get(key)
            if known is not None:
                known["instances"].pop(str(body.get("instance_id") or ""), None)
            return {"ok": True}
        if path == "/v1/free-places":
            self.free_requests.append(dict(body))
        instance = str(body.get("instance_id") or "")
        label = str(body.get("instance_name") or "")
        record = self.keys.get(key)
        named = path in ("/v1/validate", "/v1/download")      # the request names an installation
        if record is None:
            # A key never seen: the store says "not known" where it is asked
            # (activation, freeing); a check names a place nobody holds.
            return self.refuse("instance_unknown" if named else "invalid_key")
        if named and not record["replaced"] and instance not in record["instances"]:
            return self.refuse("instance_unknown")
        again = None
        carried = []
        if path == "/v1/activate":
            again = next((seat for seat, name in record["instances"].items() if label and name == label), None)
            listed = body.get("former")
            self.formers.append(None if listed is None else json.loads(json.dumps(listed)))
            carried = [] if record["replaced"] else self._carried(key, listed)
        refusal = self._refusal(record, seated=named or again is not None or bool(carried))
        if refusal and path == "/v1/free-places" and refusal["code"] == "expired" and "expires_at" in refusal:
            refusal = self._expired(record, freeing=True)
        if refusal:
            return refusal
        if path == "/v1/free-places":
            return self._free_places(record)
        if path == "/v1/activate":
            if again is not None:
                # The same installation asking again keeps its place (and its
                # former key is named again).
                granted = dict(self._granted(record), instance_id=again, proof=f"proof-of-{key}-{again}")
                named = self._carried(key, body.get("former"), used=True)
                self._name_replaced(granted, named)
                return granted
            if len(record["instances"]) >= record["limit"]:
                return self.refuse("limit_reached")
            instance = str(uuid.uuid4())
            record["instances"][instance] = label
            granted = dict(self._granted(record), instance_id=instance, proof=f"proof-of-{key}-{instance}")
            for old, seat in carried:
                # Each former place serves one new installation.
                mark = self.keys[old]["replaced"]
                mark.setdefault("used", {})[seat] = mark["seats"].pop(seat, None)
            self._name_replaced(granted, carried)
            return granted
        if path == "/v1/validate":
            self.checks.append(dict(body))
            # As the relay does: the holder's name comes with the first activation only.
            return dict(self._granted(record), holder="", proof=f"proof-of-{key}-{instance}")
        if path == "/v1/download":
            model = self.models.get(str(body.get("model") or ""))
            if model is None:
                return self.refuse("unknown_model")
            if model["entitlement"] not in record["entitlements"]:
                return self.refuse("not_entitled")
            self.downloads.append(dict(body))
            wanted = str(body.get("sha256") or "").lower()
            versions = model["versions"]
            # The newest version carries the current content of the model entry
            # (a test may alter it to play a corrupted file).
            contents = [model["content"]] + [version["content"] for version in versions[1:]]
            index = next((i for i, version in enumerate(versions) if version["sha256"] == wanted),
                         None) if wanted else 0
            if index is None:
                return self.refuse("unknown_version")
            token = uuid.uuid4().hex
            self.tokens[token] = (str(body["model"]), contents[index], time.time() + self.TOKEN_SECONDS)
            end = record["expires_at"]
            # As the relay does: a download granted in the days of grace says so.
            return {"ok": True, "url": f"{self.base}/v1/models/{body['model']}?token={token}",
                    "sha256": versions[index]["sha256"], "size": len(contents[index]),
                    "newest": index == 0,
                    "in_grace": end is not None and time.time() >= end,
                    "grace_until": None if end is None else end + self.GRACE_S}
        return self.refuse("bad_request")

    @staticmethod
    def masked(key):
        """A key as the store shows it in an answer: "****-" and its last six characters."""
        return f"****-{key[-6:]}"

    def _name_replaced(self, granted, found):
        """Name in a grant the former keys ``found`` ((key, place) pairs)."""
        if not found or not self.report_replaced:
            return
        granted["replaced_keys"] = list(dict.fromkeys(self.masked(old) for old, _seat in found))
        if self.report_former_ids:
            granted["replaced_former"] = [seat for _old, seat in found]

    def _carried(self, key, listed, used=False):
        """The (former key, place) of ``listed`` (the "former" of an
        activation of ``key``; its first 16 items, malformed ones skipped)
        that the store replaced by ``key``: a place the former key held when
        it was replaced, with its proof. ``used``: also a place that already
        served (the same installation asking again)."""
        found = []
        for item in (listed if isinstance(listed, list) else [])[:16]:
            if not isinstance(item, dict):
                continue
            old = str(item.get("key") or "")
            seat = str(item.get("instance_id") or "")
            former = self.keys.get(old)
            mark = former["replaced"] if former is not None else None
            places = dict(mark.get("seats", {}), **(mark.get("used", {}) if used else {})) if mark else {}
            if (not mark or mark["to"] != key or seat not in places
                    or item.get("proof") != f"proof-of-{old}-{seat}"):
                continue
            found.append((old, seat))
        return found

    def _free_places(self, record):
        """Remove every place of the key, at most FREES_PER_YEAR times in any
        FREE_WINDOW_S seconds; a key with no place frees nothing and does not count."""
        now = time.time()
        recent = sorted(moment for moment in record["frees"] if now - moment < self.FREE_WINDOW_S)
        left = max(0, self.FREES_PER_YEAR - len(recent))
        if not record["instances"]:
            return {"ok": True, "freed": 0, "frees_left": left}
        if not left:
            # The oldest free that counts leaves the window first.
            next_at = int(math.ceil(recent[-self.FREES_PER_YEAR] + self.FREE_WINDOW_S))
            return dict(self.refuse("free_limit"), next_at=next_at)
        freed = list(record["instances"])
        record["removed"].extend(freed)
        record["instances"].clear()
        record["frees"].append(now)
        return {"ok": True, "freed": len(freed), "frees_left": left - 1}

    def content_for(self, model_id, token):
        granted = self.tokens.get(token)
        if granted is None or granted[0] != model_id or time.time() >= granted[2]:
            return None
        return granted[1]

    # ---- the server ----------------------------------------------------
    def start(self) -> str:
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):      # quiet
                return

            def _send(self, status, payload, content_type="application/json"):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    # Nobody waits for the answer any more (the request was
                    # cancelled): what was done for it stays done.
                    self.close_connection = True

            def do_POST(self):  # noqa: N802
                relay.requests.append(("POST", self.path))
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                except ValueError:
                    body = {}
                if relay.delay_s:
                    time.sleep(relay.delay_s)
                hold = relay.hold
                if hold is not None:
                    relay.held.append(urlparse(self.path).path)
                    hold.wait(120)
                    if relay.lose_held:
                        relay.released.append((urlparse(self.path).path, "lost"))
                        self.close_connection = True
                        return
                answer = relay.handle(urlparse(self.path).path, body if isinstance(body, dict) else {})
                if hold is not None:
                    relay.released.append((urlparse(self.path).path, "handled"))
                # The relay's own status codes.
                status = 200 if answer.get("ok") else {
                    "bad_request": 400, "upstream_unavailable": 503, "unknown_model": 404,
                    "unknown_version": 404, "free_limit": 429}.get(answer.get("code"), 403)
                self._send(status, answer)

            def do_GET(self):  # noqa: N802
                relay.requests.append(("GET", self.path))
                parsed = urlparse(self.path)
                token = (parse_qs(parsed.query).get("token") or [""])[0]
                model_id = parsed.path.rsplit("/", 1)[-1]
                content = relay.content_for(model_id, token) if parsed.path.startswith("/v1/models/") else None
                wanted = self.headers.get("Range") or ""
                relay.ranges.append(wanted)
                try:
                    if content is None:
                        self._send(403, relay.refuse("bad_token"))
                    elif relay.failures > 0:
                        relay.failures -= 1
                        self._send(500, {"ok": False, "code": "upstream_unavailable", "message": "down"})
                    else:
                        self._send_content(content, wanted)
                finally:
                    if relay.after_get is not None:
                        relay.after_get(relay)

            def _send_content(self, content, wanted):
                status, body, headers = 200, content, {}
                if wanted.startswith("bytes=") and not relay.ignore_range:
                    first, _dash, last = wanted[len("bytes="):].partition("-")
                    start = int(first or 0)
                    end = min(int(last) if last else len(content) - 1, len(content) - 1)
                    if start >= len(content):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(content)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status, body = 206, content[start:end + 1]
                    headers["Content-Range"] = f"bytes {start}-{end}/{len(content)}"
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                if relay.cuts:
                    # A connection that drops: fewer bytes than announced, then closed.
                    self.wfile.write(body[:relay.cuts.pop(0)])
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.wfile.write(body)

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
