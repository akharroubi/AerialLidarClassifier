"""Where the licence of the members' models is checked, and how often.

The Railway and Power lines models are not part of the free plugin. A
licence key unlocks them: the key is checked by a small relay service of
the plugin author (not by code in this plugin alone), and the same relay
hands out the download of the models, so that they arrive by themselves
once the key is accepted.

``RELAY_URL`` is empty in a build made before the service exists: the
plugin then shows the lock screen exactly as before and never asks for a
key. The environment variable ``ALC_LICENCE_RELAY`` replaces it (tests
and development); only HTTPS is accepted, except for this computer
itself (``127.0.0.1`` / ``localhost``).

What the plugin sends to the relay: the key, a random label for this
installation ("QGIS a1b2c3d4", made once on this computer), and the name
of the model to download. Nothing else: no user name, no computer name,
no file name, no usage data.

The rules are meant to be generous to the holder of a licence: the
internet is needed once, to activate the key and download the model.
After that the licence works for a year without any contact. When the
internet is there, the plugin asks the relay about once a month, quietly;
an attempt that gets no answer changes nothing and is not repeated the
same day.
"""
import os
from urllib.parse import urlparse

RELAY_URL = ""
# Pages where a licence is bought. Each members' model is sold on its own:
# ``PURCHASE_URLS`` maps a classifier id ("railway", "power_lines") to the
# page of its product, and ``PURCHASE_URL`` is the page used for a
# classifier that has none (the store). All empty = the lock screen keeps
# its current button (core/registry.py, ``access_url``).
PURCHASE_URL = ""
PURCHASE_URLS = {}
PURCHASE_BUTTON = "Get a licence"

# Where the holder of a licence manages or cancels the subscription (the
# customer portal of the store). Shown in the licence window.
MANAGE_URL = ""
MANAGE_BUTTON = "Manage or cancel subscription"

VALIDATE_EVERY_S = 30 * 24 * 3600     # the key is checked again about once a month
OFFLINE_GRACE_S = 365 * 24 * 3600     # and stays valid a year without an answer
RETRY_AFTER_S = 24 * 3600             # an attempt (answered or not) is not repeated sooner
RENEWAL_GRACE_S = 14 * 24 * 3600      # time to see a renewal after the end date passed
REQUEST_TIMEOUT_MS = 20000
BACKGROUND_TIMEOUT_MS = 5000          # the quiet check, done while a panel opens

_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def relay_url() -> str:
    """The relay to talk to ("" when there is none or it is not acceptable)."""
    url = (os.environ.get("ALC_LICENCE_RELAY") or RELAY_URL or "").strip().rstrip("/")
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return url
    if parsed.scheme == "http" and parsed.hostname in _LOCAL_HOSTS:
        return url
    return ""


def available() -> bool:
    """True when this build knows a licence service."""
    return bool(relay_url())


def purchase_url(classifier_id: str = "") -> str:
    """Where the licence of ``classifier_id`` is bought ("" when this build
    knows no licence service or no page). Only HTTPS pages are accepted."""
    if not available():
        return ""
    url = str(PURCHASE_URLS.get(str(classifier_id)) or PURCHASE_URL or "").strip()
    return url if urlparse(url).scheme == "https" and urlparse(url).hostname else ""


def manage_url() -> str:
    """Where a subscription is managed or cancelled ("" when this build knows
    no licence service or no such page). Only HTTPS pages are accepted."""
    if not available():
        return ""
    url = str(MANAGE_URL or "").strip()
    return url if urlparse(url).scheme == "https" and urlparse(url).hostname else ""
