"""Where the licence of the members' models is checked, and how often.

The Railway and Power lines models are not part of the free plugin. A
licence key unlocks them: the key is checked by a small relay service of
the plugin author (not by code in this plugin alone), and the same relay
hands out the download of the models, so that they arrive by themselves
once the key is accepted.

``RELAY_URL`` is the address of that service. With an empty value the
plugin shows the lock screen without the key entry and never asks for a
key. The environment variable ``ALC_LICENCE_RELAY`` replaces it (tests
and development); only HTTPS is accepted, except for this computer
itself (``127.0.0.1`` / ``localhost``).

What the plugin sends to the relay: the key, a random label for this
installation ("QGIS a1b2c3d4", made once on this computer), and the name
of the model to download. Nothing else: no user name, no computer name,
no file name, no usage data. The same key and label go with a request to
free the places of the key (``/v1/free-places``), made only when the
holder asks for it in the licence window.

The rules are meant to be generous to the holder of a licence: the
internet is needed once, to activate the key and download the model.
After that the licence works without any contact until its end date
(one year after the purchase) and 14 days of grace. When the
internet is there, the plugin asks the relay about once a month, quietly;
an attempt that gets no answer changes nothing and is not repeated the
same day.
"""
import os
from urllib.parse import urlparse

RELAY_URL = "https://lidar-licence-relay.lidar-licence-relay.workers.dev"
# Pages that present a licence (what it is, its terms, its price) and where
# it is obtained. Each members' model has its own: ``PURCHASE_URLS`` maps a
# classifier id ("railway", "power_lines") to the page of its licence, and
# ``PURCHASE_URL`` is the page used for a classifier that has none.
PURCHASE_URL = ""
PURCHASE_URLS = {
    "railway": "https://buy.polar.sh/polar_cl_536ExruPHFBspoLAKRjmromNQqGbiGlek51Hm2Carrw",
    "power_lines": "https://buy.polar.sh/polar_cl_hWvuHSF4ridoXgMQoCGjekXdDLfRgkKWOWuD103XebR",
}
# The lock screen shows two steps: "1. Buy a licence", then "2. Enter your key".
PURCHASE_BUTTON = "Buy a licence"
KEY_BUTTON = "Enter your key"

# The customer page of the store: the holder's key, order and invoice. A
# licence is one payment for one year: nothing renews, so there is nothing
# to cancel. Shown in the licence window.
MANAGE_URL = "https://polar.sh/geomatic/portal"
MANAGE_BUTTON = "Your purchase and invoice"

# Where a holder writes when the places of a key cannot be freed from the
# licence window: a computer that held the key no longer has it
# (reinstalled, replaced, lost), and the places of the key were already
# freed twice in the last 365 days (the limit set by the licence service).
# The public address of the plugin (metadata.txt).
SUPPORT_CONTACT = "akharroubi2@gmail.com"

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
    """The customer page of the store ("" when this build knows no licence
    service or no such page). Only HTTPS pages are accepted."""
    if not available():
        return ""
    url = str(MANAGE_URL or "").strip()
    return url if urlparse(url).scheme == "https" and urlparse(url).hostname else ""
