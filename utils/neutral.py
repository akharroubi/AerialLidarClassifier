"""Messages that name a model by what it classifies.

The weights files, their folders and the download addresses carry internal
names. An error of the system, of the network or of a library quotes them
as they are: a path in "Permission denied: '...'", an address in a network
error. ``neutral_text`` puts the name of the model in their place before
such a text reaches the user (the log, the panel, the message bar,
Processing). The files, the folders and the addresses themselves do not
change, and a traceback keeps its module paths for support.
"""

import re

_URL = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
_RELEASE = re.compile(r"/releases/download/([^/]+)/")
_NO_ADDRESS = "the download address"


def source_label(url) -> str:
    """Where a download comes from, for a message: the host of ``url`` and,
    for a GitHub release, its tag. The file name and the rest of the address
    are left out (an address may also carry a download token). An address
    that cannot be read as one is "the download address": this only words a
    message and never decides whether a download is tried."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(url))
        host = parts.hostname
        path = parts.path or ""
    except ValueError:
        return _NO_ADDRESS
    if not host:
        return _NO_ADDRESS
    match = _RELEASE.search(path)
    return f"{host} (release {match.group(1)})" if match else host


def os_reason(error) -> str:
    """Why the system refused, without the file it names: "Permission
    denied" for ``PermissionError(13, "Permission denied", path)``."""
    reason = getattr(error, "strerror", None)
    if reason:
        return str(reason).strip().rstrip(".")
    return neutral_text(str(error)).strip().rstrip(".") or type(error).__name__


def _known():
    """(weights file, internal id, name in a sentence, folders of its
    download addresses) of every model, the longest file name first (one
    internal id starts another's file name)."""
    from ..core.registry import MODELS
    rows = []
    for spec in MODELS:
        folders = tuple(str(url).rsplit("/", 1)[0].lower() for url in spec.weights_urls or ())
        rows.append((str(spec.weights_filename), str(spec.id), str(spec.short_name), folders))
    return sorted(rows, key=lambda row: -len(row[0]))


def neutral_text(text) -> str:
    """``text`` with the name of the model in place of its weights file, of
    its folder and of its internal id, and with the host in place of an
    address that names them or carries a download token. A text that names
    none of these comes back as it is. Never raises."""
    text = str(text)
    try:
        return _neutral(text)
    except Exception:           # a message is never lost to its own wording
        return text


def _neutral(text: str) -> str:
    rows = _known()
    low = text.lower()
    if "http" not in low and not any(
            file.lower() in low or ident.lower() in low for file, ident, _name, _folders in rows):
        return text

    def address(match):
        url = match.group(0)
        piece = url.lower()
        named = "token=" in piece or any(
            file.lower() in piece or ident.lower() in piece
            or any(piece.startswith(folder) for folder in folders)
            for file, ident, _name, folders in rows)
        return source_label(url) if named else url

    text = _URL.sub(address, text)
    edge = r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])"
    for file, ident, name, _folders in rows:
        weights = f"the weights file of the {name}"
        escaped = re.escape(file)
        # The path as the system quotes it, then a path without spaces, then
        # the file name alone.
        text = re.sub(r"(['\"])(?:(?!\1).)*?" + escaped + r"\1", weights, text, flags=re.IGNORECASE)
        # A Windows path from its drive: its folders may hold spaces.
        text = re.sub(r"[A-Za-z]:[\\/](?:[^\\/\n'\"<>|*?:]*[\\/])*" + escaped, weights, text,
                      flags=re.IGNORECASE)
        text = re.sub(r"[\\/][^\s'\"<>|*?]*" + escaped, weights, text, flags=re.IGNORECASE)
        text = re.sub(escaped, weights, text, flags=re.IGNORECASE)
    for _file, ident, name, _folders in rows:
        escaped = re.escape(ident)
        # The configuration file named after the id, a folder of that name
        # in a path, then the id alone.
        text = re.sub(r"(?<![A-Za-z0-9_])" + escaped + r"\.json(?![A-Za-z0-9_])",
                      f"the configuration file of the {name}", text, flags=re.IGNORECASE)
        text = re.sub(r"([\\/]+)" + escaped + r"(?=[\\/'\"\s]|$)",
                      lambda m: f"{m.group(1)}(folder of the {name})", text, flags=re.IGNORECASE)
        text = re.sub(edge.format(escaped), f"the {name}", text, flags=re.IGNORECASE)
    return text
