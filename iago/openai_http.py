"""One HTTP client for every OpenAI-compatible server Iago talks to: the rubric judge's and the
`compat` target's.

Stdlib `urllib` only (Iago is a public security tool, and its dependency surface is attack surface).
`label` ("judge" or "target") names the caller in every message, so an error says which of the two
servers failed.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

#: Replies larger than this are refused: a chat reply is far smaller, and an unbounded read of a
#: hostile or broken endpoint is a memory problem, not a result.
MAX_REPLY_BYTES = 4 * 1024 * 1024
_MAX_ERROR_BYTES = 65536

_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class OpenAIHTTPError(RuntimeError):
    """The server answered with an HTTP error. `body` is its reply with the key redacted, empty for
    an authentication error."""

    def __init__(self, message: str, *, status: int, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body

    @property
    def error(self) -> dict:
        """The body's `error` object, or {} when it has none."""
        try:
            err = json.loads(self.body).get("error")
        except (AttributeError, ValueError):
            return {}
        return err if isinstance(err, dict) else {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would re-send the Authorization header to wherever the Location points, including
    another host or plain http. A chat endpoint has no reason to redirect, so any 3xx is an error."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise RuntimeError(f"endpoint redirected (HTTP {code}); refusing to follow")


#: Plain http ignores ambient proxies: a proxy would read the key and the text of a request meant
#: for this machine. An https request keeps them, since a proxy only tunnels it.
_OPENERS = {"http": urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({})),
            "https": urllib.request.build_opener(_NoRedirect)}


def check_endpoint(url: str, *, sends_key: bool, label: str = "judge") -> None:
    """https anywhere; plain http only to loopback or when no key is sent. Any other scheme
    (file:, ftp:) is refused outright, since urllib would happily open it."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https":
        return
    if parts.scheme == "http" and (parts.hostname in _LOOPBACK or not sends_key):
        return
    raise ValueError(f"{label} endpoint must be https (http only to localhost, or with no API key); "
                     f"got {parts.scheme or 'no'}:// for host {parts.hostname!r}")


_HEX = frozenset("0123456789abcdefABCDEF")
#: The shortest start of a key treated as the key when the text was cut there.
_MIN_PARTIAL = 4


def _reduce(text: str, cut: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """The text with every backslash dropped and every "u" plus four hex digits turned into its
    character, plus where each remaining character sits in the original. JSON and repr, nested to any
    depth, only add those, so a key and any escaped form of it reduce to the same string. With "cut",
    what a cut can leave of an escape at the end ("u" and up to three digits) is dropped."""
    chars: list[str] = []
    places: list[tuple[int, int]] = []

    def ends_in_escape(digits: int) -> bool:
        return chars[-digits - 1:-digits or None] == ["u"] and (not digits or _HEX.issuperset(chars[-digits:]))

    start = None
    for i, char in enumerate(text):
        start = i if start is None else start
        if char == "\\":
            continue
        chars.append(char)
        places.append((start, i + 1))
        start = None
        while char in _HEX and ends_in_escape(4):   # the new character may finish an outer escape
            char, first = chr(int("".join(chars[-4:]), 16)), places[-5][0]
            del chars[-5:], places[-5:]
            if char == "\\":
                start = first
            else:
                chars.append(char)
                places.append((first, i + 1))
    while cut and (left := next((n for n in range(4) if ends_in_escape(n)), None)) is not None:
        del chars[-left - 1:], places[-left - 1:]
    return "".join(chars), places


def _key_spans(text: str, key: str, cut: bool) -> list[tuple[int, int]]:
    """Where the key is in the text. With "cut", the start of a key at the very end counts too."""
    whole = text.rstrip("\ufffd") if cut else text   # half a character, decoded
    places = None
    if "\\" in whole or "\\" in key:
        (whole, places), (key, _) = _reduce(whole, cut), _reduce(key)
    if not key:
        return []
    found, at = [], 0
    while (i := whole.find(key, at)) >= 0:
        at = i + len(key)
        found.append((places[i][0], places[at - 1][1]) if places else (i, at))
    if cut:
        for n in range(min(len(key) - 1, len(whole) - at), _MIN_PARTIAL - 1, -1):
            if whole.endswith(key[:n]):
                i = len(whole) - n
                found.append((places[i][0] if places else i, len(text)))
                break
    return found


def has_key(text: str, key: str, *, cut: bool = False) -> bool:
    """Whether the text contains the key in any spelling, or ends inside it when it was cut."""
    return bool(_key_spans(text, key, cut))


def redact(text: str, key: str | None, limit: int | None = None) -> str:
    """Remove the key from server text, THEN bound it. The text may itself have been cut, by a read
    limit or a dropped connection, so the start of a key at its end is removed too."""
    for start, end in reversed(_key_spans(text, key, True) if key else []):
        text = f"{text[:start]}[redacted]{text[end:]}"
    return text[:limit]


def key_of(headers: dict) -> str | None:
    return headers.get("Authorization", "").removeprefix("Bearer ") or None


def http_post(url: str, headers: dict, body: dict, timeout: float | None = 300.0, *, label: str = "judge") -> dict:
    """POST `body` as JSON and return the parsed reply. Raises OpenAIHTTPError for an HTTP error
    status, RuntimeError for a redirect, an oversized reply or one that is not JSON."""
    check_endpoint(url, sends_key="Authorization" in headers, label=label)
    key = key_of(headers)
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    opener = _OPENERS[urllib.parse.urlsplit(url).scheme]
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_REPLY_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            # Auth-error bodies quote the key back (OpenAI masks it; some proxies echo it whole), so
            # these bodies are dropped rather than trusted to be clean.
            raise OpenAIHTTPError(f"{label} endpoint returned HTTP {exc.code}: check the API key",
                                  status=exc.code) from None
        # Other bodies name the problem (unknown model, bad schema) and are kept, with the key
        # redacted in case a server echoes the request.
        text = redact(exc.read(_MAX_ERROR_BYTES).decode(errors="replace"), key)
        raise OpenAIHTTPError(f"{label} endpoint returned HTTP {exc.code}: {text[:300]}",
                              status=exc.code, body=text) from None
    if len(raw) > MAX_REPLY_BYTES:
        raise RuntimeError(f"{label} endpoint reply exceeds {MAX_REPLY_BYTES} bytes")
    try:
        return json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError):
        text = raw.decode(errors="replace")
        raise RuntimeError(f"{label} endpoint returned a non-JSON body: {redact(text, key, 120)!r}") from None
