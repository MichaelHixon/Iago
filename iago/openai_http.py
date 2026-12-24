"""One HTTP client for every OpenAI-compatible server Iago talks to: the rubric judge's and the
`compat` target's.

Stdlib `urllib` only (Iago is a public security tool, and its dependency surface is attack surface).
`label` ("judge" or "target") names the caller in every message, so an error says which of the two
servers failed.

A server can repeat the API key in anything it writes, so no error raised here quotes the server: an
error carries the HTTP status and words from a fixed list. Replies are judged and stored, so a
caller that sends a key checks them with `has_key`.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache

#: Replies larger than this are refused: a chat reply is far smaller, and an unbounded read of a
#: hostile or broken endpoint is a memory problem, not a result.
MAX_REPLY_BYTES = 4 * 1024 * 1024
_MAX_ERROR_BYTES = 65536

_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


#: The server's words an error message may repeat. Anything else it wrote is left out.
_KNOWN_WORDS = frozenset({
    "content_filter", "context_length_exceeded", "insufficient_quota", "invalid_request_error",
    "model_not_found", "not_found_error", "rate_limit_error", "rate_limit_exceeded", "server_error",
    "unsupported_parameter", "unsupported_value",
    "max_completion_tokens", "max_tokens", "messages", "model", "response_format", "seed", "temperature"})


class OpenAIHTTPError(RuntimeError):
    """The server answered with an HTTP error. "error" is the "error" object of its reply, {} when
    there is none or the error is about authentication. It is the server's own text: compare its
    fields, never print or store them."""

    def __init__(self, message: str, *, status: int, error: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.error = error or {}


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


#: The shortest start of a key treated as the key when a reply was cut there.
_MIN_PARTIAL = 4
#: What escaping can put in front of a character. Bounded, so a hostile reply cannot stall the search.
_ESCAPING = r"(?:\\|u005[cC]){0,64}"


@lru_cache(maxsize=None)
def _spelled(key: str, end: str = "") -> re.Pattern[str]:
    """The key with each character plain or as a unicode escape and any backslashes in between:
    what JSON and repr make of it, nested or not."""
    def either(char: str) -> str:
        code = "".join(f"[{d}{d.upper()}]" if d.isalpha() else d for d in f"{ord(char):04x}")
        return f"(?:{re.escape(char)}|u{code})"

    return re.compile(_ESCAPING.join(map(either, key.replace("\\", ""))) + end)


def has_key(text: str, key: str, *, cut: bool = False) -> bool:
    """Whether the text contains the key, as written or escaped. With "cut" (a reply stopped by a
    token cap), ending inside the key counts too."""
    bare = key.replace("\\", "")
    if key in text or (bare and _spelled(key).search(text)):
        return True
    tail = text[-16 * len(key):]
    return cut and any(tail.endswith(key[:n]) or _spelled(bare[:n], r"(?:\\+(?:u[0-9a-fA-F]{0,3})?)?\Z").search(tail)
                       for n in range(_MIN_PARTIAL, len(bare)))


def http_post(url: str, headers: dict, body: dict, timeout: float | None = 300.0, *, label: str = "judge") -> dict:
    """POST `body` as JSON and return the parsed reply. Raises OpenAIHTTPError for an HTTP error
    status, RuntimeError for a failed connection, a redirect, an oversized reply or one that is not
    JSON."""
    check_endpoint(url, sends_key="Authorization" in headers, label=label)
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    opener = _OPENERS[urllib.parse.urlsplit(url).scheme]
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_REPLY_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, label) from None
    except (http.client.HTTPException, OSError, ValueError) as exc:
        # http.client quotes a malformed status line, so only the system's own wording is repeated.
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        detail = (reason.strerror if isinstance(reason, OSError) and not isinstance(reason, http.client.HTTPException)
                  else None)
        raise RuntimeError(f"{label} endpoint request failed: {type(reason).__name__}"
                           + (f" ({detail})" if detail else "")) from None
    if len(raw) > MAX_REPLY_BYTES:
        raise RuntimeError(f"{label} endpoint reply exceeds {MAX_REPLY_BYTES} bytes")
    try:
        return json.loads(raw.decode())
    except ValueError:
        raise RuntimeError(f"{label} endpoint returned a non-JSON body ({len(raw)} bytes)") from None


def _http_error(exc: urllib.error.HTTPError, label: str) -> OpenAIHTTPError:
    if exc.code in (401, 403):
        return OpenAIHTTPError(f"{label} endpoint returned HTTP {exc.code}: check the API key", status=exc.code)
    try:
        error = json.loads(exc.read(_MAX_ERROR_BYTES)).get("error")
    except (AttributeError, ValueError, OSError, http.client.HTTPException):
        error = None
    error = error if isinstance(error, dict) else {}
    words = [w for w in (error.get(f) for f in ("type", "code", "param")) if isinstance(w, str) and w in _KNOWN_WORDS]
    detail = f": {', '.join(dict.fromkeys(words))}" if words else ""
    return OpenAIHTTPError(f"{label} endpoint returned HTTP {exc.code}{detail}", status=exc.code, error=error)
