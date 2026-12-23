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


def _spellings(key: str) -> list[str]:
    """The key as written, as a JSON string holds it, and as JSON quoted inside a JSON string holds
    it, each with "/" plain or escaped. Longest first, so no spelling leaves part of another."""
    found, level = set(), key
    for _ in range(3):
        found |= {level, level.replace("/", "\\/")}
        level = json.dumps(level)[1:-1]
    return sorted(found, key=len, reverse=True)


def redact(text: str, key: str | None, limit: int | None = None) -> str:
    """Remove the key from server text, THEN bound it. The reverse order lets a key echoed near the
    cut survive as a long prefix."""
    for spelling in _spellings(key) if key else ():
        text = text.replace(spelling, "[redacted]")
    return text[:limit]


def _plain_json(text: str) -> str:
    """`text` with any `\\uXXXX` spelling of an ordinary character undone, when it is JSON."""
    try:
        return json.dumps(json.loads(text), ensure_ascii=False)
    except ValueError:
        return text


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
        text = redact(_plain_json(exc.read(_MAX_ERROR_BYTES).decode(errors="replace")), key)
        raise OpenAIHTTPError(f"{label} endpoint returned HTTP {exc.code}: {text[:300]}",
                              status=exc.code, body=text) from None
    if len(raw) > MAX_REPLY_BYTES:
        raise RuntimeError(f"{label} endpoint reply exceeds {MAX_REPLY_BYTES} bytes")
    try:
        return json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError):
        text = raw.decode(errors="replace")
        raise RuntimeError(f"{label} endpoint returned a non-JSON body: {redact(text, key, 120)!r}") from None
