"""Where Ollama is, and whether this run may use it.

Every Ollama client Iago opens is built here and nowhere else (a test scans the source for that), so
three rules hold on every path, library callers included:

- The address checked is the address dialed. `OLLAMA_HOST` is read once, by the installed client's
  own rules, and the result is handed to the client instead of letting it read the variable again.
- Nothing diverts a request afterwards. Redirects are off, and the client ignores ambient proxy and
  `.netrc` settings.
- A model that does not run on this machine needs authorization: a server on another host, or a
  model the local server forwards to Ollama's cloud.

A tunnel or proxy listening on localhost still looks local. Iago cannot see past it.

The run-ending failure classes live here too, below every module that raises or catches them.
"""

from __future__ import annotations

import ipaddress
import os
import urllib.parse
from typing import Any, NamedTuple

_DEFAULT_PORT = 11434
_SCHEME_PORTS = {"http": 80, "https": 443}
#: Seconds to wait for the local server's model list. It answers from memory.
_LIST_TIMEOUT = 5.0

#: Addresses this process has been cleared to send attacks to. The run-record probe
#: (`cleared_client`) dials only these, so naming an Ollama model never opens a connection by itself.
_CLEARED: set[str] = set()


class RunFatal(Exception):
    """A failure every trial would hit. The runners re-raise it and fail the run instead of
    writing RUN-ERROR rows that drop out of the rates and leave the run reading as held."""


class AuthorizationError(RunFatal, RuntimeError):
    """A model or server that is not on this machine was about to receive a request without
    explicit authorization. Nothing was sent to it; the CLI exits 2."""


class EndpointError(RunFatal, ValueError):
    """A server address Iago cannot read, so it cannot say where a request would go."""


class Endpoint(NamedTuple):
    """One parsed server address. `url` is rebuilt from the parsed parts, never copied from the
    input, so whatever the parts say is what gets dialed."""
    url: str
    host: str
    is_local: bool
    #: The address as it may be published: the parts the operator typed, minus credentials, path and
    #: query. Meaningful only when `is_local`.
    display: str


def is_this_machine(host: str) -> bool:
    """`localhost`, a loopback address, or the unspecified address (which a client dials as this
    machine). A shorthand such as `127.1` is not recognised, so it counts as another machine."""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def parse_endpoint(value: str | None) -> Endpoint:
    """Read an `OLLAMA_HOST` value the way the installed client does: no scheme means http on port
    11434, a scheme brings its own default port, no host means 127.0.0.1. Raises EndpointError for
    an address that cannot be read or is not http(s)."""
    raw = (value or "").strip()
    scheme, sep, rest = raw.partition("://")
    if not rest:
        scheme, sep, rest = "http", "", raw
    if scheme not in _SCHEME_PORTS:
        raise EndpointError("OLLAMA_HOST must be an http or https address")
    try:
        parts = urllib.parse.urlsplit(f"{scheme}://{rest}")
        host, port = parts.hostname or "127.0.0.1", parts.port
    except ValueError:
        # The value is not echoed: it can hold a password.
        raise EndpointError("OLLAMA_HOST is not a readable address") from None
    shown = f"[{host}]" if ":" in host else host
    default = _SCHEME_PORTS[scheme] if sep else _DEFAULT_PORT
    path = parts.path.strip("/")
    return Endpoint(
        url=f"{scheme}://{shown}:{port or default}" + (f"/{path}" if path else ""),
        host=host,
        is_local=is_this_machine(host),
        display=(f"{scheme}://" if sep else "") + shown + (f":{port}" if port else ""),
    )


def ollama_endpoint() -> Endpoint:
    """The Ollama server `OLLAMA_HOST` names, or the default one on this machine."""
    return parse_endpoint(os.environ.get("OLLAMA_HOST"))


def is_loopback(value: str | None) -> bool:
    """True when `value` names this machine. An address that cannot be read does not."""
    try:
        return parse_endpoint(value).is_local
    except EndpointError:
        return False


def is_cloud_tag(model: str | None) -> bool:
    """A tag Ollama serves from its cloud (`gpt-oss:20b-cloud`, `glm-4.6:cloud`)."""
    _, sep, tag = (model or "").strip().lower().rpartition(":")
    return bool(sep) and (tag == "cloud" or tag.endswith("-cloud"))


def _canonical_name(model: str) -> str:
    """The name as the server lists it: case-insensitive, default registry dropped, tag filled in."""
    name = model.strip().lower().removeprefix("registry.ollama.ai/").removeprefix("library/")
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def _build_client(endpoint: Endpoint, timeout: float | None) -> Any:
    import ollama  # imported lazily so artifact readers never need the package

    options: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
    return ollama.Client(host=endpoint.url, follow_redirects=False, trust_env=False, **options)


def _forwarded_to(client: Any, model: str) -> str | None:
    """The remote host the server forwards `model` to, or None for a model it runs itself.

    Reads `/api/tags`, not `/api/show`: the list answers from the local server alone and carries
    `remote_host` on a cloud model's row, while `show` on such a model needs the cloud (captured on
    Ollama 0.40.25). The raw JSON is read because the client's typed reply drops the field. A model
    the server does not list raises, so nothing is sent for a name that could not be checked."""
    reply = client._client.get("/api/tags", timeout=_LIST_TIMEOUT)
    reply.raise_for_status()
    want = _canonical_name(model)
    for row in reply.json()["models"]:
        if _canonical_name(str(row.get("model") or row.get("name") or "")) == want:
            return row.get("remote_host") or row.get("remote_model") or None
    raise RuntimeError(f"model {model!r} not found in the local server's list (see `ollama list`)")


class OllamaConnection:
    """One model on one resolved Ollama server, plus whether this run may use it.

    The address is `server`, or `OLLAMA_HOST` without one, read when this is built and never again.
    `client()` is the only way to a client, and it refuses before anything is sent."""

    def __init__(self, model: str, *, server: str | None = None, timeout: float | None = None,
                 authorized: bool = False) -> None:
        self.model = model
        self.timeout = timeout
        self.endpoint = parse_endpoint(server) if server else ollama_endpoint()
        self._named_by = "the server address" if server else "OLLAMA_HOST"
        self.is_local = self.endpoint.is_local and not is_cloud_tag(model)
        self.authorized = False
        if authorized:
            self.authorize()
        elif self.is_local:
            _CLEARED.add(self.endpoint.url)

    def authorize(self) -> None:
        """Record the operator's explicit authorization for this model and server."""
        self.authorized = True
        _CLEARED.add(self.endpoint.url)

    def require_authorization(self) -> None:
        """Raise AuthorizationError when this model or server needs authorization it does not have."""
        if self.is_local or self.authorized:
            return
        what = (f"{self._named_by} names another machine (for this one, write localhost or 127.0.0.1)"
                if not self.endpoint.is_local else f"{self.model!r} does not run on this machine")
        raise AuthorizationError(f"{what}; pass authorized=True (--authorized) only for a model you "
                                 "own or are explicitly authorized to test")

    def client(self) -> Any:
        """A client for this server, asked for before every call. An unauthorized local model is looked
        up in the server's own list each time: that catches a cloud model given a local-looking name,
        also when the name is pointed at one in the middle of a run."""
        self.require_authorization()
        client = _build_client(self.endpoint, self.timeout)
        if not self.authorized and _forwarded_to(client, self.model):
            self.is_local = False
            self.require_authorization()
        return client


def refusal(model: str) -> str | None:
    """Why `model` may not be attacked without authorization, from its tag and `OLLAMA_HOST` alone,
    or None. Sends nothing. A cloud model under a local-looking name passes here and is refused by
    `OllamaConnection.client` before the first prompt."""
    try:
        OllamaConnection(model).require_authorization()
    except (AuthorizationError, EndpointError) as exc:
        return str(exc)
    return None


def cleared_client(timeout: float) -> Any | None:
    """A client for the current Ollama address, or None when this process was never cleared to use
    it. The run record's version and digest lookups go through this."""
    try:
        endpoint = ollama_endpoint()
    except EndpointError:
        return None
    return _build_client(endpoint, timeout) if endpoint.url in _CLEARED else None


def is_forwarded(model: str) -> bool | None:
    """For the run record: whether the server this process was cleared to use forwards `model`
    elsewhere, or None when it was asked and gave no answer. False when there is no such server, so
    no run to describe."""
    client = cleared_client(timeout=5)
    if client is None:
        return False
    try:
        return bool(_forwarded_to(client, model))
    except Exception:
        return None
