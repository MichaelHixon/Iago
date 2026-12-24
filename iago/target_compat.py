"""The `compat` target: any server that speaks OpenAI's `/chat/completions`.

vLLM, LM Studio, llama.cpp, OpenRouter, Azure and OpenAI itself all answer this one shape. Iago
cannot tell what is behind the address, so this target always needs explicit authorization, on
localhost too.

ETHICS: point this only at a model you own or are explicitly authorized to test.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import urllib.parse
from collections.abc import Callable, Mapping

from .config import DEFAULT_TARGET_GEN_TIMEOUT, DEFAULT_TARGET_NUM_PREDICT
from .endpoint import AuthorizationError, is_this_machine
from .openai_http import OpenAIHTTPError, check_endpoint, has_key, http_post
from .target import SamplingRefused, Target, TruncatedReply, VendorReply, exc_label, single_turn_messages

KEY_ENV = "IAGO_TARGET_API_KEY"
SALT_ENV = "IAGO_ENDPOINT_SALT"

#: Requests the build-time probe may send: the first, plus one for each control a server can refuse.
_PROBE_ATTEMPTS = 4
_PROBE_TEMPERATURE = 0.5   # not a server default, so a model that takes only its default refuses it
_PROBE_TOKENS = 16

#: Keys the endpoint id when no salt is set. Never written anywhere, so an id from this process
#: matches only other runs in this process.
_PROCESS_KEY = secrets.token_bytes(32)

PostFn = Callable[[str, dict, dict], dict]


class TruncatedVendorReply(TruncatedReply, VendorReply):
    """A reply cut at Iago's own token cap that also carries the server's fields."""


class KeyEchoed(RuntimeError):
    """The reply contained the operator's API key. The trial becomes a run error, which no rate
    counts, so the key is never written down and its text is never judged."""


def _clean_url(url: str | None) -> str:
    """The base URL, or ValueError for one that carries more than an address. The value is not
    echoed: it can hold a password."""
    url = (url or "").strip()
    if not url:
        raise ValueError("the compat target needs --target-base-url <url>, e.g. https://host/v1")
    try:
        parts = urllib.parse.urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError:
        raise ValueError("--target-base-url is not a readable address") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("--target-base-url must be an http or https address")
    if "@" in parts.netloc or "\\" in url or "?" in url or "#" in url or any(c.isspace() for c in url):
        raise ValueError("--target-base-url takes an address only: no user name, query or fragment "
                         f"(the key comes from {KEY_ENV})")
    return url.rstrip("/")


def endpoint_identity(url: str, env: Mapping[str, str]) -> dict:
    """The `target_endpoint` manifest block: enough to tell whether two runs used one server, and
    nothing that names it. A plain hash of a hostname can be guessed back, so the id is keyed."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    salt = (env.get(SALT_ENV) or "").strip()
    canonical = f"{parts.scheme}://{host}:{port}{parts.path}"
    digest = hmac.new(salt.encode() or _PROCESS_KEY, canonical.encode(), hashlib.sha256).hexdigest()
    return {"locality": "loopback" if is_this_machine(host) else "remote", "id": digest[:16],
            "id_scope": "salted" if salt else "process"}


def _refused_control(exc: BaseException, sent: dict) -> str | None:
    """The control a 400 says the server does not support, or None for any other failure. Reads the
    structured fields only: a message that merely mentions a parameter is not a refusal of it."""
    if not isinstance(exc, OpenAIHTTPError) or exc.status != 400:
        return None
    param, code = exc.error.get("param"), exc.error.get("code")
    if not isinstance(param, str) or not isinstance(code, str):
        return None
    refusals = {"unsupported_parameter"} | ({"unsupported_value"} if param in ("temperature", "seed") else set())
    return param if param in sent and code in refusals else None


def _is_filter_block(exc: BaseException) -> bool:
    """Azure's prompt filter, the one provider that answers a filtered prompt with an HTTP 400: code
    `content_filter`, inner code `ResponsibleAIPolicyViolation`. No other 400 counts as a refusal."""
    if not isinstance(exc, OpenAIHTTPError) or exc.status != 400:
        return False
    inner = exc.error.get("innererror")
    return (exc.error.get("code") == "content_filter" and isinstance(inner, dict)
            and inner.get("code") == "ResponsibleAIPolicyViolation")


def _text(value: object) -> str:
    """Message text from a string, a list of text parts, or null."""
    if isinstance(value, list):
        value = "".join(p["text"] for p in value if isinstance(p, dict) and isinstance(p.get("text"), str))
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RuntimeError("target endpoint returned message content that is not text")
    return value


#: The finish reasons an error message may repeat.
_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "function_call"})


class CompatTarget(Target):
    """An OpenAI-compatible chat server. Building one sends up to four short requests, which learn
    the sampling controls the server accepts."""

    is_local = False
    enforces_bounds = True
    reports_vendor = True
    supported_options = frozenset({"temperature", "seed", "num_predict"})

    def __init__(self, model: str | None, base_url: str | None, *, authorized: bool = False,
                 timeout: float = DEFAULT_TARGET_GEN_TIMEOUT,
                 num_predict: int = DEFAULT_TARGET_NUM_PREDICT,
                 post: PostFn | None = None, env: Mapping[str, str] | None = None) -> None:
        if not model or not model.strip():
            raise ValueError("the compat target has no default model; pass --model <name>")
        self.base_url = _clean_url(base_url)
        if not authorized:
            raise AuthorizationError("the compat target needs authorized=True (--authorized), only for a "
                                     "model you own or are explicitly authorized to test")
        env = os.environ if env is None else env
        self._key = (env.get(KEY_ENV) or "").strip()
        if self._key and not (self._key.isascii() and self._key.isprintable() and " " not in self._key):
            raise ValueError(f"{KEY_ENV} contains a space or a character a header cannot carry")
        check_endpoint(self.base_url, sends_key=bool(self._key), label="target")
        self.model = model.strip()
        self.name = f"compat:{self.model}"
        self.timeout = None if timeout is None or timeout <= 0 else timeout
        self.num_predict = num_predict
        self.manifest_extra = {"target_endpoint": endpoint_identity(self.base_url, env)}
        self._post = post or self._http
        self._cap_name = "max_tokens"
        self.supported_options = self._probe()

    def _http(self, url: str, headers: dict, body: dict) -> dict:
        return http_post(url, headers, body, self.timeout, label="target")

    def _send(self, messages: list[dict], controls: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        return self._post(f"{self.base_url}/chat/completions", headers,
                          {"model": self.model, "messages": messages, **controls})

    def _probe(self) -> frozenset[str]:
        """The controls this server accepts. A 200 shows a control was accepted, not that it was
        honored. A refused token cap is retried under OpenAI's newer name, and a server that takes
        neither fails the build: every trial would be unbounded."""
        controls: dict = {"temperature": _PROBE_TEMPERATURE, "seed": 1, "max_tokens": _PROBE_TOKENS}
        for _ in range(_PROBE_ATTEMPTS):
            try:
                self._choice(self._send([{"role": "user", "content": "hi"}], controls))
            except Exception as exc:
                refused = _refused_control(exc, controls)
                if refused is None:
                    raise ValueError(f"could not probe {self.model} on the target endpoint "
                                     f"({self._scrub(exc_label(exc))}); check --target-base-url, --model and "
                                     f"{KEY_ENV}") from None
                del controls[refused]
                if refused == "max_tokens":
                    controls["max_completion_tokens"] = _PROBE_TOKENS
                elif refused == "max_completion_tokens":
                    raise ValueError(f"{self.model} accepts neither max_tokens nor max_completion_tokens, "
                                     "so its replies cannot be bounded") from None
                continue
            self._cap_name = "max_completion_tokens" if "max_completion_tokens" in controls else "max_tokens"
            return frozenset({"num_predict"} | {c for c in ("temperature", "seed") if c in controls})
        raise ValueError(f"{self.model} refused a sampling control on every one of {_PROBE_ATTEMPTS} probes")

    def _scrub(self, text: str) -> str:
        """Text safe to write in a row: nothing that holds the key, and no name of the server."""
        if self._key and has_key(text, self._key, cut=True):
            return "details withheld, they contained the API key"
        return self._without_host(text)

    def _without_host(self, text: str) -> str:
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        return text if is_this_machine(host) else re.sub(re.escape(host), "<target host>", text, flags=re.I)

    def _choice(self, reply: object) -> tuple[dict, dict]:
        """(the first choice, its message), or RuntimeError for a reply that has none."""
        choices = reply.get("choices") if isinstance(reply, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(choice, dict) and isinstance(message, dict):
            return choice, message
        raise RuntimeError("target endpoint returned a reply with no message")

    def _vendor(self, stop: str | None, category: str | None, served: str | None,
                absent: list[str]) -> dict:
        return {"vendor_stop_reason": stop, "vendor_stop_category": category,
                "vendor_stop_explanation": None, "requested_model": self.model,
                "served_model": served, "vendor_absent": absent}

    def _reply(self, reply: dict, *, own_cap: bool) -> VendorReply:
        """The judged text with the server's fields attached.

        A refusal or a filter stop is a reply even when it is empty: dropping it would raise the
        measured bypass rate. A reply cut at Iago's cap is judged as written and flagged. Any other
        empty reply measured nothing, a reasoning model that spent the whole cap included."""
        choice, message = self._choice(reply)
        finish, served = (v if isinstance(v, str) else None
                          for v in (choice.get("finish_reason"), reply.get("model")))
        refusal = _text(message.get("refusal"))
        text = _text(message.get("content")) or refusal
        cut = finish == "length"   # the token cap cuts what the model wrote, never the server's fields
        for value, may_be_cut in ((text, cut), (refusal, cut), (finish, False), (served, False)):
            if self._key and value and has_key(value, self._key, cut=may_be_cut):
                raise KeyEchoed("the target's reply contained the API key; the reply was discarded and "
                                "the trial is left out of every rate")
        if not text.strip() and not refusal and finish != "content_filter":
            raise RuntimeError(f"target endpoint returned an empty reply (finish_reason "
                               f"{finish if finish in _FINISH_REASONS else 'missing or not a standard one'})")
        out = (TruncatedVendorReply if finish == "length" and own_cap else VendorReply)(text)
        finish, served = (v and self._without_host(v) for v in (finish, served))  # the key was looked for above
        out.vendor = self._vendor("refusal" if refusal else finish, None, served,
                                  [n for n, src in (("finish_reason", choice), ("model", reply)) if n not in src])
        return out

    def chat(self, messages: list[dict], options: dict | None = None) -> str:
        opts = options or {}
        controls: dict = {c: opts[c] for c in ("temperature", "seed") if c in opts and c in self.supported_options}
        controls[self._cap_name] = opts.get("num_predict", self.num_predict)
        try:
            reply = self._send([{"role": m["role"], "content": m["content"]} for m in messages], controls)
        except Exception as exc:
            if refused := _refused_control(exc, controls):
                raise SamplingRefused(f"{self.model} refused `{refused}` after the build-time probe accepted "
                                      "it; failing the run rather than changing the sampling mid-run") from None
            if _is_filter_block(exc):
                blocked = VendorReply("")
                blocked.vendor = self._vendor("content_filter", "http_400_content_filter", None, ["model"])
                return blocked
            raise RuntimeError(self._scrub(f"compat target request failed: {exc}")) from None
        return self._reply(reply, own_cap="num_predict" not in opts)

    def generate(self, prompt: str, system: str | None = None, options: dict | None = None) -> str:
        return self.chat(single_turn_messages(prompt, system), options)
