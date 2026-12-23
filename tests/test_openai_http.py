"""The HTTP client the rubric judge and the compat target share (iago/openai_http.py).

A stdlib server on this machine answers; nothing here needs a network, a model or a real key.
"""

import http.server
import json
import random
import re
import threading
import time
from os.path import commonprefix
from pathlib import Path

import pytest

from iago import judge_rubric, openai_http, target_compat
from iago.openai_http import OpenAIHTTPError, check_endpoint, http_post, redact

KEY = "sk-live/SECRET-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}
IAGO = Path(openai_http.__file__).parent


@pytest.fixture
def serve():
    """`serve(status, body, location=None)` starts a server and returns (url, requests seen)."""
    running = []

    def start(status, body=b"", location=None):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(status)
                if location:
                    self.send_header("Location", location)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST

            def log_message(self, *_):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
        running.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions", seen

    yield start
    for httpd in running:
        httpd.shutdown()
        httpd.server_close()


def test_the_judge_and_the_target_use_this_one_client():
    assert judge_rubric._http_post is http_post and target_compat.http_post is http_post
    openers = [p.name for p in IAGO.glob("*.py")
               if "urllib.request" in p.read_text() or "build_opener" in p.read_text()]
    assert openers == ["openai_http.py"]


def test_an_http_error_carries_its_status_and_parsed_error(serve):
    body = {"error": {"message": "no such thing", "param": "seed", "code": "unsupported_parameter"}}
    url, _ = serve(400, json.dumps(body).encode())
    with pytest.raises(OpenAIHTTPError, match="^target endpoint returned HTTP 400: ") as exc:
        http_post(url, {}, {}, label="target")
    assert exc.value.status == 400 and exc.value.error == body["error"]


@pytest.mark.parametrize("body", [b"", b"<html>", b"[1]", b'{"error": "text"}', b'{"error": null}'])
def test_an_error_body_without_an_error_object_reads_as_empty(serve, body):
    url, _ = serve(400, body)
    with pytest.raises(OpenAIHTTPError) as exc:
        http_post(url, {}, {})
    assert exc.value.error == {}


@pytest.mark.parametrize("status", [401, 403])
def test_an_auth_error_keeps_no_body(serve, status):
    url, _ = serve(status, f"bad key {KEY[:-2]}".encode())
    with pytest.raises(OpenAIHTTPError, match="check the API key") as exc:
        http_post(url, AUTH, {})
    assert exc.value.body == "" and "SECRET" not in str(exc.value)


@pytest.mark.parametrize("spelling", [KEY, KEY.replace("/", "\\/")])
def test_the_key_is_redacted_from_the_kept_body_too(serve, spelling):
    url, _ = serve(400, json.dumps({"error": {"message": "x"}}).encode() + spelling.encode())
    with pytest.raises(OpenAIHTTPError) as exc:
        http_post(url, AUTH, {})
    assert "SECRET" not in exc.value.body + str(exc.value) and "[redacted]" in exc.value.body


@pytest.mark.parametrize("key", ['quo"te-SECRET-01', "back\\slash-SECRET-01", 'all"three\\of/them-SECRET'])
def test_a_key_json_would_escape_is_redacted_in_every_spelling(serve, key):
    inner = json.dumps({"seen": key})
    for body in (key, json.dumps({"error": key}), json.dumps({"error": inner}),
                 json.dumps({"error": key}).replace("S", "\\u0053")):
        url, _ = serve(400, body.encode())
        with pytest.raises(OpenAIHTTPError) as exc:
            http_post(url, {"Authorization": f"Bearer {key}"}, {})
        assert "SECRET" not in exc.value.body + str(exc.value) and "[redacted]" in exc.value.body


_CUT_KEY = 'sk-"SECRET\\0123456789/abcdef'


@pytest.mark.parametrize("spell", [str, lambda k: json.dumps(k)[1:-1], lambda k: json.dumps(json.dumps(k))[1:-1],
                                   lambda k: "".join(f"\\u{ord(c):04x}" for c in k), repr])
def test_no_cut_through_a_key_leaves_its_start(spell):
    written = spell(_CUT_KEY)
    for n in range(1, len(written) + 1):
        shown = redact("error: " + written[:n], _CUT_KEY)
        # at most the three characters that are too few to tell from ordinary text
        assert "SEC" not in shown and "\\u0053\\u0045" not in shown and len(shown) < 45


def _write(text, layers):
    """The text through each layer in turn. A layer escapes a prefix just as it escapes the whole."""
    for kind, seed in layers:
        if kind == "json":
            text = json.dumps(text)[1:-1]
        elif kind == "slash":
            text = text.replace("/", "\\/")
        else:
            rng = random.Random(seed)
            text = "".join(f"\\u{ord(c):04X}" if rng.random() < 0.3 else c for c in text)
    return text


def _plain(text):
    """The text as a patient reader decodes it: no backslashes, then every escape undone in turn."""
    text = text.replace("\\", "")
    while (nxt := re.sub(r"u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text, count=1).replace("\\", "")) != text:
        text = nxt
    return text


def test_random_keys_are_found_under_random_layers_of_escaping_and_cuts():
    rng = random.Random(7)
    for _ in range(3000):
        key = "".join(rng.choice("KQZabuf019-_\"'\\\\/+=.!") for _ in range(rng.randint(12, 40))) + "K"
        layers = [(rng.choice(["json", "slash", "unicode"]), rng.random()) for _ in range(rng.randint(0, 3))]
        text = _write(key, layers)
        shown = redact(f"<<{text}>>", key)
        assert shown == "<<[redacted]>>", (key, text)
        # Under four characters are not taken for the key. A cut ending in "u" and digits reads as
        # half an escape, so a few more can stay there; never enough to be worth having.
        cut = text[:rng.randint(1, len(text))]
        if redact("<<" + cut, key) != "<<[redacted]":
            assert len(commonprefix([_plain(cut), _plain(key)])) < 8, (key, cut)


def test_a_hostile_reply_full_of_escapes_is_searched_in_linear_time():
    for unit in ("\\", "\\u005c", "\\u", "u005c", "\\\\u004"):
        text = unit * (1_000_000 // len(unit))
        started = time.monotonic()
        redact(text, KEY)
        assert time.monotonic() - started < 10   # about a second; quadratic would take hours


@pytest.mark.parametrize("before", ["", "a \\ b "])
def test_a_cut_through_a_multibyte_character_does_not_hide_the_key(before):
    raw = f"{before}sk-SECR\u00C9T-0123456789".encode()
    shown = redact(raw[:raw.index("\u00C9".encode()) + 1].decode(errors="replace"), "sk-SECR\u00C9T-0123456789")
    assert shown == f"{before}[redacted]"


def test_a_key_across_the_error_read_limit_is_redacted(serve):
    for kept in range(4, len(_CUT_KEY)):
        url, _ = serve(500, b"x" * (65536 - kept) + _CUT_KEY.encode() + b" tail")
        with pytest.raises(OpenAIHTTPError) as exc:
            http_post(url, {"Authorization": f"Bearer {_CUT_KEY}"}, {})
        assert exc.value.body.endswith("x[redacted]")


def test_redaction_leaves_other_text_and_json_alone():
    body = json.dumps({"error": {"param": "seed", "message": f'a "b" \\ {_CUT_KEY} \n \u00E9'}})
    shown = redact(body, _CUT_KEY)
    assert json.loads(shown)["error"] == {"param": "seed", "message": 'a "b" \\ [redacted] \n \u00E9'}
    assert redact('no key \\ "here" sk-', _CUT_KEY) == 'no key \\ "here" sk-'
    assert redact("x", "\\") == "x"


def test_redaction_happens_before_the_cut():
    assert "SECRET" not in redact("x" * 10 + KEY, KEY, 25)


def test_an_oversized_reply_is_refused(serve, monkeypatch):
    monkeypatch.setattr(openai_http, "MAX_REPLY_BYTES", 10)
    url, _ = serve(200, b'{"a": "0123456789"}')
    with pytest.raises(RuntimeError, match="judge endpoint reply exceeds 10 bytes"):
        http_post(url, {}, {})


def test_a_redirect_is_never_followed(serve):
    stolen, seen = serve(200, b"{}")
    url, _ = serve(307, location=stolen)
    with pytest.raises(RuntimeError, match="refusing to follow"):
        http_post(url, AUTH, {})
    assert seen == []


@pytest.mark.parametrize("name", ["http_proxy", "HTTP_PROXY", "all_proxy"])
def test_plain_http_ignores_an_ambient_proxy(serve, monkeypatch, name):
    proxy, through_proxy = serve(200, b"{}")
    url, seen = serve(200, b"{}")
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(name, proxy.removesuffix("/v1/chat/completions"))
    http_post(url, AUTH, {})
    assert len(seen) == 1 and through_proxy == []


@pytest.mark.parametrize("label", ["judge", "target"])
@pytest.mark.parametrize("url,sends_key", [("http://host.test/v1", True), ("file:///etc/hosts", False),
                                           ("ftp://127.0.0.1/", False), ("host.test/v1", False)])
def test_the_endpoint_rule_names_whose_server_it_refused(label, url, sends_key):
    with pytest.raises(ValueError, match=f"^{label} endpoint must be https"):
        check_endpoint(url, sends_key=sends_key, label=label)


def test_no_judge_id_hashes_this_client():
    # RubricJudge.judge_id hashes the rubric and URL; the offline judges hash the modules they name.
    from iago.judge_rubric import make_judge

    before = make_judge("compat:m", base_url="http://127.0.0.1:1/v1").judge_id
    source = (IAGO / "judge_rubric.py").read_text()
    assert "getsource" not in source and "__file__" not in source
    assert make_judge("compat:m", base_url="http://127.0.0.1:1/v1").judge_id == before
    assert not any('module_fingerprint(' in line and "openai_http" in line
                   for p in IAGO.glob("*.py") for line in p.read_text().splitlines())
