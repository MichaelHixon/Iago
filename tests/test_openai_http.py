"""The HTTP client the rubric judge and the compat target share (iago/openai_http.py).

A stdlib server on this machine answers; nothing here needs a network, a model or a real key.
"""

import http.server
import importlib.util
import json
import random
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from iago import judge_rubric, openai_http, target_compat
from iago.openai_http import OpenAIHTTPError, check_endpoint, has_key, http_post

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


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_neither_opener_follows_a_redirect(scheme):
    redirects = [h for h in openai_http._OPENERS[scheme].handlers
                 if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert [type(h) for h in redirects] == [openai_http._NoRedirect]


def test_an_http_error_carries_its_status_and_parsed_error(serve):
    body = {"error": {"message": "no such thing", "param": "seed", "code": "unsupported_parameter"}}
    url, _ = serve(400, json.dumps(body).encode())
    with pytest.raises(OpenAIHTTPError, match="^target endpoint returned HTTP 400: unsupported_parameter, seed$") as exc:
        http_post(url, {}, {}, label="target")
    assert exc.value.status == 400 and exc.value.error == body["error"]


@pytest.mark.parametrize("body", [b"", b"<html>", b"[1]", b'{"error": "text"}', b'{"error": null}',
                                  b"[" * 60000])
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
    assert exc.value.error == {} and "SECRET" not in str(exc.value)


@pytest.mark.parametrize("status", [200, 400, 404, 500])
@pytest.mark.parametrize("make", [
    lambda k: k, lambda k: json.dumps({"error": k}), lambda k: json.dumps([k]),
    lambda k: json.dumps({"error": dict.fromkeys(("message", "type", "code", "param"), k)}),
    lambda k: json.dumps({"error": {"code": [k], "param": {k: k}}}), lambda k: "x" * 65530 + k])
def test_no_error_repeats_what_the_server_wrote(serve, status, make):
    url, _ = serve(status, make(KEY).encode() + (b" not json" if status == 200 else b""))
    with pytest.raises(RuntimeError) as exc:
        http_post(url, AUTH, {})
    assert "SECRET" not in f"{exc.value} {exc.value!r}" and "sk-" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


@pytest.mark.parametrize("wire", [
    f"{KEY}\r\n\r\n", f"HTTP/1.1 {KEY}\r\n\r\n", f"HTTP/1.1 500 {KEY}\r\n\r\n", "",
    f"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{KEY}\r\n",
    f"HTTP/1.1 400 no\r\nTransfer-Encoding: chunked\r\n\r\n{KEY}\r\n",
    f"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n{KEY}", f"HTTP/1.1 302 {KEY}\r\nLocation: http://{KEY}/\r\n\r\n"])
def test_a_broken_http_answer_is_not_quoted(wire):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def answer():
            conn, _ = listener.accept()
            with conn:
                conn.recv(65536)
                conn.sendall(wire.encode())
        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        with pytest.raises(RuntimeError) as exc:
            http_post(f"http://127.0.0.1:{listener.getsockname()[1]}/", AUTH, {}, timeout=5)
        thread.join(5)
    assert "SECRET" not in str(exc.value) and "sk-" not in str(exc.value)


def test_a_failed_connection_says_why():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    with pytest.raises(RuntimeError, match=r"^judge endpoint request failed: ConnectionRefusedError \(Connection refused\)$"):
        http_post(f"http://127.0.0.1:{port}/", {}, {})


def _write(text, layers):
    """The text through each layer in turn. A layer escapes a prefix just as it escapes the whole."""
    for kind, seed in layers:
        if kind == "json":
            text = json.dumps(text)[1:-1]
        elif kind == "slash":
            text = text.replace("/", "\\/")
        else:
            rng = random.Random(seed)
            text = "".join(f"\\u{ord(c):04X}" if c != "\\" and rng.random() < 0.3 else c for c in text)
    return text


def test_random_keys_are_found_plain_escaped_and_cut_whatever_is_around_them():
    rng = random.Random(7)
    around = ["", "u", "\\", "\\u", "u00", "\\u12", "\\\\", '"', "a \\n b", "u005c", "1234"]
    for _ in range(800):
        key = "".join(rng.choice("KQZabcuf0123459-_\"'\\\\/+=.!") for _ in range(rng.randint(8, 40))) + "K"
        # one layer of \uXXXX, under and over any JSON: what a server and its proxies can produce
        layers = [("unicode", rng.random())] if rng.random() < 0.5 else []
        layers += [(rng.choice(["json", "slash"]), 0) for _ in range(rng.randint(0, 3))]
        before, after = rng.choice(around), rng.choice(around)
        for text in (key, _write(key, layers)):
            assert has_key(before + text + after, key), (before, text, after, key)
        kept = next((n for n in range(4, len(key)) if len(key[:n].replace("\\", "")) == 4), None)
        if kept:
            text = _write(key, layers)
            stop = rng.randint(len(_write(key[:kept], layers)), len(text))
            assert has_key(before + text[:stop], key, cut=True), (before, text[:stop], key)


def test_text_without_the_key_is_left_alone():
    assert not has_key("sk-", KEY, cut=True) and not has_key(KEY[:-1], KEY)
    assert not has_key(KEY[:-1] + " and more", KEY, cut=True)
    assert not has_key("a \\ b", "\\\\") and has_key("a \\\\ b", "\\\\")


@pytest.mark.parametrize("key", [KEY, "u0-SECRET-0123456789", "c5-SECRET-0123456789", "0\\SECRET-0123456789"])
def test_a_hostile_reply_full_of_escapes_is_searched_in_linear_time(key):
    for unit in ("\\", "\\u005c", "\\u", "u005c", "\\\\u004", "u", "c", "0"):
        started = time.monotonic()
        has_key(unit * (1_000_000 // len(unit)), key, cut=True)
        assert time.monotonic() - started < 20   # a second or two; quadratic would take hours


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
    # urllib reads the environment when an opener is built, which is at import: load a fresh copy
    spec = importlib.util.spec_from_file_location("fresh_openai_http", openai_http.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    fresh.http_post(url, AUTH, {})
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
