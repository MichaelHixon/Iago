"""The one place an Ollama client is built: which machine an address names, and what cannot divert a
request once it is sent."""

import http.server
import re
import threading
from pathlib import Path

import pytest

from iago import endpoint
from iago.endpoint import EndpointError, is_cloud_tag, is_loopback, parse_endpoint

PKG = Path(endpoint.__file__).parent

# value -> does it name this machine
ADDRESSES = [
    (None, True), ("", True), ("localhost", True), ("LOCALHOST:11434", True), ("127.0.0.1", True),
    ("127.0.0.1:9", True), ("127.8.8.8", True), ("0.0.0.0", True), ("0.0.0.0:11434", True),
    ("http://127.0.0.1", True), ("https://localhost", True), ("[::1]", True), ("[::1]:9", True),
    ("http://[::1]:9/base/", True), ("[::]:11434", True), (":9", True),
    ("http://user:pw@localhost:9", True),
    ("http://evil.test#@localhost", False), ("http://evil.test?@localhost", False),
    ("http://localhost@evil.test", False), ("http://localhost:pw@evil.test:9", False),
    ("evil.test", False), ("https://evil.test", False), ("localhost.evil.test", False),
    ("http://", False), ("10.0.0.5:11434", False), ("127.1", False), ("2130706433", False),
    ("0x7f000001", False), ("[2001:db8::1]:9", False), ("host.docker.internal", False),
]


@pytest.mark.parametrize("value,local", ADDRESSES)
def test_the_parser_resolves_what_the_installed_client_dials(value, local):
    from ollama._client import _parse_host

    # revert: copy the raw value into `url`, or change a default port → differs from the client
    got = parse_endpoint(value)
    assert got.url.rstrip("/") == _parse_host(value).rstrip("/")
    assert got.is_local is local
    assert is_loopback(value) is local


@pytest.mark.parametrize("value", ["localhost:notaport", "localhost:99999", "ftp://localhost",
                                   "file:///etc/passwd", "http://[::1"])
def test_an_unreadable_address_is_never_loopback(value):
    with pytest.raises(EndpointError) as err:
        parse_endpoint(value)
    assert value not in str(err.value)      # the value can hold a password
    assert is_loopback(value) is False


@pytest.mark.parametrize("tag,cloud", [
    ("gpt-oss:20b-cloud", True), ("glm-4.6:cloud", True), ("GLM:CLOUD", True), (" x:cloud ", True),
    ("llama3.1", False), ("cloud-model:8b", False), ("my-cloud", False), ("", False), (None, False)])
def test_cloud_tags(tag, cloud):
    assert is_cloud_tag(tag) is cloud


def test_only_endpoint_builds_an_ollama_client():
    builds = {p.name for p in PKG.rglob("*.py")
              if re.search(r"ollama\.(Async)?Client\b|\bollama\.(chat|generate|show|list)\(|from ollama",
                           p.read_text())}
    assert builds == {"endpoint.py"}


class _Recorder:
    """A server that answers every request with one status/headers/body and records the paths."""

    def __init__(self, status=200, headers=(), body=b"{}"):
        hits = self.hits = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self):
                hits.append(self.path)
                self.send_response(status)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_CONNECT = _answer

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


def test_an_ambient_proxy_never_sees_a_request(monkeypatch):
    with _Recorder() as proxy, _Recorder() as real:
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, proxy.url)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        # revert: drop trust_env=False → the proxy gets the request
        endpoint._build_client(parse_endpoint(real.url), 5)._client.get("/api/version")
        assert (proxy.hits, real.hits) == ([], ["/api/version"])


def test_a_redirect_is_not_followed():
    with _Recorder() as other:
        with _Recorder(status=307, headers=[("Location", other.url + "/api/chat")]) as first:
            client = endpoint._build_client(parse_endpoint(first.url), 5)
            # revert: drop follow_redirects=False → the prompt is re-sent to `other`
            with pytest.raises(Exception):
                client.chat(model="m", messages=[{"role": "user", "content": "attack text"}])
            assert (first.hits, other.hits) == (["/api/chat"], [])
