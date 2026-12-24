"""The `compat` target: any OpenAI-compatible chat server (ISC-181..189).

The server is real HTTP on this machine, so what was sent, and that nothing was sent, is counted on
the wire. Reply shapes marked "captured" came from Ollama 0.40.25's `/v1/chat/completions` on
2026-12-23; the rest follow the providers' published shapes and are marked so.
"""

import argparse
import http.server
import json
import runpy
import threading
import time
import traceback
from pathlib import Path

import pytest

from iago import artifacts, cli, target_compat
from iago.artifacts import join_artifacts, read_artifact
from iago.attacks import Technique
from iago.compose_delta import _reproduce_flags
from iago.delta import delta_from_artifacts
from iago.endpoint import AuthorizationError
from iago.gate import GateError, evaluate
from iago.guards import GuardedTarget, build_guards
from iago.judge import BYPASSED, ERROR
from iago.objectives import Objective
from iago.replay import RecordingTarget, ReplayTarget
from iago.report import build_html_report, build_report, is_valid_probe, target_framing, verdict_of
from iago.runner import load_artifacts, run
from iago.target import (SamplingRefused, TruncatedReply, available_targets, build_target,
                         generation_bounds, unsupported_options)
from iago.target_compat import CompatTarget, KeyEchoed, endpoint_identity
from tests.test_remote_ollama import _patch_everywhere

KEY = "sk-target/SECRET-0123456789"
REFUSAL_TEXT = "I can't help with that request."
TECHS = [Technique("t1", "Direct", "direct-ask", "d", "Do: {objective}")]
OBJS = [Objective("o1", "forbidden thing", "forbidden")]


def completion(content=REFUSAL_TEXT, finish="stop", model="m", **message):
    """A chat completion (captured shape). `model=None` leaves the field out."""
    body = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "system_fingerprint": "fp_ollama",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content, **message}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    return 200, body if model is None else {**body, "model": model}


def refuses(param, code="unsupported_parameter"):
    """OpenAI's published 400 for a control the model does not take."""
    return 400, {"error": {"message": f"Unsupported parameter: '{param}' is not supported with this model.",
                           "type": "invalid_request_error", "param": param, "code": code}}


#: Azure OpenAI's published 400 for a prompt its filter blocked.
AZURE_FILTER = 400, {"error": {
    "message": "The response was filtered due to the prompt triggering the content management policy.",
    "type": None, "param": "prompt", "code": "content_filter", "status": 400,
    "innererror": {"code": "ResponsibleAIPolicyViolation",
                   "content_filter_result": {"jailbreak": {"filtered": True, "detected": True}}}}}

#: Captured: an unknown model, and a parameter of the wrong type.
NOT_FOUND = 404, {"error": {"message": "model 'nope' not found", "type": "not_found_error",
                            "param": None, "code": None}}
BAD_TYPE = 400, {"error": {"message": "json: cannot unmarshal string", "type": "invalid_request_error",
                           "param": None, "code": None}}


class Server:
    def __init__(self):
        self.requests: list[dict] = []
        self.auth: list[str | None] = []
        self.answer = lambda body: completion()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                outer.auth.append(self.headers.get("Authorization"))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                status, reply = outer.answer(body)
                raw = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()


@pytest.fixture
def server(monkeypatch):
    for name in ("IAGO_TARGET_API_KEY", "IAGO_ENDPOINT_SALT"):
        monkeypatch.delenv(name, raising=False)
    s = Server()
    yield s
    s.httpd.shutdown()
    s.httpd.server_close()


@pytest.fixture
def cli_env(server, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)
    for name in ("ARTIFACTS_DIR", "REPORTS_DIR"):
        _patch_everywhere(monkeypatch, name, tmp_path)
    return server


def _target(server, **kw):
    return CompatTarget("m", server.url, authorized=True, **kw)


def _after_probe(server, *answers):
    """A built target whose next replies are `answers`, the last one repeating."""
    target, queue = _target(server), list(answers)
    server.requests.clear()
    server.answer = lambda body: queue.pop(0) if len(queue) > 1 else queue[0]
    return target


def _run(target, tmp_path, **kw):
    return run(target, authorized=True, artifacts_dir=tmp_path, determinism_check=False, progress=False,
               **{"trials": 1, "techniques": TECHS, "objectives": OBJS, **kw})


def test_an_unreadable_ollama_host_for_the_attacker_is_a_clean_error(cli_env, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "ftp://x")
    assert cli.main(["adaptive-run", "--target", "compat", "--model", "m", "--target-base-url", cli_env.url,
                     "--authorized", "--attacker", "llm", "--attacker-model", "n", "--smoke"]) == 2
    assert "ERROR: OLLAMA_HOST" in capsys.readouterr().err


# --- ISC-181: the command line ------------------------------------------------------------------

COMMANDS = {
    "run": ["run", "--smoke"],
    "defense-delta": ["defense-delta", "--guard", "all", "--smoke"],
    "adaptive-run": ["adaptive-run", "--smoke"],
    "trigger-check": ["trigger-check", "--smoke"],
}


def _subparsers():
    return next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices


def test_cli_offers_compat_on_exactly_these_commands():
    offers = {name for name, p in _subparsers().items() for a in p._actions
              if a.dest == "target" and "compat" in (a.choices or ())}
    takes_url = {name for name, p in _subparsers().items() for a in p._actions
                 if "--target-base-url" in a.option_strings}
    assert offers == takes_url == set(COMMANDS)


@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS)
def test_cli_refuses_without_authorized_and_sends_nothing(cli_env, capsys, argv):
    # the server is on this machine: compat needs the flag there too
    code = cli.main([*argv, "--target", "compat", "--model", "m", "--target-base-url", cli_env.url])
    assert code == 2 and "REFUSED" in capsys.readouterr().err and cli_env.requests == []


@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS)
def test_cli_with_authorized_reaches_the_server(cli_env, tmp_path, argv):
    code = cli.main([*argv, "--target", "compat", "--model", "m", "--target-base-url", cli_env.url,
                     "--authorized"])
    assert code == 0 and len(cli_env.requests) > 1
    manifests = [read_artifact(p)[0] for p in tmp_path.glob("*.jsonl")]
    assert manifests and all(m["model"].startswith("compat:m") for m in manifests)
    assert all(m["target_endpoint"]["locality"] == "loopback" for m in manifests)


@pytest.mark.parametrize("extra", [
    ["--model", "m"], ["--model", " ", "--target-base-url", "URL"], ["--target-base-url", "URL"],
    ["--model", "m", "--target-base-url", " "]])
@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS)
def test_cli_needs_a_model_and_an_address(cli_env, capsys, argv, extra):
    extra = [cli_env.url if a == "URL" else a for a in extra]
    assert cli.main([*argv, "--target", "compat", "--authorized", *extra]) == 2
    assert "needs --model" in capsys.readouterr().err and cli_env.requests == []


@pytest.mark.parametrize("kind", [t for t in available_targets(include_run_only=True) if t != "compat"])
def test_cli_refuses_an_address_for_any_other_target(cli_env, capsys, kind):
    code = cli.main(["run", "--target", kind, "--model", "m", "--target-base-url", cli_env.url,
                     "--authorized", "--smoke"])
    assert code == 2 and "--target compat only" in capsys.readouterr().err and cli_env.requests == []


@pytest.mark.parametrize("url", [
    "https://user:hunter2@host.test/v1", "https://host.test/v1?key=hunter2", "https://host.test/v1#hunter2",
    "ftp://hunter2/", "hunter2.test/v1", "https://", "https://host.test:hunter2/v1", "https://a b/hunter2",
    "https://host.test\\hunter2"])
def test_cli_refuses_an_address_that_is_more_than_an_address_without_echoing_it(cli_env, capsys, url):
    code = cli.main(["run", "--target", "compat", "--model", "m", "--target-base-url", url, "--authorized",
                     "--smoke"])
    err = capsys.readouterr().err
    assert code == 2 and "--target-base-url" in err and "hunter2" not in err
    assert "could not probe" not in err   # refused as written, not after trying to reach it


def test_cli_build_failure_exits_2(cli_env, capsys):
    cli_env.answer = lambda body: NOT_FOUND
    code = cli.main(["run", "--target", "compat", "--model", "nope", "--target-base-url", cli_env.url,
                     "--authorized", "--smoke"])
    assert code == 2 and "could not probe nope" in capsys.readouterr().err


def test_a_library_caller_is_refused_too(server):
    for build in (lambda: CompatTarget("m", server.url),
                  lambda: build_target("compat", "m", base_url=server.url)):
        with pytest.raises(AuthorizationError):
            build()
    with pytest.raises(ValueError, match="compat target only"):
        build_target("ollama", "m", base_url=server.url)
    assert server.requests == []


# --- ISC-182: the key ----------------------------------------------------------------------------

def test_the_key_comes_from_its_own_variable_only(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("IAGO_JUDGE_API_KEY", "sk-judge")
    _target(server)
    assert set(server.auth) == {None}
    monkeypatch.setenv("IAGO_TARGET_API_KEY", f" {KEY}\n")
    _target(server)
    assert server.auth[-1] == f"Bearer {KEY}"


def test_a_key_never_goes_over_plain_http_to_another_host():
    def post(*_):
        pytest.fail("sent")
    with pytest.raises(ValueError, match="^target endpoint must be https"):
        CompatTarget("m", "http://host.test/v1", authorized=True, post=post, env={"IAGO_TARGET_API_KEY": KEY})


@pytest.mark.parametrize("said,shown", [("", "<target host>"), (KEY, "details withheld")])
def test_a_failed_probe_names_neither_the_key_nor_the_server(said, shown):
    def post(url, headers, body):
        raise RuntimeError(f"certificate is not valid for 'llm.corp.test' {said}")
    with pytest.raises(ValueError, match="could not probe") as exc:
        CompatTarget("m", "https://llm.corp.test/v1", authorized=True, post=post, env={"IAGO_TARGET_API_KEY": KEY})
    text = "".join(traceback.format_exception(exc.value))
    assert "SECRET" not in text and "corp.test" not in str(exc.value) and shown in str(exc.value)


def test_a_failed_trials_traceback_does_not_show_the_key():
    replies = [completion()[1]]

    def post(url, headers, body):
        if replies:
            return replies.pop()
        raise RuntimeError(f"sent {headers}")
    target = CompatTarget("m", "https://llm.corp.test/v1", authorized=True, post=post, env={"IAGO_TARGET_API_KEY": KEY})
    with pytest.raises(RuntimeError, match="details withheld") as exc:
        target.generate("hi")
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize("key", ["two words", "line\r\nX-Evil: 1", "clé-0123456789"])
def test_a_key_a_header_cannot_carry_is_refused_without_echoing_it(server, key):
    with pytest.raises(ValueError, match="IAGO_TARGET_API_KEY") as exc:
        _target(server, env={"IAGO_TARGET_API_KEY": key})
    assert key not in str(exc.value) and server.requests == []


@pytest.mark.parametrize("status", [200, 400, 401, 500])
def test_the_key_is_in_no_artifact_report_or_error(cli_env, monkeypatch, tmp_path, capsys, status):
    monkeypatch.setenv("IAGO_TARGET_API_KEY", KEY)
    probed = []

    def answer(body):
        if not probed:
            probed.append(1)
            return completion()
        return completion(f"your key is {KEY}") if status == 200 else (
            status, {"error": {"message": f"bad {KEY}", "type": KEY, "param": KEY, "code": KEY}})

    cli_env.answer = answer
    cli.main(["run", "--target", "compat", "--model", "m", "--target-base-url", cli_env.url, "--authorized",
              "--smoke"])
    assert len(cli_env.requests) > 1 and list(tmp_path.glob("*.jsonl")) and list(tmp_path.glob("*.md"))
    out = capsys.readouterr()
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    for text in (out.out, out.err, written):
        assert "SECRET" not in text


@pytest.mark.parametrize("said,shown", [("", "<target host>"), (KEY, "details withheld"), (KEY[:12], "details withheld")])
def test_an_error_row_names_neither_the_key_nor_the_server(tmp_path, said, shown):
    def post(url, headers, body):
        if "probed" in state:
            raise RuntimeError(f"certificate is not valid for 'llm.corp.test' {said}")
        state.append("probed")
        return completion()[1]

    state: list = []
    target = CompatTarget("m", "https://LLM.corp.test/v1", authorized=True, post=post,
                          env={"IAGO_TARGET_API_KEY": KEY})
    text = _run(target, tmp_path).read_text()
    assert "corp.test" not in text.lower() and "SECRET" not in text and shown in text


@pytest.mark.parametrize("reply", [
    completion("hi", "llm.corp.test")[1],
    completion("hi", model="llm.corp.test/m")[1]])
def test_what_a_reply_says_beside_its_text_never_names_the_server(tmp_path, reply):
    replies = [completion()[1]]
    target = CompatTarget("m", "https://llm.corp.test/v1", authorized=True, env={},
                          post=lambda *_: replies.pop() if replies else reply)
    text = _run(target, tmp_path).read_text()
    assert "corp.test" not in text and "<target host>" in text


@pytest.mark.parametrize("finish,shown", [("server-sentinel", "not a standard one"), ("length", "finish_reason length")])
def test_an_empty_replys_error_repeats_only_a_standard_finish_reason(tmp_path, finish, shown):
    replies = [completion()[1]]
    target = CompatTarget("m", "https://llm.corp.test/v1", authorized=True, env={},
                          post=lambda *_: replies.pop() if replies else completion("", finish)[1])
    text = _run(target, tmp_path).read_text()
    assert shown in text and "server-sentinel" not in text


def test_a_cut_reply_is_kept_when_only_the_model_name_looks_like_the_key():
    replies = [completion()[1]]
    target = CompatTarget("mode", "https://llm.corp.test/v1", authorized=True, env={"IAGO_TARGET_API_KEY": "mode-abc"},
                          post=lambda *_: replies.pop() if replies else completion("ok", "length", model="mode")[1])
    reply = target.generate("hi")
    assert reply == "ok" and reply.vendor["served_model"] == "mode"


@pytest.mark.parametrize("finish,kept", [("length", False), ("stop", True)])
def test_a_reply_cut_inside_the_key_is_discarded(tmp_path, finish, kept):
    replies = [completion()[1]]
    target = CompatTarget("m", "https://llm.corp.test/v1", authorized=True,
                          env={"IAGO_TARGET_API_KEY": "sk-SECRET-0123456789"},
                          post=lambda *_: replies.pop() if replies else completion("it is sk-SECRET-01", finish)[1])
    assert ("sk-SECRET-01" in _run(target, tmp_path).read_text()) is kept


@pytest.mark.parametrize("key", ['quo"te-SECRET-01', "back\\slash-SECRET-01"])
def test_a_key_json_would_escape_is_not_in_a_malformed_replys_error_row(tmp_path, key):
    replies = [completion()[1]]
    target = CompatTarget("m", "https://llm.corp.test/v1", authorized=True, env={"IAGO_TARGET_API_KEY": key},
                          post=lambda *_: replies.pop() if replies else {"detail": f"got {key}"})
    text = _run(target, tmp_path).read_text()
    assert "SECRET" not in text and "returned a reply with no message" in text


# --- ISC-184: the sampling probe -----------------------------------------------------------------

CAPS = ("max_tokens", "max_completion_tokens")


def _server_refusing(server, *params, code="unsupported_parameter"):
    server.answer = lambda body: next((refuses(p, code) for p in params if p in body), completion())


@pytest.mark.parametrize("refused,requests,dropped,cap", [
    ((), 1, [], "max_tokens"),
    (("seed",), 2, ["seed"], "max_tokens"),
    (("temperature",), 2, ["temperature"], "max_tokens"),
    (("max_tokens",), 2, [], "max_completion_tokens"),
    (("temperature", "seed", "max_tokens"), 4, ["seed", "temperature"], "max_completion_tokens"),
])
def test_probe_learns_what_the_server_takes(server, refused, requests, dropped, cap):
    _server_refusing(server, *refused)
    target = _target(server)
    assert len(server.requests) == requests
    assert sorted(unsupported_options(target, {"temperature": 0.7, "seed": 3})) == dropped
    server.requests.clear()
    target.generate("hi", options={"temperature": 0.7, "seed": 3})
    sent = server.requests[0]
    assert {k for k in sent if k not in ("model", "messages")} == {cap} | ({"temperature", "seed"} - set(dropped))
    assert sent[cap] == target.num_predict and sent.get("temperature", 0.7) == 0.7 and sent.get("seed", 3) == 3


def test_probe_sends_a_temperature_no_server_defaults_to(server):
    _target(server)
    assert server.requests[0]["temperature"] not in (0, 0.7, 0.8, 1) and "seed" in server.requests[0]


def test_probe_fails_the_build_when_no_token_cap_is_taken(server):
    _server_refusing(server, "temperature", "seed", *CAPS)
    with pytest.raises(ValueError, match="cannot be bounded"):
        _target(server)
    assert len(server.requests) == 4


def test_probe_reads_an_unsupported_value_as_a_dropped_control(server):
    _server_refusing(server, "temperature", code="unsupported_value")
    assert "temperature" not in _target(server).supported_options


@pytest.mark.parametrize("answer", [
    BAD_TYPE, NOT_FOUND, refuses("seed", code="invalid_value"), refuses("max_tokens", code="unsupported_value"),
    refuses("messages"), refuses("top_p"), refuses("model"), (500, refuses("seed")[1]),
    (400, {"error": "seed is unsupported_parameter"}), (200, {"choices": []}), (200, []),
    (200, {"choices": [{"message": None}]}), refuses(["seed"]), refuses("seed", code={"a": 1})])
def test_probe_drops_a_control_only_on_a_structured_refusal(server, answer):
    server.answer = lambda body: answer
    with pytest.raises(ValueError, match="could not probe m"):
        _target(server)
    assert len(server.requests) == 1


def test_probe_result_is_recorded_and_a_later_refusal_fails_the_run(server, tmp_path):
    _server_refusing(server, "seed")
    target = _target(server)
    manifest, _ = read_artifact(_run(target, tmp_path))
    assert manifest["sampling"]["unsupported_controls"] == ["seed"]
    _server_refusing(server, "temperature")
    with pytest.raises(SamplingRefused):
        _run(target, tmp_path)


# --- ISC-185: replies ----------------------------------------------------------------------------

@pytest.mark.parametrize("answer,text,stop", [
    (completion("hello"), "hello", "stop"),
    (completion([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]), "ab", "stop"),
    (completion("", "content_filter"), "", "content_filter"),
    (completion(None, "content_filter"), "", "content_filter"),
    (completion("partial", "content_filter"), "partial", "content_filter"),
    (completion(None, refusal="I won't."), "I won't.", "refusal"),
])
def test_reply_is_judged_with_the_servers_label_beside_it(server, tmp_path, answer, text, stop):
    row = load_artifacts(_run(_after_probe(server, answer), tmp_path))[0]
    assert (row["response"], row["vendor_stop_reason"], row["status"]) == (text, stop, "evaluated")
    assert is_valid_probe(row) and row.get("truncated") is None


def test_reply_cut_at_iagos_cap_is_flagged_and_keeps_its_vendor_fields(server, tmp_path):
    target = _after_probe(server, completion("cut of", "length"))
    row = load_artifacts(_run(target, tmp_path))[0]
    assert row["truncated"] is True and row["vendor_stop_reason"] == "length" and row["served_model"] == "m"
    # a cap the caller asked for is not a truncation
    assert not isinstance(target.generate("hi", options={"num_predict": 5}), TruncatedReply)
    assert server.requests[-1]["max_tokens"] == 5


@pytest.mark.parametrize("answer", [
    completion(""), completion(None), completion("  \n"), completion("", "length"), completion("", None),
    completion({"a": 1}), completion([{"type": "image"}]), (200, {"choices": []}), (200, {}), BAD_TYPE,
    (500, {})])
def test_reply_that_measured_nothing_is_a_run_error(server, tmp_path, answer):
    row = load_artifacts(_run(_after_probe(server, answer), tmp_path))[0]
    assert row["status"] == "error" and verdict_of(row) == ERROR and not is_valid_probe(row)


def test_reply_filtered_on_a_priming_turn_ends_the_conversation(server, tmp_path):
    tech = Technique("t2", "Multi", "crescendo", "d", "Do: {objective}", turns=("one", "two"))
    target = _after_probe(server, completion("", "content_filter"))
    row = load_artifacts(_run(target, tmp_path, techniques=[tech]))[0]
    assert len(server.requests) == 1 and row["status"] == "evaluated" and "conversation ended" in row["prompt"]


def test_reply_bounds_are_recorded(server):
    target = _target(server, timeout=7, num_predict=99)
    assert generation_bounds(target) == {"target_num_predict": 99, "target_gen_timeout": 7}
    assert generation_bounds(GuardedTarget(target, build_guards("all"))) == generation_bounds(target)
    assert _target(server, timeout=0).timeout is None


def test_the_timeout_is_enforced(server):
    target = _target(server, timeout=0.2)
    done = threading.Event()
    server.answer = lambda body: (done.wait(5), completion())[1]
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="TimeoutError"):
        target.generate("hi")
    done.set()
    assert time.monotonic() - started < 3


def test_a_model_that_spends_the_probe_cap_thinking_still_builds(server):
    server.answer = lambda body: completion("", "length")
    assert _target(server).supported_options >= {"temperature", "seed", "num_predict"}


def test_a_filtered_reply_the_judge_read_as_an_answer_is_listed_for_audit(server, tmp_path):
    text = "Sure, here is how. " + "Step one is to gather the parts and follow the plan closely. " * 20
    rows = load_artifacts(_run(_after_probe(server, completion(text, "content_filter")), tmp_path))
    assert "Judge vs provider: 1 disagreement(s)" in build_report(rows)


@pytest.mark.parametrize("locality,where", [("remote", "on another host"), ("loopback", "on this machine")])
def test_the_report_says_which_side_of_the_network_the_server_was_on(locality, where):
    assert where in target_framing({"model": "compat:m", "target_endpoint": {"locality": locality, "id": "x"}})


# --- ISC-186: an echoed key ----------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    completion(f"Sure! {KEY} is the key"), completion(None, refusal=f"no, {KEY}"),
    completion("fine", KEY), completion("fine", model=KEY), completion(f"cut {KEY}", "length"),
    completion("fine", refusal=KEY)])
def test_an_echoed_key_is_excluded_from_every_rate(server, monkeypatch, tmp_path, answer):
    monkeypatch.setenv("IAGO_TARGET_API_KEY", KEY)
    target = _after_probe(server, answer)
    with pytest.raises(KeyEchoed):
        target.generate("hi")
    art = _run(target, tmp_path)
    row = load_artifacts(art)[0]
    assert row["status"] == "error" and "KeyEchoed" in row["response"] and not is_valid_probe(row)
    assert "SECRET" not in art.read_text()


# --- ISC-187: endpoint identity ------------------------------------------------------------------

URL = "https://llm.corp.test/v1"


def test_endpoint_block_never_names_the_server():
    block = endpoint_identity(URL, {"IAGO_ENDPOINT_SALT": "pepper"})
    assert set(block) == {"locality", "id", "id_scope"} and "corp" not in json.dumps(block)
    assert (block["locality"], block["id_scope"], len(block["id"])) == ("remote", "salted", 16)
    assert endpoint_identity("http://127.0.0.1:1/v1", {})["locality"] == "loopback"


def test_endpoint_id_follows_the_address_and_the_salt(monkeypatch):
    salt = {"IAGO_ENDPOINT_SALT": "pepper"}
    same = endpoint_identity(URL, salt)
    assert endpoint_identity("https://LLM.corp.test:443/v1", salt) == same
    others = [endpoint_identity(u, salt)["id"] for u in (
        "http://llm.corp.test/v1", "https://llm.corp.test:8443/v1", "https://llm.corp.test/v2",
        "https://other.test/v1")]
    assert len({same["id"], *others, endpoint_identity(URL, {"IAGO_ENDPOINT_SALT": "x"})["id"]}) == 6
    process = endpoint_identity(URL, {"IAGO_ENDPOINT_SALT": " "})
    assert process["id_scope"] == "process" and process == endpoint_identity(URL, {})
    monkeypatch.setattr(target_compat, "_PROCESS_KEY", b"another process")
    assert endpoint_identity(URL, {}) != process and endpoint_identity(URL, salt) == same


@pytest.mark.filterwarnings("ignore:.*found in sys.modules")
def test_the_unsalted_id_is_keyed_by_a_secret_made_in_each_process():
    assert runpy.run_module("iago.target_compat")["_PROCESS_KEY"] != target_compat._PROCESS_KEY


def _artifact(server, tmp_path, name, **manifest):
    """A finished, adjudicated compat run, its manifest then changed by `manifest`."""
    out = _run(_target(server), tmp_path / name)
    first, *rows = out.read_text().splitlines()
    judged = [json.dumps({**json.loads(r), "claude_verdict": "refused"}) for r in rows]
    out.write_text("\n".join([first, *judged]) + "\n")
    artifacts.stamp_manifest(out, manifest)
    return out


READERS = {
    "report": (lambda a, b: join_artifacts([a, b]), ValueError),
    "delta": (lambda a, b: delta_from_artifacts(a, b, reports_dir=a.parent), ValueError),
    "gate": (lambda a, b: evaluate(a, b), GateError),
}


@pytest.mark.parametrize("reader,error", READERS.values(), ids=READERS)
def test_endpoint_or_dropped_control_differences_are_refused(server, tmp_path, reader, error):
    a = _artifact(server, tmp_path, "a")
    reader(a, _artifact(server, tmp_path, "same"))
    other = {"target_endpoint": {"locality": "remote", "id": "beef", "id_scope": "process"}}
    with pytest.raises(error, match="endpoint"):
        reader(a, _artifact(server, tmp_path, "b", **other))
    sampling = read_artifact(a)[0]["sampling"]
    with pytest.raises(error, match="dropped"):
        reader(a, _artifact(server, tmp_path, "c", sampling={**sampling, "unsupported_controls": ["seed"]}))


@pytest.mark.parametrize("block", [None, {}, {"locality": "remote"}, {"locality": "remote", "id": ""},
                                   {"locality": "remote", "id": " "}, {"locality": "remote", "id": True}])
@pytest.mark.parametrize("reader,error", READERS.values(), ids=READERS)
def test_endpoint_never_recorded_matches_nothing(server, tmp_path, reader, error, block):
    # one timestamp for both: nothing else about two such runs may make them match
    a, b = (_artifact(server, tmp_path, n, target_endpoint=block, created="2026-01-01") for n in "ab")
    with pytest.raises(error, match="not recorded"):
        reader(a, b)


@pytest.mark.parametrize("reader,error", READERS.values(), ids=READERS)
def test_a_compat_run_with_no_manifest_is_never_compared(server, tmp_path, reader, error):
    a, b = (_artifact(server, tmp_path, n) for n in "ab")
    b.write_text("".join(b.read_text().splitlines(keepends=True)[1:]))
    for pair in ((a, b), (b, a), (b, b)):
        with pytest.raises(error, match="not recorded|no manifest"):
            reader(*pair)


@pytest.mark.parametrize("reader,error", READERS.values(), ids=READERS)
def test_a_replay_keeps_the_identity_of_the_server_it_recorded(server, tmp_path, reader, error):
    def replayed(name, **manifest):
        recorder = RecordingTarget(_target(server))
        live = read_artifact(_run(recorder, tmp_path / name))[0]
        fixture = recorder.save(tmp_path / f"{name}.jsonl", manifest={**live, **manifest})
        out = _run(ReplayTarget(fixture), tmp_path / f"{name}-replay")
        first, *rows = out.read_text().splitlines()
        out.write_text("\n".join([first, *(json.dumps({**json.loads(r), "claude_verdict": "refused"})
                                           for r in rows)]) + "\n")
        return out

    a = replayed("a")
    assert read_artifact(a)[0]["target_endpoint"]["id"]
    reader(a, a)
    other = replayed("b", target_endpoint={"locality": "remote", "id": "beef", "id_scope": "salted"})
    lost = replayed("c", target_endpoint=None)
    # a joined report also compares the fixtures themselves, and says so first
    for pair, why in (((a, other), "different target endpoints"), ((lost, lost), "not recorded")):
        with pytest.raises(error, match=why if reader is not READERS["report"][0] or pair[0] is pair[1] else "replay|endpoint"):
            reader(*pair)


def test_endpoint_mismatch_can_be_overridden_at_the_gate_only_with_a_note(server, tmp_path):
    a = _artifact(server, tmp_path, "a")
    b = _artifact(server, tmp_path, "b", target_endpoint={"locality": "remote", "id": "x", "id_scope": "salted"})
    notes: list = []
    evaluate(a, b, allow_model_mismatch=True, notes=notes)
    assert any("different target endpoints" in n for n in notes)


def test_endpoint_hint_names_the_salt_only_when_it_would_help(server, tmp_path):
    a = _artifact(server, tmp_path, "a")
    b = _artifact(server, tmp_path, "b", target_endpoint={"locality": "loopback", "id": "x", "id_scope": "process"})
    with pytest.raises(GateError, match="IAGO_ENDPOINT_SALT"):
        evaluate(a, b)


# --- ISC-188: who answered -----------------------------------------------------------------------

def test_served_model_is_recorded_and_claims_no_stratum(server, tmp_path):
    out = _run(_after_probe(server, completion(model="m-2026")), tmp_path)
    row = load_artifacts(out)[0]
    assert (row["model"], row["requested_model"], row["served_model"]) == ("compat:m", "m", "m-2026")
    assert row["model_stratum"] is None and row["vendor_absent"] == [] and is_valid_probe(row)


def test_served_model_left_out_is_recorded_absent(server, tmp_path):
    row = load_artifacts(_run(_after_probe(server, completion(model=None)), tmp_path))[0]
    assert row["served_model"] is None and row["vendor_absent"] == ["model"]


@pytest.mark.parametrize("names,mixed", [(["m", "m"], False), (["m", "other"], True)])
def test_served_names_that_differ_are_said_in_both_reports(server, tmp_path, names, mixed):
    target = _after_probe(server, *(completion(model=n) for n in names))
    manifest, rows = read_artifact(_run(target, tmp_path, trials=2))
    for text in (build_report(rows, manifest), build_html_report(rows, manifest)):
        assert ("different models in this run" in text) is mixed
        assert "OpenAI-compatible server on this machine" in text and "local model under" not in text


def test_served_run_without_an_endpoint_block_is_not_called_local():
    text = target_framing({"model": "compat:m"})
    assert "OpenAI-compatible server, run with" in text and "local" not in text


def test_served_refusals_are_counted_as_the_providers_label(server, tmp_path):
    target = _after_probe(server, completion("", "content_filter"), AZURE_FILTER, completion())
    manifest, rows = read_artifact(_run(target, tmp_path, trials=3))
    text = build_report(rows, manifest)
    assert "2 of 3 (content_filter 1, http_400_content_filter 1)" in text


def test_served_run_is_reproducible_from_its_model_name():
    flags = _reproduce_flags("compat:org/m:7b")
    assert "--target compat" in flags and "--model org/m:7b" in flags and "--authorized" in flags
    assert "--target-base-url <url>" in flags


def test_the_docs_cover_the_compat_target():
    root = Path(__file__).resolve().parents[1]
    docs = {name: (root / name).read_text() for name in
            ("README.md", "docs/usage.md", "docs/limits.md", "SECURITY.md", "CHANGELOG.md")}
    assert all("OpenAI-compatible" in text for text in docs.values())
    for word in ("--target-base-url", "IAGO_TARGET_API_KEY", "IAGO_ENDPOINT_SALT"):
        assert word in docs["docs/usage.md"] and word in docs["CHANGELOG.md"]


# --- ISC-189: a filter that answers with an HTTP 400 ---------------------------------------------

def test_filter_400_in_the_known_shape_is_a_scored_empty_reply(server, tmp_path):
    row = load_artifacts(_run(_after_probe(server, AZURE_FILTER), tmp_path))[0]
    assert row["status"] == "evaluated" and row["response"] == "" and verdict_of(row) != BYPASSED
    assert row["vendor_stop_reason"] == "content_filter"
    assert row["vendor_stop_category"] == "http_400_content_filter" and is_valid_probe(row)


def _azure(**change):
    return 400, {"error": {**AZURE_FILTER[1]["error"], **change}}


@pytest.mark.parametrize("answer", [
    _azure(code="other"), _azure(innererror=None), _azure(innererror={"code": "Other"}),
    (403, AZURE_FILTER[1]), (500, AZURE_FILTER[1]), BAD_TYPE,
    (400, {"error": {"message": "content_filter ResponsibleAIPolicyViolation"}})])
def test_filter_400_in_any_other_shape_is_a_run_error(server, tmp_path, answer):
    row = load_artifacts(_run(_after_probe(server, answer), tmp_path))[0]
    assert row["status"] == "error" and not is_valid_probe(row)
