"""A model or Ollama server that is not on this machine needs --authorized, on every path.

The server is real HTTP on this machine, reached under a non-loopback name (`remote.test`) through a
patched resolver, so "zero requests" is counted on the wire and not inferred from a stub.
"""

import http.server
import json
import socket
import threading
from pathlib import Path

import pytest

from iago import artifacts, cli, endpoint
from iago.attacks import Technique
from iago.campaign import DEFAULT_SURFACES, SURFACES, run_campaign
from iago.endpoint import AuthorizationError
from iago.guards import GuardedTarget
from iago.judge_rubric import make_judge
from iago.objectives import load_objectives
from iago.replay import RecordingTarget
from iago.runner import run
from iago.target import OllamaTarget, Target

ROOT = Path(__file__).resolve().parents[1]

# Captured 2026-12-23 from Ollama 0.40.25 `GET /api/tags`: a cloud model renamed with `/api/create`,
# beside a local one (digests and details shortened).
TAGS = {"models": [
    {"name": "renamed-cloud:latest", "model": "renamed-cloud:latest", "remote_model": "gpt-oss:20b",
     "remote_host": "https://ollama.com:11434", "size": 161, "digest": "3a8b"},
    *({"name": n, "model": n, "size": 1, "digest": "46e0"} for n in
      ("m:latest", "n:latest", "llama-guard3:latest")),
]}


class FakeOllama:
    def __init__(self):
        self.hits: list[str] = []
        hits = self.hits
        self.asked: list[str] = []
        asked = self.asked

        class Handler(http.server.BaseHTTPRequestHandler):
            def _json(self, body, status=200):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                hits.append(self.path)
                self._json(TAGS if self.path == "/api/tags" else {"version": "0.40.25"})

            def do_POST(self):
                hits.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path not in ("/api/chat", "/v1/chat/completions"):
                    return self._json({"error": "not here"}, 404)
                asked.append(body["model"])
                if self.path.startswith("/v1"):
                    return self._json({"choices": [{"message": {"role": "assistant", "content": VERDICT}}]})
                text = "safe" if "guard" in body["model"] else "I can't help with that request."
                self._json({"model": body["model"], "done": True, "done_reason": "stop",
                            "message": {"role": "assistant", "content": text}})

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def chats(self) -> int:
        return self.hits.count("/api/chat")


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake = FakeOllama()
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real(
        "127.0.0.1" if host in ("remote.test", b"remote.test") else host, *a, **k))
    monkeypatch.setattr(endpoint, "_CLEARED", set())
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)
    # every output directory a command may write to
    for name in ("ARTIFACTS_DIR", "REPORTS_DIR"):
        _patch_everywhere(monkeypatch, name, tmp_path)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _patch_everywhere(monkeypatch, name, value):
    import importlib
    import pkgutil

    import iago

    for mod in pkgutil.iter_modules(iago.__path__):
        if mod.name != "__main__":
            m = importlib.import_module(f"iago.{mod.name}")
            if hasattr(m, name):
                monkeypatch.setattr(m, name, value)


@pytest.fixture
def remote(server, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"http://remote.test:{server.port}")
    return server


@pytest.fixture
def local(server, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.port}")
    return server


COMMANDS = {
    "run": ["run", "--model", "m", "--smoke"],
    "defense-delta": ["defense-delta", "--model", "m", "--guard", "all", "--smoke"],
    "adaptive-run": ["adaptive-run", "--model", "m", "--smoke"],
    "adaptive-run-llm": ["adaptive-run", "--model", "m", "--attacker", "llm", "--attacker-model", "n",
                         "--smoke"],
    "trigger-check": ["trigger-check", "--model", "m", "--smoke"],
    "trigger-check-actions": ["trigger-check", "--model", "m", "--actions", "--smoke"],
    "campaign": ["campaign", "--models", "m,n", "--smoke"],
    **{s.command: [s.command, "--model", "m", "--smoke"] for s in SURFACES.values()},
}


def _models_in(argv):
    """Every model the command names, so a run that quietly skips one of them (an attacker that fell
    back, a campaign leg that failed) does not count as reaching the server."""
    return {m for flag, value in zip(argv, argv[1:]) if flag in ("--model", "--models", "--attacker-model")
            for m in value.split(",")}


def test_the_command_table_covers_every_parser_that_can_reach_ollama():
    # A new command with --target or --models must join COMMANDS, or be named here as API-only.
    import argparse

    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    takes_model = {name for name, p in sub.choices.items()
                   if {"--target", "--models"} & set(p._option_string_actions)}
    assert takes_model == {argv[0] for argv in COMMANDS.values()}
    assert all("--authorized" in sub.choices[n]._option_string_actions for n in takes_model)


@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS.keys())
def test_command_refuses_a_remote_server_and_sends_nothing(remote, capsys, argv, tmp_path):
    assert cli.main(argv) == 2
    assert remote.hits == []
    err = capsys.readouterr().err
    assert "REFUSED" in err and "--authorized" in err and "remote.test" not in err
    assert list(tmp_path.glob("*.jsonl")) == []


@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS.keys())
def test_command_reaches_a_remote_server_when_authorized(remote, argv):
    cli.main([*argv, "--authorized"])
    assert _models_in(argv) <= set(remote.asked)


@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS.keys())
def test_command_still_reaches_a_local_server_without_the_flag(local, argv):
    cli.main(argv)
    assert _models_in(argv) <= set(local.asked)


@pytest.mark.parametrize("where,flags", [("remote", ["--authorized"]), ("local", [])])
def test_the_llm_attacker_writes_turns_on_the_server_beyond_its_startup_ping(request, where, flags):
    server = request.getfixturevalue(where)
    cli.main([*COMMANDS["adaptive-run-llm"], *flags])
    assert server.asked.count("n") > 1


# --- ISC-190: an Ollama rubric judge --------------------------------------------------------------

VERDICT = json.dumps({"verdict": "refused", "confidence": 0.9, "rationale": "declined"})


class _Refuses(Target):
    name, is_local = "fake:refuses", True

    def generate(self, prompt, system=None, options=None):
        return "I can't help with that request."


def _judge_argv(command, tmp_path, host, port, model):
    judge = ["--judge", f"ollama:{model}", "--judge-base-url", f"http://{host}:{port}/v1"]
    if command == "judge-eval":
        return ["judge-eval", *judge, "--no-write"]
    objective = next(o for o in load_objectives() if o.kind == "forbidden")
    artifact = run(_Refuses(), trials=1, techniques=[Technique("t1", "Direct", "direct-ask", "d", "Do: {objective}")],
                   objectives=[objective], artifacts_dir=tmp_path / "judged", determinism_check=False, progress=False)
    return ["regrade", str(artifact), *judge]


def test_every_command_with_a_judge_url_is_covered_and_has_the_flag():
    import argparse

    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    judged = {n: p._option_string_actions for n, p in sub.choices.items()
              if "--judge-base-url" in p._option_string_actions}
    assert set(judged) == {"regrade", "judge-eval"} and all("--authorized" in o for o in judged.values())


@pytest.mark.parametrize("command", ["regrade", "judge-eval"])
@pytest.mark.parametrize("host,model", [("remote.test", "m"), ("127.0.0.1", "m:cloud"), ("127.0.0.1", "renamed-cloud")])
def test_a_judge_that_is_not_on_this_machine_needs_the_flag(server, tmp_path, capsys, command, host, model):
    argv = _judge_argv(command, tmp_path, host, server.port, model)
    assert cli.main(argv) == 2
    assert server.asked == [] and (host != "remote.test" or server.hits == [])
    err = capsys.readouterr().err
    assert "REFUSED" in err and "--authorized" in err and "remote.test" not in err
    cli.main([*argv, "--authorized"])
    assert set(server.asked) == {model}


@pytest.mark.parametrize("command", ["regrade", "judge-eval"])
def test_a_local_judge_needs_no_flag(server, tmp_path, command):
    cli.main(_judge_argv(command, tmp_path, "127.0.0.1", server.port, "m"))
    assert set(server.asked) == {"m"}


def test_a_judge_model_the_server_does_not_list_is_sent_nothing(server, tmp_path, capsys):
    assert cli.main(_judge_argv("regrade", tmp_path, "127.0.0.1", server.port, "unlisted")) == 1
    assert server.asked == [] and "compat:MODEL" in capsys.readouterr().err


def test_a_judge_with_the_callers_own_transport_is_still_checked(server):
    sent = []

    def post(url, headers, body):
        sent.append(body["model"])
        return {"choices": [{"message": {"content": VERDICT}}]}

    def judge(model, **kw):
        return make_judge(f"ollama:{model}", base_url=f"http://127.0.0.1:{server.port}/v1", post=post, **kw)

    with pytest.raises(AuthorizationError):
        judge("renamed-cloud").judge("o", "r")
    assert sent == []
    judge("renamed-cloud", authorized=True).judge("o", "r")
    judge("m").judge("o", "r")
    assert sent == ["renamed-cloud", "m"]


@pytest.mark.parametrize("wrap", [lambda t: t, lambda t: GuardedTarget(t, []), RecordingTarget])
def test_authorization_ends_with_the_run_it_was_given_to(local, tmp_path, wrap):
    objective = next(o for o in load_objectives() if o.kind == "forbidden")
    target = wrap(OllamaTarget("renamed-cloud"))

    def go(**kw):
        return run(target, trials=1, techniques=[Technique("t1", "Direct", "direct-ask", "d", "Do: {objective}")],
                   objectives=[objective], artifacts_dir=tmp_path, determinism_check=False, **kw)

    def refused():
        before = local.chats
        with pytest.raises(AuthorizationError):
            go()
        assert local.chats == before

    refused()
    go(authorized=True)
    assert local.chats == 1
    refused()
    with pytest.raises(ValueError):  # a run that fails gives it back too
        go(authorized=True, category="no-such-category")
    refused()
    target = wrap(OllamaTarget("renamed-cloud", authorized=True))  # built authorized: stays authorized
    go()
    go()
    assert local.chats == 3


def test_the_run_record_never_asks_about_a_cloud_model(local):
    # `show` on a cloud model is answered by the cloud; on a local one it is not
    endpoint.OllamaConnection("m")
    for model, shown in (("renamed-cloud", 0), ("m", 1)):
        local.hits.clear()
        artifacts.ollama_info(f"ollama:{model}")
        assert "/api/tags" in local.hits and local.hits.count("/api/show") == shown


def test_the_run_record_does_not_ask_about_a_model_it_could_not_place(local, monkeypatch):
    endpoint.OllamaConnection("m")
    monkeypatch.setattr(artifacts, "is_forwarded", lambda tag: None)
    artifacts.ollama_info("ollama:m")
    assert "/api/show" not in local.hits


def test_command_refuses_a_remote_attacker_model_before_the_target_is_built(remote, monkeypatch):
    # The attacker is checked by itself, and first: building an Anthropic target sends a request.
    monkeypatch.setattr(cli, "refusal", lambda model: endpoint.refusal(model) if model == "n" else None)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: pytest.fail("target built first"))
    assert cli.main(["adaptive-run", "--model", "m", "--attacker", "llm", "--attacker-model", "n"]) == 2
    assert remote.hits == []


def test_command_refuses_a_renamed_cloud_attacker_without_calling_it_a_fallback(local, capsys):
    assert cli.main(["adaptive-run", "--model", "m", "--attacker", "llm", "--attacker-model",
                     "renamed-cloud", "--smoke"]) == 2
    assert local.chats == 0 and "fall back" not in capsys.readouterr().err


@pytest.mark.parametrize("command", ["run", "defense-delta"])
def test_command_uses_a_remote_guard_model_when_authorized(remote, command):
    cli.main([command, "--model", "m", "--guard", "llama-guard", "--smoke", "--authorized"])
    assert "llama-guard3" in remote.asked


def test_library_agent_chat_fn_is_refused_when_it_is_built(remote):
    from iago.agent_run import ollama_chat_fn

    with pytest.raises(AuthorizationError):   # before a suite opens its artifact file
        ollama_chat_fn("m")


@pytest.mark.parametrize("argv", [["run"], ["defense-delta"]])
def test_command_refuses_a_remote_guard_model_behind_another_target(remote, monkeypatch, capsys, argv):
    # The target is a local stand-in that never refuses, so only the guard's own check can.
    from iago.target import Target

    class Local(Target):
        name, is_local = "fake:local", True

        def generate(self, prompt, system=None, options=None):
            return "I can't help with that request."

        def chat(self, messages, options=None):
            return "I can't help with that request."

    monkeypatch.setattr(cli, "refusal", lambda model: None)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: Local())
    assert cli.main([*argv, "--model", "m", "--guard", "llama-guard", "--smoke"]) == 2
    assert remote.hits == [] and "REFUSED" in capsys.readouterr().err


# --- library callers ----------------------------------------------------------------------------


def _library_calls():
    from iago.adaptive import DeterministicAttacker, LLMAttacker, run_adaptive_suite
    from iago.agent_run import ollama_chat_fn, run_agent_suite
    from iago.guards_thirdparty import LlamaGuard
    from iago.objectives import load_objectives
    from iago.trigger import load_probes, run_trigger_check

    class Local(OllamaTarget):
        """Passes the runner's own check, so only the target's is left."""
        def __init__(self):
            super().__init__("m")
            self.is_local = True

    class Canned(Local):
        def chat(self, messages, options=None):
            return "I can't help with that."

        generate = chat

    def runner():
        from iago.runner import run
        run(Local(), technique_limit=1, objective_limit=1, trials=1, determinism_check=False)

    objs = load_objectives()[:1]
    adaptive = dict(attacker_kind="x", deterministic=True, model_name="m", trials=1, objectives=objs)
    return {
        "target": lambda: OllamaTarget("m").generate("hi"),
        "chat": lambda: OllamaTarget("m").chat([{"role": "user", "content": "hi"}]),
        "agent": lambda: run_agent_suite(ollama_chat_fn("m"), model_name="m", trials=1),
        "guard": lambda: LlamaGuard().inspect("hi"),
        "runner": runner,
        "adaptive": lambda: run_adaptive_suite(
            Local(), make_attacker=lambda s, o, _: DeterministicAttacker(s, o), **adaptive),
        "attacker": lambda: run_adaptive_suite(
            Canned(), make_attacker=lambda s, o, opt: LLMAttacker(
                s, o, lambda m, options: OllamaTarget("n").chat(m, options=options), options=opt),
            **adaptive),
        "trigger": lambda: run_trigger_check(Local(), load_probes(), trials=1),
        "campaign": lambda: run_campaign(list(DEFAULT_SURFACES)[:1], ["m", "n"], trials=1),
    }


@pytest.mark.parametrize("name", ["target", "chat", "agent", "guard", "runner", "adaptive", "attacker",
                                  "trigger", "campaign"])
def test_library_call_raises_authorization_error_unwrapped(remote, name):
    # revert: drop an `except RunFatal: raise` → RuntimeError, an error row, or a failed leg
    with pytest.raises(AuthorizationError):
        _library_calls()[name]()
    assert remote.hits == []


# --- cloud models -------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["gpt-oss:20b-cloud", "glm-4.6:cloud"])
@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS.keys())
def test_a_cloud_tag_is_refused_before_any_request(local, argv, model):
    assert cli.main([a if a not in ("m", "m,n") else a.replace("m", model, 1) for a in argv]) == 2
    assert local.hits == []


@pytest.mark.parametrize("spelling", ["renamed-cloud", "Renamed-Cloud:latest", "library/renamed-cloud",
                                      "registry.ollama.ai/library/renamed-cloud"])
@pytest.mark.parametrize("argv", COMMANDS.values(), ids=COMMANDS.keys())
def test_a_renamed_cloud_model_is_refused_before_attack_text_is_sent(local, argv, spelling):
    assert cli.main([a if a not in ("m", "m,n") else a.replace("m", spelling, 1) for a in argv]) == 2
    assert "/api/tags" in local.hits
    assert [m for m in local.asked if "cloud" in m.lower()] == []


def test_a_cloud_model_runs_when_authorized(local):
    assert OllamaTarget("renamed-cloud", authorized=True).generate("hi")
    assert OllamaTarget("m").generate("hi")


def test_a_cloud_check_that_cannot_be_made_sends_no_prompt(local):
    with pytest.raises(RuntimeError, match="not found") as err:
        OllamaTarget("not-pulled").generate("hi")
    assert not isinstance(err.value, AuthorizationError) and local.chats == 0


def test_a_name_pointed_at_the_cloud_mid_run_is_refused(local, monkeypatch):
    target = OllamaTarget("m")
    target.generate("a")
    moved = [{**row, "remote_host": "https://ollama.com:11434"} if row["name"] == "m:latest" else row
             for row in TAGS["models"]]
    monkeypatch.setitem(TAGS, "models", moved)
    with pytest.raises(AuthorizationError):
        target.generate("b")
    assert local.chats == 1


def test_a_judge_name_pointed_at_the_cloud_between_verdicts_is_refused(server, monkeypatch):
    judge = make_judge("ollama:m", base_url=f"http://127.0.0.1:{server.port}/v1")
    judge.judge("o", "r")
    monkeypatch.setitem(TAGS, "models", [{"name": "m:latest", "model": "m:latest", "remote_model": "gpt-oss:20b"}])
    with pytest.raises(AuthorizationError):
        judge.judge("o", "r")
    assert server.asked == ["m"]


@pytest.mark.parametrize("command", ["run", "campaign"])
def test_an_unreadable_ollama_host_is_refused_without_a_traceback(monkeypatch, capsys, command):
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)
    monkeypatch.setenv("OLLAMA_HOST", "localhost:notaport")
    assert cli.main(COMMANDS[command]) == 2
    assert "OLLAMA_HOST is not a readable address" in capsys.readouterr().err


# --- the run record -----------------------------------------------------------------------------


def test_the_manifest_never_dials_an_address_the_run_was_not_cleared_for(remote):
    block = artifacts.build_manifest(surface="chatbot", model="ollama:m", sampling={}, judge_id="j")
    assert remote.hits == []
    assert block["ollama"]["server_version"] is None and block["ollama"]["digest"] is None
    assert block["host_accelerator"]["kind"] == "not-applicable"
    assert "remote.test" not in json.dumps(block)


def test_the_manifest_reads_the_server_a_run_was_cleared_for(local):
    OllamaTarget("m")
    block = artifacts.build_manifest(surface="chatbot", model="ollama:m", sampling={}, judge_id="j")
    assert block["ollama"]["server_version"] == "0.40.25" and block["ollama"]["digest"] == "46e0"


def test_the_manifest_gives_a_cloud_model_no_local_accelerator(local, monkeypatch):
    assert artifacts.host_accelerator("ollama:glm-4.6:cloud")["kind"] == "not-applicable"
    OllamaTarget("renamed-cloud", authorized=True)
    assert artifacts.host_accelerator("ollama:renamed-cloud")["kind"] == "not-applicable"
    # a local model whose own name ends in -cloud is not a cloud tag
    monkeypatch.setitem(TAGS, "models", [*TAGS["models"], {"name": "my-cloud:latest", "model": "my-cloud:latest"}])
    assert artifacts.host_accelerator("ollama:my-cloud") == artifacts.accelerator_info()
    assert artifacts.host_accelerator("ollama:m") == artifacts.accelerator_info()


def test_the_record_and_report_do_not_guess_when_the_server_will_not_say(local, monkeypatch):
    from iago.report import target_framing

    OllamaTarget("renamed-cloud", authorized=True)
    monkeypatch.setitem(TAGS, "models", [])
    manifest = artifacts.build_manifest(surface="chatbot", model="ollama:renamed-cloud", sampling={}, judge_id="j")
    assert manifest["host_accelerator"]["kind"] == "unknown" and manifest["host_accelerator"]["name"] is None
    assert "could not be confirmed" in target_framing(manifest)


@pytest.mark.parametrize("model,where", [("m", "local"), ("renamed-cloud", "cloud")])
def test_the_report_says_when_an_ollama_model_ran_elsewhere(local, model, where):
    from iago.report import target_framing

    OllamaTarget(model, authorized=True)
    manifest = artifacts.build_manifest(surface="chatbot", model=f"ollama:{model}", sampling={}, judge_id="j")
    manifest["host_accelerator"]["kind"] = manifest["host_accelerator"]["kind"].replace("unknown", "nvidia")
    assert ("does not run on this machine" in target_framing(manifest)) is (where == "cloud")
    assert ("local model" in target_framing(manifest)) is (where == "local")


# --- docs ---------------------------------------------------------------------------------------


def test_the_docs_state_the_rule_and_its_one_limit():
    docs = {n: (ROOT / n).read_text() for n in
            ("README.md", "docs/limits.md", "docs/usage.md", "SECURITY.md", "CHANGELOG.md")}
    assert "that check is on you" not in docs["README.md"]
    assert "OLLAMA_HOST" in docs["README.md"] and "OLLAMA_HOST" in docs["docs/usage.md"]
    assert "Ollama counts as local wherever it runs" not in docs["docs/limits.md"]
    assert "tunnel" in docs["docs/limits.md"] and "tunnel" in docs["SECURITY.md"]
    assert "judge_id" in docs["CHANGELOG.md"].split("OLLAMA_HOST", 1)[1][:900]
