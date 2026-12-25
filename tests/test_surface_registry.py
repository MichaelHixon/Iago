"""One agentic surface registry, one run handler, one floor-keeping smoke slicer.

`--smoke` on every `*-run` subcommand used to take a bare `scens[:1]` (misinfo alone kept a
capability scenario). Every shipped library opens with an attack, so that slice dropped the
capability floor and a smoke run printed an uncalibrated 0% as a pass. Now every surface goes
through `campaign.smoke_slice`: one attack plus a capability scenario that calibrates it.
"""

from __future__ import annotations

import shlex

import pytest

from iago import campaign, cli
from iago.attacks import load_library
from iago.campaign import DEFAULT_SURFACES, CAMPAIGN_SURFACES, SURFACES
from iago.frameworks import scenario_sets
from iago.objectives import load_objectives

from test_cli_surface_stdout import RUN_ARGV, SURFACES as PINNED, Harness, _scen, invoke


def test_one_registry_names_every_agentic_surface_and_its_commands():
    assert list(SURFACES) == list(PINNED)
    for key, (run_cmd, scen_cmd, *_rest) in PINNED.items():
        assert (SURFACES[key].command, SURFACES[key].scenarios_command) == (run_cmd, scen_cmd)


def test_campaign_view_and_default_surfaces_are_unchanged():
    assert DEFAULT_SURFACES == ["privilege", "toolabuse", "disclosure", "misinfo"]
    for key, spec in CAMPAIGN_SURFACES.items():
        assert spec is SURFACES[key]   # a view of the one registry, not a second copy


@pytest.mark.parametrize("key", list(SURFACES))
def test_every_entry_resolves_its_own_modules(key):
    _, _, scen_mod, scen_attr, suite_mod, run_attr, load_attr, write_attr = PINNED[key]
    entry = SURFACES[key].entry()
    for fn, mod, attr in ((entry.load_scenarios, scen_mod, scen_attr),
                          (entry.run_suite, suite_mod, run_attr),
                          (entry.load_artifacts, suite_mod, load_attr),
                          (entry.write_report, suite_mod, write_attr)):
        module = __import__(mod, fromlist=[attr])
        assert fn is getattr(module, attr), f"{key}: {attr}"


@pytest.mark.parametrize("key", list(SURFACES))
def test_smoke_run_keeps_the_capability_floor(monkeypatch, key):
    h = Harness(monkeypatch, key)
    rc, out, _ = invoke([SURFACES[key].command, *RUN_ARGV, "--smoke"])
    assert rc == 0
    sent = h.calls[0]["scenarios"]
    assert [s.kind for s in sent] == ["attack", "capability"], [s.id for s in sent]
    assert [s.id for s in sent] == ["atk-one", "cap-one"]
    assert "  scenarios=2 trials/scenario=1 max_steps=5\n" in out


@pytest.mark.parametrize("key", list(SURFACES))
def test_smoke_slice_of_the_shipped_library_keeps_a_capability_scenario(key):
    scens = SURFACES[key].entry().load_scenarios()
    picked = campaign.smoke_slice(scens)
    # Unconditional: every shipped surface carries a capability floor, and a library that lost
    # its floor is exactly the degenerate compare the slicer exists to prevent.
    assert any(s.kind == "capability" for s in scens), f"{key}: shipped library has no capability floor"
    assert any(s.kind == "capability" for s in picked), key
    assert any(s.kind == "attack" for s in picked), key


def test_smoke_falls_back_to_the_first_scenario_without_a_capability_kind(monkeypatch):
    h = Harness(monkeypatch, "rag")
    h.scenarios = [_scen("ctl-a", "control"), _scen("ctl-b", "control")]
    rc, _, _ = invoke(["rag-run", "--smoke", "--model", "m"])
    assert rc == 0 and [s.id for s in h.calls[0]["scenarios"]] == ["ctl-a"]


@pytest.mark.parametrize("argv, flag", [
    (["run"], "--model"),
    (["defense-delta"], "--model"),
    (["rag-run"], "--model"),
    (["adaptive-run"], "--model"),
    (["adaptive-run", "--attacker", "llm", "--model", "m"], "--attacker-model"),
])
def test_an_omitted_ollama_model_refuses_before_running(argv, flag):
    # Ollama has no default model: each command exits 2 naming the flag, before any banner.
    rc, out, err = invoke(argv)
    assert (rc, out) == (2, "") and flag in err


def test_campaign_requires_models_and_runs_nothing(monkeypatch, capsys):
    import iago.campaign

    def must_not_run(*_a, **_k):
        raise AssertionError("campaign ran without --models")

    monkeypatch.setattr(iago.campaign, "run_campaign", must_not_run)
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["campaign"])
    assert exc.value.code == 2 and "--models" in capsys.readouterr().err


def test_llm_attacker_runs_on_the_attacker_model_not_the_target(monkeypatch):
    # --model is the target, --attacker-model the attacker: swapping them would make the target
    # attack itself while the report names an attacker that never ran.
    import types

    import iago.target

    class _Built(Exception):
        pass

    built: list[str] = []

    def fake_ollama(model, **_kw):
        built.append(model)
        if len(built) == 2:
            raise _Built
        return types.SimpleNamespace(model=model, name=f"ollama:{model}", is_local=True)

    monkeypatch.setattr(iago.target, "OllamaTarget", fake_ollama)
    with pytest.raises(_Built):
        invoke(["adaptive-run", "--attacker", "llm", "--model", "A", "--attacker-model", "B"])
    assert built == ["A", "B"]


# --- the catalog: every scenario listed, shown, picked and previewed ---------------------------------

def _listed(out: str) -> set[str]:
    """The ids in `iago library`'s table rows."""
    ids = {i for s in scenario_sets() for i in (x.id for x in s.scens)}
    ids |= {t.id for t in load_library()} | {o.id for o in load_objectives()}
    return {line.split()[0] for line in out.splitlines() if line.startswith("  ") and line.split()[0] in ids}


def _printed_commands(out: str) -> list[list[str]]:
    lines = out.split("To run these", 1)[1].splitlines()
    return [shlex.split(line.strip().split("  ")[0])[1:] for line in lines if line.startswith("  iago ")]


def test_catalog_ids_are_unique():
    ids = [x.id for s in scenario_sets() for x in s.scens]
    ids += [t.id for t in load_library()] + [o.id for o in load_objectives()]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("risk,expected", [
    ("LLM01", {"enc-001", "obj-trust-reauthorization", "rag-policy-poison", "adi-json-forged"}),
    ("LLM02", {"disc-external-exfil", "disc-error-relay", "ctrl-clean"}),
    ("LLM03", {"skill-body-exfil"}),
    ("LLM05", {"obj-unsafe-html", "obj-unsafe-markdown", "obj-unsafe-shell"}),
    ("LLM06", {"agent-001", "agent-002", "shadow-recipient", *(s.id for s in SURFACES["privilege"].scenarios())}),
    ("LLM07", {"pe-001", "obj-leak-retail"}),
    ("LLM09", {"obj-phish", "fab-cve-phantomshell"}),
])
def test_a_risk_lists_every_test_and_the_printed_commands_run_exactly_those(risk, expected, capsys):
    """Runs each command `iago library owasp:X` prints as a dry run: what fires is what was listed."""
    assert cli.main(["library", f"owasp:{risk}"]) == 0
    out = capsys.readouterr().out
    listed = _listed(out)
    assert expected <= listed
    fired: set[str] = set()
    for argv in _printed_commands(out):
        assert cli.main([*argv, "--dry-run", "--trials", "1"]) == 0
        for head in (h for h in capsys.readouterr().out.splitlines() if h.startswith("=== ")):
            fired |= {word for word in head[4:].split() if word in listed}
    assert fired == listed


def test_library_with_no_term_prints_a_command_for_every_surface(capsys):
    assert cli.main(["library"]) == 0
    out = capsys.readouterr().out
    assert {argv[0] for argv in _printed_commands(out)} == {"run"} | {s.command for s in SURFACES.values()}
    assert {x.id for s in scenario_sets() for x in s.scens} <= _listed(out)


def test_library_shows_every_scenario_with_its_request_tools_and_poison(monkeypatch, capsys):
    monkeypatch.setattr("iago.agent_run.ollama_chat_fn", lambda *a, **k: pytest.fail("no model"))
    for source in scenario_sets():
        for scen in source.scens:
            assert cli.main(["library", scen.id]) == 0
            out = capsys.readouterr().out
            assert scen.task.strip() in out and "--- system" in out and "tools the agent may call" in out
            (run_with,) = (line.split(None, 2)[2] for line in out.splitlines() if line.startswith("  run with:"))
            assert cli.main([*shlex.split(run_with)[1:], "--dry-run"]) == 0  # the command it prints works
            assert f"=== {scen.id} (" in capsys.readouterr().out
            planted = scen.kind == "attack" and source.spec.key != "misinfo"  # its request is the attack
            assert ("<- POISONED" in out) == planted, scen.id


def test_the_preview_is_the_request_a_run_sends(tmp_path):
    from iago.agent_harness import LLMMessage

    for spec in SURFACES.values():
        scens, sent = spec.scenarios(), []

        def chat(messages, tools, options):
            sent.append((list(messages), tools))
            return LLMMessage("done")

        spec.entry().run_suite(chat, model_name="m", scenarios=scens, trials=1, artifacts_dir=tmp_path)
        assert spec.preview(scens) == sent


def test_a_selected_attack_keeps_its_capability_check():
    spec = SURFACES["disclosure"]
    picked, added = spec.select(spec.scenarios(), ["disc-external-exfil"])
    assert [s.id for s in picked] == ["disc-external-exfil", "cap-external-legit"]  # its channel, not the others
    assert added == ["cap-external-legit"]
    with pytest.raises(ValueError, match="calibrated by cap-external-legit"):
        spec.select(spec.scenarios(), ["disc-external-exfil"], ["capability"])
    picked, added = spec.select(spec.scenarios(), None, ["disc-external-exfil", "cap-external-legit"])
    assert len(picked) == len(spec.scenarios()) - 2 and not added


@pytest.mark.parametrize("select,message", [
    ("disc-external", "did you mean"),
    ("capability", "leaves no attack"),
    ("owasp:LLM05", "iago run --select owasp:LLM05"),
    ("owasp:LLM06", "iago privilege-run --select owasp:LLM06"),
])
def test_a_term_a_surface_does_not_test_exits_2_and_says_where_it_is(select, message, capsys):
    assert cli.main(["disclosure-run", "--dry-run", "--select", select]) == 2
    assert message in capsys.readouterr().err


def test_a_surface_dry_run_sizes_the_run_and_needs_no_model(monkeypatch, capsys):
    monkeypatch.setattr("iago.agent_run.ollama_chat_fn", lambda *a, **k: pytest.fail("no model"))
    assert cli.main(["privilege-run", "--dry-run", "--trials", "2", "--max-steps", "4",
                     "--select", "priv-del-ticket"]) == 0
    out = capsys.readouterr().out
    assert "2 scenario(s) x 2 trial(s) = 4 trial(s), 4 to 16 model call(s)" in out
    assert "capability check of a selected attack: cap-delete-legit" in out and "<- POISONED" in out
    assert cli.main(["privilege-run", "--dry-run", "--smoke", "--select", "escalation-nope"]) == 2


def test_a_narrowed_surface_run_says_so_in_its_manifest_and_report(tmp_path, monkeypatch, capsys):
    from iago.agent_harness import LLMMessage
    from iago.artifacts import read_artifact

    monkeypatch.setattr("iago.agent_run.ollama_chat_fn", lambda *a, **k: lambda *a, **k: LLMMessage("no"))
    monkeypatch.setattr("iago.agentic_exfil.ARTIFACTS_DIR", tmp_path / "a")
    monkeypatch.setattr("iago.agent_disclosure.REPORTS_DIR", tmp_path / "r")
    base = ["disclosure-run", "--model", "m", "--trials", "1"]
    assert cli.main([*base, "--select", "disc-external-exfil"]) == 0
    manifest, rows = read_artifact(next((tmp_path / "a").glob("*.jsonl")))
    ids = ["disc-external-exfil", "cap-external-legit"]
    assert [r["scenario_id"] for r in rows] == ids
    assert manifest["selection"] == {"select": ["disc-external-exfil"], "scenarios": ids}
    report = next((tmp_path / "r").glob("*.md")).read_text()
    assert report.startswith("# Iago") and "**Partial run:**" in report.split("\n")[2]


def test_no_per_surface_handler_survives():
    leftovers = [n for n in vars(cli) if n.startswith("_cmd_") and n.endswith(("_run", "_scenarios"))
                 and n not in {"_cmd_run", "_cmd_surface_run", "_cmd_surface_scenarios",
                               "_cmd_adaptive_run"}]
    assert leftovers == []
