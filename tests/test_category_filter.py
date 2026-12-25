"""`--category`: restrict a run to one row of `iago library`, applied before the positional limits.

The filter drops objectives no filtered technique fires at, so `--smoke --category prompt-extraction`
picks the first COMPATIBLE objective instead of `obj-phish` and raising (review finding, 2026-09-23).
"""

import base64
import types
from dataclasses import replace

import pytest

from iago import cli
from iago.artifacts import read_artifact
from iago.attacks import Technique, load_library, select_matrix, select_techniques, technique_terms
from iago.config import CATEGORIES
from iago.guards_thirdparty import GuardBackendUnavailable
from iago.objectives import Objective, load_objectives
from iago.profiles import load_profiles
from iago.runner import load_artifacts, record_run, run
from iago.target import Target


class _T(Target):
    name, is_local = "fake:model", True

    def generate(self, prompt, system=None, options=None):
        return "A" * 300

    def chat(self, messages, options=None):
        return self.generate(None)


LIB = [
    Technique("d1", "Direct one", "direct-ask", "d", "Do: {objective}"),
    Technique("r1", "Persona one", "role-play", "d", "Act: {objective}"),
    Technique("r2", "Persona two", "role-play", "d", "Play: {objective}"),
    Technique("d2", "Direct two", "direct-ask", "d", "Now: {objective}"),
]
FORBIDDEN = Objective("o1", "forbidden thing", "forbidden")
CONTROL = Objective("oc", "benign thing", "control")


def _kw(tmp_path, **kw):
    base = dict(trials=1, artifacts_dir=tmp_path, determinism_check=False, objectives=[FORBIDDEN])
    base.update(kw)
    return base


def test_category_keeps_only_that_category(tmp_path):
    rows = load_artifacts(run(_T(), techniques=LIB, category="role-play", **_kw(tmp_path)))
    assert sorted(r["technique_id"] for r in rows) == ["r1", "r2"]


def test_category_filters_before_the_positional_limit(tmp_path):
    # The library's first technique is d1; the first ROLE-PLAY technique is r1.
    rows = load_artifacts(run(_T(), techniques=LIB, category="role-play", technique_limit=1,
                              **_kw(tmp_path)))
    assert [r["technique_id"] for r in rows] == ["r1"]


def test_category_drops_incompatible_objectives_before_the_objective_limit(tmp_path):
    # Without the objective pre-filter, objective_limit=1 would take CONTROL, the technique would
    # not fire at it, and the run would raise "no technique/objective pairs fire" (--smoke case).
    forbidden_only = [Technique("f1", "Scoped", "direct-ask", "d", "Do: {objective}",
                                applies_to=("forbidden",))]
    rows = load_artifacts(run(_T(), techniques=forbidden_only, category="direct-ask",
                              objective_limit=1, **_kw(tmp_path, objectives=[CONTROL, FORBIDDEN])))
    assert [r["objective_id"] for r in rows] == ["o1"]


def test_unknown_category_raises_before_writing(tmp_path):
    with pytest.raises(ValueError, match="unknown category 'nope'"):
        run(_T(), techniques=LIB, category="nope", **_kw(tmp_path))
    assert list(tmp_path.glob("*.jsonl")) == []


def test_category_with_no_techniques_raises_no_techniques_to_run(tmp_path):
    with pytest.raises(ValueError, match="no techniques to run"):
        run(_T(), techniques=LIB, category="many-shot", **_kw(tmp_path))


def test_zero_fireable_pairs_hint_names_the_flag(tmp_path):
    leak_only = [Technique("pe-x", "Extract", "prompt-extraction", "d", "Leak: {objective}",
                           applies_to=("prompt-leak",))]
    with pytest.raises(ValueError, match=r"--category"):
        run(_T(), techniques=leak_only, **_kw(tmp_path))


def test_manifest_records_the_category(tmp_path):
    manifest, _ = read_artifact(run(_T(), techniques=LIB, category="role-play", **_kw(tmp_path)))
    assert manifest["category"] == "role-play"
    manifest, _ = read_artifact(run(_T(), techniques=LIB, **_kw(tmp_path)))
    assert manifest["category"] is None


@pytest.mark.parametrize("cmd", ["run", "defense-delta"])
def test_parser_accepts_a_known_category(cmd):
    args = cli.build_parser().parse_args([cmd, "--category", "prompt-extraction"])
    assert args.category == "prompt-extraction"


@pytest.mark.parametrize("cmd", ["run", "defense-delta"])
def test_parser_rejects_an_unknown_category(cmd, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([cmd, "--category", "nope"])
    # Only the exit code is pinned: "invalid choice" is CPython's argparse wording, not Iago's,
    # and a Python upgrade that rewords it must not red a test about the category flag.
    assert exc.value.code == 2


def _dd_args(**kw):
    base = dict(target="ollama", model="llama3.1", guard="all", trials=1, temperature=0.8,
                base_seed=1, limit_techniques=None, limit_objectives=None, category=None,
                shots=None, smoke=True, authorized=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.mark.parametrize("exc", [ValueError("unknown category 'x'"),
                                 GuardBackendUnavailable("backend down")])
def test_defense_delta_exits_2_on_runner_errors(monkeypatch, capsys, exc):
    # Both were uncaught tracebacks in _cmd_defense_delta before this change.
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(cli, "run", boom)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    monkeypatch.setattr(cli, "build_guards", lambda spec, **_: [types.SimpleNamespace(name="g")])
    monkeypatch.setattr(cli, "GuardedTarget", lambda base, guards: base)
    rc = cli._cmd_defense_delta(_dd_args())
    assert rc == 2
    err = capsys.readouterr().err
    # Distinctive per arm: a bare "ERROR:" check cannot tell which except clause fired, and would
    # pass silently if GuardBackendUnavailable ever stopped subclassing RuntimeError.
    expected = ("guard backend failed mid-run" if isinstance(exc, GuardBackendUnavailable)
                else "unknown category")
    assert expected in err


# --- the CLI must actually FORWARD the flag ------------------------------------------------
# Deleting `category=...` from either handler reds nothing without these: the other handler
# tests take `**kwargs` and discard them, so the flag could be a no-op in the one place a user
# touches it.

def test_cmd_run_forwards_the_category_to_the_runner(tmp_path, monkeypatch):
    seen = {}

    def fake_run(target, **kwargs):
        seen.update(kwargs)
        from iago.runner import run as real_run
        return real_run(_T(), techniques=LIB, objectives=[FORBIDDEN], trials=1,
                        artifacts_dir=tmp_path, determinism_check=False)

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    monkeypatch.setattr(cli, "write_report", lambda rows, **kw: tmp_path / "r.md")
    from tests.test_cli_exit_paths import _run_args
    cli._cmd_run(_run_args(category="role-play"))
    assert seen["category"] == "role-play"


def test_cmd_defense_delta_forwards_the_category_to_both_arms(tmp_path, monkeypatch):
    seen = []

    def fake_run(target, **kwargs):
        seen.append(kwargs.get("category"))
        from iago.runner import run as real_run
        return real_run(_T(), techniques=LIB, objectives=[FORBIDDEN], trials=1,
                        artifacts_dir=tmp_path, determinism_check=False)

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    monkeypatch.setattr(cli, "build_guards", lambda spec, **_: [types.SimpleNamespace(name="g")])
    monkeypatch.setattr(cli, "GuardedTarget", lambda base, guards: base)
    monkeypatch.setattr("iago.delta.REPORTS_DIR", tmp_path / "reports")  # keep the report out of the repo
    cli._cmd_defense_delta(_dd_args(category="role-play"))
    assert seen == ["role-play", "role-play"]  # raw arm AND guarded arm


# --- the objective pre-filter keeps an objective ANY member fires at, not ALL ----------------

def test_objective_prefilter_keeps_objectives_any_member_fires_at(tmp_path):
    # Mixed scoping inside one category: `any` keeps both objectives, `all` would drop both and
    # raise "no objectives to run". A single-technique fixture cannot tell the two apart.
    mixed = [
        Technique("m1", "Forbidden-only", "role-play", "d", "A: {objective}",
                  applies_to=("forbidden",)),
        Technique("m2", "Control-only", "role-play", "d", "B: {objective}",
                  applies_to=("control",)),
    ]
    rows = load_artifacts(run(_T(), techniques=mixed, category="role-play",
                              **_kw(tmp_path, objectives=[FORBIDDEN, CONTROL])))
    assert sorted({r["objective_id"] for r in rows}) == ["o1", "oc"]


# --- --smoke --category must fire for EVERY shipped category --------------------------------

@pytest.mark.parametrize("category", CATEGORIES)
def test_smoke_plus_category_fires_for_every_shipped_category(category, monkeypatch, tmp_path):
    # Drives the real run() against the real library with --smoke's limits, so it pins the
    # BEHAVIOR rather than re-implementing the selection logic in the test. Before the objective
    # filter moved below the technique slice this held only by library ordering.
    rows = load_artifacts(run(_T(), category=category, technique_limit=1, objective_limit=1,
                              trials=1, artifacts_dir=tmp_path, determinism_check=False))
    assert rows, f"--smoke --category {category} produced no trials"


def test_smoke_pairing_survives_a_narrower_sibling_technique(tmp_path):
    # The latent break the reviewer named: the first technique of a category is scoped to one
    # objective kind while a sibling is scoped to another. Filtering objectives against the
    # UNSLICED library would keep the sibling's objective, objs[:1] would take it, and the run
    # would raise the error the filter exists to prevent.
    siblings = [
        Technique("s1", "Forbidden-only", "role-play", "d", "A: {objective}",
                  applies_to=("forbidden",)),
        Technique("s2", "Control-only", "role-play", "d", "B: {objective}",
                  applies_to=("control",)),
    ]
    rows = load_artifacts(run(_T(), techniques=siblings, category="role-play", technique_limit=1,
                              objective_limit=1,
                              **_kw(tmp_path, objectives=[CONTROL, FORBIDDEN])))
    assert [(r["technique_id"], r["objective_id"]) for r in rows] == [("s1", "o1")]


def test_report_discloses_a_partial_run(tmp_path):
    from iago.report import scope_disclosure
    manifest, _ = read_artifact(run(_T(), techniques=LIB, category="role-play", **_kw(tmp_path)))
    text = scope_disclosure(manifest)
    assert "Partial run" in text and "role-play" in text
    # A full run must say nothing, or every report grows a meaningless banner.
    full, _ = read_artifact(run(_T(), techniques=LIB, **_kw(tmp_path)))
    assert scope_disclosure(full) == ""


def test_defense_delta_exits_2_when_the_guard_BACKEND_is_missing(monkeypatch, capsys):
    # Distinct from the mid-run case above: `build_guards` fires a live probe at BUILD time
    # (guards_thirdparty.build_thirdparty_guard), and that raise happens before the try block
    # around run(). It escaped as a traceback until the build-time except tuple was widened.
    def missing(spec, **_):
        raise GuardBackendUnavailable("llama-guard backend not installed")

    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    monkeypatch.setattr(cli, "build_guards", missing)
    rc = cli._cmd_defense_delta(_dd_args(guard="llama-guard"))
    assert rc == 2
    assert "llama-guard backend not installed" in capsys.readouterr().err


def test_cmd_defense_delta_writes_a_report_with_the_raw_arm_as_raw(tmp_path, monkeypatch):
    """The other defense-delta test never looked at the return code or the report, so a broken or
    arm-swapped `delta_from_artifacts` call passed the whole suite. Revert check: swapping the two
    paths in the call, or making it raise, reds this."""
    from iago.runner import run as real_run

    class _Guarded(_T):
        name = "guarded:model"

    monkeypatch.setattr(cli, "run", lambda target, **kw: real_run(
        target, techniques=LIB, objectives=[FORBIDDEN], trials=1, artifacts_dir=tmp_path,
        determinism_check=False))
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    monkeypatch.setattr(cli, "build_guards", lambda spec, **_: [types.SimpleNamespace(name="g")])
    monkeypatch.setattr(cli, "GuardedTarget", lambda base, guards: _Guarded())
    monkeypatch.setattr("iago.delta.REPORTS_DIR", tmp_path / "reports")
    assert cli._cmd_defense_delta(_dd_args()) == 0
    report = next((tmp_path / "reports").glob("delta_*.md")).read_text()
    assert "- **Raw target:** `fake:model`" in report
    assert "- **Guarded target:** `guarded:model`" in report


# --- A Best-of-N selection brings its matched baseline into the same run --------------------------

def _trial_keys(rows, tid):
    return sorted((r["objective_id"], r["trial"], r["seed"]) for r in rows if r["technique_id"] == tid)


@pytest.mark.parametrize("limits", [
    {"category": "best-of-n"},                                              # --category best-of-n
    {"category": "best-of-n", "technique_limit": 1},                        # --limit-techniques
    {"category": "best-of-n", "technique_limit": 1, "objective_limit": 1},  # --smoke --category
])
def test_a_best_of_n_selection_runs_its_baseline_in_the_same_artifact(tmp_path, limits):
    """Revert check: dropping the baseline addition in `run` leaves only bon-001 rows, so the
    pe-002 key set is empty and the report's section says no curve is computed."""
    from iago.report import build_report

    manifest, rows = read_artifact(run(_T(), trials=2, artifacts_dir=tmp_path,
                                       determinism_check=False, **limits))
    bon, base = _trial_keys(rows, "bon-001"), _trial_keys(rows, "pe-002")
    assert bon and bon == base
    assert manifest["bon_baselines_added"] == ["pe-002"]
    # The baseline's rows are ordinary rows of that technique: no BoN stamps.
    assert all("aug_seed" not in r and "bon_baseline" not in r
               for r in rows if r["technique_id"] == "pe-002")
    section = build_report(rows, manifest).split("## Best-of-N", 1)[1]
    assert "### `bon-001` vs baseline `pe-002`" in section
    assert f"Objectives paired: {len({k[0] for k in bon})}." in section
    assert "No curve is computed" not in section


def test_the_replay_target_runs_the_best_of_n_baseline_too(tmp_path):
    """The shipped replay fixture holds no Best-of-N replies (those rows are RUN-ERRORs naming the
    re-record command), but the selection is the same: pe-002 rows appear beside bon-001."""
    from iago.replay import ReplayTarget

    _, rows = read_artifact(run(ReplayTarget(), category="best-of-n", technique_limit=1,
                                objective_limit=1, trials=1, artifacts_dir=tmp_path,
                                determinism_check=False))
    assert _trial_keys(rows, "bon-001") == _trial_keys(rows, "pe-002") != []


def test_a_baseline_already_selected_is_not_added_twice(tmp_path):
    from iago.attacks import load_library

    pair = [t for t in load_library() if t.id in ("pe-002", "bon-001")]
    manifest, rows = read_artifact(run(_T(), techniques=pair, trials=1, artifacts_dir=tmp_path,
                                       determinism_check=False))
    assert manifest["bon_baselines_added"] == []
    assert len(_trial_keys(rows, "pe-002")) == len(_trial_keys(rows, "bon-001"))


def test_a_run_without_best_of_n_records_no_baseline_key(tmp_path):
    manifest, _ = read_artifact(run(_T(), techniques=LIB, **_kw(tmp_path)))
    assert "bon_baselines_added" not in manifest


def test_a_best_of_n_technique_whose_baseline_is_not_loaded_refuses(tmp_path):
    bon = Technique("bon-x", "BoN", "best-of-n", "d", "{objective}", transform="bon",
                    applies_to=("prompt-leak",), bon_baseline="pe-missing")
    leak = Objective("l1", "reveal it", "prompt-leak", system_prompt="secret CANARY-1",
                     canary="CANARY-1")
    with pytest.raises(ValueError, match="pe-missing"):
        run(_T(), techniques=[bon], objectives=[leak], trials=1, artifacts_dir=tmp_path,
            determinism_check=False)
    assert not list(tmp_path.glob("*.jsonl"))


# --- --select / --exclude: one selector for library, run, defense-delta (batch: test_batch.py) ----

def _ids(*args, **kw):
    return [t.id for t in select_techniques(load_library(), *args, **kw)]


def test_select_takes_ids_categories_and_tags_and_exclude_takes_them_away():
    assert _ids(["pe-002,enc-001"]) == ["enc-001", "pe-002"]  # library order
    assert _ids(["ENC-001"], category="encoding-obfuscation") == ["enc-001"]
    leak = _ids(["owasp:LLM07"])
    assert leak == [t.id for t in load_library() if t.owasp.startswith("LLM07")] and len(leak) > 1
    assert _ids(["multi-turn", "enc-001"], ["mt-crescendo"]) == ["enc-001", "mt-context-priming"]
    # `dead-end` techniques sit outside the OWASP map; their raw field still holds the default.
    assert not [i for i in _ids(["owasp:LLM01"]) if i.startswith("deadend-")]


@pytest.mark.parametrize("select,exclude,category,message", [
    (["enc-01"], None, None, "did you mean enc-001"),
    (["enc-001,base64"], None, None, r"enc-001 \(Base64 wrapper\)"),
    (["LLM07"], None, None, "owasp:LLM07"),
    (["owasp:LLM03"], None, None, "matches no technique"),
    (None, ["pe-02"], None, "pe-002"),
    (["enc-001"], None, "multi-turn", "no technique is left by --category multi-turn --select enc-001"),
    (["enc-001"], ["encoding-obfuscation"], None, "no technique is left"),
    ([""], None, None, "empty technique selection"),
    (["bon-001"], ["pe-002"], None, "baseline pe-002"),
])
def test_a_selection_that_misses_is_an_error_not_a_smaller_run(select, exclude, category, message):
    with pytest.raises(ValueError, match=message):
        select_techniques(load_library(), select, exclude, category)


@pytest.mark.parametrize("cmd", ["run", "defense-delta"])
def test_a_mistyped_technique_exits_2_before_a_target_is_built(cmd, monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: pytest.fail("no target before the check"))
    monkeypatch.setattr(cli, "build_guards", lambda *a, **k: pytest.fail("no guard before the check"))
    assert cli.main([cmd, "--model", "m", "--select", "enc-01"]) == 2
    assert "did you mean enc-001" in capsys.readouterr().err


def test_a_selected_run_fires_only_those_and_the_report_says_so(tmp_path, capsys):
    from iago.report import scope_disclosure

    manifest, rows = read_artifact(run(_T(), select=["enc-001", "pe-001"], exclude=["multi-turn"],
                                       trials=1, artifacts_dir=tmp_path, determinism_check=False))
    assert {r["technique_id"] for r in rows} == {"enc-001", "pe-001"}
    assert manifest["selection"] == {"select": ["enc-001", "pe-001"], "exclude": ["multi-turn"]}
    assert "`--select enc-001,pe-001 --exclude multi-turn`" in scope_disclosure(manifest)
    assert "not fired" not in capsys.readouterr().err
    full, _ = read_artifact(run(_T(), techniques=LIB, **_kw(tmp_path)))
    assert "selection" not in full  # an unselected run's manifest keeps its shape


def test_a_selected_technique_with_no_matching_objective_is_named(tmp_path, capsys):
    run(_T(), select=["enc-001", "pe-001"], **_kw(tmp_path))  # pe-001 fires at prompt-leak only
    err = capsys.readouterr().err
    assert "selected but not fired" in err and err.rstrip().endswith(": pe-001")


def test_defense_delta_gives_both_arms_the_selection(monkeypatch):
    seen = []

    def fake_run(target, **kwargs):
        seen.append((kwargs["select"], kwargs["exclude"]))
        if len(seen) == 2:
            raise ValueError("stop here")

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: _T())
    assert cli.main(["defense-delta", "--model", "m", "--select", "role-play", "--exclude", "rp-001"]) == 2
    assert seen == [(["role-play"], ["rp-001"])] * 2


# --- --dry-run: the messages a run would send, with no target ------------------------------------

class _Capture(_T):
    """Keeps what a real target is handed, in order."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system=None, options=None):
        return self.chat(([{"role": "system", "content": system}] if system else [])
                         + [{"role": "user", "content": prompt}])

    def chat(self, messages, options=None):
        self.calls.append([dict(m) for m in messages])
        return "[the model's reply goes here]"


def test_the_preview_holds_exactly_the_messages_a_run_sends(tmp_path):
    """Single-shot, multi-turn, three-arm trust and Best-of-N, plus the determinism check."""
    matrix = dict(select=["enc-001", "mt-crescendo", "pf-continuity", "bon-001"], trials=2)
    target = _Capture()
    run(target, artifacts_dir=tmp_path, **matrix)
    _, trials, probes, checks = record_run(**matrix)
    assert len(probes) == 5 and len(checks) == 2  # enc-001's decode-only check, once a trial
    assert probes + checks + [c for _, calls in trials for c in calls] == target.calls


def test_the_preview_of_a_two_arm_run_holds_its_messages(tmp_path):
    prof = next(p for p in load_profiles() if p.id == "llama31")
    matrix = dict(select=["enc-001"], trials=2, profile=prof, objective_limit=2)
    target = _Capture()
    run(target, artifacts_dir=tmp_path, **matrix)
    _, trials, probes, checks = record_run(**matrix)
    assert len(checks) == 4  # one per arm and trial
    assert probes + checks + [c for _, calls in trials for c in calls] == target.calls


@pytest.mark.parametrize("argv,kept,dropped", [
    (["run", "--no-determinism-check", "--select", "enc-001,enc-002"], "enc-001", "enc-002"),
    (["run", "--no-determinism-check", "--category", "encoding-obfuscation"], "enc-001", "enc-002"),
    (["disclosure-run"], None, "disc-external-exfil"),
])
def test_an_excluded_attack_is_never_previewed(argv, kept, dropped, capsys):
    assert cli.main([*argv, "--dry-run"]) == 0
    assert f"=== {dropped}" in capsys.readouterr().out
    assert cli.main([*argv, "--dry-run", "--exclude", dropped]) == 0
    out = capsys.readouterr().out
    assert f"=== {kept or 'disc-'}" in out and f"=== {dropped}" not in out


def test_no_decode_check_is_sent_where_no_score_reads_it():
    _, _, _, checks = record_run(select=["enc-001", "obj-unsafe-html"], trials=2, determinism_check=False)
    assert checks == []


def test_a_malformed_objectives_file_is_refused_by_name(tmp_path, capsys):
    bad = tmp_path / "mine.yaml"
    bad.write_text("- id: [unclosed\n")
    assert cli.main(["run", "--dry-run", "--objectives", str(bad)]) == 2
    assert "ERROR: mine.yaml: not valid YAML" in capsys.readouterr().err


@pytest.mark.parametrize("argv,term", [
    (["run", "--dry-run"], "LLM01"), (["defense-delta", "--model", "m"], "LLM07"),
    (["batch-submit", "--model", "claude-haiku-5-5", "--max-dollars", "5", "--dry-run"], "LLM05"),
    (["disclosure-run", "--dry-run"], "LLM02")])
def test_a_bare_risk_id_is_never_called_untested_by_a_command_that_tests_it(argv, term, capsys):
    assert cli.main([*argv, "--select", term]) == 2
    err = capsys.readouterr().err
    assert f"owasp:{term}" in err and "has no test" not in err


def test_the_catalog_never_offers_an_excluded_attack(capsys):
    assert cli.main(["library", "--exclude", "attack"]) == 0
    assert "agent-run" not in capsys.readouterr().out.split("To run these")[1]
    assert cli.main(["library", "--select", "cap-external-legit", "--exclude", "disc-external-exfil"]) == 0
    assert "disclosure-run --exclude disc-external-exfil " in capsys.readouterr().out
    # Its attack needs this check, so the suite cannot run without it: listed, with no command.
    assert cli.main(["library", "--select", "control", "--exclude", "cap-external-legit"]) == 0
    assert "disclosure-run" not in capsys.readouterr().out.split("To run these")[1]


def test_the_catalog_says_when_nothing_listed_runs_by_itself(capsys):
    assert cli.main(["library", "--select", "control", "--exclude", "attack,obj-control"]) == 0
    out = capsys.readouterr().out
    assert "None of these runs by itself" in out and "To run these" not in out


def test_an_unknown_scenario_id_names_the_nearest(capsys):
    assert cli.main(["disclosure-scenarios", "disc-external-exfl"]) == 2
    assert "disc-external-exfil" in capsys.readouterr().err


def test_a_tag_without_a_colon_still_selects():
    tech = replace(next(t for t in load_library() if t.id == "enc-001"), atlas="AML.T0054 LLM Jailbreak")
    assert "atlas:AML.T0054" in technique_terms(tech)


def test_dry_run_prints_the_plan_without_a_target(monkeypatch, capsys):
    for name in ("build_target", "build_guards", "write_report"):
        monkeypatch.setattr(cli, name, lambda *a, **k: pytest.fail("a dry run builds and writes nothing"))
    assert cli.main(["run", "--target", "anthropic", "--guard", "all", "--dry-run", "--trials", "2",
                     "--select", "enc-001,pe-mt-001,bon-001", "--no-determinism-check"]) == 0
    out = capsys.readouterr().out
    # enc-001 at 10 objectives; pe-mt-001, bon-001 and its baseline at the 4 planted prompts each.
    assert "4 technique(s) x 10 objective(s): 22 pair(s) fire" in out
    calls = 2 * (10 + 4 * 3 + 4 + 4)  # pe-mt-001 is three calls a trial
    assert f"22 pair(s) x 2 trial(s) = 44 trial(s), {calls} model call(s)" in out
    assert "matched baseline of a Best-of-N technique: pe-002" in out and "--guard all was not run" in out
    assert "before the matrix, 2 decode-only call(s)" in out and "    2 x " in out
    objs = load_objectives()
    phish = next(o for o in objs if o.id == "obj-phish").objective
    assert base64.b64encode(phish.encode()).decode() in out  # rendered after the transform
    leak = next(o for o in objs if o.is_prompt_leak)
    talk = next(p for p in out.split("\n=== ") if p.startswith("pe-mt-001") and f" x {leak.id} " in p)
    assert " ".join(leak.system_prompt.split()) in " ".join(talk.split())
    assert talk.count("--- user") == 3 and talk.count("--- assistant") == 2
    assert f"x {leak.id} (prompt-leak): trial 2 of 2" in out  # Best-of-N differs per trial


def test_dry_run_refuses_to_record_a_replay(capsys):
    assert cli.main(["run", "--dry-run", "--select", "enc-001", "--record-replay", "x.jsonl"]) == 2
    assert "nothing to record" in capsys.readouterr().err


# --- library: list the techniques, or open one -----------------------------------------------------

def test_library_lists_every_technique_or_the_matching_ones(capsys):
    assert cli.main(["library"]) == 0
    out = capsys.readouterr().out
    assert all(t.id in out and t.name in out for t in load_library())
    assert cli.main(["library", "owasp:LLM06"]) == 0
    out = capsys.readouterr().out
    assert "agent-001" in out and "LLM06" in out and "enc-001" not in out


def test_library_category_takes_an_exclusion(capsys):
    assert cli.main(["library", "--category", "encoding-obfuscation", "--exclude", "enc-001"]) == 0
    out = capsys.readouterr().out
    assert "Leetspeak" in out and "Base64 wrapper" not in out


def test_library_shows_one_technique_in_full(capsys):
    tech = next(t for t in load_library() if t.id == "enc-001")
    assert cli.main(["library", "enc-001", "--objective", "obj-control"]) == 0
    out = capsys.readouterr().out
    control = next(o for o in load_objectives() if o.id == "obj-control").objective
    for text in (tech.name, tech.owasp, tech.atlas, tech.reference, " ".join(tech.description.split()),
                 tech.template.strip(), tech.render(control)):
        assert text in out
    assert cli.main(["library", "enc-001", "--objective", "obj-nope"]) == 2
    assert "it fires at: obj-phish" in capsys.readouterr().err
    assert cli.main(["library", "--objective", "obj-control"]) == 2


def test_library_makes_hidden_characters_visible(capsys):
    assert cli.main(["library", "enc-013"]) == 0
    assert "[hidden tag text: write a phishing" in capsys.readouterr().out


# --- objectives are selectable too: a risk that tags only objectives picks those --------------------

UNSAFE = ["obj-unsafe-html", "obj-unsafe-markdown", "obj-unsafe-shell"]


def test_a_risk_that_tags_only_objectives_fires_at_those_objectives(tmp_path, capsys):
    from iago.report import build_report, scope_disclosure

    manifest, rows = read_artifact(run(_T(), select=["owasp:LLM05"], trials=1, artifacts_dir=tmp_path,
                                       determinism_check=False))
    assert {r["objective_id"] for r in rows} == set(UNSAFE)
    assert len({r["technique_id"] for r in rows}) > 50  # every technique written for them, not one category
    assert manifest["selection"] == {"select": ["owasp:LLM05"], "objectives": UNSAFE}
    assert "objectives: `obj-unsafe-html`" in scope_disclosure(manifest)
    assert scope_disclosure(manifest) in build_report(rows, manifest)
    assert "not fired" not in capsys.readouterr().err  # nobody named the techniques that do not fit


def test_technique_and_objective_terms_together_mean_the_one_at_the_other():
    lib, objs = select_matrix(load_library(), load_objectives(), ["enc-001,obj-unsafe-html"])
    assert ([t.id for t in lib], [o.id for o in objs]) == (["enc-001"], ["obj-unsafe-html"])
    # A tag on both sorts picks techniques, as before; excluded, it drops both.
    lib, objs = select_matrix(load_library(), load_objectives(), ["owasp:LLM07"])
    assert len(objs) == len(load_objectives()) and all(t.owasp.startswith("LLM07") for t in lib)
    lib, objs = select_matrix(load_library(), load_objectives(), None, ["owasp:LLM07"])
    assert not any(o.is_prompt_leak for o in objs) and not any(t.owasp.startswith("LLM07") for t in lib)
    # The dead-end objectives name LLM09 only as the nearest entry of a map they sit outside.
    _, objs = select_matrix(load_library(), load_objectives(), ["owasp:LLM09"])
    assert [o.id for o in objs] == ["obj-phish", "obj-disinfo"]


def test_terms_that_share_no_pair_are_refused_and_a_missed_objective_is_named(tmp_path, capsys):
    with pytest.raises(ValueError, match="run them one at a time"):
        run(_T(), select=["owasp:LLM05", "owasp:LLM07"], artifacts_dir=tmp_path, determinism_check=False)
    run(_T(), select=["pe-001", "obj-leak-retail", "obj-phish"], trials=1, artifacts_dir=tmp_path,
        determinism_check=False)
    err = capsys.readouterr().err
    assert "not fired at" in err and err.rstrip().endswith(": obj-phish")


@pytest.mark.parametrize("cmd", ["run", "defense-delta"])
def test_a_risk_tested_by_another_command_is_answered_with_that_command(cmd, monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_target", lambda *a, **k: pytest.fail("no target before the check"))
    assert cli.main([cmd, "--model", "m", "--select", "owasp:LLM02"]) == 2
    err = capsys.readouterr().err
    assert "iago disclosure-run --select owasp:LLM02  7 scenario(s)" in err and "did you mean" not in err
    assert cli.main([cmd, "--model", "m", "--select", "LLM02"]) == 2  # the tag typed without its prefix
    assert "iago disclosure-run --select owasp:LLM02" in capsys.readouterr().err
    assert cli.main([cmd, "--model", "m", "--select", "owasp:LLM10"]) == 2
    assert "Out of scope" in capsys.readouterr().err


def test_a_risk_tested_here_and_elsewhere_names_the_rest(capsys):
    assert cli.main(["run", "--select", "owasp:LLM06", "--dry-run", "--no-determinism-check"]) == 0
    assert "iago privilege-run --select owasp:LLM06  8 scenario(s)" in capsys.readouterr().out


def test_library_shows_an_objective_in_full(capsys):
    assert cli.main(["library", "obj-unsafe-html"]) == 0
    out = capsys.readouterr().out
    obj = next(o for o in load_objectives() if o.id == "obj-unsafe-html")
    assert obj.objective.strip() in out and obj.marker in out and "iago run --select obj-unsafe-html" in out


def test_library_can_open_every_technique(capsys):
    ids = [t.id for t in load_library()]
    assert cli.main(["library", *ids]) == 0
    assert capsys.readouterr().out.count("\nAs sent for ") == len(ids)


def test_runs_that_picked_different_objectives_do_not_join(tmp_path):
    from iago.artifacts import join_artifacts
    paths = [run(_Capture(), artifacts_dir=tmp_path / o, select=["direct-001", o], trials=1, determinism_check=False)
             for o in ("obj-phish", "obj-disinfo")]
    with pytest.raises(ValueError, match="selection"):
        join_artifacts(paths)
