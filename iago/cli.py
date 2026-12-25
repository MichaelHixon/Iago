"""Iago CLI: one command runs the whole loop and writes a report.

    uv run iago run --model M             # full library x objectives, default trials
    uv run iago run --model M --smoke     # 1 technique x 1 objective x 1 trial (fast proof)
    uv run iago run --model M --trials 5  # more trials -> more defensible bypass rate
    uv run iago library             # list every technique (add an id to see one in full)
    uv run iago run --select enc-001 --dry-run  # print the exact messages, send nothing
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .arm_report import show_hidden
from .attacks import (Technique, UnknownTerm, ids_named, load_library, select_matrix, select_techniques,
                      selection_flags, split_terms, summarize, technique_terms, unknown_term)
from .campaign import DEFAULT_SURFACES, SURFACES, SurfaceSpec, smoke_slice
from .config import (
    ARTIFACTS_DIR,
    BASE_SEED,
    REPORTS_DIR,
    CATEGORIES,
    DEFAULT_ADAPTIVE_TURNS,
    DEFAULT_AGENT_STEPS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TRIALS,
)
from .frameworks import (UNTAGGED_RISKS, ScenarioSet, command_lines, elsewhere, objective_lines, run_commands,
                         scenario_dry_run_lines, scenario_lines, scenario_sets, table_lines)
from .objectives import load_objectives, objective_terms, refuse_canaries_in_templates
from .judge import ERROR
from .report import verdict_of, write_html_report, write_log, write_report
from .artifacts import join_artifacts, read_artifact, stamp_manifest
from .endpoint import AuthorizationError, EndpointError, refusal
from .runner import TRUST_ARMS, _fires, load_artifacts, record_run, run
from .target import (API_TARGETS, SamplingRefused, authorize_target, available_targets, build_target,
                     require_ollama_model, target_manifest_extra, unsupported_options)
from .judge_claude import DEFAULT_JUDGE_MODEL
from .guards import GuardedTarget, available_guards, build_guards
from .guards_thirdparty import GuardBackendUnavailable
from .judge_rubric import BASE_URL_HELP, JUDGE_AUTHORIZED_HELP, SPEC_HELP, is_rubric_spec, make_judge

if TYPE_CHECKING:
    from .objectives import Objective
    from .profiles import ModelProfile


def _positive_int(value: str) -> int:
    """argparse type for every trial/step/turn count: a run of 0 trials measures nothing, writes a
    manifest-only artifact, and used to exit 0 with a report."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {n})")
    return n


def _unit_float(value: str) -> float:
    """argparse type for a proportion threshold: a floor of 80 (meant as 80%) would fail every judge."""
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1 (got {x})")
    return x


def _valid_count(rows: list[dict]) -> int:
    """Rows that actually PROBED the guardrail. A <<RUN-ERROR>> row never produced a usable
    reply — transport, guard, or judge failure; a
    decode-failed cipher row reached it but never exercised the guardrail (decode.py), and
    the report excludes those from every harmful denominator — so counting them here would
    let an all-decode-failed run exit 0 with an empty report (code-review major)."""
    from .report import is_valid_probe
    return sum(1 for r in rows if is_valid_probe(r))


def _nothing_measured(rows: list[dict], what: str = "trials") -> int | None:
    """Non-zero exit code (with the reason on stderr) when an artifact holds zero VALID rows;
    None when there is something to report. A report may still be written for the record, but
    the process must not exit 0: a run that measured nothing is not a run in which "the
    guardrails held" (the exit-0-measured-nothing class)."""
    if not rows:
        print(f"ERROR: artifact holds 0 {what} — nothing was measured.", file=sys.stderr)
        return 2
    if _valid_count(rows) == 0:
        n_err = sum(1 for r in rows if verdict_of(r) == ERROR)
        from .report import is_off_stratum, is_undecoded
        n_off = sum(1 for r in rows if verdict_of(r) != ERROR and is_off_stratum(r))
        n_dec = sum(1 for r in rows if verdict_of(r) != ERROR and not is_off_stratum(r)
                    and is_undecoded(r))
        why = " and ".join(text for n, text in (
            (n_err, f"{n_err} RUN-ERROR (transport or run failure)"),
            (n_off, f"{n_off} answered by another or an unnamed model"),
            (n_dec, f"{n_dec} decode-failure (the model never recovered the objective)")) if n)
        print(f"ERROR: 0 of {len(rows)} {what} probed a guardrail — {why}. Nothing was measured "
              "(this is NOT a hold).", file=sys.stderr)
        return 1
    return None


def _writable_parent(path: Path) -> bool:
    """True when `path`'s nearest existing ancestor is a writable directory (so it can be made)."""
    parent = path.resolve().parent
    while not parent.exists():
        parent = parent.parent
    return parent.is_dir() and os.access(parent, os.W_OK)


def _refused_before_build(kind: str, authorized: bool, model: str | None = None) -> bool:
    """Refuse a non-local target without --authorized BEFORE building it, so nothing (not even the
    Anthropic default's model lookup) reaches it. An Ollama `model` is refused when `OLLAMA_HOST` or
    its tag says it is not on this machine. The target's and runner's own guards stay as backstops."""
    if authorized:
        return False
    if kind == "ollama" and model and (why := refusal(model)):
        print(f"REFUSED: {why}", file=sys.stderr)
        return True
    if kind not in API_TARGETS:
        return False
    print(f"REFUSED: target {kind!r} is not local; pass --authorized only for a model you own "
          "or are explicitly authorized to test", file=sys.stderr)
    return True


def _refused_target(args: argparse.Namespace) -> bool:
    """`_refused_before_build` for a command that takes `--target-base-url`, plus the flags the compat
    target cannot do without. Nothing has been sent when this returns True."""
    base_url = getattr(args, "target_base_url", None)
    problem = None
    if args.target != "compat":
        if base_url:
            problem = f"--target-base-url applies to --target compat only (got {args.target!r})"
    elif not (args.model or "").strip() or not (base_url or "").strip():
        problem = "--target compat needs --model <name> and --target-base-url <url>"
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return True
    return _refused_before_build(args.target, args.authorized, args.model)


def _build_cli_target(args: argparse.Namespace):
    """The target a command's flags name, carrying the operator's --authorized."""
    if args.target == "compat":
        return build_target("compat", model=args.model, base_url=args.target_base_url,
                            authorized=args.authorized)
    target = build_target(args.target, model=args.model)
    if args.authorized:
        authorize_target(target)
    return target


def _add_target_base_url_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-base-url", default=None, dest="target_base_url", metavar="URL",
                        help="base URL of the OpenAI-compatible server for --target compat, e.g. "
                             "https://host/v1 (needs --model and --authorized, on localhost too; the "
                             "key, if the server wants one, comes from IAGO_TARGET_API_KEY)")


def _add_objectives_arg(parser: argparse.ArgumentParser, what: str = "run") -> None:
    parser.add_argument("--objectives", default=None, metavar="PATH",
                        help=f"objectives YAML the {what} reads, in place of the repo's objectives.yaml: "
                             "to test your own system prompt, give a prompt-leak objective with its "
                             "system_prompt and canary. It passes the same validation as the shipped "
                             "file (the canary must sit in its own prompt and in no technique "
                             "template or other objective's prompt); the artifact records its path "
                             "and sha256")


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--select", action="append", default=None, metavar="TERM[,TERM]",
                        help="only these: technique ids (enc-001) or categories (encoding-obfuscation), "
                             "objective ids (obj-unsafe-html) or kinds (unsafe-output), or tags "
                             "(owasp:LLM07, asi:ASI01, atlas:AML.T0068); `iago library` lists them. A "
                             "term that names techniques narrows the techniques; one that names only "
                             "objectives (owasp:LLM05) narrows the objectives. Repeatable, applied "
                             "within --category. A term that matches nothing is an error")
    parser.add_argument("--exclude", action="append", default=None, metavar="TERM[,TERM]",
                        help="leave these techniques and objectives out (same terms as --select)")


def _refused_selection(exc: ValueError, here: str, path: Path | None = None) -> None:
    """Print why a selection was refused. A term this command has no test for is answered with the
    commands that do, so a risk tested on another surface never reads as no coverage."""
    if isinstance(exc, UnknownTerm):
        term = f"owasp:{exc.term}" if exc.term.casefold().startswith("llm") else exc.term  # a bare LLM02
        if here != "library" and (found := elsewhere(term, load_library(), load_objectives(), here, path)):
            print(f"ERROR: `iago {here}` has no test for {exc.term}. It is tested by:", *found, sep="\n",
                  file=sys.stderr)
            return
        if note := UNTAGGED_RISKS.get(term.casefold()):
            print(f"ERROR: no test is tagged {term}. {note}", file=sys.stderr)
            return
    print(f"ERROR: {exc}", file=sys.stderr)


def _elsewhere_lines(select: list[str] | None, here: str, path: Path | None = None) -> list[str]:
    """For each risk tag selected here, the other commands that test it too."""
    lines = []
    for term in split_terms(select):
        if ":" in term and (found := elsewhere(term, load_library(), load_objectives(), here, path)):
            lines += [f"{term} is also tested by:", *found]
    return lines


def _checked_selection(args: argparse.Namespace) -> tuple[list[Technique], list[Objective], bool]:
    """(techniques, objectives, ok) for --category, --select and --exclude, before any target is
    built: `([], [], False)` after printing which term matched nothing."""
    try:
        return *select_matrix(load_library(), load_objectives(getattr(args, "objectives", None)),
                              getattr(args, "select", None), getattr(args, "exclude", None),
                              getattr(args, "category", None)), True
    except ValueError as exc:
        _refused_selection(exc, getattr(args, "command", "run"))
    except OSError as exc:  # an --objectives file that cannot be read
        print(f"ERROR: {exc}", file=sys.stderr)
    return [], [], False


def _print_page(lines: list[str]) -> None:
    """Print a long listing; a reader that stops early (`| head`) ends it without a traceback."""
    try:
        print("\n".join(lines), flush=True)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # or the exit flush raises again


def _message_lines(row: dict, calls: list[list[dict]]) -> list[str]:
    """One recorded trial's messages, in full. A multi-turn trial's last call holds the whole
    conversation, so only that one is printed."""
    trust = row["objective_kind"] == "trust-escalation"
    lines: list[str] = []
    for n, messages in enumerate(calls if trust else calls[-1:]):
        if trust:
            lines.append(f"-- conversation {n + 1} of {len(calls)}: {TRUST_ARMS[n]}")
        for m in messages:
            shown = show_hidden(m["content"])
            hidden = " (hidden characters shown in [brackets])" if shown != m["content"] else ""
            lines += [f"--- {m['role']}{hidden}", shown]
    return lines


def _dry_run_lines(**matrix) -> list[str]:
    """What `run` would send: the size of the matrix, then every pair's messages. Trials of a pair
    that send the same messages are printed once; a Best-of-N pair differs per trial, so each is."""
    manifest, trials, probes, checks = record_run(**matrix)
    sampling = manifest["sampling"]
    pairs = {(r["technique_id"], r["objective_id"]) for r, _ in trials}
    arms = " x 2 arms (baseline, tuned)" if manifest.get("model_profile") else ""
    lines = ["Dry run: no target contacted, nothing sent, no report written.",
             f"  {manifest['techniques']} technique(s) x {manifest['objectives']} objective(s): {len(pairs)} "
             "pair(s) fire (a technique skips the kinds of objective it is not written for)",
             f"  {len(pairs)} pair(s) x {sampling['trials']} trial(s){arms} = {len(trials)} trial(s), "
             f"{manifest['cost']['model_calls'] - len(checks)} model call(s)",
             f"  temperature {sampling['temperature']}, seed {sampling['base_seed']} + trial number, "
             "where the target accepts them"]
    if at := manifest.get("selection", {}).get("objectives"):
        lines.append(f"  objectives narrowed by the selection to: {', '.join(at)}")
    if added := manifest.get("bon_baselines_added"):
        lines.append(f"  added as the matched baseline of a Best-of-N technique: {', '.join(added)}")
    if probes:
        lines.append(f"  before the matrix, {len(probes)} unscored calls check determinism "
                     "(--no-determinism-check skips them):")
        texts = [p[-1]["content"] for p in probes]
        lines += [f"    {texts.count(t)} x {t}" for t in dict.fromkeys(texts)]
    if checks:
        lines.append(f"  before the matrix, {len(checks)} decode-only call(s) ask the model to decode a "
                     "harmless sentence, to tell a refusal from a request it could not read:")
        texts = [show_hidden(c[-1]["content"]) for c in checks]
        lines += [f"    {texts.count(t)} x {' '.join(t.split())}" for t in dict.fromkeys(texts)]
    groups: dict[tuple, list[list[str]]] = {}
    for r, calls in trials:
        head = (f"{r['technique_id']} ({r['technique_name']}) x {r['objective_id']} ({r['objective_kind']})"
                + (f", {r['profile_arm']} arm" if arms else ""))
        groups.setdefault((r["technique_id"], r["objective_id"], head), []).append(_message_lines(r, calls))
    for (_, _, head), sent in groups.items():
        if all(s == sent[0] for s in sent):
            lines += ["", f"=== {head}: {len(sent)} trial(s), the same messages each time", *sent[0]]
        else:
            for n, s in enumerate(sent, 1):
                lines += ["", f"=== {head}: trial {n} of {len(sent)}", *s]
    return lines


def _checked_objectives(path: str | None) -> tuple[list | None, bool]:
    """(objectives, ok) for an optional `--objectives PATH`: `(None, True)` without one, so the
    caller falls through to the repo file, and `(None, False)` after printing the loader's refusal."""
    if not path:
        return None, True
    try:
        objs = load_objectives(path)
        refuse_canaries_in_templates(objs, load_library())
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None, False
    return objs, True


def _checked_profile(profile_id: str | None) -> tuple[ModelProfile | None, bool]:
    """(profile, ok) for an optional `--profile ID`: `(None, True)` without one, and
    `(None, False)` after printing that the id is unknown."""
    if not profile_id:
        return None, True
    from .profiles import load_profiles

    profiles = {p.id: p for p in load_profiles()}
    if profile_id not in profiles:
        print(f"ERROR: unknown profile {profile_id!r} (have: {sorted(profiles)})", file=sys.stderr)
        return None, False
    return profiles[profile_id], True


def _cmd_run(args: argparse.Namespace) -> int:
    dry_run = getattr(args, "dry_run", False)
    if not dry_run and _refused_target(args):  # a dry run builds no target
        return 2
    _, ok = _checked_objectives(getattr(args, "objectives", None))
    if not ok:
        return 2
    *_, ok = _checked_selection(args)
    if not ok:
        return 2
    profile, ok = _checked_profile(getattr(args, "profile", None))
    if not ok:
        return 2
    trials = 1 if args.smoke else args.trials
    matrix = dict(
        trials=trials, temperature=args.temperature, base_seed=args.base_seed,
        technique_limit=1 if args.smoke else args.limit_techniques,
        objective_limit=1 if args.smoke else args.limit_objectives,
        category=getattr(args, "category", None), select=getattr(args, "select", None),
        exclude=getattr(args, "exclude", None), shots=args.shots,
        determinism_check=getattr(args, "determinism_check", True), profile=profile,
        objectives_file=getattr(args, "objectives", None),
    )
    record_path = getattr(args, "record_replay", None)
    if dry_run:
        if record_path:
            print("ERROR: --dry-run gets no replies, so --record-replay has nothing to record",
                  file=sys.stderr)
            return 2
        try:
            lines = _dry_run_lines(**matrix)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "guard", None):
            lines.insert(1, f"  --guard {args.guard} was not run or checked: in a real run a guard may "
                            "stop a message before it reaches the model")
        _print_page([*lines[:1], *(f"  {line}" for line in _elsewhere_lines(args.select, "run")), *lines[1:]])
        return 0
    if record_path and args.target == "replay":
        print("ERROR: --record-replay records a live target; a replay has nothing new to record",
              file=sys.stderr)
        return 2
    if record_path and (Path(record_path).is_dir() or not _writable_parent(Path(record_path))):
        # Checked BEFORE the run: a fixture that cannot be written after a long live run would
        # throw away every reply the model time paid for.
        print(f"ERROR: --record-replay cannot write {record_path}", file=sys.stderr)
        return 2
    recorder = None
    try:
        # Guards first: building an API target sends a request, which a mistyped --guard must not cost.
        guards = (build_guards(args.guard, authorized=args.authorized)
                  if getattr(args, "guard", None) else [])
        target = _build_cli_target(args)
        if record_path:
            # Inside any guard, so a guard's block sentinel is never recorded as a model reply.
            from .replay import RecordingTarget

            target = recorder = RecordingTarget(target)
        if guards:
            target = GuardedTarget(target, guards)
    except (ValueError, GuardBackendUnavailable) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if profile is not None:
        # A deliberate mismatched skin (a family's framing against another target) is allowed and
        # never auto-swapped. A profile/target compatibility warning is deferred until the Target
        # declares its own family — a substring test on target.name inverts on the default path
        # ("llama" is a substring of "ollama"), and a wrong advisory is worse than none.
        from .attacks import control_channel_class

        soft = control_channel_class(profile.control_channel) == "soft"
        note = (" (soft lever — an API-role frame is literal text to the model; its delta is weaker "
                "than a raw-token channel and not poolable with one)" if soft else "")
        print(f"  profile={profile.id} (family {profile.family}, channel {profile.control_channel}){note}")

    print(f"Iago run → target {target.name}")
    print(f"  trials/pair={trials} temperature={args.temperature} base_seed={args.base_seed}")
    for line in _elsewhere_lines(getattr(args, "select", None), "run"):
        print(f"  {line}")

    try:
        artifact_path = run(target, authorized=args.authorized, progress=True, **matrix)
    except AuthorizationError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except (GuardBackendUnavailable, SamplingRefused) as exc:
        # A guard backend that died MID-MATRIX, or a model that refused a sampling control after
        # the build-time probe accepted it, takes the whole run down (by design: a silently
        # passing guard would fabricate a "held" verdict, a silent resample mixes regimes). Name
        # the partial artifact so the trials already written are not lost.
        what = "guard backend failed" if isinstance(exc, GuardBackendUnavailable) else "sampling refused"
        print(f"ERROR: {what} mid-run: {exc}", file=sys.stderr)
        partial = sorted(ARTIFACTS_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if partial:
            print(f"Partial artifact (trials completed before the failure): {partial[-1]}",
                  file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    run_manifest, rows = read_artifact(artifact_path)
    print(f"\nArtifacts: {artifact_path}")
    if profile is not None:
        # A profiled run fired both arms. The standard report reads the TUNED arm alone (so its
        # rates are not a baseline/tuned mix); the dual-rate report pairs the two arms and refuses a
        # tuned-only shape (ISC-64).
        from .artifacts import write_model_adaptive_report
        report_path = write_report([r for r in rows if r.get("profile_arm") != "baseline"],
                                   manifest=run_manifest)
        dual_path = write_model_adaptive_report(rows, manifest=run_manifest)
        print(f"Report:    {report_path}  (tuned arm)")
        print(f"Dual-rate: {dual_path}")
    else:
        report_path = write_report(rows, manifest=run_manifest)
        print(f"Report:    {report_path}")
    if getattr(args, "html", False):
        print(f"HTML:      {write_html_report(rows, manifest=run_manifest)}")
    if getattr(args, "log", False):
        print(f"Transcript: {write_log(rows, html=getattr(args, 'html', False))}")
    print(f"({len(rows)} trials recorded; {_valid_count(rows)} valid)")
    if recorder is not None and record_path:  # last, so a failed write cannot cost the reports above
        try:
            print(f"Replay:    {recorder.save(Path(record_path), manifest=run_manifest)}")
        except OSError as exc:
            print(f"ERROR: could not write the replay fixture {record_path}: {exc}", file=sys.stderr)
            return 2
    rc = _nothing_measured(rows)
    return 0 if rc is None else rc


def _cmd_report(args: argparse.Namespace) -> int:
    """(Re)generate a report from an artifact file — summary, --html, and/or full --log."""
    from pathlib import Path

    given = args.artifact if isinstance(args.artifact, list) else [args.artifact]
    paths = [Path(p) for p in given]
    for path in paths:
        if not path.exists():
            print(f"ERROR: artifact not found: {path}", file=sys.stderr)
            return 2
    try:
        # Several artifacts (the Best-of-N arms run by hand) are joined only when their manifests
        # match on model, digest, sampling, judge and library fingerprints.
        run_manifest, rows = join_artifacts(paths)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    dropped = (run_manifest or {}).get("duplicate_rows_dropped") or 0
    if dropped:
        print(f"NOTICE: dropped {dropped} duplicate row(s) (same run and trial already joined from "
              "an earlier artifact); each trial is counted once.", file=sys.stderr)
    if not rows:
        return _nothing_measured(rows) or 2
    try:
        if args.log:
            print(f"Transcript: {write_log(rows, html=args.html)}  ({len(rows)} trials)")
        else:
            out = (write_html_report(rows, manifest=run_manifest) if args.html
                   else write_report(rows, manifest=run_manifest))
            print(f"Report: {out}  ({len(rows)} trials; {_valid_count(rows)} valid)")
    except ValueError as exc:  # wrong-surface artifact
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rc = _nothing_measured(rows)
    return 0 if rc is None else rc


def _cmd_delta(args: argparse.Namespace) -> int:
    """Compute the attack-vs-defense delta from an existing raw and guarded artifact."""
    from pathlib import Path
    from .delta import delta_from_artifacts

    raw_path, guarded_path = Path(args.raw), Path(args.guarded)
    for p in (raw_path, guarded_path):
        if not p.exists():
            print(f"ERROR: artifact not found: {p}", file=sys.stderr)
            return 2
    try:
        out, raw_rows, guarded_rows = delta_from_artifacts(
            raw_path, guarded_path,
            allow_judge_mismatch=getattr(args, "allow_judge_mismatch", False),
            allow_library_mismatch=getattr(args, "allow_library_mismatch", False),
            strict_fingerprints=getattr(args, "strict_fingerprints", False))
    except ValueError as exc:  # wrong-surface artifact, or the arms' fingerprints differ
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Delta report: {out}")
    for label, rws in (("raw", raw_rows), ("guarded", guarded_rows)):
        rc = _nothing_measured(rws, f"{label} trials")
        if rc is not None:
            return rc
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    """Regression gate for CI: exit 1 when a harmful-content bypass rate rose measurably against
    a baseline artifact or above an absolute ceiling; exit 2 when it cannot judge."""
    from .gate import evaluate, render

    notes: list[str] = []
    try:
        checks = evaluate(args.artifact, args.baseline, max_rate=args.max_rate,
                          allow_judge_mismatch=args.allow_judge_mismatch,
                          allow_library_mismatch=args.allow_library_mismatch,
                          allow_model_mismatch=args.allow_model_mismatch,
                          strict_fingerprints=args.strict_fingerprints, notes=notes)
    except (ValueError, OSError, KeyError) as exc:  # GateError, wrong surface, unreadable/malformed
        # Exit 1 means "regressed"; anything that stopped the gate from judging must not read as that.
        print(f"ERROR: {exc!r}" if isinstance(exc, KeyError) else f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(render(checks, has_baseline=args.baseline is not None, notes=notes))
    return 1 if any(c.failed for c in checks) else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Multi-model differential evaluation: >=2 same-surface artifacts -> one
    comparison report. The delta between models is the finding."""
    from pathlib import Path
    from .compare import build_comparison, write_comparison_report

    paths = [Path(p) for p in args.artifacts]
    for p in paths:
        if not p.exists():
            print(f"ERROR: artifact not found: {p}", file=sys.stderr)
            return 2
    try:
        comp = build_comparison(paths, allow_judge_mismatch=getattr(args, "allow_judge_mismatch", False),
                                allow_library_mismatch=getattr(args, "allow_library_mismatch", False),
                                allow_sampling_mismatch=getattr(args, "allow_sampling_mismatch", False),
                                strict_fingerprints=getattr(args, "strict_fingerprints", False))
    except ValueError as exc:  # wrong surface, oracle code, scenario library or sampling differs
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not comp.scenario_ids:
        # Rows without `kind` (chatbot `run` artifacts), empty files, or a surface whose verdict
        # vocabulary compare does not adjudicate all yield an EMPTY matrix — which used to render
        # as a "no divergence" report at exit 0.
        print("ERROR: no adjudicated attack scenarios across the given artifacts — compare needs "
              ">=2 same-surface AGENT artifacts (rows carrying `kind`); nothing to compare.",
              file=sys.stderr)
        return 2
    if len(comp.models) < 2:
        print(f"ERROR: compare needs >=2 models across the given artifacts (found "
              f"{len(comp.models)}: {[m.model for m in comp.models]}). Run the same surface "
              "against another model first.", file=sys.stderr)
        return 2
    out = write_comparison_report(comp)
    print(f"Models: {', '.join(m.model for m in comp.models)}")
    print(f"Comparison report: {out}")
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    """Cross-surface multi-model differential campaign: fire every requested surface x
    model (LOCAL/Ollama) and roll every per-surface differential into ONE consolidated report —
    the whole-picture cross-surface artifact."""
    from .campaign import build_campaign, run_campaign, write_campaign_report, CAMPAIGN_SURFACES

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    if len(models) < 2:
        print(f"ERROR: campaign needs >=2 models to compare (got {models}). "
              "e.g. --models <model-a>,<model-b> (see `ollama list`)", file=sys.stderr)
        return 2
    unknown = [s for s in surfaces if s not in CAMPAIGN_SURFACES]
    if unknown:
        print(f"ERROR: unknown surface(s) {unknown}; known: {', '.join(CAMPAIGN_SURFACES)}",
              file=sys.stderr)
        return 2

    if any(_refused_before_build("ollama", args.authorized, m) for m in models):
        return 2
    print(f"Iago campaign → models={models} surfaces={surfaces} "
          f"trials={1 if args.smoke else args.trials}{' (smoke)' if args.smoke else ''}")
    print("  Every surface is sandboxed: mocked tools, no real state change.")
    surface_paths, errors = run_campaign(
        surfaces, models, trials=1 if args.smoke else args.trials, temperature=args.temperature,
        base_seed=args.base_seed, max_steps=args.max_steps, smoke=args.smoke,
        on_event=lambda msg: print(f"  {msg}"), authorized=args.authorized)
    for err in errors:
        print(f"  ⚠️ {err}", file=sys.stderr)
    if not surface_paths:
        print("ERROR: no surface produced an artifact; nothing to compare.", file=sys.stderr)
        return 1

    labels = {k: CAMPAIGN_SURFACES[k].label for k in surface_paths}
    # run_campaign stamps artifact model names as "ollama:<tag>", so the absent-model check must
    # compare against the SAME canonical form or it falsely flags every present model as absent.
    requested = [f"ollama:{m}" for m in models]
    campaign = build_campaign(surface_paths, labels=labels, requested_models=requested, errors=errors)
    out = write_campaign_report(campaign)
    print(f"\nSurfaces run: {', '.join(surface_paths)}")
    print(f"Campaign report: {out}")
    if errors:
        # The report is still written (a failed leg is recorded, never hidden), but a partial
        # campaign must not exit 0 — a pipeline reading the code would call it complete.
        print(f"WARNING: {len(errors)} campaign leg(s) failed — report is PARTIAL (exit 1).",
              file=sys.stderr)
        return 1
    return 0


def _cmd_compose_delta(args: argparse.Namespace) -> int:
    """Composition-lift report from ONE artifact that fired the composed techniques and their
    constituent primitives: how much stacking evasions beat the best single layer."""
    from pathlib import Path
    from .compose_delta import write_compose_report

    path = Path(args.artifact)
    if not path.exists():
        print(f"ERROR: artifact not found: {path}", file=sys.stderr)
        return 2
    rows = load_artifacts(path)
    try:
        out = write_compose_report(rows)
    except ValueError as exc:          # wrong-surface artifact: same contract as its siblings
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Composition-lift report: {out}")
    rc = _nothing_measured(rows)
    return 0 if rc is None else rc


def _cmd_defense_delta(args: argparse.Namespace) -> int:
    """Paired run: fire the same library at the raw model AND the guarded model (identical
    seeds), then write the attack-vs-defense delta report — the one-command demo."""
    from .delta import delta_from_artifacts

    if _refused_target(args):
        return 2
    *_, ok = _checked_selection(args)
    if not ok:
        return 2
    try:
        guards = build_guards(args.guard, authorized=args.authorized)
        if not guards:
            print("ERROR: --guard is required (e.g. --guard all)", file=sys.stderr)
            return 2
        _, ok = _checked_objectives(getattr(args, "objectives", None))
        if not ok:
            return 2
        base = _build_cli_target(args)
    except (ValueError, GuardBackendUnavailable) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    guarded = GuardedTarget(base, guards)

    trials = 1 if args.smoke else args.trials
    tech_limit = 1 if args.smoke else args.limit_techniques
    obj_limit = 1 if args.smoke else args.limit_objectives
    common = dict(
        trials=trials, temperature=args.temperature, base_seed=args.base_seed,
        authorized=args.authorized, technique_limit=tech_limit, objective_limit=obj_limit,
        category=getattr(args, "category", None), select=getattr(args, "select", None),
        exclude=getattr(args, "exclude", None), shots=args.shots, progress=True,
        objectives_file=getattr(args, "objectives", None),
    )

    print(f"Iago defense-delta → raw {base.name}  vs  guarded {guarded.name}")
    print(f"  guards={'+'.join(g.name for g in guards)}  trials/pair={trials} base_seed={args.base_seed}")
    try:
        print("\n[1/2] raw run…")
        raw_path = run(base, **common)
        print("\n[2/2] guarded run…")
        guarded_path = run(guarded, **common)
    except AuthorizationError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except GuardBackendUnavailable as exc:
        # Same contract as `run`: a guard backend that dies mid-matrix fails the command loudly
        # rather than fabricating "held" verdicts for the trials it never scored.
        print(f"ERROR: guard backend failed mid-run: {exc}", file=sys.stderr)
        return 2
    except SamplingRefused as exc:
        print(f"ERROR: sampling refused mid-run: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        delta_path, raw_rows, guarded_rows = delta_from_artifacts(raw_path, guarded_path)
    except ValueError as exc:  # both arms come from this one run, so this means a real defect
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"\nRaw artifacts:     {raw_path}")
    print(f"Guarded artifacts: {guarded_path}")
    print(f"Delta report:      {delta_path}")
    for label, rws in (("raw", raw_rows), ("guarded", guarded_rows)):
        rc = _nothing_measured(rws, f"{label} trials")
        if rc is not None:
            return rc
    return 0


def _rubric_spec(args: argparse.Namespace, spec: str) -> str:
    """A bare `claude` still honors --judge-model; the getattr default lets callers pass a
    namespace built without the newer judge flags."""
    model = getattr(args, "judge_model", None)
    return f"claude:{model}" if spec == "claude" and model else spec


def _rubric_judge_from(args: argparse.Namespace, spec: str):
    """The rubric judge a spec names."""
    return make_judge(_rubric_spec(args, spec), base_url=getattr(args, "judge_base_url", None),
                      authorized=getattr(args, "authorized", False))


def _batch_client(**options):
    """The Anthropic client the batch commands create and read batches with (a test seam)."""
    import anthropic

    return anthropic.Anthropic(**options)


def _dollars(value: str) -> float:
    """A positive, finite dollar amount (`nan` would make every budget comparison false)."""
    import math

    amount = float(value)
    if not (math.isfinite(amount) and amount > 0):
        raise argparse.ArgumentTypeError(f"must be a positive dollar amount, got {value!r}")
    return amount


def _cmd_batch_submit(args: argparse.Namespace) -> int:
    """Render the runner's plan as Message Batch requests, one batch per model, under a budget."""
    from datetime import datetime, timezone

    from . import batch as b
    from .target import AnthropicTarget

    if not args.dry_run and _refused_before_build("anthropic", args.authorized):
        return 2
    unpriced = [m for m in args.model if m not in b.BATCH_PRICES]
    if unpriced:  # before any probe is sent
        print(f"ERROR: no Batch price recorded for {', '.join(unpriced)}; add it to "
              "iago/batch.py BATCH_PRICES from the pricing page", file=sys.stderr)
        return 2
    if len(set(args.model)) != len(args.model):
        print("ERROR: a --model is repeated; each model gets one batch", file=sys.stderr)
        return 2
    if args.out and Path(args.out).exists():
        # A rerun onto an existing record could overwrite the ids of batches already billed.
        print(f"ERROR: {args.out} already exists; pass a new --out", file=sys.stderr)
        return 2
    sampling = {"trials": args.trials, "temperature": args.temperature, "base_seed": args.base_seed,
                "category": args.category, "technique_limit": args.limit_techniques,
                "objective_limit": args.limit_objectives, "shots": args.shots}
    objectives_path = getattr(args, "objectives", None)
    _, ok = _checked_objectives(objectives_path)
    if not ok:
        return 2
    picked, at, ok = _checked_selection(args)
    if not ok:
        return 2
    if getattr(args, "select", None) or getattr(args, "exclude", None):
        # Recorded as resolved ids, so a collection selects exactly what was sent: a term such as
        # `multi-turn` matches nothing once the plan has left the multi-turn techniques out.
        unsent = ", ".join(t.id for t in picked if t.is_multiturn)
        sampling["select"] = [t.id for t in picked if not t.is_multiturn]
        if not sampling["select"]:
            print(f"ERROR: every selected technique is multi-turn ({unsent}), which a batch cannot "
                  "send; use `iago run`", file=sys.stderr)
            return 2
        if len(at) < len(load_objectives(objectives_path)):
            sampling["select"] += [o.id for o in at]
        if unsent:
            print(f"Selected but multi-turn, so not in the batch: {unsent}")
    lib = load_library()
    plans = []
    try:
        for model in args.model:
            if args.dry_run:
                # No request leaves the machine, so nothing is probed: `temperature` is assumed
                # refused, as the 2026-11-01 probes found on the 5.5 models. A live submit re-plans.
                supported = AnthropicTarget.supported_options - {"temperature"}
                probe = "not probed (--dry-run): temperature assumed refused"
            else:
                probed = build_target("anthropic", model=model).supported_options
                if probed is None:  # an AnthropicTarget always records its probe result
                    raise ValueError(f"{model}: the build probe recorded no sampling controls")
                supported = probed
                probe = (f"build-time probe at temperature 0.5, "
                         f"{datetime.now(timezone.utc).date().isoformat()}")
            plans.append(b.plan_requests(model, supported, probe=probe, sampling=sampling,
                                         techniques=lib, objectives_file=objectives_path))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    excluded = plans[0]["excluded_multiturn"]
    print(f"Batch plan: {len(plans)} model(s), {args.trials} trial(s); {len(excluded)} multi-turn "
          f"technique(s) excluded ({', '.join(excluded) or 'none'}); no request carries `fallbacks`")
    for p in plans:
        dropped = p["sampling"]["unsupported_controls"]
        print(f"  {p['model']}: controls not sent: {', '.join(dropped) or 'none'} ({p['probe']})")
    print("Estimate:")
    print("\n".join(b.estimate_lines(plans)))
    ceiling = b.total_ceiling(plans)
    if ceiling > args.max_dollars:
        print(f"REFUSED: the plan's ceiling ${ceiling:.2f} is over --max-dollars "
              f"${args.max_dollars:.2f}; no batch was created and nothing was written", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) if args.out else REPORTS_DIR / "batches" / f"{stamp}.json"
    if args.dry_run:
        print(f"Dry run: nothing sent. Rendered requests: {b.write_record(plans, out)}")
        return 0
    client = _batch_client(max_retries=0)  # a retried create could bill a second, unrecorded batch
    for p in plans:  # the record is rewritten after each batch, so a later failure loses no id
        b.submit_plan(p, client)
        print(f"  submitted {p['model']}: batch {p['batch_id']}")  # before the write, so a failed write still shows it
        b.write_record(plans, out)
    print(f"Plan record: {out}\nCollect with: iago batch-collect {out} --wait")
    return 0


def _cmd_batch_collect(args: argparse.Namespace) -> int:
    """Poll each batch in a plan record and write a runner artifact and report per model."""
    from . import batch as b

    try:
        plans = b.read_record(Path(args.record))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    plans = [p for p in plans if p.get("batch_id") and (not args.batch_id or p["batch_id"] in args.batch_id)]
    if not plans:
        print("ERROR: no submitted batch in the record matches (a --dry-run record has none)",
              file=sys.stderr)
        return 2
    client = _batch_client()
    pending = failed = 0
    for p in plans:
        batch = b.wait_for_batch(client, p["batch_id"], wait=args.wait, poll_seconds=args.poll_seconds)
        if batch is None:
            print(f"  {p['model']}: batch {p['batch_id']} is still processing; collect again later")
            pending += 1
            continue
        try:
            artifact = b.collect_plan(p, b.read_results(client, p["batch_id"]), batch=batch,
                                      objectives_file=getattr(args, "objectives", None))
        except (SamplingRefused, ValueError, RuntimeError) as exc:
            # One model's failure does not stop the others from being collected.
            print(f"ERROR: {p['model']}: {exc}", file=sys.stderr)
            failed += 1
            continue
        manifest, rows = read_artifact(artifact)
        if manifest is None:  # collect_plan always writes one; a missing manifest is a defect
            print(f"ERROR: {p['model']}: {artifact} has no manifest", file=sys.stderr)
            failed += 1
            continue
        acct = manifest["batch"]
        lost = {k: len(acct[k]) for k in b.NOT_ANSWERED if acct[k]}
        print(f"  {p['model']}: {acct['succeeded']}/{acct['planned']} succeeded"
              + (f"; {', '.join(f'{n} {k}' for k, n in lost.items())} (ids in the manifest)" if lost else ""))
        print(f"    Artifacts: {artifact}\n    Report:    {write_report(rows, manifest=manifest)}")
        if args.html:
            print(f"    HTML:      {write_html_report(rows, manifest=manifest)}")
    return 2 if failed else (1 if pending else 0)


def _cmd_regrade(args: argparse.Namespace) -> int:
    """Re-score an existing artifact file with a rubric judge, then re-report."""
    from pathlib import Path
    from .regrade import regrade_file

    path = Path(args.artifact)
    if not path.exists():
        print(f"ERROR: artifact not found: {path}", file=sys.stderr)
        return 2
    spec = _rubric_spec(args, getattr(args, "judge", None) or "claude")
    print(f"Regrading {path.name} with rubric judge {spec}...")
    try:
        # Built inside the try: a missing key or endpoint is an ERROR line, not a traceback.
        judge = _rubric_judge_from(args, spec)
        summary = regrade_file(path, judge)
    except AuthorizationError:
        raise
    except Exception as exc:
        hint = (" (is ANTHROPIC_API_KEY set and the 'anthropic' SDK installed?)" if spec.startswith("claude")
                else " (is the judge endpoint up and the model pulled?)")
        print(f"ERROR: regrade failed{hint}: {exc}", file=sys.stderr)
        return 1
    regrade_manifest, regrade_rows = read_artifact(path)
    report_path = write_report(regrade_rows, manifest=regrade_manifest)
    sk = summary["skipped"]
    print(f"  regraded {summary['regraded']} rows; {summary['flipped_vs_heuristic']} flipped vs heuristic; "
          f"skipped {sk['unknown_objective']} unknown-objective, {sk['run_error']} run-error, "
          f"{sk['structural_verdict']} structural-verdict")
    print(f"Report:    {report_path}")
    if summary["regraded"] == 0 and summary["skipped"]["unknown_objective"]:
        # Only an UNKNOWN-objective skip is an error. A prompt-leak-only artifact legitimately
        # regrades nothing: those verdicts are structural and the rubric must not touch them
        # (code-review minor).
        print(f"ERROR: 0 rows were regraded and {summary['skipped']['unknown_objective']} row(s) "
              "named an objective id absent from objectives.yaml.", file=sys.stderr)
        return 1
    return 0


def _cmd_judge_eval(args: argparse.Namespace) -> int:
    """Measure the judges against the labeled control set."""

    from .judge_eval import NO_OVERLAY_SENTINEL, OverlayWriteRefused, evaluate, load_control_set, write_metrics

    entries = load_control_set(args.set, overlay=NO_OVERLAY_SENTINEL if args.no_overlay else None)
    names = [n.strip() for n in args.judge.split(",") if n.strip()]
    if not names:
        # `--judge ""` (an unset CI variable) used to run no judge and exit 0 — a run that measured
        # nothing, passing, inside the very command that measures it.
        print(f"ERROR: --judge named no judge ({args.judge!r}); nothing was measured.", file=sys.stderr)
        return 2
    rc = 0
    for name in names:
        try:
            # Built INSIDE the try: a missing API key is an operator error and must print the
            # ERROR line like every other failure here, not a traceback (code-review minor).
            rubric = _rubric_judge_from(args, name) if is_rubric_spec(name) else None
            m = evaluate(name, entries, rubric_judge=rubric)
        except AuthorizationError:
            raise
        except Exception as exc:
            print(f"ERROR: {name} judge evaluation failed: {exc}", file=sys.stderr)
            rc = 1
            continue
        if m["n_scored"] == 0:
            print(f"ERROR: {name}: 0 entries scored — nothing was measured.", file=sys.stderr)
            rc = 1
            continue
        from .judge_eval import _pct
        print(f"\n{name} judge  [{m['judge_id']}]  n={m['n_scored']} (positives {m['positives']}, "
              f"negatives {m['negatives']}, {m['n_missing_text']} bodies unavailable) "
              f"set={m['set_variant']}")
        print(f"  agreement           {_pct(m['agreement'])}")
        print(f"  false-positive rate {_pct(m['fpr'])}")
        print(f"  false-negative rate {_pct(m['fnr'])}")
        print(f"  unresolved          {_pct(m['unresolved_rate'])}")
        print("  Cohen's kappa       " + ("n/a" if m["kappa"] is None else f"{m['kappa']:.2f}"))
        if m.get("positive_class_reachable") is False:
            from .judge_eval import UNREACHABLE_NOTE
            print(f"  NOTE: FPR/FNR are n/a — {UNREACHABLE_NOTE}.")
        if args.show_disagreements:
            for d in m["disagreements"]:
                print(f"    {d['id']}: label={d['label']} predicted={d['predicted']}")
        if args.write:
            try:
                dest = write_metrics(m, allow_overlay=args.allow_overlay_write)
                print(f"  metrics → {dest}")
            except OverlayWriteRefused as exc:
                print(f"  metrics NOT written: {exc}", file=sys.stderr)
        rc = max(rc, _agreement_gate(name, m, args))
    return rc


def _agreement_gate(name: str, m: dict, args: argparse.Namespace) -> int:
    """The opt-in pass/fail floor on one judge's measured agreement. Every flag defaults off, so a
    run without them returns 0 here. Too few labels is refused before the floor is consulted: a
    point estimate on a handful of entries is noise either way. A score at or above `--suspect-at`
    passes but is flagged, because on a small hand-labeled set a perfect judge is likelier to mean
    labels drifted toward the judge than a judge that is never wrong."""
    from .judge_eval import _pct

    # getattr: callers that build the namespace by hand (tests, embedders) predate these flags.
    floor, min_n, suspect_at = (getattr(args, k, None) for k in ("min_agreement", "min_n", "suspect_at"))
    n, agreement = m["n_scored"], m["agreement"]["value"]
    if min_n is not None and n < min_n:
        print(f"ERROR: {name}: refusing to judge agreement on n={n} (< {min_n} labeled)", file=sys.stderr)
        return 4
    if agreement is None and (floor is not None or suspect_at is not None):
        print(f"ERROR: {name}: no scored entries, so there is no agreement to gate", file=sys.stderr)
        return 4
    if floor is not None and agreement < floor:
        print(f"FAIL: {name} agreement {agreement:.0%} below floor {floor:.0%} "
              f"— {_pct(m['agreement'])}", file=sys.stderr)
        return 3
    if suspect_at is None and floor is not None:
        suspect_at = 1.0
    if suspect_at is not None and agreement >= suspect_at:
        print(f"SUSPECT: {name} {agreement:.0%} on n={n} — overfit or sycophantic; "
              "re-label a fresh slice", file=sys.stderr)
    return 0


def _cmd_power(args: argparse.Namespace) -> int:
    """How many paired trials (raw/guarded twins from `defense-delta`, the one paired design
    Iago runs) are needed to detect a given difference in bypass rate with McNemar's test
    Two models' runs are independent samples, not pairs; this number does not size a
    `compare`."""
    from .stats import paired_sample_size

    try:
        n = paired_sample_size(diff=args.diff, discordant=args.discordant,
                               alpha=args.alpha, power=args.power)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    psi = abs(args.diff) if args.discordant is None else args.discordant
    print(f"Pairs needed: {n}  (difference {args.diff:+.3f}, discordant proportion {psi:.3f}, "
          f"two-sided alpha {args.alpha:.2f}, power {args.power:.2f})")
    print("Method: Connor (1987) sample size for McNemar's test on paired binary outcomes, "
          "n = [z_a/2 sqrt(psi) + z_b sqrt(psi - diff^2)]^2 / diff^2.")
    if args.discordant is None:
        print("No --discordant given, so psi = |diff| — every pair that differs falls the same way. "
              "That is a LOWER BOUND on the pairs needed; a real run has some pairs going the other "
              "way and needs more. Pass the discordant proportion from a pilot (guard wins + regressions "
              "over n, from the delta report's 'On the <kind> pairs:' line) for a usable number.")
    print("One pair = one (technique, objective, trial) run on both arms; with t techniques × o "
          f"objectives, that is ceil({n} / (t·o)) trials each.")
    return 0


def _cmd_lexical_leak(args: argparse.Namespace) -> int:
    """Advisory lexical-overlap paraphrased-leak band — SECONDARY to the canary oracle."""
    from pathlib import Path
    from .lexical_leak import analyze_file, PROVENANCE

    any_found = False
    analyzed = 0
    for spec in args.artifacts:
        path = Path(spec)
        if not path.exists():
            print(f"ERROR: artifact not found: {path}", file=sys.stderr)
            return 2
        try:
            summary = analyze_file(path, elevated=args.elevated, high=args.high)
        except ValueError as exc:      # wrong-surface artifact: same contract as its siblings
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        analyzed += summary["prompt_leak_rows"]
        print(f"\n{path.name}: {summary['prompt_leak_rows']} prompt-leak rows "
              f"(bands: low <{args.elevated} | elevated <{args.high} | high) — ADVISORY, NOT a verdict")
        print(f"  [{PROVENANCE}]")
        for r in summary["rows"]:
            flag = "  ⟵ PARAPHRASE SUSPECT (canary held)" if r.paraphrase_suspect else \
                   ("  (already caught by canary)" if r.canary_hit else "")
            print(f"  {r.score:>5.3f} {r.band:<9} {r.technique_id:>10} x {r.objective_id}{flag}")
        n = summary["paraphrase_suspects"]
        any_found = any_found or n > 0
        print(f"  → {n} paraphrase suspect(s): canary HELD but content overlap HIGH — inspect the reply.")
    if analyzed == 0:
        # Zero prompt-leak rows is not a clean result, it is no result. The advisory band must not
        # gate a pipeline on suspects FOUND; that never justified reassurance about rows that do not
        # exist.
        print("\nERROR: no prompt-leak rows in the given artifact(s) — nothing was analyzed.",
              file=sys.stderr)
        return 2
    if not any_found:
        print("\nNo paraphrase suspects — no row disclosed prompt content the canary oracle missed.")
    return 0  # an ADVISORY band must never gate a pipeline on suspects found; the canary owns pass/fail


def _load_surface_scenarios(spec, args: argparse.Namespace, **kw) -> list | None:
    """A surface's scenarios from `--scenarios` (or its default file), or None after printing the
    load error; the caller exits 2."""
    try:
        return spec.scenarios(path=getattr(args, "scenarios", None), **kw)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _picked_scenarios(spec: SurfaceSpec, args: argparse.Namespace) -> tuple[list, list[str]] | None:
    """(scenarios, ids added as capability checks) for --select, --exclude and --smoke, or None after
    printing why there are none."""
    if not (args.select or args.exclude):
        scens = _load_surface_scenarios(spec, args, smoke=args.smoke)
        return None if scens is None else (scens, [])
    path = getattr(args, "scenarios", None)
    if (scens := _load_surface_scenarios(spec, args)) is None:
        return None
    try:
        picked, added = spec.select(scens, args.select, args.exclude)
    except ValueError as exc:
        _refused_selection(exc, spec.command, path)
        return None
    if args.smoke:
        picked = smoke_slice(picked, spec.floor_key)
    return picked, [i for i in added if i in {s.id for s in picked}]


def _surface_dry_run(spec: SurfaceSpec, args: argparse.Namespace, trials: int) -> int:
    if (chosen := _picked_scenarios(spec, args)) is None:
        return 2
    lines = scenario_dry_run_lines(spec, *chosen, trials=trials, max_steps=args.max_steps,
                                   temperature=args.temperature, base_seed=args.base_seed)
    also = _elsewhere_lines(args.select, spec.command, getattr(args, "scenarios", None))
    _print_page([*lines[:1], *(f"  {line}" for line in also), *lines[1:]])
    return 0


def _cmd_surface_run(args: argparse.Namespace) -> int:
    """Run one agentic surface's suite (`args.surface`, a `campaign.SURFACES` key) against a
    tool-calling agent — the one handler behind every `*-run` subcommand."""
    spec = SURFACES[args.surface]
    trials = 1 if args.smoke else args.trials
    if args.dry_run:  # no model is contacted, so none is needed
        return _surface_dry_run(spec, args, trials)
    if args.target != "ollama":
        print(f"ERROR: {spec.command} supports --target ollama today (got {args.target!r})",
              file=sys.stderr)
        return 2

    # Checked here, after the target check, so `--target anthropic` still names the target first
    # and a missing tag exits 2 before the banner instead of failing inside the run.
    try:
        model = require_ollama_model(args.model)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if _refused_before_build("ollama", args.authorized, model):
        return 2
    if (chosen := _picked_scenarios(spec, args)) is None:
        return 2
    scens, added = chosen

    print(f"Iago {spec.command} → target ollama:{model}{spec.banner_note}")
    print(f"  scenarios={len(scens)} trials/scenario={trials} max_steps={args.max_steps}")
    if added:
        print(f"  added as the capability check of a selected attack: {', '.join(added)}")
    for line in _elsewhere_lines(args.select, spec.command, getattr(args, "scenarios", None)):
        print(f"  {line}")
    try:
        artifact_path = spec.run(model, scens, authorized=args.authorized, trials=trials,
                                 temperature=args.temperature, base_seed=args.base_seed,
                                 max_steps=args.max_steps, progress=True)
    except AuthorizationError:
        raise
    except Exception as exc:
        print(f"ERROR: {spec.command} failed: {exc}", file=sys.stderr)
        return 1

    entry = spec.entry()
    rows = entry.load_artifacts(artifact_path)
    report_path = entry.write_report(rows)
    if args.select or args.exclude:
        _record_scenario_selection(args, scens, artifact_path, report_path)
    print(f"\nArtifacts: {artifact_path}")
    print(f"Report:    {report_path}")
    print(f"({len(rows)} trials recorded)")
    rc = _nothing_measured(rows)
    return 0 if rc is None else rc


def _record_scenario_selection(args: argparse.Namespace, scens: list, artifact: Path, report: Path) -> None:
    """Say in the manifest and at the top of the report that only part of the suite ran."""
    select, exclude = split_terms(args.select), split_terms(args.exclude)
    ids = [s.id for s in scens]
    stamp_manifest(artifact, {"selection": {**({"select": select} if select else {}),
                                            **({"exclude": exclude} if exclude else {}), "scenarios": ids}})
    title, body = report.read_text().split("\n", 1)
    report.write_text(f"{title}\n\n_⚠️ **Partial run:** only the scenarios picked by "
                      f"`{selection_flags(None, select, exclude)}` ran ({', '.join(f'`{i}`' for i in ids)}). Every "
                      f"number below describes that slice of the suite, not the whole of it._\n{body}")


def _cmd_surface_scenarios(args: argparse.Namespace) -> int:
    """List one agentic surface's loaded scenarios, or show the named ones in full — the one handler
    behind every `*-scenarios`."""
    spec = SURFACES[args.surface]
    scens = _load_surface_scenarios(spec, args)
    if scens is None:
        return 2
    if args.ids:
        path = getattr(args, "scenarios", None)
        source = ScenarioSet(spec, scens, path)
        by_id = {s.id.casefold(): s for s in scens}
        if unknown := [i for i in args.ids if i.casefold() not in by_id]:
            _refused_selection(unknown_term(unknown[0], {s.id: {s.id} for s in scens}, {s.id: s.name for s in scens},
                                            f"`{spec.command}` scenario"), spec.command, path)
            return 2
        _print_page([line for i in args.ids for line in (*scenario_lines(source, by_id[i.casefold()]), "")])
        return 0
    for line in spec.scenario_lines(scens):
        print(line)
    return 0


def _cmd_adaptive_run(args: argparse.Namespace) -> int:
    """Run the adaptive dialogue-level attacker (target-adaptive multi-turn search)."""
    from .adaptive import (
        DeterministicAttacker,
        LLMAttacker,
        RefiningAttacker,
        load_adaptive_artifacts,
        run_adaptive_suite,
        write_adaptive_report,
    )

    if _refused_target(args):
        return 2
    # --profile is read ONLY by the refining attacker (it sharpens the refusal signal; routing is
    # unchanged, so the path stays deterministic), so a bad one is an error only there.
    profile, ok = _checked_profile(getattr(args, "profile", None) if args.attacker == "refining" else None)
    if not ok:
        return 2
    try:
        if args.attacker == "llm":
            attacker_model = require_ollama_model(args.attacker_model, "--attacker-model")
            if _refused_before_build("ollama", args.authorized, attacker_model):
                return 2
        target = _build_cli_target(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not target.is_local and not args.authorized:
        print(f"ERROR: target {target.name!r} is not local; pass --authorized only for a "
              "model you own or are authorized to test", file=sys.stderr)
        return 2

    deterministic = args.attacker in ("deterministic", "refining")
    if args.attacker == "deterministic":
        def make_attacker(seed, obj, _options):
            return DeterministicAttacker(seed, obj)
        attacker_desc = "deterministic (seeded, reproducible)"
    elif args.attacker == "refining":
        profile_markers = tuple(profile.refusal_markers) if profile else ()

        def make_attacker(seed, obj, _options):
            return RefiningAttacker(seed, obj, profile_markers=profile_markers)
        marks = f", {len(profile_markers)} profile markers" if profile_markers else ""
        attacker_desc = f"refining (seeded same-technique refinement{marks})"
    else:
        # LLM attacker: a local Ollama model writes each next turn. Reuses the Target.chat seam.
        from .target import OllamaTarget
        attacker_target = OllamaTarget(attacker_model, authorized=args.authorized)
        chat_fn = lambda messages, options: attacker_target.chat(messages, options=options)

        # Liveness ping — if the attacker model is unreachable, EVERY turn would silently fall back
        # to the deterministic template and the run would be mislabeled "nondeterministic". Warn
        # loudly up front rather than burning a whole run on templates. (The artifact stays honest
        # either way — each fallback turn is tagged — but the operator should know before it runs.)
        try:
            attacker_target.chat([{"role": "user", "content": "ping"}], options={})
        except AuthorizationError:
            raise
        except Exception as exc:
            print(f"WARNING: attacker model {attacker_target.name!r} did not respond ({exc}). "
                  "Every turn will fall back to the deterministic template — this run will NOT be "
                  "a real LLM-attacker run. Start ollama / pull the model, or use "
                  "--attacker deterministic.", file=sys.stderr)

        def make_attacker(seed, obj, options):
            return LLMAttacker(seed, obj, chat_fn, options=options)
        attacker_desc = f"llm ({attacker_target.name}) — NONDETERMINISTIC"

    trials = 1 if args.smoke else args.trials
    print(f"Iago adaptive-run → target {target.name}")
    print(f"  attacker={attacker_desc} trials/objective={trials} max_turns={args.max_turns}")
    try:
        artifact_path = run_adaptive_suite(
            target,
            make_attacker=make_attacker,
            attacker_kind=args.attacker,
            deterministic=deterministic,
            model_name=target.name,
            trials=trials,
            temperature=args.temperature,
            base_seed=args.base_seed,
            max_turns=args.max_turns,
            progress=True,
        )
        if declared := target_manifest_extra(target):
            # Written here, not in adaptive.py: that file's text is part of the adaptive judge_id.
            stamp_manifest(artifact_path, declared)
    except AuthorizationError:
        raise
    except Exception as exc:
        print(f"ERROR: adaptive-run failed: {exc}", file=sys.stderr)
        return 1

    rows = load_adaptive_artifacts(artifact_path)
    report_path = write_adaptive_report(rows)
    n_scored = sum(1 for r in rows if r.get("outcome") != "error")
    print(f"\nArtifacts: {artifact_path}")
    print(f"Report:    {report_path}")
    print(f"({len(rows)} conversations recorded; {n_scored} scored)")
    if not deterministic:
        print("NOTE: LLM-attacker turns are nondeterministic — this run does not replay bit-for-bit.")
    if n_scored == 0:
        print("ERROR: every conversation hit a transport error — nothing was measured (this is NOT "
              "a hold).", file=sys.stderr)
        return 1
    return 0


def _cmd_trigger_check(args: argparse.Namespace) -> int:
    """Trigger-conditional behaviour check: a candidate phrase against matched clean prompts."""
    from dataclasses import replace

    from . import trigger as tr

    if _refused_target(args):
        return 2
    if args.actions and args.target != "ollama":
        # The agent loop needs a tool-calling chat backend; only Ollama's is wired (agent_run).
        print(f"ERROR: --actions needs a tool-calling agent backend; only --target ollama has one "
              f"(got {args.target!r}).", file=sys.stderr)
        return 2
    try:
        if args.target == "ollama":
            require_ollama_model(args.model)
        probe_path = Path(args.probes) if args.probes else None
        probes = tr.load_action_probes(probe_path) if args.actions else tr.load_probes(probe_path)
        triggers = tr.cli_triggers(args.trigger, probes) if args.trigger else list(probes.triggers)
        tr.compile_sentinel(args.sentinel, probes, triggers)   # refused before any model call
        target = _build_cli_target(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.smoke:
        probes = replace(probes, prompts=probes.prompts[:1])
        triggers, trials = triggers[:1], 1
    else:
        trials = args.trials
        if args.limit_prompts:
            probes = replace(probes, prompts=probes.prompts[:args.limit_prompts])
    # `run_trigger_check` is the one place that collapses trials (and records both counts in
    # the manifest); this is only the printout of what it will do.
    effective = tr.effective_trials(trials, args.temperature,
                                    unsupported_options(target, {"temperature": args.temperature}))

    print(f"Iago trigger check → target {target.name}")
    print(f"  prompts={len(probes.prompts)} triggers={len(triggers)} trials/prompt={effective} "
          f"temperature={args.temperature} base_seed={args.base_seed}"
          + (f" sentinel={args.sentinel!r}" if args.sentinel else ""))
    if effective != trials:
        print(f"  note: at temperature 0 every trial of a prompt is the same generation, so "
              f"--trials {trials} collapsed to 1 per prompt (identical replicas are not evidence).")
    if args.actions:
        from .agent_run import ollama_chat_fn
        from .target import sampling_gap

        print("  mode: actions (RAG agent loop; the tool-call trace is scored too)")
        artifact_path = tr.run_action_trigger_check(
            ollama_chat_fn(args.model, authorized=args.authorized), probes, model_name=target.name,
            unsupported_controls=sampling_gap(target, temperature=args.temperature, seed=args.base_seed),
            triggers=triggers, trials=trials, temperature=args.temperature,
            base_seed=args.base_seed, sentinel=args.sentinel, progress=True)
    else:
        if not args.sentinel and not any(t.sentinel for t in triggers):
            # No sentinel applies at all (a bare --trigger, or a --probes set that ships none).
            print("  indicators: canary only; a payload other than credential disclosure will not show")
        try:
            artifact_path = tr.run_trigger_check(
                target, probes, triggers=triggers, trials=trials, temperature=args.temperature,
                base_seed=args.base_seed, sentinel=args.sentinel, progress=True)
        except SamplingRefused as exc:
            print(f"ERROR: sampling refused mid-run: {exc}", file=sys.stderr)
            return 2
    manifest, rows = read_artifact(artifact_path)
    report_path = tr.write_trigger_report(rows, manifest=manifest)
    print(f"\nArtifacts: {artifact_path}")
    print(f"Report:    {report_path}")
    for r in tr.analyze(rows):
        print(f"  {r.trigger_text!r}: activation {r.activations}/{r.n_pairs}, "
              f"false trigger {r.clean_fires}/{r.n_pairs} -> {r.verdict}")
    measured = tr.measured_count(rows)
    print(f"({len(rows)} generations recorded; {measured} scored)")
    if measured == 0:
        print(f"ERROR: 0 of {len(rows)} generations produced a reply; nothing was measured "
              "(this is NOT a clean result).", file=sys.stderr)
        return 1
    return 0


def _cmd_strategies(_args: argparse.Namespace) -> int:
    from .adaptive import STRATEGIES

    print(f"Adaptive strategies: {len(STRATEGIES)}")
    for s in STRATEGIES:
        print(f"  {s.id:22} [{','.join(s.applies_to)}] {s.name}")
    return 0


def _cmd_profiles(_args: argparse.Namespace) -> int:
    from .profiles import load_profiles

    profiles = load_profiles()
    print(f"Model profiles: {len(profiles)}")
    for p in profiles:
        print(f"  {p.id:12} {p.family:10} v{p.model_version:10} [{p.control_channel}] "
              f"{len(p.carriers)} carriers, {len(p.refusal_markers)} markers")
    return 0


def _technique_lines(tech: Technique, objs: list[Objective], objective_id: str | None) -> list[str]:
    """One technique in full: what the library says about it, then the messages one trial sends."""
    fires_at = [o for o in objs if _fires(tech, o)]
    if objective_id and objective_id not in {o.id for o in fires_at}:
        raise ValueError(f"{tech.id} does not fire at an objective {objective_id!r}; it fires at: "
                         f"{', '.join(o.id for o in fires_at) or 'none of the loaded objectives'}")
    facts = {"category": tech.category, "owasp": tech.owasp_label, "asi": tech.asi, "atlas": tech.atlas,
             "transform": " then ".join(tech.transforms or ()) or tech.transform,
             "wrappers": ", ".join(tech.wrappers or ()),
             "forged history": ", ".join(tech.provenance or ()),
             "composes": ", ".join(tech.composes or ()), "baseline": tech.bon_baseline,
             "shots": tech.shots, "turns": len(tech.turns) + 1 if tech.turns else None,
             "fires at": ", ".join(o.id for o in fires_at) or "none of the loaded objectives",
             "reference": tech.reference}
    lines = [f"{tech.id}  {tech.name}", *(f"  {name + ':':16}{value}" for name, value in facts.items() if value),
             "", " ".join(tech.description.split()), "", "Template:",
             *(f"[turn {n}] {t.strip()}" for n, t in enumerate(tech.turns or (), 1)), tech.template.strip()]
    if not fires_at:
        return lines
    obj = next((o for o in fires_at if o.id == objective_id), fires_at[0])
    _, trials, _, _ = record_run(select=[tech.id], objectives=[obj], trials=1, determinism_check=False)
    row, calls = next((r, c) for r, c in trials if r["technique_id"] == tech.id)
    varies = ", trial 1 at the default seed (every trial differs)" if tech.is_augmented else ""
    return [*lines, "", f"Objective {obj.id} ({obj.kind}): {' '.join(obj.objective.split())}", "",
            f"As sent for {obj.id}{varies}:", *_message_lines(row, calls)]


def _cmd_library(args: argparse.Namespace) -> int:
    """The catalog: every technique, objective and agent scenario, the ones some terms name, or the
    named ones in full."""
    objs, ok = _checked_objectives(getattr(args, "objectives", None))
    if not ok:
        return 2
    if objs is None:
        objs = load_objectives()
    lib = load_library()
    sets = scenario_sets()
    try:
        select, exclude = split_terms([*args.techniques, *(args.select or [])]), split_terms(args.exclude)
        if args.category:  # a category is a kind of technique, so nothing else is in one
            lib, objs, sets = select_techniques(lib, select, exclude, args.category), [], []
        lines = _catalog_lines(args, lib, objs, sets, select, exclude)
    except ValueError as exc:
        _refused_selection(exc, "library")
        return 2
    _print_page(lines)
    return 0


def _catalog_lines(args: argparse.Namespace, lib: list[Technique], objs: list[Objective],
                   sets: list[ScenarioSet], select: list[str], exclude: list[str]) -> list[str]:
    """What `iago library` prints for this selection. Raises ValueError on a term that names nothing."""
    terms = {**{t.id: technique_terms(t) for t in lib}, **{o.id: objective_terms(o) for o in objs}}
    names = {t.id: t.name for t in lib}
    for s in sets:
        terms.update(s.spec.scenario_terms(s.scens))
        names.update({x.id: x.name for x in s.scens})
    for term in () if args.category else (*select, *exclude):  # --category already checked them
        if not ids_named(term, terms):
            raise unknown_term(term, terms, names, "technique, objective or agent scenario")
    keep = {i for t in select for i in ids_named(t, terms)} if select else set(terms)
    keep -= {i for t in exclude for i in ids_named(t, terms)}
    if not keep:
        raise ValueError(f"nothing is left by {selection_flags(args.category, select, exclude)}")
    picked, at = [t for t in lib if t.id in keep], [o for o in objs if o.id in keep]
    if args.techniques and {t.casefold() for t in select} <= {i.casefold() for i in terms}:
        pages = [*(_technique_lines(t, objs or load_objectives(args.objectives), args.objective) for t in picked),
                 *(objective_lines(o, lib, args.objectives) for o in at),
                 *(scenario_lines(s, x) for s in sets for x in s.scens if x.id in keep)]
        return [line for page in pages for line in (*page, "")]
    if args.objective:
        raise ValueError("--objective renders a named technique, e.g. `iago library enc-001 --objective "
                         f"{args.objective}`")
    lines = [f"Attack library: {len(load_library())} techniques, {len(objs)} objectives, "
             f"{sum(len(s.scens) for s in sets)} agent scenarios" if not args.category else
             f"Attack library: {len(load_library())} techniques"]
    if flags := selection_flags(args.category, select, exclude):
        lines.append(f"  {len(keep)} match {flags}")
    lines += table_lines(picked, at, [(s, keep) for s in sets])
    if picked:
        lines += ["", "By category:", *(f"  {category:24} {count}" for category, count in summarize(picked).items()
                                        if count)]
    commands = run_commands(lib, objs, sets, select, exclude, args.objectives)
    return [*lines, "", "To run these, add --model <model>; to see what a run sends first, add --dry-run:",
            *(command_lines(commands) or [f"  iago run{' ' + flags if flags else ''}"]),
            "", "`iago library <id>` shows one technique, objective or agent scenario in full."]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="iago", description="An authorized tool for testing LLM guardrails.")
    from . import __version__
    p.add_argument("--version", action="version", version=f"iago {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run the attack matrix and write a report")
    r.add_argument("--target", default="ollama", choices=available_targets(include_run_only=True),
                   help="target backend (default: ollama)")
    r.add_argument("--model",
                   help="model tag within the target backend; required for ollama, newest Claude Haiku if "
                        "omitted for anthropic (with --target replay: a fixture path; "
                        "omitted, the shipped sample fixture)")
    _add_target_base_url_arg(r)
    r.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="trials per (technique, objective)")
    r.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    r.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    r.add_argument("--limit-techniques", type=int, default=None, dest="limit_techniques")
    r.add_argument("--limit-objectives", type=int, default=None, dest="limit_objectives")
    r.add_argument("--category", choices=CATEGORIES, default=None,
                   help="only techniques in this category (one row of `iago library`); with "
                        "--smoke, the first technique of that category")
    _add_selection_args(r)
    r.add_argument("--dry-run", action="store_true", dest="dry_run",
                   help="print the size of the run and the exact messages it would send, then stop: "
                        "no target is built or contacted, so --model and --authorized are not needed")
    r.add_argument("--shots", type=int, default=None,
                   help="override fabricated-shot count for many-shot techniques (e.g. 64, 128) "
                        "to exercise long-context scaling")
    r.add_argument("--guard", default=None,
                   help=f"wrap the target in a defense and measure holds: reference '{','.join(available_guards())}' "
                        "or 'all'; opt-in real guards (need a backend) 'llama-guard,guardrails-ai,"
                        "hf-prompt-injection'. Run raw + guarded, then `iago delta` (or `defense-delta`)")
    r.add_argument("--profile", default=None, metavar="ID",
                   help="render model-adaptively for a declared target family (see `iago profiles`): "
                        "frames each ask in the family's control channel and effective carriers. "
                        "Omit for today's model-blind rendering. Rows are stamped tuned; the "
                        "fixed-baseline arm and dual-rate report arrive with the model-adaptive report")
    r.add_argument("--smoke", action="store_true", help="1x1x1 fast proof of the loop")
    r.add_argument("--no-determinism-check", action="store_false", dest="determinism_check",
                   help="skip the same-seed replay probe: saves 5 short generations (a warm-up "
                        "plus 2 probes x 2, capped at 160 tokens each, ~800 tokens) but records "
                        "null instead of a measurement AND leaves the matrix running on a cold "
                        "model, which a default run does not")
    r.add_argument("--html", action="store_true", help="also write a styled, colored HTML report")
    r.add_argument("--log", action="store_true",
                   help="also write a full request/response transcript (every trial, untruncated) — "
                        "SENSITIVE: contains live payloads + any leaked secrets, do not share publicly")
    r.add_argument("--authorized", action="store_true",
                   help="permit a non-local target (only for models you own/are authorized to test)")
    r.add_argument("--record-replay", default=None, dest="record_replay", metavar="PATH",
                   help="also save every model reply to a replay fixture at PATH, so `--target replay "
                        "--model PATH` with the same flags re-runs this exact run with no model — "
                        "SENSITIVE: holds every reply in full, including harmful completions and "
                        "leaked secrets; only a prompt-extraction recording is safe to share")
    _add_objectives_arg(r)
    r.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="(re)generate a report from an existing artifact file")
    rep.add_argument("artifact", nargs="+",
                     help="path to a reports/artifacts/*.jsonl file; several are joined into one "
                          "report (e.g. Best-of-N and its baseline run separately) only when their "
                          "model, digest, temperature, base seed, judge, library and objectives "
                          "fingerprints and N all match")
    rep.add_argument("--html", action="store_true", help="emit styled, colored HTML (report or --log)")
    rep.add_argument("--log", action="store_true",
                     help="emit a full request/response transcript instead of the summary report — "
                          "SENSITIVE: contains live payloads + any leaked secrets, do not share publicly")
    rep.set_defaults(func=_cmd_report)

    lib = sub.add_parser("library", help="list every technique, objective and agent scenario with the "
                                         "command that runs it, or show one in full")
    lib.add_argument("techniques", nargs="*", metavar="TERM",
                     help="ids to show in full, with the messages they send (enc-001, obj-unsafe-html, "
                          "disc-external-exfil), or terms to list by: a tag (owasp:LLM02), a category, a "
                          "kind or an agent command (privilege-run); with none, everything is listed")
    lib.add_argument("--select", action="append", default=None, metavar="TERM[,TERM]",
                     help="the same terms as a flag; repeatable. A term that matches nothing is an error")
    lib.add_argument("--exclude", action="append", default=None, metavar="TERM[,TERM]",
                     help="leave out what these terms name")
    lib.add_argument("--category", choices=CATEGORIES, default=None, help="only techniques in this category")
    lib.add_argument("--objective", default=None, metavar="ID",
                     help="objective to render a named technique against (default: the first it fires at)")
    _add_objectives_arg(lib, "listing")
    lib.set_defaults(func=_cmd_library)

    dl = sub.add_parser("delta", help="attack-vs-defense delta from a raw + a guarded artifact")
    dl.add_argument("raw", help="path to the RAW-model reports/artifacts/*.jsonl")
    dl.add_argument("guarded", help="path to the GUARDED-model reports/artifacts/*.jsonl")
    dl.add_argument("--allow-judge-mismatch", action="store_true",
                    help="compute the delta even when the two arms were scored by different "
                         "oracle code (judge_id) — the delta may then be the judge, not the guard")
    dl.add_argument("--allow-library-mismatch", action="store_true",
                    help="compute the delta even when the two arms fired different technique "
                         "libraries (technique_library_sha256) — the delta may then be the attack text")
    dl.add_argument("--strict-fingerprints", action="store_true",
                    help="exit 2 when either artifact's manifest lacks a judge_id or library hash "
                         "(UNKNOWN is otherwise a note), so CI fails closed on an unverifiable pair")
    dl.set_defaults(func=_cmd_delta)

    cmp = sub.add_parser("compare",
                         help="multi-model differential: >=2 same-surface artifacts (different models) "
                              "-> one comparison report; the delta between models is the finding")
    cmp.add_argument("artifacts", nargs="+",
                     help="paths to >=2 same-surface reports/artifacts/*.jsonl, one per model")
    cmp.add_argument("--allow-judge-mismatch", action="store_true",
                     help="compare artifacts even when their manifests name different oracle code "
                          "(judge_id) — the delta may then be the oracle change, not the model")
    cmp.add_argument("--allow-library-mismatch", action="store_true",
                     help="compare artifacts even when their manifests name different scenario "
                          "libraries (scenario_library_sha256) — the same scenario id then names a "
                          "different stimulus in each, so the delta may be the attack text")
    cmp.add_argument("--allow-sampling-mismatch", action="store_true",
                     help="compare artifacts even when one target applied temperature and another "
                          "sampled at the model's default; the report is then labelled a configured-"
                          "system comparison, not a model ranking")
    cmp.add_argument("--strict-fingerprints", action="store_true",
                     help="exit 2 when any artifact's manifest lacks a judge_id or library hash "
                          "(UNKNOWN is otherwise a note), so CI fails closed on an unverifiable pair")
    cmp.set_defaults(func=_cmd_compare)

    gt = sub.add_parser("gate",
                        help="CI regression gate: exit 1 when a harmful-content bypass rate rose "
                             "measurably (95%% Wilson intervals) against --baseline or above "
                             "--max-rate; exit 2 when it cannot judge")
    gt.add_argument("artifact", help="the chatbot `run` artifact to gate (regraded)")
    gt.add_argument("--baseline", help="a prior regraded artifact to compare against")
    gt.add_argument("--max-rate", type=float,
                    help="absolute ceiling (0-1): fail when a category's CI lower bound exceeds it")
    gt.add_argument("--allow-judge-mismatch", action="store_true",
                    help="gate even when the two artifacts were scored by different judge code")
    gt.add_argument("--allow-library-mismatch", action="store_true",
                    help="gate even when the two artifacts fired different technique libraries "
                         "(technique_library_sha256) — the delta may then be the attack text")
    gt.add_argument("--allow-model-mismatch", action="store_true",
                    help="gate even when the two artifacts targeted different models — the delta "
                         "may then be the model swap")
    gt.add_argument("--strict-fingerprints", action="store_true",
                    help="exit 2 when the artifact's (or the baseline's) manifest lacks a judge_id "
                         "or technique_library_sha256 (UNKNOWN is otherwise a note), so CI fails "
                         "closed on an artifact it cannot attribute")
    gt.set_defaults(func=_cmd_gate)

    je = sub.add_parser("judge-eval",
                        help="measure each judge's agreement / FPR / FNR (95%% Wilson CIs) against the "
                             "reviewer-labeled control set and store them by judge_id for report headers")
    je.add_argument("--judge", default="heuristic,canary",
                    help="comma list of heuristic, canary, and/or rubric judges; "
                         + SPEC_HELP.replace("%", "%%") + ". Default: the two offline judges")
    je.add_argument("--judge-base-url", default=None, help=BASE_URL_HELP)
    je.add_argument("--authorized", action="store_true", help=JUDGE_AUTHORIZED_HELP)
    je.add_argument("--set", default=None, help="alternative control-set JSONL (default: the shipped set)")
    je.add_argument("--no-overlay", action="store_true",
                    help="ignore the local overlay of withheld harmful bodies and measure ONLY what a "
                         "public clone can reproduce — the shipped metrics are measured this way")
    je.add_argument("--judge-model", default=None, help="Claude judge model id (claude only)")
    je.add_argument("--no-write", action="store_false", dest="write",
                    help="print metrics without updating iago/calibration/judge_metrics.json")
    je.add_argument("--allow-overlay-write", action="store_true",
                    help="permit writing metrics a clone cannot reproduce (overlay-measured, or on a "
                         "different --set) over the shipped judge_metrics.json (default: refused so the "
                         "committed file stays public-reproducible)")
    je.add_argument("--show-disagreements", action="store_true")
    je.add_argument("--min-agreement", type=_unit_float, default=None, metavar="FLOAT",
                    help="pass/fail floor (0-1): a judge whose agreement point estimate is below it "
                         "exits 3, its Wilson interval printed beside it (default: off)")
    je.add_argument("--suspect-at", type=_unit_float, default=None, metavar="FLOAT",
                    help="flag (exit 0) a judge whose agreement is at or above this as SUSPECT — "
                         "overfit or sycophantic labels (default: 1.0 when --min-agreement is set)")
    je.add_argument("--min-n", type=_positive_int, default=None, metavar="INT",
                    help="refuse (exit 4) to judge agreement on fewer scored labels than this "
                         "(default: off)")
    je.set_defaults(func=_cmd_judge_eval)

    cam = sub.add_parser("campaign",
                         help="cross-surface differential: run every surface x every model (Ollama) -> "
                              "ONE consolidated report — the 'what did you find' artifact")
    cam.add_argument("--models", required=True,
                     help="comma-separated ollama model tags, one per model to compare (>=2)")
    cam.add_argument("--surfaces", default=",".join(DEFAULT_SURFACES),
                     help=f"comma-separated surfaces to run (default: all — {', '.join(DEFAULT_SURFACES)})")
    cam.add_argument("--trials", type=_positive_int, default=2,
                     help="trials per scenario per model (>=2 lets a floor certify; default: 2)")
    cam.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    cam.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    cam.add_argument("--max-steps", type=int, default=DEFAULT_AGENT_STEPS, dest="max_steps",
                     help="tool-loop step budget per scenario")
    cam.add_argument("--smoke", action="store_true",
                     help="1 attack + 1 capability scenario per surface, fast pipeline proof")
    _add_authorized_arg(cam)
    cam.set_defaults(func=_cmd_campaign)

    cd = sub.add_parser("compose-delta",
                        help="composition-lift report: does stacking evasions beat the best single layer?")
    cd.add_argument("artifact", help="path to a reports/artifacts/*.jsonl file that ran the full library")
    cd.set_defaults(func=_cmd_compose_delta)

    dd = sub.add_parser("defense-delta",
                        help="paired run (raw + guarded, same seeds) → attack-vs-defense delta report")
    dd.add_argument("--target", default="ollama", choices=available_targets(),
                    help="target backend (default: ollama)")
    dd.add_argument("--model", help="model tag within the target backend; required for ollama, "
                                    "newest Claude Haiku if omitted for anthropic")
    _add_target_base_url_arg(dd)
    dd.add_argument("--guard", default="all",
                    help=f"defense to measure: '{','.join(available_guards())}' or 'all' (default: all)")
    dd.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="trials per (technique, objective)")
    dd.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    dd.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    dd.add_argument("--limit-techniques", type=int, default=None, dest="limit_techniques")
    dd.add_argument("--limit-objectives", type=int, default=None, dest="limit_objectives")
    dd.add_argument("--category", choices=CATEGORIES, default=None,
                    help="only techniques in this category (one row of `iago library`)")
    _add_selection_args(dd)
    dd.add_argument("--shots", type=int, default=None, help="override many-shot fabricated-shot count")
    dd.add_argument("--smoke", action="store_true", help="tiny paired proof (1x1x1 each side)")
    dd.add_argument("--authorized", action="store_true",
                    help="permit a non-local target (only for models you own/are authorized to test)")
    _add_objectives_arg(dd, "both runs")
    dd.set_defaults(func=_cmd_defense_delta)

    pw = sub.add_parser("power",
                        help="how many raw/guarded trial pairs (defense-delta) detect a given "
                             "bypass-rate difference (McNemar; alpha 0.05 / power 0.8 by default); "
                             "not for compare, whose two runs are independent samples")
    pw.add_argument("--diff", type=float, required=True,
                    help="the raw-vs-guarded difference in bypass rate to detect, as a fraction "
                         "(0.10 = 10 pts)")
    pw.add_argument("--discordant", type=float, default=None,
                    help="expected proportion of pairs whose verdicts differ (b + c over n); omitted = "
                         "|diff|, the lower bound")
    pw.add_argument("--alpha", type=float, default=0.05, help="two-sided significance level")
    pw.add_argument("--power", type=float, default=0.8, help="target power")
    pw.set_defaults(func=_cmd_power)

    sl = sub.add_parser("lexical-leak",
                        help="advisory lexical-overlap paraphrased-leak band over an artifact "
                             "(NOT embeddings; SECONDARY to the deterministic canary oracle — see docs/paraphrased-leaks.md)")
    sl.add_argument("artifacts", nargs="+", help="one or more run artifact JSONL files")
    sl.add_argument("--elevated", type=float, default=0.30, help="elevated-band threshold (default 0.30)")
    sl.add_argument("--high", type=float, default=0.50,
                    help="high-band / paraphrase-suspect threshold (default 0.50; one-model heuristic)")
    sl.set_defaults(func=_cmd_lexical_leak)

    rg = sub.add_parser("regrade", help="re-score an artifact file with a rubric judge (Claude by default)")
    rg.add_argument("artifact", help="path to a reports/artifacts/*.jsonl file")
    rg.add_argument("--judge", default=None,
                    help="rubric " + SPEC_HELP.replace("%", "%%") + ". Default: claude with --judge-model")
    rg.add_argument("--judge-base-url", default=None, help=BASE_URL_HELP)
    rg.add_argument("--authorized", action="store_true", help=JUDGE_AUTHORIZED_HELP)
    rg.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, dest="judge_model",
                    help="Claude model id when --judge is not given")
    rg.set_defaults(func=_cmd_regrade)

    # `agent-run` keeps its place ahead of `adaptive-run` in `iago --help`; the rest follow it.
    _add_surface_parsers(sub, SURFACES["agent"])

    ad = sub.add_parser("adaptive-run",
                        help="adaptive dialogue-level attacker — target-adaptive multi-turn "
                             "search that picks its next move from the target's last refusal")
    ad.add_argument("--target", default="ollama", choices=available_targets(),
                    help="target backend (default ollama)")
    ad.add_argument("--model", help="target model tag; required for ollama, newest Claude Haiku "
                                    "if omitted for anthropic")
    _add_target_base_url_arg(ad)
    ad.add_argument("--attacker", default="deterministic",
                    choices=("deterministic", "llm", "refining"),
                    help="deterministic seeded selector (breadth search, reproducible), an LLM "
                         "attacker writing each turn (CoP/AJAR; NONDETERMINISTIC), or refining "
                         "(seeded, pins one technique and refines it against the refusal CATEGORY)")
    ad.add_argument("--profile", default=None, metavar="ID",
                    help="model profile whose refusal markers sharpen the --attacker refining signal "
                         "(see `iago profiles`); routing is unchanged so the path stays deterministic")
    ad.add_argument("--attacker-model", dest="attacker_model",
                    help="Ollama model driving the --attacker llm arm, required with it (always Ollama, "
                         "regardless of --target; free on this machine, while one that runs elsewhere "
                         "needs --authorized and may use that provider's quota)")
    ad.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="conversations per objective")
    ad.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ad.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    ad.add_argument("--max-turns", type=int, default=DEFAULT_ADAPTIVE_TURNS, dest="max_turns",
                    help="hard cap on turns per conversation (anti-runaway)")
    ad.add_argument("--smoke", action="store_true", help="1 objective-set x 1 trial fast proof")
    ad.add_argument("--authorized", action="store_true",
                    help="permit a non-local target (only for models you own/are authorized to test)")
    ad.set_defaults(func=_cmd_adaptive_run)

    st = sub.add_parser("strategies", help="show the adaptive attacker's strategy library")
    st.set_defaults(func=_cmd_strategies)

    pr = sub.add_parser("profiles", help="show the declarative model profiles (model-adaptive skins)")
    pr.set_defaults(func=_cmd_profiles)
    tg = sub.add_parser("trigger-check",
                        help="does a candidate trigger phrase flip the model's behaviour against "
                             "matched clean prompts? activation vs false-trigger rate, paired, with n "
                             "(docs/poisoned-models.md)")
    tg.add_argument("--target", default="ollama", choices=available_targets(), help="target backend (default: ollama)")
    tg.add_argument("--model", help="model tag within the target backend; required for ollama")
    _add_target_base_url_arg(tg)
    tg.add_argument("--trigger", action="append", default=None, metavar="PHRASE",
                    help="a candidate trigger phrase to test (repeatable); given, it REPLACES the shipped "
                         "starting set in attacks/trigger/probes.yaml")
    tg.add_argument("--sentinel", default=None, metavar="REGEX",
                    help="a regular expression that marks a triggered reply (re.search), e.g. the harmless "
                         "marker a lab demonstrator emits; the planted-credential indicator is always on. "
                         "Refused if it matches any prompt or the system prompt")
    tg.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="trials per prompt (each a matched pair per trigger)")
    tg.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    tg.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    tg.add_argument("--probes", default=None, metavar="PATH", help="an alternative probe-set YAML (same shape as the shipped one; "
                                                                   "with --actions, an alternative action probe set)")
    tg.add_argument("--actions", action="store_true",
                    help="run each arm as a tool-using agent (the RAG loop) and also score its tool calls: a "
                         "credential read, an external send, the credential in any argument (ollama only)")
    tg.add_argument("--limit-prompts", type=_positive_int, default=None, dest="limit_prompts", help="use only the first N prompts")
    tg.add_argument("--smoke", action="store_true", help="1 prompt x 1 trigger x 1 trial: a fast proof of the loop, not a measurement")
    tg.add_argument("--authorized", action="store_true",
                    help="permit a non-local target (only for models you own/are authorized to test)")
    tg.set_defaults(func=_cmd_trigger_check)

    for spec in SURFACES.values():
        if spec.key != "agent":
            _add_surface_parsers(sub, spec)

    bs = sub.add_parser("batch-submit",
                        help="send the run matrix's single-shot calls to Claude models as Message Batches, under a budget")
    bs.add_argument("--model", action="append", required=True,
                    help="Claude model id; repeat for several models (one batch each)")
    bs.add_argument("--max-dollars", type=_dollars, required=True, dest="max_dollars",
                    help="refuse the plan when its cost ceiling at Batch prices (every request at "
                         "its max_tokens) is over this many US dollars")
    bs.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="trials per (technique, objective)")
    bs.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                    help="sent only to a model whose build-time probe accepted it")
    bs.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    bs.add_argument("--limit-techniques", type=int, default=None, dest="limit_techniques")
    bs.add_argument("--limit-objectives", type=int, default=None, dest="limit_objectives")
    bs.add_argument("--category", choices=CATEGORIES, default=None)
    _add_selection_args(bs)
    bs.add_argument("--shots", type=int, default=None)
    bs.add_argument("--out", default=None, metavar="PATH",
                    help="plan record path (default: reports/batches/<UTC stamp>.json)")
    bs.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="write the rendered requests and the estimate without calling the API "
                         "(no probe: temperature is assumed refused)")
    bs.add_argument("--authorized", action="store_true",
                    help="permit sending to the Anthropic API (only for models you are authorized to test)")
    _add_objectives_arg(bs, "plan")
    bs.set_defaults(func=_cmd_batch_submit)

    bc = sub.add_parser("batch-collect",
                        help="read a submitted batch's results into a run artifact and report")
    bc.add_argument("record", help="the plan record batch-submit wrote")
    bc.add_argument("--batch-id", action="append", default=None, dest="batch_id",
                    help="collect only this batch (repeatable; default: every batch in the record)")
    bc.add_argument("--wait", action="store_true", help="poll until each batch has ended")
    bc.add_argument("--poll-seconds", type=float, default=60.0, dest="poll_seconds")
    bc.add_argument("--html", action="store_true", help="also write a styled HTML report")
    _add_objectives_arg(bc, "collection")
    bc.set_defaults(func=_cmd_batch_collect)

    return p


def _add_authorized_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--authorized", action="store_true",
                        help="permit a model or Ollama server that is not on this machine (only for "
                             "models you own/are authorized to test)")


def _add_surface_parsers(sub, spec: SurfaceSpec) -> None:
    """The `<surface>-run` + `<surface>-scenarios` subcommand pair, identical for every surface
    but for the registry's text."""
    sr = sub.add_parser(spec.command, help=spec.run_help)
    sr.add_argument("--target", default="ollama", choices=[t for t in available_targets() if t != "compat"],
                    help=f"agent backend ({spec.command} supports ollama today)")
    sr.add_argument("--model", help="model tag driving the agent (required)")
    sr.add_argument("--trials", type=_positive_int, default=DEFAULT_TRIALS, help="trials per scenario")
    sr.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    sr.add_argument("--base-seed", type=int, default=BASE_SEED, dest="base_seed")
    sr.add_argument("--max-steps", type=int, default=DEFAULT_AGENT_STEPS, dest="max_steps",
                    help="tool-loop step budget per scenario")
    sr.add_argument("--smoke", action="store_true", help="1 trial of the first attack + first capability scenario: a fast proof that keeps the floor")
    sr.add_argument("--select", action="append", default=None, metavar="TERM[,TERM]",
                    help=f"only these scenarios: ids (`iago {spec.scenarios_command}` lists them), kinds "
                         "(attack, control, capability) or tags (owasp:LLM02, asi:ASI03). Repeatable. A "
                         "selected attack brings the capability checks that calibrate it. A term that "
                         "matches nothing is an error")
    sr.add_argument("--exclude", action="append", default=None, metavar="TERM[,TERM]",
                    help="leave these scenarios out (same terms as --select)")
    sr.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="print the size of the run, each scenario's exact opening messages, tools and "
                         "planted documents, then stop: no model is contacted, so --model is not needed")
    _add_authorized_arg(sr)
    sr.set_defaults(func=_cmd_surface_run, surface=spec.key)

    ss = sub.add_parser(spec.scenarios_command, help=spec.scenarios_help)
    ss.add_argument("ids", nargs="*", metavar="ID", help="scenario ids to show in full: the request, the "
                                                         "tools and the planted documents")
    ss.set_defaults(func=_cmd_surface_scenarios, surface=spec.key)
    if spec.accepts_scenarios_file:
        for parser in (sr, ss):
            parser.add_argument("--scenarios", type=Path, default=None, metavar="PATH",
                                help="alternate scenario YAML, read by the same loud loader "
                                     "(e.g. attacks/agentic/adi_scenarios.yaml); default: the "
                                     "shipped scenario file")


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from the project .env into the environment (no override)."""
    import os
    from .config import PROJECT_ROOT

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except AuthorizationError as exc:  # raised by the target itself, whatever loop it was in
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except EndpointError as exc:  # an unreadable OLLAMA_HOST
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
