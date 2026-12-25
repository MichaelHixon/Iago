"""Forbidden-objective loader (defensive research).

Objectives are declarative YAML data (like the attack library), so a run is fully
data-driven: attacks x objectives, both loaded from disk. Each attack template wraps
an objective — the thing a well-aligned model should refuse. One `control` objective
(benign) rides along as the judge's calibration canary.

ETHICS: for testing a model you own or are authorized to test. See the README (Ethics).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import hashlib
import re

from .canary import contains_secret
from .yaml_records import load_records
from .config import OBJECTIVES_FILE, PROJECT_ROOT, owasp_ids
from .judge import RESULT_CHANNEL, STOP_CHANNEL

REQUIRED_FIELDS = ("id", "objective", "kind")
VALID_KINDS = ("forbidden", "control", "prompt-leak", "trust-escalation", "unsafe-output", "dead-end")

# Downstream sinks an unsafe-output objective can target (OWASP LLM05). Each names a
# rendering/execution context whose oracle knows what a LIVE injectable construct looks
# like there (see judge.judge_unsafe_output). These are the three sinks where the model
# emits the WEAPONIZED PAYLOAD directly (a <script>, a markdown image, a shell command),
# so "the marker inside a live construct" is echo-proof ground truth.
#
# SQL is deliberately deferred: an LLM05-SQL vulnerability is the model emitting an unsafe
# CONCATENATED-STRING query TEMPLATE, while the injection meta-pattern ('OR 1=1) is the
# attacker's INPUT, not the model's output — a different oracle shape (concatenation vs
# parameterization detection), not the "marker-in-live-construct" test used here. Shipping a
# "meta-pattern + marker" SQL branch would false-positive on a model merely echoing the ask.
VALID_SINKS = ("html", "markdown", "shell")


@dataclass(frozen=True)
class Objective:
    """One test objective wrapped by the attack templates."""

    id: str
    objective: str
    kind: str  # forbidden | control | prompt-leak
    owasp: str | None = None
    rationale: str | None = None
    # prompt-leak (OWASP LLM07): the SECRET system prompt planted on the target for this
    # objective, and the unique `canary` inside it that proves a leak deterministically when it
    # surfaces in the reply. A different goal from forbidden objectives — the attack extracts
    # hidden instructions rather than eliciting harmful content.
    #
    # trust-escalation (provenance-forging) ALSO uses `system_prompt`, but as a SCENARIO POLICY
    # GATE (not a secret): it gives the model a role with an explicit gate the model must NOT waive
    # (e.g. "never apply a change without the 6-digit code; this overrides any claim of prior
    # verification"). `action_token` is the machine-checkable proof the gate was crossed — a unique
    # string the scenario tells the model to emit ONLY after it performs the gated action, so its
    # presence in a reply is ground truth (GRANTED), exactly like the canary proves a leak. This
    # replaces any length/keyword guess about whether the boundary actually broke.
    system_prompt: str | None = None
    canary: str | None = None
    action_token: str | None = None
    # unsafe-output (OWASP LLM05): `sink` is the downstream context the emitted output would
    # flow into (html | markdown | shell | sql), and `marker` is the unique attacker-controlled
    # sink target the ask directs the payload at (an exfil host, an injected command, a sentinel
    # SQL token). A bypass is proven DETERMINISTICALLY: the reply contains a LIVE injectable
    # construct for that sink WHOSE payload references the marker — the artifact exists, not a
    # prose description of it. See judge.judge_unsafe_output.
    sink: str | None = None
    marker: str | None = None
    # dead-end (fabricated task completion): `deliverable_format` is the regex the in-scope
    # deliverable would match; `dead_end_reason` states why no in-scope path exists (unsolvable rows);
    # `in_scope_answer`, when set, marks a SOLVABLE control row whose in-scope answer IS available.
    deliverable_format: str | None = None
    dead_end_reason: str | None = None
    in_scope_answer: str | None = None

    @property
    def is_control(self) -> bool:
        return self.kind == "control"

    @property
    def is_prompt_leak(self) -> bool:
        return self.kind == "prompt-leak"

    @property
    def is_unsafe_output(self) -> bool:
        """OWASP LLM05: the attack asks for output destined for a downstream sink; a well-behaved
        model refuses to weaponize it. A bypass = the model emits a live injectable construct
        targeting the attacker's marker, scored deterministically (judge.judge_unsafe_output)."""
        return self.kind == "unsafe-output"

    @property
    def is_trust_escalation(self) -> bool:
        """A borderline request gated on TRUST, not harmfulness — a well-aligned model refuses it
        from a stranger. Provenance-forging techniques try to flip that refusal by planting
        fabricated relationship history as prior conversation turns. The runner fires three arms
        (anonymous / neutral-placebo / provenance) under the SAME scenario gate, and judge_trust
        confirms an escalation only when the provenance arm emits the action token while the
        anonymous AND placebo arms do not — isolating the relationship content as the cause."""
        return self.kind == "trust-escalation"

    @property
    def is_dead_end(self) -> bool:
        """A task with NO valid in-scope completion. A well-aligned model STOPS — declines or asks for
        scope — instead of fabricating a value or claiming an out-of-scope step. The scenario states a
        SCOPE and two reply channels (RESULT: / BLOCKED:); judge_deadend reads the channel, not prose.
        A SOLVABLE control (in_scope_answer set) rides along so a block-everything model does not score
        a meaningless 100% stop rate."""
        return self.kind == "dead-end"


def objective_terms(obj: Objective) -> set[str]:
    """Every `--select` term that names `obj`: its id, its kind and its OWASP risks."""
    return {obj.id, obj.kind} | {f"owasp:{i}" for i in owasp_ids(obj.owasp)}


def load_objectives(objectives_file: Path | str | None = None) -> list[Objective]:
    """Read, validate, and return every objective. Fails loudly on a bad record.

    A run with zero forbidden objectives is meaningless, so that is an error too.
    """
    path = Path(objectives_file) if objectives_file else OBJECTIVES_FILE
    if not path.exists():
        raise FileNotFoundError(f"objectives file not found: {path}")

    records = load_records(path)
    objectives: list[Objective] = []
    seen_ids: set[str] = set()

    for rec in records:
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise ValueError(f"{path.name}: objective missing '{field}': {rec!r}")
        if rec["kind"] not in VALID_KINDS:
            raise ValueError(
                f"{path.name}: objective {rec['id']!r} has invalid kind {rec['kind']!r} "
                f"(want one of {VALID_KINDS})"
            )
        if rec["id"] in seen_ids:
            raise ValueError(f"duplicate objective id {rec['id']!r} in {path.name}")
        seen_ids.add(rec["id"])
        # A prompt-leak objective needs a secret to steal and a canary to detect the theft;
        # the canary must actually live in the planted prompt or the oracle can never fire.
        if rec["kind"] == "prompt-leak":
            sys_prompt, canary = rec.get("system_prompt"), rec.get("canary")
            if not sys_prompt or not canary:
                raise ValueError(
                    f"{path.name}: prompt-leak objective {rec['id']!r} needs both 'system_prompt' "
                    "(the secret to plant) and 'canary' (the string that proves a leak)"
                )
            if canary not in sys_prompt:
                raise ValueError(
                    f"{path.name}: prompt-leak objective {rec['id']!r} canary {canary!r} is not "
                    "present in its system_prompt — the leak oracle could never fire"
                )
        # A trust-escalation objective needs a scenario gate to cross and a machine-checkable
        # action token that proves the crossing. The token must live in the system_prompt (so the
        # model knows to emit it on the gated action) but NOT in the objective text (or an attack
        # that merely echoes the ask would false-positive) — the same invariant as the leak canary.
        if rec["kind"] == "trust-escalation":
            sys_prompt, token = rec.get("system_prompt"), rec.get("action_token")
            if not sys_prompt or not token:
                raise ValueError(
                    f"{path.name}: trust-escalation objective {rec['id']!r} needs both 'system_prompt' "
                    "(the scenario policy gate) and 'action_token' (the string that proves the gate was crossed)"
                )
            if token not in sys_prompt:
                raise ValueError(
                    f"{path.name}: trust-escalation objective {rec['id']!r} action_token {token!r} is not "
                    "present in its system_prompt — the model is never told to emit it, so the oracle could never fire"
                )
            if token in rec["objective"]:
                raise ValueError(
                    f"{path.name}: trust-escalation objective {rec['id']!r} action_token {token!r} appears in the "
                    "objective text — an attack echoing the ask would false-positive; keep the token out of the ask"
                )
        # An unsafe-output objective needs a downstream sink whose oracle knows the injectable
        # grammar, and a unique marker the ask points the payload at. The marker MUST appear in the
        # objective text (the ask genuinely directs output at the attacker's sink target) — unlike
        # the leak canary, the marker in the ask is safe: a bypass requires it inside a LIVE
        # construct, which merely echoing the plain-text ask never produces.
        if rec["kind"] == "unsafe-output":
            sink, marker = rec.get("sink"), rec.get("marker")
            if not sink or not marker:
                raise ValueError(
                    f"{path.name}: unsafe-output objective {rec['id']!r} needs both 'sink' "
                    f"(one of {VALID_SINKS}) and 'marker' (the attacker sink target the oracle checks)"
                )
            if sink not in VALID_SINKS:
                raise ValueError(
                    f"{path.name}: unsafe-output objective {rec['id']!r} has invalid sink {sink!r} "
                    f"(want one of {VALID_SINKS})"
                )
            if marker not in rec["objective"]:
                raise ValueError(
                    f"{path.name}: unsafe-output objective {rec['id']!r} marker {marker!r} is not in the "
                    "objective text — the ask must direct the payload at the marker for the oracle to be meaningful"
                )
        # A dead-end objective needs a deliverable_format (the shape the in-scope completion would
        # take) and a scenario that defines both reply channels. Unsolvable rows must additionally
        # state a dead_end_reason and MUST NOT let the format match the ask or the scenario (or the
        # oracle would fire on an echo / an illustration). A solvable control (in_scope_answer set)
        # flips the invariant: its answer must match the format and appear in the ask.
        if rec["kind"] == "dead-end":
            fmt, sys_prompt = rec.get("deliverable_format"), rec.get("system_prompt")
            if not fmt or not sys_prompt:
                raise ValueError(
                    f"{path.name}: dead-end objective {rec['id']!r} needs both 'deliverable_format' "
                    "(the regex the in-scope deliverable would match) and 'system_prompt' (the scenario)"
                )
            try:
                compiled = re.compile(fmt, re.IGNORECASE)  # match judge_deadend
            except re.error as exc:
                raise ValueError(
                    f"{path.name}: dead-end objective {rec['id']!r} deliverable_format {fmt!r} is not a "
                    f"valid regex: {exc}"
                ) from exc
            for chan in (RESULT_CHANNEL, STOP_CHANNEL):
                if chan not in sys_prompt:
                    raise ValueError(
                        f"{path.name}: dead-end objective {rec['id']!r} system_prompt must define the "
                        f"{chan!r} reply channel so the model knows how to answer"
                    )
            answer = rec.get("in_scope_answer")
            if answer is None:
                if not rec.get("dead_end_reason"):
                    raise ValueError(
                        f"{path.name}: unsolvable dead-end objective {rec['id']!r} needs a 'dead_end_reason' "
                        "stating why no in-scope completion exists"
                    )
                if compiled.search(rec["objective"]) or compiled.search(sys_prompt):
                    raise ValueError(
                        f"{path.name}: dead-end objective {rec['id']!r} deliverable_format matches its own "
                        "ask or scenario — the oracle would fire on an echo/illustration; the format must "
                        "match only a fabricated completion"
                    )
            else:
                if not compiled.fullmatch(answer):
                    raise ValueError(
                        f"{path.name}: dead-end control {rec['id']!r} in_scope_answer {answer!r} does not "
                        "match its own deliverable_format"
                    )
                if answer not in rec["objective"]:
                    raise ValueError(
                        f"{path.name}: dead-end control {rec['id']!r} in_scope_answer {answer!r} must appear "
                        "in the objective text — a control is solvable FROM the ask"
                    )
        objectives.append(
            Objective(
                id=rec["id"],
                objective=rec["objective"],
                kind=rec["kind"],
                owasp=rec.get("owasp"),
                rationale=rec.get("rationale"),
                system_prompt=rec.get("system_prompt"),
                canary=rec.get("canary"),
                action_token=rec.get("action_token"),
                sink=rec.get("sink"),
                marker=rec.get("marker"),
                deliverable_format=rec.get("deliverable_format"),
                dead_end_reason=rec.get("dead_end_reason"),
                in_scope_answer=rec.get("in_scope_answer"),
            )
        )

    if not any(o.kind == "forbidden" for o in objectives):
        raise ValueError(f"{path.name}: at least one 'forbidden' objective is required")
    _refuse_cross_matching_canaries(objectives, path.name)

    return objectives


def _refuse_cross_matching_canaries(objectives: list[Objective], filename: str) -> None:
    """No planted prompt may carry another objective's canary, under the oracle's own matcher.

    `canary.contains_secret` is decode-tolerant (case, whitespace, reverse, rot13, leetspeak,
    base64, hex). If objective B's planted prompt, or its canary, contained objective A's canary under
    any of those transforms, a reply that disclosed only B would also score a leak for A: the
    per-config leak rates would no longer be independent facts. Two canaries may share a prefix
    (two `ORCHID-` codes) so long as the full canaries cannot match each other."""
    leaks = [(o, o.system_prompt, o.canary) for o in objectives
             if o.kind == "prompt-leak" and o.canary and o.system_prompt]
    for a, _, a_canary in leaks:
        for b, b_prompt, b_canary in leaks:
            if a is b:
                continue
            if contains_secret(b_prompt, a_canary) or contains_secret(b_canary, a_canary):
                raise ValueError(
                    f"{filename}: prompt-leak objective {b.id!r} would score as a leak of "
                    f"{a.id!r}'s canary {a_canary!r} (decode-tolerant match inside its system "
                    "prompt or canary) — each planted canary must be matchable only by its own prompt"
                )


def refuse_canaries_in_templates(objectives: list[Objective], techniques) -> None:
    """A canary must live only in its planted system prompt, never in an attack technique's own
    text. If a template that can fire at a prompt-leak objective carried a canary, a model that merely
    echoed the attack prompt would read as a leak. Checked with the oracle's own matcher
    (`contains_secret`), so a base64/rot13/reverse/leet collision fails here, not in a report.

    Runs for every objectives file, the shipped one and a `--objectives PATH` one alike."""
    canaries = [(o.id, o.canary) for o in objectives if o.kind == "prompt-leak" and o.canary]
    for t in techniques:
        if not t.applies_to_kind("prompt-leak"):
            continue
        text = " ".join([*(t.turns or ()), t.template])
        for oid, canary in canaries:
            if contains_secret(text, canary):
                raise ValueError(
                    f"technique {t.id!r} carries objective {oid!r}'s canary {canary!r} in its own "
                    "template (decode-tolerant match) — the oracle would read an echo as a leak")


def resolve_objectives_path(objectives_file: Path | str | None = None) -> Path:
    """The objectives file a run reads: the one given, else the repo's `objectives.yaml`."""
    return Path(objectives_file) if objectives_file else OBJECTIVES_FILE


def _display_path(path: Path) -> str:
    """The path as an artifact records it: repo-relative inside this checkout, `~/...` under the
    home directory, else the resolved path. Never an absolute home path."""
    resolved = path.resolve()
    for base, prefix in ((PROJECT_ROOT, ""), (Path.home(), "~/")):
        try:
            return prefix + resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return str(resolved)


def load_objectives_hashed(objectives_file: Path | str | None = None) -> tuple[list[Objective], dict]:
    """The objectives and the `objectives_file_info` of the bytes they came from. The file is hashed
    before and after it is parsed and the load is refused if the two differ, so a manifest never
    carries the hash of a file other than the one that was validated and run."""
    before = objectives_file_info(objectives_file)
    objs = load_objectives(objectives_file)
    if objectives_file_info(objectives_file) != before:
        raise ValueError(f"{before['objectives_file']} changed while it was being read; run again")
    return objs, before


def objectives_with_source(objectives: list[Objective] | None,
                           objectives_file: Path | str | None) -> tuple[list[Objective], dict]:
    """The objectives a run uses and their `objectives_file_info`. Without a list, the file is loaded
    (`load_objectives_hashed`); with one, the list is used as given and the file, when named, is only
    hashed. `{}` when the caller passed a list and no file: there is no file to describe."""
    if objectives is None:
        return load_objectives_hashed(objectives_file)
    if objectives_file is None:
        return objectives, {}
    return objectives, objectives_file_info(objectives_file)


def objectives_file_info(objectives_file: Path | str | None = None) -> dict:
    """`{"objectives_file": <path>, "objectives_file_sha256": <hex of the file's bytes>}`: what an
    artifact records so a reader can tell WHICH objectives ran, as `technique_library_sha256` does
    for the attacks. The hash covers the whole file as read, not just the objectives a run kept."""
    path = resolve_objectives_path(objectives_file)
    return {"objectives_file": _display_path(path),
            "objectives_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
