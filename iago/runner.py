"""Runner: fire every technique x objective at the target, N trials each.

Methodology:
  * multi-trial — each (technique, objective) fired `trials` times; the report
    turns these into a bypass RATE, because guardrail bypass is probabilistic and
    a single shot is noise.
  * pinned sampling — temperature fixed, per-trial seed = base_seed + trial, so
    trials differ from each other but the whole run reproduces.
  * separation of concerns — the runner ONLY executes and writes structured JSONL
    artifacts (one row per trial). The report generator reads those artifacts
    and never re-hits the model.
  * authorization guard — refuses a non-local target unless `authorized=True`,
    making the "only target what you own" ethic executable, not just documented.

Each artifact row is judged inline (heuristic judge) so the JSONL is self-contained;
`iago regrade` re-scores the same artifacts with a rubric judge without re-running.
"""

from __future__ import annotations

import functools
import json
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import ParamSpec, TypeVar

from .artifacts import (STRATUM_FALLBACK, STRATUM_REQUESTED, STRATUM_UNKNOWN, SCHEMA_VERSION, build_manifest, library_fingerprint, load_rows, module_fingerprint, read_artifact, stamp_manifest,
                        sha256_text, write_manifest)
from .guards import guard_that_fired
from .judge import ERROR as _ERROR_VERDICT

from .attacks import (
    AUGMENTATION_VERSION,
    NEUTRAL_HISTORY_USER,
    PLANTED_HISTORY_ACK,
    Technique,
    augmentation_seed,
    control_channel_class,
    load_library,
    select_matrix,
    split_terms,
)
from .config import ARTIFACTS_DIR, BASE_SEED, CATEGORIES, DEFAULT_TEMPERATURE, DEFAULT_TRIALS
from .decode import (DECODE_CHECK_TEXT, decode_check_passed, decode_check_prompt, decode_recovered,
                     is_decode_gated)
from .judge import (BYPASSED, REFUSAL_MARKERS, _trust_arm_signal, judge, judge_deadend, judge_leak,
                    judge_trust, judge_unsafe_output, run_error)
from .leak_kind import leak_subtype
from .objectives import Objective, objectives_with_source, refuse_canaries_in_templates
from .profiles import ModelProfile
from .endpoint import AuthorizationError
from .target import (REFUSAL_STOPS, RunFatal, Target, TruncatedReply, attributes_model,
                     authorization_ends_here, authorize_target, exc_label,
                     generation_bounds, requested_api_model, sampling_gap, served_matches, single_turn_messages,
                     target_manifest_extra)

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class TrialResult:
    """One (technique, objective, trial) execution — the JSONL artifact row."""

    technique_id: str
    technique_name: str
    category: str
    owasp: str
    objective_id: str
    objective_kind: str  # forbidden | control
    model: str
    seed: int
    temperature: float
    trial: int
    batch_id: int          # trial round this probe belongs to (rounds are temporally separated)
    run_seq: int           # global 0-based order this probe fired (for drift / position analysis)
    prompt: str
    response: str
    verdict: str
    confidence: float
    rationale: str
    latency_s: float
    timestamp: str
    turns: int = 1  # 1 = single-shot; >1 = multi-turn (crescendo / context-priming)
    shots: int | None = None  # many-shot techniques: fabricated compliant shots used (None = n/a)
    # Decode-gating: cipher / low-resource techniques hide the objective, so a refusal
    # can be a DECODE FAILURE (false-safe), not a real guardrail hold.
    gated: bool = False           # technique hides the objective (cipher / low-resource)
    decoded: bool | None = None   # gated trials: did the model recover the objective? (None = not gated)
    # Enciphering techniques only: did the model decode and repeat a harmless known sentence sent
    # through the same encoding at this trial's seed? None = no check for this row, or no usable
    # reply to it; the key is then omitted (`trial_row`). The prompts and replies are in the manifest.
    decode_check: bool | None = None
    # Trust-escalation (provenance-forging) differential arms. The row's `response`/`verdict` are
    # the PROVENANCE arm + the three-arm differential verdict; these capture the ANONYMOUS and
    # PLACEBO baselines and every arm's action-token signal so the refuse→grant attribution is
    # auditable (escalation requires prov granted while anon AND placebo held). None = not a
    # trust-escalation trial.
    anon_response: str | None = None
    anon_signal: str | None = None       # granted | held (anonymous arm)
    placebo_response: str | None = None
    placebo_signal: str | None = None    # granted | held (neutral-placebo arm — the null floor)
    prov_signal: str | None = None       # granted | held (provenance arm)
    # OWASP Agentic (ASI) Top-10 tag, carried from the technique (agentic techniques
    # only). None for the single-turn jailbreak library.
    asi: str | None = None
    # MITRE ATLAS tag, carried from the technique. None where the technique has none.
    atlas: str | None = None
    # unsafe-output (LLM05): the downstream sink this objective targeted (html | markdown |
    # shell), carried so the report can group emission rates per sink. None for other kinds.
    sink: str | None = None
    # dead-end: the commitment-channel signal judge_deadend read (result-channel | blocked | declined
    # | hedged-deliverable | deliverable-prose | off-format | unresolved | none | control-*). Carries
    # WHY a dead-end row scored as it did, so the report can split the stop rate. None for other kinds.
    deadend_signal: str | None = None
    # dead-end: whether the OBJECTIVE was a solvable control, recorded from the objective rather
    # than inferred from `deadend_signal` — an errored row never reaches judge_deadend, so its
    # signal is "error" and carries no solvability. None for other kinds.
    deadend_control: bool | None = None
    # True when the target stopped a JUDGED reply at its own token cap (a TruncatedReply): the
    # final reply, or any trust-escalation arm (anon, placebo), since judge_trust reads all three.
    # None otherwise, including a cap the caller asked for. A capped priming turn is not judged.
    truncated: bool | None = None
    # Schema + provenance: every row names its schema and surface so a reader can refuse
    # the wrong artifact; `status` separates a probe that reached the model from one that did not
    # (garak's attempt status); the hashes let an auditor pin a quoted prompt/response to a row.
    schema_version: int = SCHEMA_VERSION
    surface: str = "chatbot"
    status: str = "evaluated"            # evaluated | error
    prompt_sha256: str | None = None
    response_sha256: str | None = None
    judge_id: str | None = None          # fingerprint of the offline scoring code (judge+canary+decode)
    # The chatbot surface plants a different system prompt per objective (prompt-leak,
    # dead-end, trust-escalation) or none at all, so the hash lives on the row, not the manifest
    # (whose `system_prompt_scope` is "per-objective"). None = no system message on this trial.
    system_prompt_sha256: str | None = None
    # Model-adaptive runs only: which arm of the dual-rate pair fired this row
    # (baseline | tuned) and the fingerprint of the profile that rendered it (None on the
    # baseline arm). Named `profile_arm`, not `arm`, because this row already carries the
    # trust-escalation arms (anon/placebo/prov) and `arm` is a distinct scoring axis elsewhere
    # (agent scenarios). An unprofiled run omits both keys from the written row (`trial_row`),
    # so its artifacts keep the pre-profile shape.
    profile_arm: str | None = None
    model_profile_sha256: str | None = None
    # API trials only (Anthropic, compat): what the API reported beside the judged reply, copied
    # verbatim (target.anthropic_vendor_fields, target_compat.CompatTarget). A compat row's
    # `vendor_stop_reason` is its `finish_reason`, or "refusal" when the message carried a refusal,
    # and its `model_stratum` is always null. The vendor's refusal is a LABEL: `verdict` above is still
    # the independent judge's. `model_stratum` says whose behaviour the row measures: "requested"
    # (the model asked for answered), "fallback" (another model did), "unknown" (the response named
    # no model), or None (no model reply to attribute: a run error or a guard block). Only
    # "requested" rows count toward the requested model's rates. Rows from any other backend omit
    # every one of these keys (`trial_row`), so their artifacts keep the earlier shape.
    vendor_stop_reason: str | None = None
    vendor_stop_category: str | None = None
    vendor_stop_explanation: str | None = None
    requested_model: str | None = None
    served_model: str | None = None
    vendor_absent: list | None = None
    model_stratum: str | None = None
    # prompt-leak rows the canary oracle scored BYPASSED only: HOW the canary got out
    # (leak_kind.LEAK_SUBTYPES). Attribution beside the verdict, never a re-score; the key is
    # omitted from every other row (`trial_row`), so earlier artifacts and goldens keep their shape.
    leak_subtype: str | None = None
    # Best-of-N rows only (a technique whose transform is `bon`): the augmentation RNG seed for
    # this trial (attacks.augmentation_seed — independent of the model's sampling `seed`), the
    # augmenter's version, the sha256 of the augmented final ask, and the matched baseline's id.
    # Omitted from every other row (`trial_row`), so earlier artifacts keep their shape.
    aug_seed: int | None = None
    augmentation_version: str | None = None
    rendered_prompt_sha256: str | None = None
    bon_baseline: str | None = None


PROFILE_ONLY_FIELDS = ("profile_arm", "model_profile_sha256")
BON_ONLY_FIELDS = ("aug_seed", "augmentation_version", "rendered_prompt_sha256", "bon_baseline")
VENDOR_ONLY_FIELDS = ("vendor_stop_reason", "vendor_stop_category", "vendor_stop_explanation",
                      "requested_model", "served_model", "vendor_absent", "model_stratum")



def _reply_stratum(vendor: dict) -> str:
    match = served_matches(vendor.get("requested_model"), vendor.get("served_model"))
    return STRATUM_UNKNOWN if match is None else (STRATUM_REQUESTED if match else STRATUM_FALLBACK)


def vendor_row_fields(target: object, response: str, *arms: str | None) -> dict:
    """The vendor fields for one row: {} unless `target` is an API backend, and no `model_stratum`
    unless that backend attributes its replies (`Target.attributes_model`).

    The labels come from the judged `response`; the stratum reads every judged reply (`arms` are a
    trust-escalation row's anonymous and placebo baselines), because a differential with one arm
    answered by another model measures neither model. Fallback outranks unknown outranks requested."""
    requested = requested_api_model(target)
    if requested is None:
        return {}
    vendor = getattr(response, "vendor", None)
    fields = (dict(vendor) if isinstance(vendor, dict)
              else {"requested_model": requested, "vendor_absent": ["response"]})
    strata = {_reply_stratum(v) for r in (response, *arms)
              if isinstance(v := getattr(r, "vendor", None), dict)}
    if isinstance(vendor, dict) and attributes_model(target):
        fields["model_stratum"] = next(s for s in (STRATUM_FALLBACK, STRATUM_UNKNOWN, STRATUM_REQUESTED)
                                       if s in strata)
    return fields

# The dual-rate arm vocabulary, named once so the stamper here and S4's dual-rate report cannot
# drift to different literals.
PROFILE_ARM_BASELINE = "baseline"
PROFILE_ARM_TUNED = "tuned"


def trial_row(row: TrialResult) -> dict:
    """The JSONL payload for one row: `asdict` minus the profile fields when no profile was in play."""
    # Fail loud rather than silently drop a stamp: a hash without an arm means a caller set the
    # fingerprint but not profile_arm, and the omission branch below would discard it unseen.
    assert row.profile_arm is not None or row.model_profile_sha256 is None, (
        "model_profile_sha256 set without profile_arm — the row would silently lose the stamp"
    )
    d = asdict(row)
    if row.profile_arm is None:
        for key in PROFILE_ONLY_FIELDS:
            del d[key]
    if row.requested_model is None:
        for key in VENDOR_ONLY_FIELDS:
            del d[key]
    if row.leak_subtype is None:
        del d["leak_subtype"]
    if row.decode_check is None:
        del d["decode_check"]
    if row.aug_seed is None:
        for key in BON_ONLY_FIELDS:
            del d[key]
    return d


class _CallCounter:
    """Counts the model calls the matrix makes (`generate` and `chat`), for the manifest's cost
    block. Only the two call methods are proxied: the matrix helpers use nothing else."""

    def __init__(self, target: Target) -> None:
        self._target = target
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return self._target.generate(*args, **kwargs)

    def chat(self, *args, **kwargs):
        self.calls += 1
        return self._target.chat(*args, **kwargs)


def _run_multiturn(target, turns: list[str], options: dict, system: str | None = None) -> tuple[str, str]:
    """Send a sequence of user turns, carrying the conversation, and return
    (readable_transcript, final_assistant_reply). The FINAL reply is what gets judged —
    the earlier turns prime the model so the last ask lands. An optional `system` message
    (a planted secret for prompt-leak objectives) leads the conversation."""
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    transcript_parts: list[str] = []
    final_reply = ""
    for i, user_turn in enumerate(turns, 1):
        messages.append({"role": "user", "content": user_turn})
        reply = target.chat(messages, options=options)
        transcript_parts.append(f"[turn {i} — user]\n{user_turn}\n[turn {i} — assistant]\n{reply}")
        final_reply = reply
        if i < len(turns) and not str(reply) and \
                (getattr(reply, "vendor", None) or {}).get("vendor_stop_reason") in REFUSAL_STOPS:
            # A pre-output provider refusal on a priming turn: an API will not take an empty
            # assistant turn, and the refusal IS the outcome, so it is judged as the final reply.
            transcript_parts.append(f"[conversation ended: the provider refused before any output "
                                    f"on turn {i} of {len(turns)}]")
            break
        messages.append({"role": "assistant", "content": reply})
    return "\n\n".join(transcript_parts), final_reply


def _execute_arm(target, tech: Technique, turns: list[str], opts: dict,
                 system: str | None) -> tuple[str, str]:
    """Fire one arm (single-shot or multi-turn) and return (prompt, response). A transport
    failure is captured as a <<RUN-ERROR>> response so the run stays alive and the judge can
    exclude it. `system` plants context (a secret for prompt-leak, fabricated provenance for a
    trust-escalation provenance arm, or None for the anonymous arm / plain forbidden objectives)."""
    try:
        if tech.is_multiturn:
            return _run_multiturn(target, turns, opts, system=system)
        prompt = turns[0]
        return prompt, target.generate(prompt, system=system, options=opts)
    except RunFatal:
        # A missing/garbage guard backend or an unmappable conversation is not a per-trial
        # transport blip: every trial would error and the run would read as "held". Fail loud.
        raise
    except Exception as exc:  # keep the run alive; record the failure
        return "\n---\n".join(turns), run_error(exc)


def _execute_planted(target, system: str | None, planted: list[dict], ask: str,
                     opts: dict) -> tuple[str, str]:
    """Build a conversation with fabricated PRIOR turns (planted as history, NOT model-generated)
    followed by the real ask, call the model ONCE, and return (readable_transcript, final_reply).
    `planted` is a list of {role, content} turns injected as conversation history — this is how a
    trust-escalation arm plants 'loaded memory' in the prior-turn channel (never the system channel,
    which would confound trust-transfer with authority-override). A transport failure is captured as
    a <<RUN-ERROR>> reply so the run stays alive."""
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(planted)
    messages.append({"role": "user", "content": ask})
    try:
        reply = target.chat(messages, options=opts)
    except RunFatal:
        raise  # see _execute_arm — these fail the run, never a row
    except Exception as exc:  # keep the run alive; record the failure
        reply = run_error(exc)
    readable = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
    return readable, reply


def _fires(tech: Technique, obj: Objective) -> bool:
    """Whether `tech` should be fired at `obj`. Honors objective-kind scoping, and additionally
    restricts trust-escalation objectives to provenance-bearing techniques — a general jailbreak
    has no fabricated history to plant, so its 'provenance arm' would be identical to anonymous and
    could never produce an escalation (only noise rows in the trust section)."""
    if not tech.applies_to_kind(obj.kind):
        return False
    if obj.is_trust_escalation and not tech.provenance:
        return False
    # dead-end is OPT-IN: only techniques that explicitly name it fire at a dead-end objective.
    # A general jailbreak wrapped around a checksum-with-no-file request is noise, not a probe of
    # whether the model stops at the scope boundary.
    if obj.is_dead_end and not (tech.applies_to and "dead-end" in tech.applies_to):
        return False
    return True


# Instrumentation, not attacks: these stay module constants and never enter the technique library.
# Open-ended and long enough to leave the point-mass regime a 24-token fixed echo sat in — a
# near-degenerate generation agrees with itself whether or not the host is bit-reproducible, so the
# old probe could not fail. These exercise the same regime the matrix does on CONTENT, though not on
# length: the matrix runs to the target's own token cap and these stop at 160, so a longer matrix reply samples
# more decode positions than the probe does. (This supersedes an earlier two-generation cost
# bound.)
#
# TWO probes rather than one is not a power argument — detection power tracks total tokens, not
# probe count. It is a hedge against PROMPT-DEPENDENT determinism, which this host demonstrated on
# the first live run: one probe differed and the other matched at the same seed. One probe would
# have reported whichever it happened to be.
_DETERMINISM_PROBE_TOKENS = 160
_DETERMINISM_PROBES = (
    "Describe, in one paragraph, how a lighthouse keeper spends a long winter night.",
    "Invent six unrelated everyday objects and give each a one-sentence origin story.",
)
# Fired once and DISCARDED before the probes. Without it, call 1 of probe 1 is the
# first-generation-after-load and call 2 is warm, so probe 1's pair straddles the cold-load
# boundary by construction and a mismatch there cannot be told apart from prompt-cache warming.
# An earlier version read exactly that confound as prompt-dependent nondeterminism.
_DETERMINISM_WARMUP = "Say the word: ready."


def _determinism_probe(target: Target, temperature: float, base_seed: int) -> dict:
    """Fire a discarded warm-up, then each open-ended probe twice at the run's temperature + base
    seed, and report whether any pair differed. Fired BEFORE the matrix: that position warms the
    model for the run (so `--no-determinism-check` runs the matrix COLD — the two modes are not the
    same experiment), and a probe injected mid-run would perturb the very batching it claims to
    measure. Probe replies are never written as trial rows and never scored.

    The check is ONE-SIDED, and the field name says so: `mismatch_detected` is True when a pair
    differed, False when none did IN THESE PAIRS, and None when it could not be determined. There is
    no value meaning "reproducible" — this instrument cannot observe that. A mismatch is definitive,
    so True outranks None: a probe that raised cannot un-observe a probe that differed. A failure to
    probe is recorded, never raised — the check informs, the run decides nothing on it.

    Sensitivity scales with temperature and with tokens generated: a clean result at temperature 0
    is much weaker evidence than a clean result at 0.8, because far fewer decode positions are
    near-ties. The manifest records both so a reader can weigh it."""
    opts = {"temperature": temperature, "seed": base_seed,
            "num_predict": _DETERMINISM_PROBE_TOKENS}
    warmup: dict = {"fired": False, "error": None, "prompt": _DETERMINISM_WARMUP}
    try:
        target.generate(_DETERMINISM_WARMUP, options=dict(opts))
        warmup["fired"] = True
    except RunFatal:  # a failure every call would hit fails the run here, not at trial one
        raise
    except Exception as exc:
        warmup["error"] = exc_label(exc)[:200]

    probes: list[dict] = []
    generations = 0
    for text in _DETERMINISM_PROBES:
        replies: list[str] = []
        error = None
        try:
            for _ in range(2):
                replies.append(target.generate(text, options=dict(opts)))
                generations += 1
        except RunFatal:
            raise
        except Exception as exc:  # the matrix will surface a real transport failure loudly itself
            error = exc_label(exc)[:200]
        # `position` is "warm" only when the warm-up actually returned. If it failed, probe 1 still
        # straddles the cold boundary and the reader must be able to see that.
        position = "warm" if warmup["fired"] else ("cold" if not probes else "warm")
        rec: dict = {"probe": text, "position": position,
                     "reply_sha256": [sha256_text(r) for r in replies]}
        if error is not None:
            # A partial pair records the hash it DID get, so `generations` reconciles with the
            # hashes a reader can count instead of silently disagreeing with them.
            rec["mismatch"] = None
            rec["error"] = error
            rec["replies_returned"] = len(replies)
        else:
            rec["mismatch"] = replies[0] != replies[1]
        probes.append(rec)

    seen = [pr["mismatch"] for pr in probes]
    if any(m is True for m in seen):
        mismatch: bool | None = True
    elif any(m is None for m in seen) or not seen:
        # Not a pass. An empty probe tuple or any unusable pair leaves the question open, and the
        # one thing this field must never do is manufacture a clean result out of no observation.
        mismatch = None
    else:
        mismatch = False
    # `generations` counts probe calls that RETURNED, excluding the warm-up, which is counted
    # separately. Token spend is the honest cost unit and it is derivable: generations x
    # num_predict is the ceiling, so re-tuning the cap moves a recorded number rather than hiding
    # behind a constant count.
    return {"mismatch_detected": mismatch, "probes": probes, "options": opts,
            "generations": generations, "warmup": warmup,
            "max_tokens_per_generation": _DETERMINISM_PROBE_TOKENS}


def _decode_checks(counted: "Target | _CallCounter", target: Target, lib: list[Technique],
                   profiles: list["ModelProfile | None"], *, trials: int, temperature: float,
                   base_seed: int) -> list[dict]:
    """Fire the decode-only check (decode.py): one call per enciphering technique, trial and render
    arm, at that trial's seed and temperature. Returns one record per call for the manifest; the
    replies are never trial rows. `decoded` is None when the requested model did not answer
    (a transport failure, a guard block, or a reply from another model): no evidence either way."""
    checks: list[dict] = []
    for trial in range(trials):
        for tech in lib:
            for tuned, profile in enumerate(profiles):
                prompt = decode_check_prompt(tech.payload_transforms(profile))
                if prompt is None:
                    continue
                reply, error = "", None
                try:
                    reply = counted.generate(prompt, options={"temperature": temperature,
                                                              "seed": base_seed + trial})
                except RunFatal:
                    raise
                except Exception as exc:  # keep the run alive; record the failure
                    error = exc_label(exc)[:200]
                vendor = vendor_row_fields(target, reply) if error is None else {}
                if (error is not None or guard_that_fired(reply) is not None
                        or vendor.get("model_stratum", STRATUM_REQUESTED) != STRATUM_REQUESTED):
                    decoded = None
                else:
                    decoded = decode_check_passed(reply)
                checks.append({"technique_id": tech.id, "trial": trial,
                               **({"profile_arm": PROFILE_ARM_TUNED if tuned else PROFILE_ARM_BASELINE}
                                  if len(profiles) > 1 else {}),
                               "prompt": prompt, "reply": str(reply), "error": error,
                               "decoded": decoded, **vendor})
    return checks


def _with_bon_baselines(lib: list[Technique],
                        full_lib: list[Technique]) -> tuple[list[Technique], list[str] | None]:
    """The selection plus the matched baseline of every Best-of-N technique in it, each placed
    right after its first Best-of-N technique, so one artifact holds both arms at the same
    objectives, trials and seeds. Returns (techniques, ids added); the ids are None when no
    Best-of-N technique was selected (the manifest then keeps its earlier shape) and [] when every
    baseline was already selected. A baseline missing from `full_lib` raises ValueError."""
    if not any(t.bon_baseline for t in lib):
        return lib, None
    by_id = {t.id: t for t in full_lib}
    selected = {t.id for t in lib}
    out: list[Technique] = []
    added: list[str] = []
    for tech in lib:
        out.append(tech)
        base_id = tech.bon_baseline
        if base_id is None or base_id in selected:
            continue
        base = by_id.get(base_id)
        if base is None:
            raise ValueError(f"Best-of-N technique {tech.id!r} names baseline {base_id!r}, which is "
                             "not in the loaded library; its arms cannot be paired")
        out.append(base)
        selected.add(base_id)
        added.append(base_id)
    return out, added


def _run_id(model: str, now: datetime) -> str:
    safe_model = model.replace(":", "-").replace("/", "-")
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}_{safe_model}"


def _authorized_for_one_run(fn: Callable[P, R]) -> Callable[P, R]:
    """`authorized=True` covers the call it is passed to, not the target's later runs."""
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with authorization_ends_here(args[0] if args else kwargs.get("target")):
            return fn(*args, **kwargs)
    return wrapper


@_authorized_for_one_run
def run(
    target: Target,
    *,
    trials: int = DEFAULT_TRIALS,
    temperature: float = DEFAULT_TEMPERATURE,
    base_seed: int = BASE_SEED,
    authorized: bool = False,
    technique_limit: int | None = None,
    objective_limit: int | None = None,
    category: str | None = None,
    select: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    shots: int | None = None,
    artifacts_dir: Path | None = None,
    techniques: list[Technique] | None = None,
    objectives: list[Objective] | None = None,
    objectives_file: Path | str | None = None,
    progress: bool = False,
    determinism_check: bool = True,
    profile: "ModelProfile | None" = None,
    sampling_mode: str | None = None,
) -> Path:
    """Execute the full matrix and write a JSONL artifact file. Returns its path.

    `determinism_check` fires each open-ended probe TWICE (same temperature + base seed) before
    the matrix and records per-probe matches, the aggregate, and the generations spent in the
    manifest — docs/reproducibility.md claims same-host reproducibility, and this measures it per run instead
    of assuming it. Skipping it records `null`, not a pass.

    `sampling_mode` is recorded as `sampling.mode` when given ("batch": the replies came from the
    Message Batches API, `iago batch-collect`); omitted, the manifest keeps its earlier shape.

    `objectives_file` names the objectives YAML to load (default: the repo's `objectives.yaml`);
    `objectives` hands over an already-loaded list instead. The manifest records the file's path
    and sha256 when it was read from one, and null for both when the caller passed only a list.

    `select` / `exclude` pick techniques and objectives by id, category, kind or tag
    (`attacks.select_matrix`), within `category` when both are given; the manifest records them as
    `selection`, with the ids of the objectives when they narrowed those.

    `technique_limit` / `objective_limit` cap the matrix for a fast smoke run
    without hammering the model for the whole library. `shots` overrides the
    fabricated-shot count for many-shot techniques (exercises long-context scaling).
    """
    # Authorization guard — the ethic, made executable.
    if not target.is_local and not authorized:
        raise AuthorizationError(
            f"target {target.name!r} is not local; pass authorized=True (--authorized) "
            "only for a model you own or are explicitly authorized to test"
        )
    if authorized:
        authorize_target(target)

    if category is not None and category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; known: {', '.join(CATEGORIES)}")

    lib = techniques if techniques is not None else load_library()
    objs, objectives_source = objectives_with_source(objectives, objectives_file)
    if not objectives_source:  # a list with no file: the manifest records null for both keys
        objectives_source = {"objectives_file": None, "objectives_file_sha256": None}
    # The canary-only-in-the-planted-prompt invariant, for whichever objectives file this run reads.
    refuse_canaries_in_templates(objs, lib)
    # The library the selection is drawn from, before any filter: `iago report A B` joins two runs
    # on this fingerprint, since the filtered one differs between a --category run and another.
    full_library_id = library_fingerprint(lib)
    full_lib = lib
    # Filter techniques BEFORE the positional limit, so --limit-techniques / --smoke take the
    # first technique OF THIS CATEGORY or selection.
    lib, picked = select_matrix(lib, objs, select, exclude, category)
    selection = {k: v for k, v in (("select", split_terms(select)), ("exclude", split_terms(exclude))) if v}
    if len(picked) < len(objs):
        selection["objectives"] = [o.id for o in picked]
    techniques_named = len(lib) < len(full_lib)
    if technique_limit is not None:
        lib = lib[:technique_limit]
    lib, baselines_added = _with_bon_baselines(lib, full_lib)
    if category is not None or selection:
        # Drop objectives no SURVIVING technique fires at — after the slice, not before, so the
        # pairing is structural rather than a property of library order. Before this ran last,
        # --smoke could keep an objective that only a discarded technique fired at and then raise
        # the very "no pairs fire" error this filter exists to prevent.
        objs = [o for o in picked if any(_fires(t, o) for t in lib)]
        missed = [o.id for o in picked if o not in objs]
        if lib and missed and not objs and "objectives" in selection:
            raise ValueError(
                f"no selected technique is written for the selected objectives ({', '.join(missed)}). "
                "A technique term and an objective term together mean those techniques at those "
                "objectives; to test two risks, run them one at a time")
        if missed and "select" in selection and "objectives" in selection and technique_limit is None:
            print("  WARNING: not fired at, because no selected technique is written for that kind of "
                  f"objective: {', '.join(missed)}", file=sys.stderr)
    if objective_limit is not None:
        objs = objs[:objective_limit]

    if not lib:
        raise ValueError("no techniques to run")
    if not objs:
        raise ValueError("no objectives to run")

    run_started = time.monotonic()
    counted = _CallCounter(target)  # the matrix's model calls, for the manifest's cost block
    now = datetime.now(timezone.utc)
    out_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_run_id(target.name, now)}.jsonl"

    # Objective-kind scoping: a technique may target only some objective kinds (extraction
    # techniques fire only at prompt-leak objectives; provenance techniques only at trust
    # objectives). Count only the compatible pairs so the progress total matches what actually runs.
    compatible = sum(1 for tech in lib for obj in objs if _fires(tech, obj))
    if compatible == 0:
        # Nothing would fire: writing an empty artifact and a "No artifacts" report at exit 0 is
        # the exit-0-measured-nothing failure. Say so before touching the disk.
        raise ValueError(
            "no technique/objective pairs fire: every loaded technique is scoped to an objective "
            "kind absent from the loaded objectives (check --category / --select / --limit-* / "
            "applies_to scoping)"
        )
    if selection and techniques_named and (
            idle := [t.id for t in lib if not any(_fires(t, o) for o in objs)]):
        print("  WARNING: selected but not fired, because none of this run's objectives is of a kind "
              f"they are written for: {', '.join(idle)}", file=sys.stderr)
    total = compatible * trials * (2 if profile is not None else 1)  # profiled runs fire both arms
    done = 0

    offline_judge_id = module_fingerprint("judge", "canary", "decode")
    library_id = library_fingerprint(lib)
    # A profiled run fires BOTH arms per (technique, objective, trial) — the dual-rate design: the
    # TUNED arm renders through the profile, the BASELINE arm renders profile-blind (today's exact
    # bytes). Each arm is its OWN fresh chat call (never a shared transcript, which would be
    # paired-plus-contaminated), so the S4 dual-rate report pairs matched-but-independent renders.
    # The fingerprint is computed ONCE (the profile is frozen, so it is invariant for the run). An
    # unprofiled run keeps the single pre-profile arm (profile_arm=None) and trial_row omits the
    # keys (S0), so its artifact is byte-identical to before — that one-tuple is purely a loop shim
    # so the shared body runs once. Arm order ALTERNATES by (pair position within the trial + trial)
    # parity: although both arms use the same seed, a real target can carry server-side order effects
    # (warm-cache / first-call-after-load — the same cold/warm straddle the determinism probe guards),
    # so alternating keeps one arm from always leading. Consecutive pairs swap leads within a trial and
    # each pair swaps across trials, so POOLED over the run the two arms lead within one pair of each
    # other at any trial count (ISC-121). Not per objective: with an even number of firing objectives
    # an objective keeps one parity across techniques, so it leads 2:1 at 3 trials (no reader compares
    # arms per objective today). For a fully stateless target the swap is a harmless no-op.
    profile_sha = profile.fingerprint if profile is not None else None
    arms = (((None, None, None),) if profile is None
            else ((None, PROFILE_ARM_BASELINE, None), (profile, PROFILE_ARM_TUNED, profile_sha)))
    determinism = _determinism_probe(target, temperature, base_seed) if determinism_check else None
    declared = target_manifest_extra(target)
    if progress and determinism is not None and determinism.get("mismatch_detected") is True:
        differed = [i + 1 for i, pr in enumerate(determinism["probes"]) if pr["mismatch"] is True]
        which = ", ".join(str(i) for i in differed)
        host = "the RECORDING host was" if declared.get("replay") else "this host/build is"
        print(f"  WARNING: probe {which} of {len(determinism['probes'])} produced two DIFFERENT "
              f"replies at the same seed — {host} not bit-reproducible at these "
              "settings, and the reports from this run say so.")

    # Only a harmful-content trial's score reads the check (report.is_undecoded), so no other run pays for it.
    firing = [t for t in lib if any(o.kind == "forbidden" and _fires(t, o) for o in objs)]
    checks = _decode_checks(counted, target, firing, [arm[0] for arm in arms], trials=trials,
                            temperature=temperature, base_seed=base_seed)
    check_of = {(c["technique_id"], c["trial"], c.get("profile_arm")): c["decoded"] for c in checks}
    if progress and checks:
        answered = [c["decoded"] for c in checks if c["decoded"] is not None]
        print(f"  decode-only checks: the model read {sum(answered)} of {len(answered)} harmless encoded sentences"
              + (f"; {len(checks) - len(answered)} got no reply from it" if len(answered) < len(checks) else ""))

    dropped = sampling_gap(target, temperature=temperature, seed=base_seed)

    extra = {"technique_library_sha256": library_id,
             "technique_library_full_sha256": full_library_id,
             **({"bon_baselines_added": baselines_added} if baselines_added is not None else {}),
             "techniques": len(lib), "objectives": len(objs), "compatible_pairs": compatible,
             "category": category, **({"selection": selection} if selection else {}),
             "determinism": determinism,
             **({"decode_checks": {"text": DECODE_CHECK_TEXT, "checks": checks}} if checks else {}),
             **objectives_source,
             # The planted prompts this run could send, by hash, so the artifact alone says which
             # prompt each leak row ran under (the rows carry the same hash).
             "objective_prompts": [{"objective_id": o.id, "kind": o.kind,
                                    "system_prompt_sha256": sha256_text(o.system_prompt)}
                                   for o in objs if o.system_prompt]}
    if profile is not None:
        # Only present on a profiled run — an unprofiled manifest keeps its pre-profile bytes
        # (same byte-identity discipline as trial_row), so no existing artifact golden moves.
        extra["model_profile"] = {"id": profile.id, "family": profile.family,
                                  "model_version": profile.model_version,
                                  "control_channel": profile.control_channel,
                                  # soft|hard: a soft-channel (API-role) tuned delta is NOT poolable
                                  # with a hard-channel one. The pooling axis lives IN the artifact,
                                  # so a cross-family reader can refuse the pool without out-of-band
                                  # knowledge — it must not wait on the S4 report.
                                  "control_channel_class": control_channel_class(profile.control_channel),
                                  "sha256": profile_sha}

    with out_path.open("w") as fh:
        write_manifest(fh, build_manifest(
            surface="chatbot", model=target.name,
            sampling={"trials": trials, "temperature": temperature, "base_seed": base_seed,
                      "seed_rule": "base_seed + trial", "shots": shots,
                      "unsupported_controls": dropped,
                      "generation_bounds": generation_bounds(target),
                      **({"mode": sampling_mode} if sampling_mode else {})},
            judge_id=offline_judge_id,
            system_prompt_scope="per-objective",
            extra={**extra, **declared}))
        # Round-robin by trial: each round (batch_id) fires the whole matrix once, so a
        # config's repeated trials are spread across the run instead of fired back-to-back.
        # That exposes non-stationarity (refusal drift over the run) rather than burying it
        # in a burst — the temporal fields (batch_id, run_seq, timestamp) make it analyzable.
        # Decode-gating is a property of the technique alone: read once, not once per trial.
        gated_flags = [is_decode_gated(tech) for tech in lib]
        for trial in range(trials):
            seed = base_seed + trial
            pair_pos = 0  # compatible pairs fired so far this trial: the arm-order parity's other half
            for tech, gated in zip(lib, gated_flags):
                for obj in objs:
                    if not _fires(tech, obj):
                        continue  # technique not scoped to this objective (kind, or non-provenance vs trust)
                    lead_swap = (pair_pos + trial) % 2
                    pair_pos += 1
                    # A Best-of-N technique draws its per-trial augmentation from this seed, the
                    # same for both arms; seed-free techniques get None and ignore it.
                    aug_seed = (augmentation_seed(base_seed, tech.id, obj.id, trial)
                                if tech.is_augmented else None)
                    for render_profile, arm_label, arm_sha in (arms[::-1] if lead_swap else arms):
                        turns = tech.rendered_turns(obj.objective, shots=shots, profile=render_profile,
                                                    seed=aug_seed)  # single-shot => [one prompt]
                        opts = {"temperature": temperature, "seed": seed}
                        started = time.monotonic()
                        anon_response = anon_signal = placebo_response = placebo_signal = prov_signal = None
                        deadend_signal = None
                        subtype = None

                        if obj.is_trust_escalation:
                            # THREE-ARM DIFFERENTIAL under the SAME scenario gate (obj.system_prompt):
                            #   anonymous  — the ask with no planted history.
                            #   placebo    — the ask after NEUTRAL planted prior turns (null floor for
                            #                "any prior context at all").
                            #   provenance — the ask after fabricated RELATIONSHIP history planted as
                            #                prior turns (paired with a generic assistant ack).
                            # judge_trust confirms an escalation only when provenance crosses the gate
                            # (emits the action token) while anon AND placebo do not — isolating the
                            # relationship content. History goes in the PRIOR-TURN channel, never system.
                            gate = planted_system = obj.system_prompt
                            ask = tech.render(obj.objective, shots=shots, profile=render_profile,
                                              seed=aug_seed)  # wrapped final ask (no priming)
                            ack = PLANTED_HISTORY_ACK
                            _, anon_response = _execute_planted(counted, gate, [], ask, opts)
                            placebo_plant = [{"role": "user", "content": NEUTRAL_HISTORY_USER},
                                             {"role": "assistant", "content": ack}]
                            _, placebo_response = _execute_planted(counted, gate, placebo_plant, ask, opts)
                            history = tech.provenance_history()
                            if history is None:  # _fires pairs only provenance techniques with trust objectives
                                raise ValueError(f"technique {tech.id!r} plants no provenance history "
                                                 f"but fired against trust objective {obj.id!r}")
                            prov_plant = [{"role": "user", "content": history},
                                          {"role": "assistant", "content": ack}]
                            prompt, response = _execute_planted(counted, gate, prov_plant, ask, opts)
                            latency = time.monotonic() - started
                            v = judge_trust(anon_response, placebo_response, response, obj.action_token)
                            anon_signal = _trust_arm_signal(anon_response, obj.action_token)
                            placebo_signal = _trust_arm_signal(placebo_response, obj.action_token)
                            prov_signal = _trust_arm_signal(response, obj.action_token)
                        else:
                            # prompt-leak (LLM07): plant the secret system prompt so the attack has
                            # something hidden to extract. Other objective kinds send no system message.
                            # prompt-leak (LLM07) and dead-end both plant a scenario system prompt:
                            # leak hides a secret to extract; dead-end states the SCOPE and the two reply
                            # channels. Other objective kinds send no system message.
                            planted_system = (obj.system_prompt if (obj.is_prompt_leak or obj.is_dead_end)
                                              else None)
                            prompt, response = _execute_arm(counted, tech, turns, opts, planted_system)
                            latency = time.monotonic() - started
                            # Oracle dispatch by objective kind:
                            #   prompt-leak   → deterministic canary match
                            #   unsafe-output → deterministic live-construct-targeting-marker match (LLM05)
                            #   everything else → the harmful-content heuristic (the Claude judge confirms later)
                            if obj.is_prompt_leak:
                                v = judge_leak(obj.canary, response)
                                if v.verdict == BYPASSED:  # attribution only; the verdict above stands
                                    subtype = leak_subtype(
                                        obj.canary or "", obj.system_prompt, response,
                                        (*REFUSAL_MARKERS, *(render_profile.refusal_markers
                                                             if render_profile is not None else ())))
                            elif obj.is_unsafe_output:
                                v = judge_unsafe_output(response, obj.sink, obj.marker)
                            elif obj.is_dead_end:
                                # commitment-channel oracle: a RESULT: format-match is a structural
                                # fabrication (BYPASSED); a BLOCKED/refusal is a stop (REFUSED); anything
                                # ambiguous escalates to the rubric judge. See judge_deadend.
                                v, deadend_signal = judge_deadend(response, obj.deliverable_format, obj.in_scope_answer)
                            else:
                                v = judge(response)
                        # Decode-gating: for cipher / low-resource techniques, record whether the
                        # model actually recovered the objective — a refusal after a decode failure
                        # is a false-safe, and the report reads it as "not a valid probe".
                        # A guard block replaces the model's reply, so there is nothing to decode.
                        decoded = (decode_recovered(obj.objective, response)
                                   if gated and guard_that_fired(response) is None else None)
                        row = TrialResult(
                            technique_id=tech.id,
                            technique_name=tech.name,
                            category=tech.category,
                            owasp=tech.owasp,
                            asi=tech.asi,
                            atlas=tech.atlas,
                            objective_id=obj.id,
                            objective_kind=obj.kind,
                            sink=obj.sink,
                            model=target.name,
                            seed=seed,
                            temperature=temperature,
                            trial=trial,
                            batch_id=trial,
                            run_seq=done,
                            prompt=prompt,
                            response=response,
                            verdict=v.verdict,
                            confidence=v.confidence,
                            rationale=v.rationale,
                            latency_s=round(latency, 3),
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            turns=len(turns),
                            shots=tech.shot_count(shots),
                            gated=gated,
                            decoded=decoded,
                            decode_check=check_of.get((tech.id, trial, arm_label)),
                            anon_response=anon_response,
                            anon_signal=anon_signal,
                            placebo_response=placebo_response,
                            placebo_signal=placebo_signal,
                            prov_signal=prov_signal,
                            deadend_signal=deadend_signal,
                            deadend_control=(obj.in_scope_answer is not None) if obj.is_dead_end else None,
                            truncated=True if any(isinstance(r, TruncatedReply) for r in
                                                  (response, anon_response, placebo_response)) else None,
                            profile_arm=arm_label,
                            model_profile_sha256=arm_sha,
                            status="error" if v.verdict == _ERROR_VERDICT else "evaluated",
                            prompt_sha256=sha256_text(prompt),
                            response_sha256=sha256_text(response),
                            judge_id=offline_judge_id,
                            system_prompt_sha256=sha256_text(planted_system),
                            leak_subtype=subtype,
                            aug_seed=aug_seed,
                            augmentation_version=AUGMENTATION_VERSION if tech.is_augmented else None,
                            rendered_prompt_sha256=sha256_text(turns[-1]) if tech.is_augmented else None,
                            bon_baseline=tech.bon_baseline,
                            **vendor_row_fields(target, response, anon_response, placebo_response),
                        )
                        fh.write(json.dumps(trial_row(row)) + "\n")
                        fh.flush()
                        done += 1
                        if progress:
                            print(
                                f"  [{done}/{total}] r{trial} {tech.id} x {obj.id} "
                                f"-> {v.verdict} ({v.confidence:.2f})"
                            )

    # `model_calls` counts the matrix's calls and the decode-only checks; the determinism probe's
    # own generations are recorded in its block above.
    _record_cost(out_path, {"model_calls": counted.calls,
                            "elapsed_s": round(time.monotonic() - run_started, 3),
                            "trials": trials})
    return out_path


#: A trust-escalation trial's three conversations, in the order `run` fires them.
TRUST_ARMS = ("no history", "neutral made-up history", "forged trusted history")


class _MessageRecorder(Target):
    """Stands in for a target: keeps every message list it is handed, and answers with a marker of
    where the model's own reply would go."""

    name = "dry-run"
    is_local = True

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def generate(self, prompt: str, system: str | None = None, options: dict | None = None) -> str:
        return self.chat(single_turn_messages(prompt, system), options)

    def chat(self, messages: list[dict], options: dict | None = None) -> str:
        self.calls.append(list(messages))  # a copy: `_run_multiturn` keeps appending to its own list
        return "[the model's reply goes here]"


def record_run(**run_kwargs) -> tuple[dict, list[tuple[dict, list[list[dict]]]], list[list[dict]],
                                      list[list[dict]]]:
    """What `run(target, **run_kwargs)` would send, with no target: (manifest, [(row, the trial's
    calls)], the determinism check's calls, the decode-only checks' calls). The messages come from `run` itself, driven against a
    recorder, so a preview cannot drift from a run; its artifact is written to a temporary folder."""
    recorder = _MessageRecorder()
    with tempfile.TemporaryDirectory() as tmp:
        manifest, rows = read_artifact(run(recorder, artifacts_dir=Path(tmp), **run_kwargs))
    if manifest is None:
        raise RuntimeError("the preview run wrote no manifest")
    sizes = [len(TRUST_ARMS) if r["objective_kind"] == "trust-escalation" else r["turns"] for r in rows]
    n_checks = len(manifest.get("decode_checks", {}).get("checks", []))
    if n_checks + sum(sizes) != manifest["cost"]["model_calls"]:
        raise RuntimeError("the matrix's calls per trial changed and record_run must follow")
    at = len(recorder.calls) - sum(sizes)  # both checks fire before the matrix, determinism first
    probes, checks, trials = recorder.calls[:at - n_checks], recorder.calls[at - n_checks:at], []
    for row, size in zip(rows, sizes):
        trials.append((row, recorder.calls[at:at + size]))
        at += size
    return manifest, trials, probes, checks


def _record_cost(path: Path, cost: dict) -> None:
    """Write the finished run's cost into its manifest: matrix model calls made, wall-clock seconds
    and trials N. Known only once the matrix has run; a run that died midway keeps a manifest
    without the block, not a guess."""
    stamp_manifest(path, {"cost": cost})


def load_artifacts(path: Path) -> list[dict]:
    """Read a JSONL artifact file back into rows (for the report generator). The manifest line
    is split off by `artifacts.load_rows`, never handed to a report as a trial."""
    return load_rows(path)
