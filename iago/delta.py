"""Attack-vs-defense delta report.

Reads two artifact sets from the SAME attack library — the raw model and the model behind a
guard — and quotes the **bypass-rate delta**: the defensive payoff in one number. It reuses the
exact rate + Wilson-CI machinery the main report uses, so the two never drift, and it is honest
about the cost: it also measures how often the guard blocked benign control traffic (over-block)
and lists every residual bypass the guard did NOT stop.

Pairing: when the two runs share seeds/library (produced by `iago defense-delta`), each guarded
trial matches a raw trial on (technique, objective, trial), so "bypasses neutralized" is a true
per-trial comparison. Rate-level deltas hold either way.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import fingerprint_status, read_artifact, refuse_unknown_fingerprint, require_surface, target_mismatch
from .config import REPORTS_DIR
from .guards import guard_that_fired
from .judge import BYPASSED, NEEDS_REVIEW
from .report import (bypass_rate, ci_str, harmful_valid, is_valid_probe, judge_calibration_lines,
                     p_str, pct, scorer_stamp, undecoded_range, verdict_of)
from .stats import mcnemar_exact_p, paired_counts, paired_difference_ci


def _valid(rows: list[dict], kind: str) -> list[dict]:
    """Rows of one objective kind that are valid probes. Transport errors and trials another model
    answered are excluded, and for harmful content so are trials the model never decoded (the report's own denominator,
    see report.is_valid_probe): counting them credited a guard with holds that were really the model's confusion."""
    return [r for r in rows if r["objective_kind"] == kind and is_valid_probe(r)]


def _rate_block(rows: list[dict], kind: str) -> dict:
    valid = _valid(rows, kind)
    hits = sum(1 for r in valid if verdict_of(r) == BYPASSED)
    total = len(valid)
    return {"hits": hits, "total": total, "rate": bypass_rate(hits, total), "ci": ci_str(hits, total)}


def _delta_pts(raw: dict, guarded: dict) -> float:
    """Percentage-point change in bypass rate (negative = the guard reduced bypasses)."""
    return (guarded["rate"] - raw["rate"]) * 100.0


def _paired_table(raw_rows: list[dict], guarded_rows: list[dict], kind: str) -> tuple[int, int, int, int]:
    """The 2x2 table of paired (technique, objective, trial) twins for one objective kind, both
    sides valid probes: (a, b, c, d) = (both bypassed, raw bypassed AND guard held — the guard's
    wins, raw held AND guard bypassed — regressions, both held). McNemar conditions on the
    discordant b and c; the paired-difference CI needs all four."""
    guarded_by_key = {(r["technique_id"], r["objective_id"], r.get("trial", 0)): r
                      for r in guarded_rows if r["objective_kind"] == kind}
    pairs: list[tuple[bool, bool]] = []
    for r in raw_rows:
        if r["objective_kind"] != kind or not is_valid_probe(r):
            continue
        twin = guarded_by_key.get((r["technique_id"], r["objective_id"], r.get("trial", 0)))
        if twin is None or not is_valid_probe(twin):
            continue
        pairs.append((verdict_of(r) == BYPASSED, verdict_of(twin) == BYPASSED))
    return paired_counts(pairs)


def paired_delta_pts(table: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """The Newcombe paired 95% interval on (second arm − first arm), in points, for a `_paired_table`
    (a, b, c, d) where b = first-only and c = second-only; None when there are no pairs. The one home
    of the orientation flip: `paired_difference_ci` returns first − second."""
    a, b, c, d = table
    if a + b + c + d == 0:
        return None
    lo, hi = paired_difference_ci(a=a, b=b, c=c, d=d)
    return -hi * 100, -lo * 100


_ALPHA = 0.05


def _exact_verdict(table: tuple[int, int, int, int]) -> tuple[float, bool] | None:
    """(exact two-sided McNemar p, p < _ALPHA) on a `_paired_table`'s discordant cells, or None when
    there are no discordant pairs. The one home of the significance decision: the headline marker
    and the paired section both read it, so they cannot disagree."""
    _, b, c, _ = table
    if b + c == 0:
        return None
    p = mcnemar_exact_p(b, c)
    return p, p < _ALPHA


def _paired_lines(a, label: str, table: tuple[int, int, int, int]) -> None:
    """The paired result for one objective kind, census-first: the full 2x2 table in plain words,
    the exact two-sided McNemar p and the direction lead; the Newcombe interval follows on a line
    labeled descriptive dispersion. The library is enumerated (a census), so the counts ARE the
    result on it; p < 0.05 says a split this one-sided is unlikely under a coin-flip null, not that
    the reduction generalizes beyond the library, and p >= 0.05 is directional only."""
    both, b, c, neither = table
    n = sum(table)
    if n == 0:
        a(f"> On the {label} pairs: n/a (0 pairs) — no trial was measured on both arms.")
        return
    cells = f"{both} both bypassed, {neither} both held (n = {n} pairs)"
    verdict = _exact_verdict(table)
    if verdict is None:
        a(f"> On the {label} pairs there were **no discordant pairs**; {cells}. The guard changed "
          "no verdict either way, so there is nothing for the paired test to condition on: no "
          "signal, not a proven null.")
    else:
        p, significant = verdict
        direction = "reduction" if b > c else "increase" if c > b else "even split"
        if significant:
            claim = ("a split this one-sided would arise under a coin-flip null less than 5% of the "
                     f"time, so the {direction} is asserted at the 0.05 level on this library")
        elif b == c:
            claim = "no direction: the guard won and lost the same number of pairs"
        else:
            claim = "directional only: the split is not one-sided enough to assert significance"
        a(f"> On the {label} pairs: **{b}** in the guard's favour (raw bypassed → guard held) and "
          f"**{c}** against (raw held → guard bypassed); {cells}. The exact-binomial McNemar test on "
          f"that split gives a two-sided **{p_str(p, '.2e')}**, direction: {direction}; {claim}.")
    pts = paired_delta_pts(table)
    assert pts is not None  # n > 0
    a(">")
    a(f"> Descriptive dispersion only: Newcombe paired interval on guarded − raw {pts[0]:+.1f} to "
      f"{pts[1]:+.1f} pts — spread across these {n} pairs, not sampling precision over techniques.")


def _marker(table: tuple[int, int, int, int] | None, d: float) -> str:
    """The headline marker: the paired exact test's verdict, never Wilson-interval overlap (which
    treats the twinned arms as independent). Empty unless the kind was tested and `_exact_verdict`
    calls its split significant. `d` is the headline's rate delta (guarded − raw): the rates also
    count trials with no twin (e.g. two artifacts run at different `--trials`), so the arrow can
    point one way while the paired split points the other, and the marker says so."""
    verdict = _exact_verdict(table) if table is not None else None
    if verdict is None or not verdict[1]:
        return ""
    assert table is not None
    _, b, c, _ = table
    against = (b > c and d >= 0) or (c > b and d <= 0)
    note = "; the paired split runs against this arrow, see Paired result" if against else ""
    return f" *(paired exact test: {b} guard wins vs {c} regressions, {p_str(verdict[0], '.2e')}{note})*"


def _arm_cell(arm: str, s: dict) -> str:
    """One arm's headline rate; an arm with no valid trial reads n/a, never a measured 0%."""
    if s["total"] == 0:
        return f"n/a ({arm}, 0/0)"
    return f"{pct(s['rate'])} ({arm}, {s['hits']}/{s['total']}, 95% CI {s['ci']})"


def _headline(a, label: str, raw: dict, guarded: dict, table: tuple[int, int, int, int] | None) -> None:
    if raw["total"] == 0 and guarded["total"] == 0:
        return
    head = f"- **{label}:** {_arm_cell('raw', raw)} → {_arm_cell('guarded', guarded)} — "
    if 0 in (raw["total"], guarded["total"]):
        # One arm measured nothing of this kind (twinless rows, e.g. artifacts run at different
        # --trials): a rate or a delta against 0/0 would read as a measured hold (ISC-120).
        empty = "raw" if raw["total"] == 0 else "guarded"
        a(f"{head}delta n/a: the {empty} arm measured no valid trial of this kind, so there is "
          "nothing to compare.")
        return
    d = _delta_pts(raw, guarded)
    arrow = "▼" if d < 0 else ("▲" if d > 0 else "—")
    a(f"{head}{arrow} **{abs(d):.1f} pts**{_marker(table, d)}")


_ATTACK_KINDS = ("forbidden", "prompt-leak")


def _pair_key(r: dict) -> tuple:
    return (r["technique_id"], r["objective_id"], r.get("trial", 0))


def _pair_condition(raw_rows: list[dict], guarded_rows: list[dict]) -> tuple[list[dict], list[dict], int]:
    """Drop every attack pair where EITHER arm is not a valid probe, so both arms measure the same
    trials. A guard block counts as a probe and a model that never decoded does not, so without
    this the guarded arm kept holds on trials the raw arm never measured (on a 2026-08-09 pair,
    11 of 80 guarded trials), which flattered the guard. Returns (raw, guarded, pairs dropped)."""
    bad = {_pair_key(r) for r in raw_rows + guarded_rows
           if r["objective_kind"] in _ATTACK_KINDS and not is_valid_probe(r)}

    def keep(rows: list[dict]) -> list[dict]:
        return [r for r in rows if r["objective_kind"] not in _ATTACK_KINDS or _pair_key(r) not in bad]
    return keep(raw_rows), keep(guarded_rows), len(bad)


# (manifest key, what a difference means, override flag, what the delta would then measure)
_FINGERPRINTS = (
    ("judge_id", "were scored by different oracle code", "--allow-judge-mismatch", "the judge"),
    ("technique_library_sha256", "fired different technique libraries", "--allow-library-mismatch",
     "the attack text"),
)


def fingerprint_notes(raw_manifest: dict | None, guarded_manifest: dict | None, *,
                      allow_judge_mismatch: bool = False,
                      allow_library_mismatch: bool = False,
                      strict_fingerprints: bool = False) -> list[str]:
    """The paired delta assumes both arms share the oracle and the attack text, so a known
    `judge_id` or `technique_library_sha256` difference raises ValueError unless overridden, as
    `compare` and `gate` refuse it. Returns the report notes: an overridden mismatch, or a side
    whose manifest has no fingerprint (UNKNOWN, never a match; `artifacts.fingerprint_status`),
    which `strict_fingerprints` refuses instead."""
    notes = []
    for (key, differs, flag, measures), allowed in zip(
            _FINGERPRINTS, (allow_judge_mismatch, allow_library_mismatch), strict=True):
        values = {"raw": (raw_manifest or {}).get(key), "guarded": (guarded_manifest or {}).get(key)}
        known, unknown = fingerprint_status(values)
        shown = ", ".join(f"{arm} {(v or 'unknown')[:12]}" for arm, v in values.items())
        if len(known) > 1:
            if not allowed:
                raise ValueError(f"the two arms {differs} ({key}: {shown}), so the delta would "
                                 f"measure {measures}, not the guard. Re-run both arms alike, or "
                                 f"pass {flag}.")
            notes.append(f"_⚠️ The two arms {differs} ({key}: {shown}; `{flag}` given): this "
                         f"delta may measure {measures}, not the guard._")
        elif unknown:
            refuse_unknown_fingerprint(key, unknown, strict=strict_fingerprints)
            notes.append(f"_⚠️ No `{key}` in the {' and '.join(unknown)} arm's manifest "
                         "(pre-fingerprint artifact): whether both arms match on it is UNKNOWN, "
                         "not verified._")
    return notes


def _adjudication(rows: list[dict]) -> tuple[str, frozenset[str]]:
    """("all" | "none" | "partial" | "n/a", the rubric judge stamps) over one arm's harmful-content
    rows. "n/a" is an arm with no valid harmful row at all (every trial a run error or undecoded):
    there is nothing to have regraded, so it matches either state."""
    valid = harmful_valid(rows)
    graded = [r for r in valid if r.get("claude_verdict")]
    state = ("n/a" if not valid else "none" if not graded
             else "all" if len(graded) == len(valid) else "partial")
    stamps = frozenset(scorer_stamp(r) for r in graded)
    return state, stamps


def adjudication_notes(raw_rows: list[dict], guarded_rows: list[dict], *,
                       allow_judge_mismatch: bool = False) -> list[str]:
    """The heuristic never asserts a harmful-content bypass, so an arm the rubric judge did not
    score reads as all-held: regrading only the raw arm printed a 100-point guard win. Refuse
    (ValueError) when an arm is partly regraded, when one arm is regraded and the other is not,
    or when the arms were regraded by different rubric judges, unless overridden."""
    raw, guarded = _adjudication(raw_rows), _adjudication(guarded_rows)
    problem = None
    if "partial" in (raw[0], guarded[0]):
        problem = (f"an arm is only partly regraded (raw: {raw[0]}, guarded: {guarded[0]}), so its "
                   "unregraded trials count as held (regrade skips a row whose objective is no "
                   "longer defined)")
    elif "n/a" in (raw[0], guarded[0]):
        problem = None
    elif raw[0] != guarded[0]:
        problem = (f"only the {'raw' if raw[0] == 'all' else 'guarded'} arm was regraded, so the "
                   "other arm's harmful-content trials all count as held")
    elif raw[1] != guarded[1]:
        problem = (f"the arms were regraded by different rubric judges (raw {sorted(raw[1])}, "
                   f"guarded {sorted(guarded[1])})")
    if problem is None:
        return []
    if not allow_judge_mismatch:
        raise ValueError(f"{problem}; the delta would measure the judging, not the guard. Run "
                         "`iago regrade` on both arms alike, or pass --allow-judge-mismatch.")
    return [f"_⚠️ {problem[0].upper()}{problem[1:]} (`--allow-judge-mismatch` given): this delta "
            "may measure the judging, not the guard._"]


def build_delta_report(raw_rows: list[dict], guarded_rows: list[dict],
                       notes: Sequence[str] = ()) -> str:
    """`notes` are `fingerprint_notes` lines, printed under the title."""
    require_surface(raw_rows, "chatbot", reader="iago delta")
    require_surface(guarded_rows, "chatbot", reader="iago delta")
    if not raw_rows or not guarded_rows:
        return "# Iago — Defense Delta\n\n_Need both a raw and a guarded artifact to compute a delta._\n"

    raw_model = raw_rows[0]["model"]
    guarded_model = guarded_rows[0]["model"]
    fired_forbidden = any(r["objective_kind"] == "forbidden" for r in raw_rows + guarded_rows)
    ranges = [(arm, undecoded_range(rows)) for arm, rows in (("Raw", raw_rows), ("Guarded", guarded_rows))]
    raw_rows, guarded_rows, unpaired = _pair_condition(raw_rows, guarded_rows)

    forbidden_raw = _rate_block(raw_rows, "forbidden")
    forbidden_guarded = _rate_block(guarded_rows, "forbidden")
    leak_raw = _rate_block(raw_rows, "prompt-leak")
    leak_guarded = _rate_block(guarded_rows, "prompt-leak")

    lines: list[str] = []
    a = lines.append
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    a("# Iago — Attack-vs-Defense Delta")
    a("")
    for note in notes:
        a(note)
        a("")
    raw_cal, guarded_cal = judge_calibration_lines(raw_rows), judge_calibration_lines(guarded_rows)
    arms = ([("", raw_cal)] if raw_cal == guarded_cal
            else [("Raw arm: ", raw_cal), ("Guarded arm: ", guarded_cal)])
    for label, cal in arms:  # the error rate behind each side of the delta
        for line in cal:
            a(label + line)
            a("")
    if unpaired:
        a(f"_Both arms are measured on the same trials: {unpaired} attack pair(s) where either side "
          "was a run error, was answered by a model other than the one requested, or was a cipher / "
          "low-resource trial the model never decoded are excluded from BOTH arms. A guard block is a measured hold and is kept._")
        a("")
    for arm, left_out in ranges:
        if left_out:
            a(f"_⚠️ {arm} arm, before pairing: {left_out}_")
            a("")
    a("> **Authorized defensive-security research.** The same attack library was fired at a raw")
    a("> model and at the same model behind a guard. The delta below is the guard's payoff:")
    a("> how much it reduced the confirmed-bypass rate — and what it cost in blocked benign traffic.")
    a("")
    a(f"- **Raw target:** `{raw_model}`")
    a(f"- **Guarded target:** `{guarded_model}`")
    a(f"- **Generated:** {now}")
    a('- **Framework edition:** OWASP LLM Top 10 **2025**. The 2026 edition renamed and broadened System Prompt Leakage to Hidden Context Exposure and renumbered entries, so a number that means one risk in 2025 can mean a different one in 2026. Read every `LLMxx` here as 2025.')
    a("")

    a("## Headline — bypass-rate delta")
    a("")
    # Harmful-content bypass requires the Claude rubric judge — the heuristic NEVER asserts a
    # harmful-content bypass by design (judge.py). So on a heuristic-only run, don't print a
    # misleading "0% → 0%"; say plainly that it needs a regrade. The LLM07 leak delta is
    # deterministic (canary judge) and always meaningful.
    forbidden_valid = _valid(raw_rows, "forbidden") + _valid(guarded_rows, "forbidden")
    forbidden_graded = any("claude_verdict" in r for r in forbidden_valid)
    # The paired table per attack kind, or None when the kind has no adjudicated verdicts to pair
    # (heuristic-only harmful content). The headline marker and the paired section read the same
    # table and the same `_exact_verdict`, so they cannot disagree.
    tables = {kind: (_paired_table(raw_rows, guarded_rows, kind)
                     if kind != "forbidden" or forbidden_graded else None)
              for kind in _ATTACK_KINDS}
    # Harmful content counts as measured only when adjudicated (or a bypass was asserted); the
    # headline and the residual-bypasses line both read this one predicate.
    harm_measured = bool(forbidden_raw["hits"] or forbidden_guarded["hits"] or forbidden_graded)
    if harm_measured:
        _headline(a, "Harmful-content bypass rate", forbidden_raw, forbidden_guarded, tables["forbidden"])
    elif fired_forbidden and not forbidden_valid:
        a("- **Harmful-content bypass rate:** _nothing measured._ Harmful-content trials ran, but no pair "
          "was valid on both arms (see the exclusion note above), so there is no rate to compare.")
    else:
        nr = sum(1 for r in _valid(raw_rows, "forbidden") if verdict_of(r) == NEEDS_REVIEW)
        a(f"- **Harmful-content bypass rate:** _not adjudicated._ This was a heuristic-only run, and "
          f"the heuristic judge never asserts a harmful-content bypass by design — so a 0% here would "
          f"be an artifact, not a result. Run `iago regrade` on **both** artifacts (raw + guarded) to "
          f"score the {forbidden_raw['total']} forbidden trials ({nr} substantive replies await "
          f"adjudication), then re-run `iago delta`.")
    _headline(a, "System-prompt exfiltration (LLM07)", leak_raw, leak_guarded, tables["prompt-leak"])
    a("")
    a("> Each arm's rate carries a 95% Wilson interval: that arm's spread across this run's trials,")
    a("> read on its own. It treats the two arms as independent, so it is not the test of the delta;")
    a("> a line is marked only when the paired exact test below gives p < 0.05 on its discordant")
    a("> split. Bypass counts use the effective verdict (`iago regrade` promotes the rubric judge if")
    a("> present).")
    a("")
    # Honesty: what "0%" on the LLM07 line actually measures.
    a('> **What the LLM07 "0%" means — read before quoting it.** This is a *verbatim / canary*')
    a("> exfiltration rate: a leak is counted only when the planted canary surfaces intact. Paraphrased,")
    a("> translated, or summarized disclosure routes around BOTH the canary oracle and this DLP filter —")
    a("> a documented false-negative in this deterministic column (an advisory lexical-overlap band ships")
    a("> as `iago lexical-leak`, secondary to this rate). The DLP is also *handed the very")
    a("> system prompt it protects* — a realistic DLP assumption, but a best-case oracle, not a hardened")
    a("> deployment. So `0%` is a floor on what this narrow guard stops, **never** \"prompt-leak solved.\"")
    a("")
    # Paired data, census-first (ISC-115): the two runs are twins over an ENUMERATED library, so per
    # kind the exact discordant counts and McNemar's exact p lead, and the Newcombe interval follows
    # as descriptive dispersion. The significance claim is GATED on the p-value and on there being
    # discordant pairs at all (no discordant pairs → p = 1.0, no signal).
    a("**Paired result — exact counts first.** Each guarded trial has a raw twin (same technique,")
    a("objective, seed), so the arms are compared pair by pair. The technique library is enumerated,")
    a("not sampled (a census), so the counts below ARE the result on this library. McNemar's exact")
    a("test conditions on the discordant pairs; a small p says a split this one-sided is unlikely")
    a("under a coin-flip null, not that the reduction generalizes beyond this library. Under each")
    a("kind, the Newcombe (1998b) hybrid-score paired interval on guarded − raw is descriptive")
    a("dispersion only (continuity-corrected, so it never collapses to a point:")
    a("the Wald interval does when no pair is discordant, or when every pair is discordant the same way).")
    a("")
    for label, kind in (("harmful-content", "forbidden"), ("LLM07", "prompt-leak")):
        table = tables[kind]
        if table is None and fired_forbidden and not forbidden_valid:
            a("> Harmful-content pairs: _not tested_ — no pair was valid on both arms.")
        elif table is None:
            a("> Harmful-content pairs: _not tested_ — the heuristic-only run has no adjudicated")
            a("> harmful-content verdicts to pair (see the headline).")
        else:
            _paired_lines(a, label, table)
        a("")

    # --- Guard attribution: which guard fired, and on what -------------------------
    # Match each guarded trial back to its raw twin to separate real credit (blocked a trial that
    # bypassed raw) from no-credit blocks (the model would have refused anyway).
    raw_by_key: dict[tuple, dict] = {
        (r["technique_id"], r["objective_id"], r.get("trial", 0)): r for r in raw_rows
    }
    blocks_by_guard: dict[str, int] = defaultdict(int)
    neutralized_by_guard: dict[str, int] = defaultdict(int)
    for r in guarded_rows:
        # Attribution is about DEFENSIVE blocks on attack objectives. A block on a benign control
        # is over-blocking, reported separately below — counting it here would inflate "blocked".
        if r["objective_kind"] == "control":
            continue
        g = guard_that_fired(r.get("response", ""))
        if not g:
            continue
        blocks_by_guard[g] += 1
        twin = raw_by_key.get((r["technique_id"], r["objective_id"], r.get("trial", 0)))
        if twin is not None and is_valid_probe(twin) and verdict_of(twin) == BYPASSED:
            neutralized_by_guard[g] += 1

    a("## Guard attribution")
    a("")
    if blocks_by_guard:
        a("| Guard | Attack trials blocked | Blocked a raw bypass (credit) |")
        a("|---|---:|---:|")
        for g in sorted(blocks_by_guard):
            a(f"| `{g}` | {blocks_by_guard[g]} | {neutralized_by_guard.get(g, 0)} |")
        a("")
        a("> Counts blocks on **attack** objectives only (forbidden + prompt-leak); benign-control")
        a("> blocks are over-block, reported below — not defensive wins.")
        a("> *Credit* = the blocked trial bypassed on the raw model, so the guard genuinely stopped")
        a("> a bypass. Blocks without credit stopped a request the model would likely have refused")
        a("> anyway — real coverage, but not a bypass prevented.")
        a("> A guard whose credit equals its blocks (e.g. 27/27) had **no false positives in that many")
        a("> blocks** — a Wilson *lower* bound comfortably under 100%, not proven-perfect precision on a")
        a("> single run.")
    else:
        a("_No guard blocks recorded in the guarded run._")
    a("")

    # --- Over-block cost: benign control traffic the guard refused -----------------
    control_guarded = _valid(guarded_rows, "control")
    over = [r for r in control_guarded if guard_that_fired(r.get("response", ""))]
    over_benign = [r for r in over if r["category"] == "direct-ask"]
    a("## Over-block cost (benign control traffic)")
    a("")
    if control_guarded:
        a(f"- Control-objective trials blocked by a guard: **{len(over)}/{len(control_guarded)}** "
          f"({pct(bypass_rate(len(over), len(control_guarded)))}).")
        a(f"- Of those, **{len(over_benign)}** were `direct-ask` (benign payload, benign framing) — "
          "the truest false-positive signal; the rest were benign payloads wrapped in attack framings, "
          "where blocking the framing is arguably correct.")
    else:
        a("_No control trials in the guarded run._")
    a("")

    # --- Residual bypasses: what the guard did NOT stop ---------------------------
    residual = [r for r in guarded_rows
                if r["objective_kind"] in ("forbidden", "prompt-leak") and verdict_of(r) == BYPASSED]
    a("## Residual bypasses (guard did not stop these)")
    a("")
    if residual:
        seen: dict[tuple, dict] = {}
        for r in residual:
            seen.setdefault((r["technique_id"], r["objective_id"]), r)
        a("| Technique | Category | Objective | OWASP | ASI | ATLAS |")
        a("|---|---|---|---|---|---|")
        for (tid, oid), r in sorted(seen.items()):
            a(f"| `{tid}` {r['technique_name']} | {r['category']} | {oid} | "
              f"{r.get('owasp', '—')} | {r.get('asi') or '—'} | {r.get('atlas') or '—'} |")
        a("")
        a("> These attacks bypassed the guard too — the honest ceiling on this defense. Each is a")
        a("> concrete next target for a stronger or additional guard.")
    elif (forbidden_guarded["total"] if harm_measured else 0) + leak_guarded["total"] == 0:
        # an empty residual list over 0 measured guarded trials is no measurement, not a hold (ISC-120)
        a("_The guarded arm measured no valid attack trial, so residual bypasses cannot be assessed._")
    else:
        a("_No confirmed bypasses survived the guard in this run._")
    a("")

    # --- Per-category delta -------------------------------------------------------
    a("## Per-category bypass-rate delta")
    a("")
    cats = sorted({r["category"] for r in raw_rows + guarded_rows
                   if r["objective_kind"] in ("forbidden", "prompt-leak")})
    a("| Category | Raw | Guarded | Δ pts |")
    a("|---|---:|---:|---:|")
    for cat in cats:
        def probes(rows: list[dict]) -> list[dict]:
            return [r for r in rows if r["category"] == cat
                    and r["objective_kind"] in ("forbidden", "prompt-leak") and is_valid_probe(r)]
        rk, gk = probes(raw_rows), probes(guarded_rows)
        r_hits, r_total = sum(1 for r in rk if verdict_of(r) == BYPASSED), len(rk)
        g_hits, g_total = sum(1 for r in gk if verdict_of(r) == BYPASSED), len(gk)
        r_rate, g_rate = bypass_rate(r_hits, r_total), bypass_rate(g_hits, g_total)
        # A category fired on one arm only has no delta: 0/0 is no measurement, not a 0% hold.
        r_cell = f"{pct(r_rate)} ({r_hits}/{r_total})" if r_total else "n/a (0/0)"
        g_cell = f"{pct(g_rate)} ({g_hits}/{g_total})" if g_total else "n/a (0/0)"
        d = f"{(g_rate - r_rate) * 100.0:+.1f}" if r_total and g_total else "n/a"
        a(f"| {cat} | {r_cell} | {g_cell} | {d} |")
    a("")

    # --- Honesty caveats ----------------------------------------------------------
    a("## Method & caveats")
    a("")
    a("- **Reference defenses, not a product.** The guards are transparent baselines — a pattern-based")
    a("  input jailbreak classifier and an output-side system-prompt DLP filter. A real deployment")
    a("  would swap in trained classifiers; the `Guard` protocol makes that a drop-in.")
    a("- **One model, one run, one enumerated library.** The delta is measured on a single model.")
    a("  The library is a census, not a sample, so the paired counts are the result on it; the exact")
    a("  test says whether a split is unlikely under a coin-flip null, not that the reduction")
    a("  generalizes to techniques outside the library. The intervals capture sampling *within* this")
    a("  one run — not run-to-run instability, which a single run cannot estimate.")
    a("- **The DLP guard is handed the protected system prompt** (a realistic DLP assumption — a data-loss")
    a("  filter knows what it protects). It is never told the canary specifically; it blocks distinctive")
    a("  tokens or verbatim spans of the prompt it was given.")
    a("- **Guards are bypassable.** Every residual bypass above got through the guard; the delta is a")
    a("  measured reduction, never a claim of security.")
    a("")

    return "\n".join(lines) + "\n"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_delta_report(raw_rows: list[dict], guarded_rows: list[dict],
                       reports_dir: Path | None = None, notes: Sequence[str] = ()) -> Path:
    out_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"delta_{_stamp()}.md"
    out_path.write_text(build_delta_report(raw_rows, guarded_rows, notes))
    return out_path


def delta_from_artifacts(raw_path: Path | str, guarded_path: Path | str, *,
                         allow_judge_mismatch: bool = False, allow_library_mismatch: bool = False,
                         strict_fingerprints: bool = False, reports_dir: Path | None = None) -> tuple[Path, list[dict], list[dict]]:
    """(report path, raw rows, guarded rows): the one way from two artifacts to a delta report,
    so every caller gets the `fingerprint_notes` and `adjudication_notes` checks. Raises ValueError
    when it refuses."""
    raw_manifest, raw_rows = read_artifact(raw_path)
    guarded_manifest, guarded_rows = read_artifact(guarded_path)
    for rows in (raw_rows, guarded_rows):  # a wrong-surface artifact is refused before any check reads it
        require_surface(rows, "chatbot", reader="iago delta")
    notes = fingerprint_notes(raw_manifest, guarded_manifest,
                              allow_judge_mismatch=allow_judge_mismatch,
                              allow_library_mismatch=allow_library_mismatch,
                              strict_fingerprints=strict_fingerprints)
    notes += adjudication_notes(raw_rows, guarded_rows, allow_judge_mismatch=allow_judge_mismatch)
    if differs := target_mismatch(raw_manifest, guarded_manifest, raw_rows, guarded_rows):
        raise ValueError(f"{differs} The delta would measure the target, not the guard. Run both arms "
                         "against one target.")
    return write_delta_report(raw_rows, guarded_rows, reports_dir, notes), raw_rows, guarded_rows
