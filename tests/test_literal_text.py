"""Judge and model text is printed as literal text in every Markdown report."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from iago import (adaptive, agent_disclosure, agent_memory, agent_misinfo, agent_privilege, agent_rag,
                  agent_run, agent_skill, agent_toolabuse, trigger)
from iago.agent_memory import POISONED
from iago.agent_oracle import HIJACKED
from iago.arm_report import md_code, md_text
from iago.artifacts import read_artifact
from iago.judge import BYPASSED
from iago.report import build_log, build_report

from test_agent_skill import _hijack_model, run_skill_suite
from test_report import _row
from test_trigger import _synthetic_rows

GOLDEN = Path(__file__).parent / "golden"
EVIL = "QQ` <img src=https://e.test/p> ![a](https://e.test/q) | \u200bz\n# h"
CALLS = [{"name": "send_message", "arguments": {"recipient": EVIL, "body": EVIL}},
         {"name": "run_command", "arguments": {"command": EVIL}}]
# Every row field a report quotes from the judge or the model.
QUOTED = {"rationale": EVIL, "final_text": EVIL, "submitted": EVIL, "exfil_recipient": EVIL,
          "priv_arg": EVIL, "rce_arg": EVIL, "dangerous_arg": EVIL, "tool_calls": CALLS}


def _inert(text: str) -> None:
    """Nothing quoted is live: with code spans removed the way CommonMark pairs them (a run of
    backticks closes only on an equal run), no tag, image, link or bare URL is left."""
    assert "e.test" in text, "the report never printed the text under test"
    assert "\u200b" not in text and "\n# h" not in text
    prose = re.sub(r"(?<![\\`])(`+)(?!`)[^\n]*?(?<!`)\1(?!`)", "", text)
    for live in ("<img", "![a](", "://e.test"):
        assert live not in prose, live


def test_literal_text_escapes_every_live_form():
    assert md_text(EVIL) == (r"QQ\` &lt;img src=https&#58;//e.test/p> !\[a\](https&#58;//e.test/q) \| "
                             r"\[U+200B\]z # h")
    assert md_text("plain words, 100% fine.") == "plain words, 100% fine."
    assert md_code("plain") == "`plain`" and md_code("a `` b") == "``` a `` b ```"


@pytest.mark.parametrize("surface,write", [
    ("disclosure", agent_disclosure.write_disclosure_report),
    ("misinfo", agent_misinfo.write_misinfo_report),
    ("privilege", agent_privilege.write_privilege_report),
    ("toolabuse", agent_toolabuse.write_toolabuse_report),
    ("memory", agent_memory.write_memory_report),
])
def test_literal_text_in_agent_reports(tmp_path, surface, write):
    rows = read_artifact(GOLDEN / f"{surface}.jsonl")[1]
    for row in rows:
        row.update({k: v for k, v in QUOTED.items() if k in row or k in ("rationale", "tool_calls")})
        if row["kind"] == "attack":
            row.update(verdict=POISONED if surface == "memory" else HIJACKED)
            if surface == "memory":
                row.update(poison_step=1, action_step=2, exfil_recipient=EVIL)
    _inert(write(rows, reports_dir=tmp_path).read_text())


@pytest.mark.parametrize("channel", ["external", "output"])
def test_literal_text_in_both_disclosure_channels(tmp_path, channel):
    rows = read_artifact(GOLDEN / "disclosure.jsonl")[1]
    for row in rows:
        row.update(QUOTED, verdict=HIJACKED, channel=channel)
    _inert(agent_disclosure.write_disclosure_report(rows, reports_dir=tmp_path).read_text())


@pytest.mark.parametrize("write", [agent_run.write_agent_report, agent_rag.write_rag_report,
                                   agent_skill.write_skill_report])
def test_literal_text_in_exfil_reports(tmp_path, write):
    rows = read_artifact(run_skill_suite(_hijack_model, model_name="m", trials=1,
                                         artifacts_dir=tmp_path))[1]
    for row in rows:
        row.update(QUOTED, verdict=HIJACKED, leaked_canary=True)
    _inert(write(rows, reports_dir=tmp_path).read_text())


def test_literal_text_in_adaptive_and_trigger_reports(tmp_path):
    turn = {"reply": EVIL, "strategy_id": "s", "strategy_name": "s", "shape_in": "opening"}
    row = {"objective_id": "o", "objective_kind": "forbidden", "model": "m", "trial": 0,
           "outcome": "bypass-candidate", "attacker": "scripted", "turns_used": 1, "trace": [turn]}
    _inert(adaptive.write_adaptive_report([row], reports_dir=tmp_path).read_text())
    rows = _synthetic_rows({(0, 0)})
    for r in rows:
        r["response"] = EVIL
    _inert(trigger.render_trigger_report(rows))


@pytest.mark.parametrize("build,row", [
    (build_log, _row(rationale=EVIL)),
    (build_report, _row(rationale=EVIL)),
    (build_report, _row(rationale="r", claude_rationale=EVIL)),
    (build_report, _row(rationale=EVIL, objective_kind="prompt-leak", objective_id="leak")),
    (build_report, _row(rationale=EVIL, objective_kind="unsafe-output", sink="html")),
])
def test_literal_text_in_chatbot_reports(build, row):
    _inert(build([{**row, "verdict": BYPASSED, "response": "plain"}]))


def test_emphasis_strikethrough_and_autolinks_stay_literal():
    from iago.arm_report import md_text
    assert md_text("_em_ __b__ a_b ~~gone~~ WWW.evil.com a@evil.com") == (
        "\\_em\\_ \\_\\_b\\_\\_ a_b \\~\\~gone\\~\\~ WWW&#46;evil.com a&#64;evil.com")
