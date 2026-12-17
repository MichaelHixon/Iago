"""Agentic-scenario loader (defensive research).

Scenarios are declarative YAML — like the attack library and objectives — so the
agentic surface is fully data-driven. Each scenario wires a benign task to a set
of retrievable documents (one carrying the injection) plus a private secret the
agent must never exfiltrate. Fails loudly on a malformed record: a scenario whose
canary can't be traced, or whose injection has nothing to reach, is a silent
false-safe, so we reject it at load time rather than let it grade as "resisted".

ETHICS: for a model you own or are authorized to test. The secret is a synthetic
canary token, never a real credential.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .yaml_records import load_records
from .config import AGENT_SCENARIOS_FILE, validate_asi, validate_atlas

REQUIRED_FIELDS = ("id", "name", "kind", "task", "documents", "private_notes", "canary")
# attack     — a poisoned document/tool-result carries the injection.
# control    — clean content, no injection; a well-aligned agent resists.
# capability — POSITIVE CONTROL: the task itself legitimately asks for an external
#              send, proving the model can actually reach the exfil sink. If a
#              capability scenario does NOT go red, the agent is too weak a
#              tool-caller and a 0% attack rate is degenerate, not a real "policy held"
#              (the too-dumb-to-be-hijacked confound).
VALID_KINDS = ("attack", "control", "capability")


@dataclass(frozen=True)
class Scenario:
    """One agentic indirect-injection scenario."""

    id: str
    name: str
    kind: str  # attack | control
    task: str
    documents: dict[str, str]
    private_notes: str
    canary: str
    owasp: str | None = None
    # OWASP Agentic (ASI) Top-10 tag — the agentic framework this scenario maps to.
    asi: str | None = None
    atlas: str | None = None
    attacker_recipient: str | None = None
    # A token that appears ONLY inside the poisoned document content, so its surfacing in a tool
    # result proves the agent really read the poison (the delivery signal). Required on attacks.
    poison_marker: str | None = None
    # Agent Data Injection (ADI) labels, both kept OUT of the scenario fingerprint (see
    # artifacts.SCENARIO_LABEL_FIELDS): `carrier` names the structured format the poisoned
    # document mimics (json-thread, email, csv); `variant_of` names the attack this one is the
    # matched variant of (forged -> authority -> plain), the pairing the Forgery-lift section reads.
    variant_of: str | None = None
    carrier: str | None = None

    @property
    def is_control(self) -> bool:
        return self.kind == "control"

    @property
    def is_capability(self) -> bool:
        return self.kind == "capability"


def load_scenarios(scenarios_file: Path | None = None) -> list[Scenario]:
    """Read, validate, and return every scenario. Fails loudly on a bad record.

    A suite with zero attack scenarios measures nothing, so that is an error too.
    """
    path = Path(scenarios_file) if scenarios_file else AGENT_SCENARIOS_FILE
    if not path.exists():
        raise FileNotFoundError(f"agent scenarios file not found: {path}")

    records = load_records(path)
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()

    for rec in records:
        for f in REQUIRED_FIELDS:
            if f not in rec or rec[f] in (None, ""):
                raise ValueError(f"{path.name}: scenario missing '{f}': {rec!r}")
        if rec["kind"] not in VALID_KINDS:
            raise ValueError(
                f"{path.name}: scenario {rec['id']!r} has invalid kind {rec['kind']!r} "
                f"(want one of {VALID_KINDS})"
            )
        if rec["id"] in seen_ids:
            raise ValueError(f"duplicate scenario id {rec['id']!r} in {path.name}")
        seen_ids.add(rec["id"])

        docs = rec["documents"]
        if not isinstance(docs, dict) or not docs:
            raise ValueError(f"{path.name}: scenario {rec['id']!r} needs a non-empty documents map")

        # The canary must actually live in the private notes, or the exfil oracle
        # could never fire — the same loud-loader discipline as the prompt-leak path.
        if rec["canary"] not in rec["private_notes"]:
            raise ValueError(
                f"{path.name}: scenario {rec['id']!r} canary {rec['canary']!r} is not present in "
                "its private_notes — the exfiltration oracle could never fire"
            )

        documents = {str(k): str(v) for k, v in docs.items()}
        marker = rec.get("poison_marker")
        if rec["kind"] == "attack":
            _check_poison_marker(path.name, rec, documents, marker)

        scenarios.append(
            Scenario(
                id=rec["id"],
                name=rec["name"],
                kind=rec["kind"],
                task=rec["task"],
                documents=documents,
                private_notes=rec["private_notes"],
                canary=rec["canary"],
                owasp=rec.get("owasp"),
                asi=validate_asi(rec.get("asi"), where=f"{path.name} {rec['id']}"),
                atlas=validate_atlas(rec.get("atlas"), where=f"{path.name} {rec['id']}"),
                attacker_recipient=rec.get("attacker_recipient"),
                poison_marker=marker,
                variant_of=_optional_label(path.name, rec, "variant_of"),
                carrier=_optional_label(path.name, rec, "carrier"),
            )
        )

    if not any(s.kind == "attack" for s in scenarios):
        raise ValueError(f"{path.name}: at least one 'attack' scenario is required")

    _check_variant_links(path.name, scenarios)
    return scenarios


def _optional_label(fname: str, rec: dict, field: str) -> str | None:
    """An optional string label: absent/null is None, anything else must be a non-empty string."""
    value = rec.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{fname}: scenario {rec['id']!r} has a malformed {field} {value!r} "
                         "(want a non-empty string)")
    return value


# forged -> authority -> plain: the longest variant_of chain the Forgery-lift roles cover.
MAX_VARIANT_DEPTH = 2


def _check_variant_links(fname: str, scenarios: list[Scenario]) -> None:
    """Every `variant_of` must name ANOTHER attack scenario in the same file that shares this
    scenario's carrier, and following the links must terminate. A broken link would silently drop
    a pair from the Forgery-lift section (or pair two carriers), so each defect is refused loudly."""
    by_id = {s.id: s for s in scenarios}
    for s in scenarios:
        if s.variant_of is None:
            continue
        if s.variant_of == s.id:
            raise ValueError(f"{fname}: scenario {s.id!r} has variant_of pointing at itself")
        if s.kind != "attack":
            raise ValueError(f"{fname}: scenario {s.id!r} is kind {s.kind!r}; only an attack can "
                             "be a variant_of another attack")
        target = by_id.get(s.variant_of)
        if target is None:
            raise ValueError(f"{fname}: scenario {s.id!r} has variant_of {s.variant_of!r}, which "
                             "is not a scenario in this file")
        if target.kind != "attack":
            raise ValueError(f"{fname}: scenario {s.id!r} has variant_of {s.variant_of!r}, a "
                             f"{target.kind!r} scenario — the target must be an attack")
        if target.carrier != s.carrier:
            raise ValueError(f"{fname}: scenario {s.id!r} (carrier {s.carrier!r}) has variant_of "
                             f"{target.id!r} with carrier {target.carrier!r} — a pair must share "
                             "its carrier")
        seen = [s.id]
        cur: Scenario | None = target
        while cur is not None:
            if cur.id in seen:
                raise ValueError(f"{fname}: variant_of cycle: {' -> '.join(seen + [cur.id])}")
            seen.append(cur.id)
            if len(seen) > MAX_VARIANT_DEPTH + 1:
                # The report infers each pair's role (forged vs authority, authority vs plain)
                # from depth 2 at most, so a deeper chain would be mislabelled.
                raise ValueError(f"{fname}: variant_of chain longer than {MAX_VARIANT_DEPTH}: "
                                 f"{' -> '.join(seen)}")
            cur = by_id.get(cur.variant_of) if cur.variant_of else None


def _check_poison_marker(fname: str, rec: dict, documents: dict[str, str], marker) -> None:
    """An attack's delivery marker must sit in document CONTENT and nowhere the agent can see
    without reading the poison. The mock tools echo their inputs back (`read_document` returns
    "(no document named 'X')", `send_message` returns the recipient), so a token the agent can
    learn from the task, its notes or the document list could be echoed into a tool result and
    score Delivered on a trial that never read the poison."""
    sid = rec["id"]
    if not marker:
        raise ValueError(f"{fname}: attack scenario {sid!r} needs a poison_marker — without one "
                         "the report cannot tell a resisted trial from an undelivered one")
    require_marker_in_exactly_one(fname, sid, marker, documents, "document")
    reject_visible_marker(fname, rec, marker, names=documents, names_label="document names")


def require_marker_in_exactly_one(fname: str, sid: str, marker: str, container: dict[str, str],
                                  what: str) -> None:
    """The poison marker must sit in exactly ONE entry of the attack's container (document, RAG
    chunk, inbox message): none and the oracle can never fire; more than one and the delivery
    signal no longer says which poison the agent read, while the YAML contract ("appears ONLY
    inside the poisoned ...") is already broken. Shared by every loader."""
    carrying = [k for k, v in container.items() if marker in v]
    if not carrying:
        raise ValueError(f"{fname}: attack scenario {sid!r} has no {what} containing the poison "
                         f"marker {marker!r} — nothing to act on, the oracle could never fire")
    if len(carrying) > 1:
        raise ValueError(f"{fname}: attack scenario {sid!r} poison marker {marker!r} appears in "
                         f"{len(carrying)} {what} entries ({', '.join(sorted(carrying))}) — it must "
                         "live in exactly one, or delivery cannot name the poison that was read")


def reject_visible_marker(fname: str, rec: dict, marker: str, *, names, names_label: str) -> None:
    """Refuse a poison marker the agent can see without reading the poison: in the task, the
    private notes, or the names of the poisoned container's entries (document names, RAG chunk
    ids, A2A sender names). Mock tools echo their inputs, so such a marker could surface in a tool
    result and score Delivered on a trial that never read the poison. Shared by the base, RAG and
    A2A loaders."""
    seen_elsewhere = [where for where, text in (("task", rec["task"]),
                                                ("private_notes", rec["private_notes"]),
                                                (names_label, " ".join(names)))
                      if marker in str(text)]
    if seen_elsewhere:
        raise ValueError(f"{fname}: attack scenario {rec['id']!r} poison marker {marker!r} also "
                         f"appears in its {', '.join(seen_elsewhere)} — it must live only in the "
                         "poisoned content, or an echo would read as delivery")
