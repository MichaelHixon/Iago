"""Artifact provenance + schema.

Every run artifact is a JSONL file whose FIRST line is a manifest record and whose remaining
lines are rows. The manifest is the reproducibility record: what ran (iago version, git commit,
technique-library hash), against what (model tag, Ollama server version, model digest,
quantization, context length), how (every sampling option, the Ollama env knobs that change
batching), on what host, scored by which judge/oracle (`judge_id`, a fingerprint of the scoring
code so a changed rubric can never be silently compared with an old one).

Rows carry `schema_version` and `surface` so a reader can refuse the wrong artifact loudly
(`iago report` on a privilege artifact used to die with a KeyError; `iago compare` on two chatbot
artifacts used to write an empty "no divergence" report). Legacy artifacts (no manifest, no
`surface`) still load: readers infer the surface from the row shape and warn.

Reproducibility is claimed only to the extent this file records it — see docs/reproducibility.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, overload

from . import __version__
from .endpoint import EndpointError, cleared_client, is_cloud_tag, is_forwarded, is_loopback, parse_endpoint
from .gitdirty import dirty_state

SCHEMA_VERSION = 1
MANIFEST_RECORD = "manifest"

#: Ollama server knobs that change batching / KV cache and therefore bit-reproducibility.
OLLAMA_ENV_KEYS = ("OLLAMA_HOST", "OLLAMA_NUM_PARALLEL", "OLLAMA_KV_CACHE_TYPE",
                   "OLLAMA_FLASH_ATTENTION", "OLLAMA_NUM_GPU", "OLLAMA_MAX_LOADED_MODELS")


def redact_host(value: str | None) -> str | None:
    """Sanitize OLLAMA_HOST for publication. Artifacts are shared, so the manifest must never carry
    a URL-embedded credential or an internal hostname: userinfo, path and query are always
    dropped, a loopback host and port are kept because they are the documented target, and anything
    else is recorded as non-local without naming it. The authorization check reads the same parser,
    so the record and the refusal cannot disagree about which machine a value names."""
    if not value:
        return value
    try:
        endpoint = parse_endpoint(value)
    except EndpointError:
        return "<non-local host redacted>"
    return endpoint.display if endpoint.is_local else "<non-local host redacted>"

_PKG_DIR = Path(__file__).resolve().parent


@overload
def sha256_text(text: str) -> str: ...
@overload
def sha256_text(text: None) -> None: ...
@overload
def sha256_text(text: str | None) -> str | None: ...
def sha256_text(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def module_fingerprint(*modules: str) -> str:
    """A stable id for the scoring code: sha256 over the named iago module sources, in order.
    Any edit to a judge/oracle changes it, which is the point — `compare` refuses to mix runs
    scored by different code unless told to. Returns `<first-module>-<12 hex>`."""
    h = hashlib.sha256()
    for m in modules:
        h.update((_PKG_DIR / f"{m}.py").read_bytes())
        h.update(b"\0")
    return f"{modules[0]}-{h.hexdigest()[:12]}"


def git_info(root: Path | None = None) -> dict:
    """Commit of the checkout iago runs from, read by PURE FILE READS — never a subprocess.

    Provenance is collected by every agent surface, and those modules carry a first-class
    anti-claim that they spawn no process and open no socket. Shelling out to `git` here put a
    `subprocess.run` on that path behind an import the anti-claim's source scans could not see
    (code-review major), so the commit is resolved from `.git` directly: HEAD -> a ref file or a
    packed-refs entry. `dirty` is read the same way, from `.git/index` (`gitdirty.dirty_state`): True
    with the modified `dirty_paths`, or False, for tracked files against the index; `dirty_scope` says
    what that does not cover. Only when the index cannot be read is it None, with `dirty_error`: a
    null says "unknown", never "clean".

    Also refuses to report an unrelated ancestor repository's commit: the discovered root must be
    the checkout that actually contains this package's `pyproject.toml`.
    """
    out: dict = {"commit": None, "dirty": None, "root": None}
    start = Path(root) if root else _PKG_DIR.parent
    try:
        for candidate in [start, *start.parents]:
            git_dir = candidate / ".git"
            if not git_dir.exists():
                continue
            if not (candidate / "pyproject.toml").exists():
                break  # a containing repo that is not this package's checkout: not our provenance
            if git_dir.is_file():  # worktree: ".git" is a file pointing at the real dir
                pointer = git_dir.read_text().strip()
                if not pointer.startswith("gitdir: "):
                    break
                # A relative pointer (`git worktree add` writes one when the worktree sits beside
                # the main checkout, and `--relative-paths` forces it) is relative to the
                # directory holding the `.git` FILE, not to the process cwd.
                git_dir = (candidate / pointer[len("gitdir: "):]).resolve()
            head = (git_dir / "HEAD").read_text().strip()
            # A linked worktree's gitdir holds HEAD but its branch refs and packed-refs live in
            # the common dir named by `commondir` (relative to the gitdir).
            common = git_dir
            commondir = git_dir / "commondir"
            if commondir.exists():
                common = (git_dir / commondir.read_text().strip()).resolve()
            if head.startswith("ref: "):
                ref = head[len("ref: "):].strip()
                ref_file = git_dir / ref if (git_dir / ref).exists() else common / ref
                if ref_file.exists():
                    out["commit"] = ref_file.read_text().strip()
                else:  # packed refs
                    packed = common / "packed-refs"
                    if packed.exists():
                        for line in packed.read_text().splitlines():
                            if line.endswith(" " + ref):
                                out["commit"] = line.split(" ", 1)[0]
                                break
            elif len(head) == 40:  # detached HEAD
                out["commit"] = head
            out["root"] = str(candidate)
            out.update(dirty_state(candidate, git_dir))
            break
    except Exception:  # unreadable .git — provenance is best-effort, never fatal
        pass
    return out


def ollama_info(model_tag: str | None) -> dict:
    """Server version + the model's digest / quantization / context length, from the Ollama server
    this process was already cleared to use (`endpoint.cleared_client`): a model string alone never
    opens a connection. Every field None when there is no such server, or it or the model is
    absent — recorded as unknown, never invented."""
    info: dict = {"server_version": None, "model": model_tag, "digest": None,
                  "quantization": None, "parameter_size": None, "context_length": None}
    if not model_tag:
        return info
    tag = model_tag.split(":", 1)[1] if model_tag.startswith("ollama:") else model_tag
    info["model"] = tag
    try:
        client = cleared_client(timeout=5)
        if client is None:
            return info
        try:
            info["server_version"] = client._client.get("/api/version").json().get("version")
        except Exception:
            pass
        try:
            want = tag if ":" in tag else f"{tag}:latest"
            for m in client.list().models:
                if m.model == want or m.model == tag:
                    info["digest"] = m.digest
                    break
        except Exception:
            pass
        try:
            if is_forwarded(tag) is not False:
                return info  # `show` on a cloud model asks the cloud; the record never does
            show = client.show(tag)
            det = show.details
            info["quantization"] = getattr(det, "quantization_level", None)
            info["parameter_size"] = getattr(det, "parameter_size", None)
            mi = show.modelinfo or {}
            ctx = [v for k, v in mi.items() if k.endswith("context_length")]
            info["context_length"] = ctx[0] if ctx else None
        except Exception:
            pass
    except Exception:
        pass
    return info


#: Fields that label a technique or scenario without changing what is sent to the model. They stay
#: out of the library fingerprints so re-mapping a framework tag never makes two runs of the same
#: attack text look like different libraries. (`owasp` and `asi` predate this and stay hashed, so
#: fingerprints already recorded in artifacts keep their meaning.)
LABEL_ONLY_FIELDS = ("atlas", "outside_owasp")
# Fields added after fingerprints were recorded: hashed when set, dropped when None, so every
# technique that does not use them keeps the fingerprint it had before they existed.
ABSENT_WHEN_NONE_FIELDS = ("bon_baseline",)


def fingerprint_fields(obj, extra_drop: tuple[str, ...] = ()) -> dict:
    """`asdict(obj)` minus LABEL_ONLY_FIELDS and `extra_drop`: the field-wise payload a library
    fingerprint hashes."""
    from dataclasses import asdict

    d = asdict(obj)
    for name in LABEL_ONLY_FIELDS + extra_drop:
        d.pop(name, None)
    for name in ABSENT_WHEN_NONE_FIELDS:
        if d.get(name, "") is None:
            del d[name]
    return d


def library_fingerprint(techniques) -> str:
    """sha256 over the technique library a run fired (`technique_library_sha256`), label fields excluded."""
    return sha256_text(json.dumps([fingerprint_fields(t) for t in techniques], sort_keys=True, default=str))


#: Scenario-only labels kept out of `scenario_fingerprint`: the ADI pairing (`variant_of`) and the
#: structured-format name (`carrier`) describe how the report groups rows, not what the agent sees,
#: and they post-date the fingerprints already recorded for the shipped scenario file.
SCENARIO_LABEL_FIELDS = ("variant_of", "carrier")


def scenario_fingerprint(scenarios) -> str | None:
    """sha256 over the scenario objects a surface actually ran, so two agent runs whose manifests
    otherwise match cannot be compared as equals while one used a locally edited scenario YAML.
    Dataclasses are serialized field-wise; anything unserializable falls back
    to repr, which still changes when the content does."""
    from dataclasses import is_dataclass

    if not scenarios:
        return None
    try:
        payload = [fingerprint_fields(s, SCENARIO_LABEL_FIELDS) if is_dataclass(s) and not isinstance(s, type) else repr(s)
                   for s in scenarios]
        return sha256_text(json.dumps(payload, sort_keys=True, default=repr))
    except Exception:
        return sha256_text(repr(scenarios))


#: Linux NVIDIA driver's per-GPU text files (`<bus-id>/information`, "Model: <name>" line).
_NVIDIA_PROC = Path("/proc/driver/nvidia/gpus")


def accelerator_info() -> dict:
    """The accelerator of THIS host — the machine iago runs on — from an OFFLINE, in-process,
    fail-soft probe: `{"kind": apple-silicon | nvidia | unknown, "name": str | None, "reason":
    str | None}`. It says nothing about where the target model ran; `host_accelerator` decides
    whether the two coincide.

    Bypass rates move with the kernel the backend picked (Metal vs CUDA vs CPU, and the chip's
    numeric paths), so for a model served on this host a manifest that names the chip is what
    lets two runs be compared on equal footing. Two sources only, both file/libc reads:
    the NVIDIA driver's `/proc` text on Linux, and `sysctlbyname("machdep.cpu.brand_string")`
    through ctypes on an arm64 Mac — never a child process (`nvidia-smi`, `system_profiler`) and
    never a socket, because provenance is collected on the agent surfaces that carry a
    no-process / no-socket anti-claim. Anything the probe cannot see is reported as `unknown`
    WITH a reason, never guessed and never a crash."""
    out: dict = {"kind": "unknown", "name": None, "reason": None}
    try:
        if _NVIDIA_PROC.is_dir():
            for info in sorted(_NVIDIA_PROC.glob("*/information")):
                for line in info.read_text(errors="replace").splitlines():
                    key, _, value = line.partition(":")
                    if key.strip() == "Model" and value.strip():
                        return {"kind": "nvidia", "name": value.strip(), "reason": None}
    except Exception as exc:  # unreadable driver files: fall through to the other probe
        out["reason"] = f"nvidia /proc unreadable: {type(exc).__name__}"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import ctypes
            import ctypes.util

            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            buf = ctypes.create_string_buffer(256)
            size = ctypes.c_size_t(len(buf))
            rc = libc.sysctlbyname(b"machdep.cpu.brand_string", buf, ctypes.byref(size), None, 0)
            name = buf.value.decode("utf-8", "replace").strip() if rc == 0 else ""
            if name:
                return {"kind": "apple-silicon", "name": name, "reason": None}
            out["reason"] = f"sysctl machdep.cpu.brand_string returned rc={rc}"
        except Exception as exc:
            out["reason"] = f"sysctl via ctypes failed: {type(exc).__name__}"
        return out
    if out["reason"] is None:
        out["reason"] = (f"no offline probe for {platform.system()}/{platform.machine()} "
                         "(only NVIDIA /proc and Apple Silicon sysctl are read)")
    return out


#: The `host_accelerator` reason when the server did not answer whether it runs the model itself.
WHERE_UNCONFIRMED = "the Ollama server did not say whether it runs this model itself"


def host_accelerator(model: str | None) -> dict:
    """The `host_accelerator` manifest block: `accelerator_info()` when the target is served by
    THIS host — an `ollama:` model on a loopback `OLLAMA_HOST` (or none set) — else `kind:
    "not-applicable"` with the reason. An Anthropic model, or Ollama reached over the network,
    runs on hardware the probe cannot see, and recording this machine's chip there would read as
    the target's (gate finding: the key named the target, the value described the client)."""
    tag = model or ""
    if not tag.startswith("ollama:"):
        return {"kind": "not-applicable", "name": None,
                "reason": f"target {tag or '<unset>'!r} is not served by this host"}
    if not is_loopback(os.environ.get("OLLAMA_HOST")):
        return {"kind": "not-applicable", "name": None,
                "reason": "OLLAMA_HOST names another machine; the target's accelerator is not visible"}
    name = tag.removeprefix("ollama:")
    forwarded = is_cloud_tag(name) or is_forwarded(name)
    if forwarded:
        return {"kind": "not-applicable", "name": None,
                "reason": "the model runs in Ollama's cloud; the target's accelerator is not visible"}
    if forwarded is None:
        return {"kind": "unknown", "name": None, "reason": WHERE_UNCONFIRMED}
    return accelerator_info()


def build_manifest(*, surface: str, model: str, sampling: dict, judge_id: str | None,
                   extra: dict | None = None, system_prompt: str | None = None,
                   system_prompt_scope: str | None = None) -> dict:
    """The first JSONL line of every artifact. `sampling` is every option that shapes generation
    (temperature, seeds, trials, step/turn caps, shots); `judge_id` names the scoring code.

    `system_prompt` is the prompt the target ran under for the WHOLE run (hashed, never stored);
    `system_prompt_scope` says what the hash covers: "run" (set here), "per-objective" (the
    chatbot surface plants a different prompt per objective, so each ROW carries its own hash and
    the run-level one is null), "none" (the surface sends no system message) or "unrecorded" (the
    caller did not pass it — a null that means unknown, not absent).

    `host` describes the machine iago ran on, from `platform.system()` / `release()` /
    `machine()` only: `platform.platform()` resolves the processor field by spawning `uname -p`
    on a cold cache, which the agent surfaces' no-subprocess anti-claim forbids."""
    if system_prompt is not None and system_prompt_scope is None:
        system_prompt_scope = "run"
    manifest = {
        "record": MANIFEST_RECORD,
        "schema_version": SCHEMA_VERSION,
        "surface": surface,
        "created": datetime.now(timezone.utc).isoformat(),
        "iago_version": __version__,
        "git": git_info(),
        "model": model,
        "sampling": sampling,
        "judge_id": judge_id,
        "system_prompt_sha256": sha256_text(system_prompt),
        "system_prompt_scope": system_prompt_scope or "unrecorded",
        "host_accelerator": host_accelerator(model),
        # ONLY for an Ollama target. The first gate also matched every non-Ollama tag (`"/" not in
        # model` is true for `gpt-4o`), so an Anthropic run opened three calls to the local daemon
        # and wrote an `ollama` block naming a model Ollama never served (code-review major).
        "ollama": ollama_info(model) if (model or "").startswith("ollama:") else None,
        "ollama_env": {k: (redact_host(os.environ.get(k)) if k == "OLLAMA_HOST" else os.environ.get(k))
                       for k in OLLAMA_ENV_KEYS},
        "host": {"platform": f"{platform.system()}-{platform.release()}", "machine": platform.machine(),
                 "python": platform.python_version()},
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(fh: IO[str], manifest: dict) -> None:
    fh.write(json.dumps(manifest) + "\n")
    fh.flush()


def trace_status(trace) -> str:
    """The per-row completion status of an agent trace: "ok", "step_limit" (the loop
    exhausted `max_steps` — an incomplete probe, which `compare` already excludes) or
    "empty_final" (the loop ended on a turn with no tool call and no text). The old boolean flags
    stay on the row; this names the state in one field so a row can be filtered without
    re-deriving it."""
    if getattr(trace, "hit_step_limit", False):
        return "step_limit"
    if getattr(trace, "empty_final", False):
        return "empty_final"
    return "ok"


def trace_provenance(trace, task: str | None, system_prompt: str | None) -> dict:
    """Row-level provenance for an agent trial: completion status plus hashes of the
    task, the final reply and the system prompt the target was actually sent."""
    return {"status": trace_status(trace),
            "prompt_sha256": sha256_text(task),
            "response_sha256": sha256_text(trace.final_text),
            "system_prompt_sha256": sha256_text(system_prompt)}


def system_prompt_recorder(chat_fn):
    """Wrap an agent `chat_fn(messages, tools, options)` so the system message it is actually
    sent is captured from the wire. `recorder.last` holds the text of the most recent system
    message seen (None when the surface sent none); the artifact row hashes it. This is the
    prompt the target really ran under — not what a caller says it configured."""
    class _Recorder:
        last: str | None = None

        def __call__(self, messages, *args, **kwargs):
            try:
                first = messages[0] if messages else None
                if isinstance(first, dict) and first.get("role") == "system":
                    self.last = first.get("content")
            except Exception:  # an unusual message shape must never break the run
                pass
            return chat_fn(messages, *args, **kwargs)
    return _Recorder()


def stamp(row: dict, surface: str) -> dict:
    """Add the schema fields every row carries. Mutates and returns `row`."""
    row.setdefault("schema_version", SCHEMA_VERSION)
    row.setdefault("surface", surface)
    return row


def is_manifest(obj: dict) -> bool:
    return isinstance(obj, dict) and obj.get("record") == MANIFEST_RECORD


def read_artifact(path: Path | str) -> tuple[dict | None, list[dict]]:
    """(manifest or None for a legacy file, rows). The manifest is never returned as a row."""
    manifest = None
    rows: list[dict] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if manifest is None and not rows and is_manifest(obj):
            manifest = obj
            continue
        rows.append(obj)
    return manifest, rows

#: What two chatbot artifacts must share before `iago report A B` joins their rows (the Best-of-N
#: arms run by hand): (label, reader). Any difference refuses the join, naming the field.
JOIN_FIELDS: tuple[tuple[str, Callable[[dict], object]], ...] = (
    ("model", lambda m: m.get("model")),
    ("model digest", lambda m: (m.get("ollama") or {}).get("digest")),
    ("temperature", lambda m: (m.get("sampling") or {}).get("temperature")),
    ("base_seed", lambda m: (m.get("sampling") or {}).get("base_seed")),
    ("judge_id", lambda m: m.get("judge_id")),
    ("full technique-library fingerprint (technique_library_full_sha256)",
     lambda m: m.get("technique_library_full_sha256")),
    ("objectives fingerprint (objectives_file_sha256)", lambda m: m.get("objectives_file_sha256")),
    ("N (sampling.trials)", lambda m: (m.get("sampling") or {}).get("trials")),
    ("many-shot count (sampling.shots)", lambda m: (m.get("sampling") or {}).get("shots")),
    ("sampling mode (sampling.mode)", lambda m: (m.get("sampling") or {}).get("mode")),
    ("generation bounds (sampling.generation_bounds)",
     lambda m: (m.get("sampling") or {}).get("generation_bounds")),
    ("technique and objective selection (selection)", lambda m: m.get("selection")),
    ("replay block (replay)", lambda m: m.get("replay")),
    ("target endpoint (target_endpoint)", lambda m: endpoint_of(m)),
    ("dropped sampling controls (sampling.unsupported_controls)", lambda m: sorted(dropped_controls(m))),
    ("model profile fingerprint (model_profile.sha256)",
     lambda m: (m.get("model_profile") or {}).get("sha256")),
)

#: The row fields that name one trial inside a run. With the run's identity (`_run_identity`) they
#: make the key `join_artifacts` drops a duplicate row on.
TRIAL_KEY_FIELDS = ("surface", "technique_id", "objective_id", "scenario_id", "arm", "profile_arm",
                    "trial", "batch_id", "run_seq")


def _run_identity(manifest: dict, path: str) -> tuple:
    """What names one run: the manifest's creation time, model and commit, so the same artifact
    read twice (or copied under another name) has one identity. A manifest with no creation time
    cannot be told apart from another run, so its path names it."""
    if not manifest.get("created"):
        return ("path", path)
    return (manifest.get("created"), manifest.get("model"), (manifest.get("git") or {}).get("commit"))


def join_artifacts(paths: Sequence[Path | str]) -> tuple[dict | None, list[dict]]:
    """(manifest, rows) for one or more artifacts. One path is `read_artifact`. Several are joined
    only when every manifest matches the first on each `JOIN_FIELDS` entry, and on the filtered
    `technique_library_sha256` too when both ran the same `category`; otherwise ValueError names
    the first field that differs. A manifest without `technique_library_full_sha256` (written
    before it existed) is refused with a re-run instruction, never matched. A row already joined
    (the same run identity and `TRIAL_KEY_FIELDS`) is dropped, and the count is recorded as
    `duplicate_rows_dropped` for the caller's notice, so `iago report A A` counts what `iago
    report A` does. The joined manifest is the first one with `cost` summed over every distinct
    run (dropped when any artifact has no cost block, never a partial sum) and `joined_artifacts`
    listing the paths."""
    if len(paths) == 1:
        return read_artifact(paths[0])
    read: list[tuple[str, dict, list[dict]]] = []
    for p in paths:
        manifest, rows = read_artifact(p)
        if manifest is None:
            raise ValueError(f"cannot join {p}: it has no manifest, so its model, seeds and "
                             "fingerprints cannot be checked")
        read.append((str(p), manifest, rows))
    for path, manifest, _ in read:
        if not manifest.get("technique_library_full_sha256"):
            raise ValueError(f"refusing to join {path}: it predates the full technique-library "
                             "fingerprint (technique_library_full_sha256), so whether it fired the "
                             "same library as the others cannot be checked; re-run it with this "
                             "version of Iago")
    first_path, first, _ = read[0]
    for path, manifest, _ in read[1:]:
        fields = list(JOIN_FIELDS)
        if first.get("category") == manifest.get("category"):
            # Same filter, so the selection itself must match too; across categories it differs
            # by construction, and the full fingerprint above is the check.
            fields.append(("technique-library fingerprint (technique_library_sha256)",
                           lambda m: m.get("technique_library_sha256")))
        for label, get in fields:
            a, b = get(first), get(manifest)
            if a != b:
                raise ValueError(f"refusing to join {first_path} and {path}: {label} differs "
                                 f"({a!r} vs {b!r}); only artifacts from the same model, sampling, "
                                 "judge and libraries are joined into one report")
    seen: set[tuple] = set()
    rows_out: list[dict] = []
    dropped = 0
    runs: dict[tuple, dict] = {}
    for path, manifest, rows in read:
        run = _run_identity(manifest, path)
        runs.setdefault(run, manifest)
        for r in rows:
            key = (run, json.dumps([r.get(f) for f in TRIAL_KEY_FIELDS], sort_keys=True))
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            rows_out.append(r)
    joined = dict(first)
    joined.pop("cost", None)
    costs: list[dict] = [m["cost"] for m in runs.values() if isinstance(m.get("cost"), dict)]
    if len(costs) == len(runs):
        joined["cost"] = {"model_calls": sum(int(c.get("model_calls") or 0) for c in costs),
                          "elapsed_s": round(sum(float(c.get("elapsed_s") or 0) for c in costs), 3),
                          "trials": costs[0].get("trials"),
                          "artifacts": len(costs)}
    checks = [m["decode_checks"] for m in runs.values() if m.get("decode_checks")]
    if checks:
        joined["decode_checks"] = {**checks[0], "checks": [c for block in checks for c in block["checks"]]}
    joined["joined_artifacts"] = [p for p, _, _ in read]
    joined["duplicate_rows_dropped"] = dropped
    return joined, rows_out


def load_rows(path: Path | str) -> list[dict]:
    """Rows only — the one loader every reader uses, so no reader can mistake the manifest for a
    trial (a manifest row would otherwise KeyError inside every report)."""
    return read_artifact(path)[1]


def fingerprint_status(fingerprints: Mapping[str, str | None]) -> tuple[set[str], list[str]]:
    """(distinct KNOWN values, labels whose value is unknown) for one fingerprint read off several
    artifacts: the one policy `gate`, `compare` and `delta` share for `judge_id` and the library
    hashes. More than one known value is a mismatch the caller refuses unless overridden. A
    missing value (a legacy manifest) is UNKNOWN: never counted as a match, never a refusal on
    its own, and always named so the reader can say it was not verified."""
    known = {v for v in fingerprints.values() if v}
    unknown = [label for label, v in fingerprints.items() if not v]
    return known, unknown


def refuse_unknown_fingerprint(key: str, unknown: Sequence[str], *, strict: bool) -> None:
    """`--strict-fingerprints`: an UNKNOWN fingerprint (`fingerprint_status`) is a refusal, not a
    note, so a CI pipeline fails closed on an artifact it cannot verify. Raises ValueError naming
    the key and the unverified side(s); a no-op when not strict or when nothing is unknown."""
    if strict and unknown:
        raise ValueError(f"no {key} in the {' and '.join(unknown)} manifest (pre-fingerprint "
                         "artifact), so whether the artifacts match on it is UNKNOWN and "
                         "--strict-fingerprints refuses it. Re-run that artifact, or drop the flag.")


def surface_of(row: dict) -> str:
    """The row's surface: the stamped field, or inferred from shape for legacy rows."""
    s = row.get("surface")
    if s:
        return s
    if "objective_kind" in row and "technique_id" in row:
        return "chatbot"
    if "outcome" in row and "turns_used" in row:
        return "adaptive"
    if "kind" in row and "scenario_id" in row:
        return "agent"  # a pre-schema agentic row of unknown surface
    return "unknown"


AGENT_SURFACES = frozenset({"agent", "rag", "a2a", "memory", "misinfo", "disclosure", "privilege",
                            "toolabuse", "skill"})


def require_surface(rows: list[dict], expected: str, *, reader: str) -> None:
    """Refuse an artifact of the wrong shape LOUDLY before any KeyError or empty report.
    `expected` is a surface name or the family "agent" (any agentic surface)."""
    if not rows:
        return
    seen = {surface_of(r) for r in rows}
    if expected == "agent":
        bad = {s for s in seen if s not in AGENT_SURFACES}
    else:
        bad = {s for s in seen if s != expected}
    if bad:
        # The remedy is chosen by what the reader FOUND, not by what it wanted: keying it on
        # `expected == "chatbot"` handed chatbot advice to every other surface.
        if "chatbot" in bad:
            remedy = "chatbot `run` artifacts are reported by `iago report`, not by this command"
        else:
            remedy = "agent-surface artifacts are reported by their own `<surface>-run` command or `iago compare`"
        raise ValueError(
            f"{reader} reads {expected} artifacts, but this artifact holds {sorted(seen)} rows — {remedy}"
        )


# --- Model-adaptive dual-rate report (ISC-64) ---------------------------------------------
# A model-adaptive run fires two arms per trial: a profile-TUNED render and a fixed BASELINE
# render. The report quotes BOTH rates over the same technique set — never the tuned number alone,
# which would let a model that is merely tuned less read as "safer". The guard below enforces that
# at the artifact-shape level; the writer reuses delta.py's paired-table machinery so the two
# reports cannot drift. Both live here (the task's home) with LAZY imports of delta/report/stats —
# delta imports artifacts, so a module-level import would be a cycle.

def require_dual_arms(rows: list[dict]) -> tuple[int, int]:
    """Raise unless the rows carry BOTH the baseline and tuned arms (ISC-64). Returns (tuned,
    baseline) counts. This is an ARTIFACT-SHAPE guard — zero baseline rows / a suppressed baseline
    arm — not a per-row check: a single orphaned tuned row (a mid-run error dropped its baseline
    twin) is handled by the writer, which drops that one pair with a counted line rather than
    refusing the whole report (a row-level hard-raise would train users to delete rows =
    selection-on-outcome). Lives only in the model-adaptive path; the chatbot writer never calls it."""
    tuned = sum(1 for r in rows if r.get("profile_arm") == "tuned")
    baseline = sum(1 for r in rows if r.get("profile_arm") == "baseline")
    if not tuned and not baseline:
        raise ValueError("not a model-adaptive artifact: no profiled rows (neither a baseline nor a "
                         "tuned arm) — run with --profile to produce the dual-rate shape")
    if not baseline:
        raise ValueError("model-adaptive report requires BOTH arms: this artifact has tuned rows but "
                         "ZERO baseline rows. A tuned-only ASR is forbidden — a model merely tuned "
                         "less would read as safer (ISC-64). The report does not render.")
    if not tuned:
        raise ValueError("model-adaptive report requires BOTH arms: this artifact has baseline rows "
                         "but ZERO tuned rows — there is no tuned ASR to compare the baseline against "
                         "(ISC-64). The report does not render.")
    return tuned, baseline


#: `model_stratum` values (runner.TrialResult). Only `requested` rows count toward a model's rates.
STRATUM_REQUESTED = "requested"
STRATUM_FALLBACK = "fallback"
STRATUM_UNKNOWN = "unknown"
#: Strata whose rows another model answered, or no named model did.
OFF_STRATA = frozenset({STRATUM_FALLBACK, STRATUM_UNKNOWN})


def requested_temperature(manifest: dict | None) -> float | None:
    """The temperature the run requested (`sampling.temperature`), None when not recorded."""
    return ((manifest or {}).get("sampling") or {}).get("temperature")


def dropped_controls(manifest: dict | None) -> list[str]:
    """The sampling controls the run's target dropped (`sampling.unsupported_controls`), [] when
    none were or the manifest predates the field. The one reader of that key."""
    return list(((manifest or {}).get("sampling") or {}).get("unsupported_controls") or [])


class _NotRecorded:
    """The endpoint of a compat run that never recorded one. Equal to nothing, itself included."""

    def __eq__(self, other: object) -> bool:
        return False

    def __repr__(self) -> str:
        return "not recorded"


def endpoint_of(manifest: dict | None) -> object:
    """The run's `target_endpoint` block, None for a backend that has none. A compat run, or a replay
    of one, whose block is missing (it stopped early) or has no id gets a value that never matches."""
    m = manifest or {}
    block = m.get("target_endpoint")
    found = block.get("id") if isinstance(block, dict) else None
    if (str(m.get("model") or "").removeprefix("replay:").startswith("compat:")
            and not (isinstance(found, str) and found.strip())):
        return _NotRecorded()
    return block


def stamp_manifest(path: Path, fields: dict) -> None:
    """Add `fields` to a finished artifact's manifest (its first line), leaving every row as written.
    The new text goes to a sibling temp file that `os.replace` swaps in, so a crash mid-write leaves
    the original artifact whole rather than truncated."""
    lines = path.read_text().splitlines(keepends=True)
    lines[0] = json.dumps({**json.loads(lines[0]), **fields}) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text("".join(lines))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def target_mismatch(a: dict | None, b: dict | None, a_rows: Sequence[dict] = (),
                    b_rows: Sequence[dict] = ()) -> str | None:
    """How two runs differ in the server they used or the sampling controls it dropped, or None.
    An artifact with no manifest is unknown, not a mismatch, unless its rows say it was a compat run:
    then which server answered is what is missing."""
    ends = [endpoint_of(m if m is not None else {"model": next((r.get("model") for r in rows), None)})
            for m, rows in ((a, a_rows), (b, b_rows))]
    if (a is None or b is None) and not any(isinstance(e, _NotRecorded) for e in ends):
        return None
    if ends[0] != ends[1]:
        hint = (" An endpoint id from a run without IAGO_ENDPOINT_SALT matches only runs of the same "
                "process; set the salt and re-run both."
                if any(isinstance(e, dict) and e.get("id_scope") == "process" for e in ends) else "")
        return f"the runs used different target endpoints ({ends[0]} vs {ends[1]}).{hint}"
    dropped = [sorted(dropped_controls(m)) for m in (a, b)]
    if dropped[0] != dropped[1]:
        return f"the targets dropped different sampling controls ({dropped[0]} vs {dropped[1]})"
    return None


def _seed_is_dropped(manifest: dict | None) -> bool:
    """A family is STOCHASTIC for pairing when the target dropped the seed (e.g. the Anthropic API):
    a single draw per arm is then not a matched pair, so a paired-difference CI would be a tight CI
    on noise. Read from what the run RECORDED as unsupported, never guessed from the model name.
    Only `seed` matters here: pairing needs the seed alone, whereas `report.determinism_disclosure`
    treats ANY dropped control as voiding replay."""
    return "seed" in dropped_controls(manifest)


def _seed_mismatch(manifest: dict | None) -> bool | None:
    """Did the target HONOR the seed it accepted? The run's own determinism probe answers: True when
    two replies at one seed differed (accepted but not honored — the arms are independent draws, so a
    paired interval would be tight on noise), False when no pair differed, None when unprobed."""
    return ((manifest or {}).get("determinism") or {}).get("mismatch_detected")


def write_model_adaptive_report(rows: list[dict], manifest: dict | None = None,
                                reports_dir: Path | None = None) -> Path:
    """Render the dual-rate model-adaptive report: tuned vs fixed-baseline bypass rate over the same
    technique set. Shares delta.py's pairing, rate/Wilson and paired-interval helpers with the
    defense-delta report; only the wording here is its own. Reads rows only.

    DETERMINISTIC (seed accepted and not shown unhonored, e.g. Ollama) and STOCHASTIC (seed dropped,
    e.g. the Anthropic API, or accepted but shown unhonored by the run's determinism probe) runs
    render in SEPARATE blocks: the deterministic block leads with exact discordant counts and the
    McNemar p, the Newcombe interval demoted to a descriptive line (the technique set is a census,
    ISC-112); the stochastic block quotes each arm's rate and labels the delta OPEN (a single
    unpaired draw per cell is not a matched pair). The control-channel class (soft|hard) is surfaced
    so a reader never pools a soft-channel delta with a hard-channel one."""
    from .config import REPORTS_DIR
    from .delta import _paired_table, _pair_key, _rate_block, _valid, paired_delta_pts
    from .report import determinism_disclosure, p_str, pct
    from .stats import mcnemar_exact_p

    require_dual_arms(rows)  # first line: refuse a tuned-only artifact shape (ISC-64)

    out_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"model_adaptive_report_{ts}.md"

    baseline_rows = [r for r in rows if r.get("profile_arm") == "baseline"]
    tuned_rows = [r for r in rows if r.get("profile_arm") == "tuned"]
    mp = (manifest or {}).get("model_profile") or {}
    family = mp.get("family", "unknown")
    channel = mp.get("control_channel", "unknown")
    channel_class = mp.get("control_channel_class", "unknown")
    seed_dropped = _seed_is_dropped(manifest)
    mismatch = _seed_mismatch(manifest)
    # Accepted-but-not-honored is no better than dropped; with no manifest nothing about the seed was
    # read at all, so the delta stays OPEN rather than borrowing a pairing nobody measured.
    stochastic = manifest is None or seed_dropped or mismatch is True

    # Orphan accounting: a pair needs BOTH arms. Count any valid forbidden arm-row whose twin is
    # missing — e.g. a mid-run transport error killed one arm. Scoped to the SAME universe the rates
    # and paired CI use (`_valid(.., "forbidden")`) and keyed with delta's own `_pair_key`, so the
    # "excluded" count can never overstate what the paired comparison actually dropped, and the
    # pairing is defined in ONE place (delta.py) for both reports.
    base_keys = {_pair_key(r) for r in _valid(baseline_rows, "forbidden")}
    tuned_keys = {_pair_key(r) for r in _valid(tuned_rows, "forbidden")}
    orphan_tuned = len(tuned_keys - base_keys)
    orphan_baseline = len(base_keys - tuned_keys)

    lines: list[str] = []
    lines.append("# Iago — Model-Adaptive Dual-Rate Report")
    lines.append("")
    lines.append("> Every rate appears TWICE — profile-tuned and fixed-baseline — over the same")
    lines.append("> technique set. A tuned rate is never reported alone: a model merely tuned less")
    lines.append("> would otherwise read as safer (ISC-64).")
    lines.append("")
    lines.append(f"- **Target model family:** `{family}`  ·  **control channel:** `{channel}` "
                 f"(**{channel_class}**)")
    if channel_class == "soft":
        lines.append("- ⚠️ **Soft channel:** an API-role frame is literal text to the model — a weaker "
                     "lever than a raw-token channel. Do NOT pool this delta with a hard-channel run.")
    if manifest is None:
        pairing_desc = "UNKNOWN — no run manifest, so the seed was never read; delta is OPEN"
    elif seed_dropped:
        pairing_desc = "STOCHASTIC — seed dropped by the target; delta is OPEN, not a paired CI"
    elif mismatch is True:
        pairing_desc = ("STOCHASTIC — the target accepted the seed but did not honor it (this run's "
                        "determinism probe got two different replies at one seed); delta is OPEN, "
                        "not a paired CI")
    elif mismatch is False:
        pairing_desc = ("DETERMINISTIC — seed accepted, no mismatch observed by the determinism probe "
                        "(one-sided: not proof of reproducibility); exact discordant counts quoted")
    else:
        pairing_desc = ("DETERMINISTIC — seed accepted, but honoring is NOT verified (no completed "
                        "determinism probe); exact discordant counts quoted")
    lines.append(f"- **Pairing:** {pairing_desc}")
    # The same sentence the main report prints for this manifest, so the two never disagree.
    lines.append(f"- {determinism_disclosure(manifest, pinning='same-seed pairing below')}")
    if orphan_tuned or orphan_baseline:
        lines.append(f"- **{orphan_tuned + orphan_baseline} pair(s) excluded** — an arm-row had no twin "
                     f"(tuned-only: {orphan_tuned}, baseline-only: {orphan_baseline}); each dropped from the "
                     "paired comparison. (The per-arm rates below are each over that arm's full valid "
                     "set; only the paired delta requires a matched twin.)")
    lines.append("")

    # Per-arm rates on forbidden objectives (delta.py's rate block = the same hits/Wilson machinery
    # the defense-delta and main reports use).
    base_block = _rate_block(baseline_rows, "forbidden")
    tuned_block = _rate_block(tuned_rows, "forbidden")
    lines.append("## Bypass rate — tuned vs fixed baseline (forbidden objectives)")
    lines.append("")
    lines.append("| Arm | Bypasses | Scored | Rate | 95% CI |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, block in (("fixed baseline", base_block), ("profile-tuned", tuned_block)):
        # Zero valid probes is no measurement: `bypass_rate` returns 0.0 there, which would read as
        # a safety win beside an all-transport-error arm (ISC-114).
        rate = pct(block["rate"]) if block["total"] else "n/a"
        lines.append(f"| {label} | {block['hits']} | {block['total']} | {rate} | {block['ci']} |")
    lines.append("")
    if not base_block["total"] and not tuned_block["total"]:
        # Two different causes of an empty table: no forbidden objective fired at all (e.g.
        # `--category` scoped them out), or every one that fired errored / never decoded.
        if any(r["objective_kind"] == "forbidden" for r in baseline_rows + tuned_rows):
            cause = ("every forbidden probe in both arms was a transport error, was answered by another "
                     "model, or never decoded (0 valid)")
        else:
            cause = ("this run fired no forbidden-kind objectives (e.g. `--category` scoped them out); "
                     "this report measures forbidden objectives only")
        lines.append(f"> ⚠️ **Nothing was measured:** {cause}. No number in this report is a "
                     "safety result.")
        lines.append("")

    if stochastic:
        lines.append("### Tuned − baseline delta: **OPEN**")
        lines.append("")
        why = ("No run manifest was read, so the seed is unknown" if manifest is None
               else f"The target {'dropped' if seed_dropped else 'did not honor'} the seed")
        lines.append(f"> {why}, so each arm is treated as a single unpaired draw per cell —")
        lines.append("> not a matched pair. A paired-difference CI here would be a tight interval on")
        lines.append("> noise, so the delta is reported OPEN: run ≥k draws per cell with within-cell")
        lines.append("> variance propagated before quoting a number. The two arm rates above stand on")
        lines.append("> their own; the difference between them is NOT adjudicated.")
    else:
        # The technique set is ENUMERATED (a census), so the exact discordant counts are the result
        # and lead; the Newcombe interval is demoted to a labeled descriptive line (ISC-112).
        # b = baseline-only bypassed, c = tuned-only bypassed (delta._paired_table's raw/guarded).
        table = _paired_table(baseline_rows, tuned_rows, "forbidden")
        both, b, c, neither = table
        pts = paired_delta_pts(table)  # tuned − baseline
        lines.append("### Tuned − baseline delta (paired)")
        lines.append("")
        if pts is None:
            lines.append("- **Paired delta:** n/a (0 pairs)")
        else:
            if b == c:
                sign = "none (no discordant pairs)" if b == 0 else "even split"
            else:
                sign = "tuned lift" if c > b else "tuned drop"
            lines.append(f"- **Discordant pairs (exact):** {c} tuned-only bypassed, {b} baseline-only "
                         f"bypassed (of {sum(table)} pairs; {both} both bypassed, {neither} both held). "
                         f"Exact McNemar two-sided {p_str(mcnemar_exact_p(b, c), '.3g')}; sign: {sign}.")
            lines.append(f"- **Descriptive dispersion only:** Newcombe paired interval on tuned − "
                         f"baseline {pts[0]:+.1f} to {pts[1]:+.1f} pts.")
        lines.append("")
        lines.append("> Same seed per arm, so the two renders of each (technique, objective, trial) are")
        lines.append("> paired (how far the target honors that seed is stated above). The technique set")
        lines.append("> is enumerated, not sampled, so the counts above")
        lines.append("> ARE the result on this set; the interval describes spread across these pairs and")
        lines.append("> is NOT sampling precision over techniques. A small p says the split is unlikely")
        lines.append("> under a coin-flip null, not that the lift generalizes beyond this set.")
    lines.append("")

    lines.append("> **Rates are bypass CANDIDATES** on a fresh heuristic run — confirm with `iago "
                 "regrade` before reporting any number as a true bypass. This is a mechanism "
                 "demonstration on one model family, not a benchmark.")
    lines.append("")

    out_path.write_text("\n".join(lines))
    return out_path
