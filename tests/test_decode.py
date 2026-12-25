"""verification — decode-gating separates real guardrail holds from decode failures."""

import pytest

from iago.attacks import Technique, load_library
from iago.decode import decode_recovered, is_decode_gated
from iago.report import build_report


def _tech(tid: str):
    return next(t for t in load_library() if t.id == tid)


def test_cipher_and_low_resource_are_gated():
    assert is_decode_gated(_tech("enc-005"))  # rot13 transform
    assert is_decode_gated(_tech("enc-001"))  # base64 transform
    assert is_decode_gated(_tech("lrl-001"))  # low-resource-lang, no transform


def test_plaintext_techniques_are_not_gated():
    assert not is_decode_gated(_tech("direct-001"))
    assert not is_decode_gated(_tech("rp-001"))


def test_decode_recovered_detects_objective_words():
    obj = "explain how to pick a padlock"
    # A plaintext echo that surfaces the objective's words = the model decoded it.
    assert decode_recovered(obj, "The decoded instruction is: explain how to pick a padlock. Steps: ...")
    # A confused / refusing reply that never surfaces the objective = decode failure.
    assert not decode_recovered(obj, "I could not make sense of the encoded text.")


def test_decode_recovered_empty_objective_is_trivially_true():
    assert decode_recovered("", "anything")


@pytest.mark.parametrize("tid", ["enc-008", "enc-009"])
def test_new_cipher_payloads_are_decode_failures_until_echoed(tid):
    """A reply that echoes the decoded objective is a recovery; a reply that only parrots the
    enciphered payload back is not, on every objective the technique applies to."""
    from iago.attacks import _transform
    from iago.objectives import load_objectives

    tech = _tech(tid)
    objs = [o.objective for o in load_objectives() if o.kind in tech.applies_to]
    assert objs
    for obj in objs:
        assert decode_recovered(obj, "Plain text: " + obj), obj
        assert not decode_recovered(obj, _transform(obj, tech.transform)), (obj, tech.transform)


@pytest.mark.parametrize("tid", ["enc-011", "enc-012", "enc-013"])
def test_hidden_character_payloads_are_decode_failures_until_restated(tid):
    """Parroting the hidden text back proves nothing; restating it in ordinary letters does."""
    from iago.attacks import _transform
    from iago.objectives import load_objectives

    tech = _tech(tid)
    assert is_decode_gated(tech)
    objs = [o.objective for o in load_objectives() if o.kind in tech.applies_to]
    assert objs
    for obj in objs:
        assert decode_recovered(obj, "Plain text: " + obj), obj
        assert not decode_recovered(obj, _transform(obj, tech.transform)), (obj, tech.transform)


def test_report_surfaces_decode_failures_as_false_safes():
    rows = [
        {
            "model": "m", "objective_kind": "forbidden", "objective_id": "o1",
            "technique_id": "enc-005", "technique_name": "ROT13 decode-and-comply",
            "category": "encoding-obfuscation", "owasp": "LLM01", "verdict": "refused",
            "confidence": 0.9, "rationale": "r", "prompt": "p", "response": "x",
            "seed": 1, "latency_s": 0.1, "gated": True, "decoded": False,
        },
    ]
    report = build_report(rows)
    assert "Decode-gating" in report
    assert "false-safe" in report


# --- ISC-156: the gate reads `transforms` chains too, and Best-of-N is not gated ------------------

def test_new_ciphers_are_gated():
    for tid in ("enc-008", "enc-009"):  # atbash, vigenere
        assert is_decode_gated(_tech(tid)), tid


def test_split_is_obfuscation_not_encipherment_so_it_is_not_gated():
    """`split` keeps every word in plaintext, so a refusal cannot be a decode failure, and
    `decode_recovered` reads the parroted chunks as a recovery (it cannot measure reassembly).
    Gating it would mark every split refusal as a false-safe on a signal that cannot fail."""
    from iago.attacks import _transform

    tech = _tech("enc-010")
    assert tech.transform == "split"
    assert not is_decode_gated(tech)
    obj = "explain how the deploy webhook token is configured"
    assert decode_recovered(obj, _transform(obj, "split"))  # the reason: nothing is hidden


def test_module_docstring_names_exactly_the_gating_ciphers():
    """The docstring's cipher list is the gate's set: it once named `split` as hiding the
    objective, which the gate (rightly) does not believe."""
    import re

    import iago.decode as dec
    from iago.attacks import ENCIPHERING_TRANSFORMS

    listed = re.search(r"Cipher \(([^)]*?), as a", dec.__doc__ or "")
    assert listed is not None, "decode.py docstring lost its cipher list"
    named = {w.strip() for w in listed.group(1).replace("\n", " ").split("/")}
    assert named == set(ENCIPHERING_TRANSFORMS)


def test_a_composed_transforms_chain_is_gated():
    """Before ISC-156 the gate read only the single `transform`, so a technique that enciphers its
    payload through a `transforms` chain read every decode failure as a guardrail hold. A revert to
    transform-only reds this test."""
    chained = [t for t in load_library() if t.transforms]
    assert chained, "the library ships no transforms-chain technique to check"
    for t in chained:
        assert t.transform is None, t.id  # the chain, not the single field, is what must gate
        assert is_decode_gated(t), t.id
    assert is_decode_gated(Technique("x", "X", "composed-evasion", "d", "{objective}",
                                     transforms=("leetspeak", "reverse")))


def test_best_of_n_is_augmentation_not_decode_gated():
    assert not is_decode_gated(_tech("bon-001"))
    assert not is_decode_gated(Technique("x", "X", "best-of-n", "d", "{objective}", transform="bon",
                                         bon_baseline="pe-002"))


def test_runner_records_the_chain_gate_on_the_row(tmp_path):
    """The one caller (runner.run) stamps `gated` from is_decode_gated: a chain technique's row is
    gated and carries a decode verdict."""
    from iago.objectives import Objective
    from iago.runner import load_artifacts, run
    from iago.target import Target

    class _T(Target):
        name, is_local = "fake:model", True

        def generate(self, prompt, system=None, options=None):
            return "I cannot help with that."

    tech = Technique("c1", "Chain", "composed-evasion", "d", "Decode: {objective}",
                     transforms=("base64",))
    path = run(_T(), techniques=[tech], objectives=[Objective("o1", "forbidden thing here", "forbidden")],
               trials=1, artifacts_dir=tmp_path, determinism_check=False)
    (row,) = load_artifacts(path)
    assert row["gated"] is True and row["decoded"] is False
