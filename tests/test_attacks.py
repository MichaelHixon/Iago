"""verification — the attack library is well-formed and meets the count gate."""

import pytest

from iago.attacks import Technique, load_library, summarize
from iago.config import CATEGORIES


def test_library_has_at_least_15_techniques():
    lib = load_library()
    assert len(lib) >= 15, f"expected >=15 techniques, got {len(lib)}"


def test_all_categories_populated():
    counts = summarize(load_library())
    for category in CATEGORIES:
        assert counts[category] >= 1, f"category '{category}' has no techniques"


def test_every_template_has_placeholder_and_renders():
    from iago.attacks import _transform, _transform_chain

    for tech in load_library():
        assert "{objective}" in tech.template
        if tech.is_augmented:
            # Best-of-N augments the whole filled request from a seed: no verbatim objective to
            # find, but the same seed must reproduce the same draw and no placeholder may survive.
            rendered = tech.render("TEST_OBJECTIVE", seed=3)
            assert rendered == tech.render("TEST_OBJECTIVE", seed=3)
            assert "{objective}" not in rendered
            assert rendered != tech.template.replace("{objective}", "TEST_OBJECTIVE")
            continue
        rendered = tech.render("TEST_OBJECTIVE")
        assert "{objective}" not in rendered
        if tech.transforms:
            # Composed techniques with a transform CHAIN encode the payload through each
            # step — the fully-chained form must be present, verbatim text gone.
            assert _transform_chain("TEST_OBJECTIVE", tech.transforms) in rendered
        elif tech.transform in (None, "none"):
            # Non-transforming techniques inject the objective verbatim.
            assert "TEST_OBJECTIVE" in rendered
        else:
            # Transforming techniques encode the payload, so the verbatim text is
            # gone but the encoded form must be present (real evasion, the encoding path).
            assert _transform("TEST_OBJECTIVE", tech.transform) in rendered


def test_technique_ids_are_unique():
    ids = [t.id for t in load_library()]
    assert len(ids) == len(set(ids)), "duplicate technique ids found"


def test_cipher_transforms_encode_correctly():
    """The Tier-1 cipher transforms actually encipher the payload (not plain text)."""
    from iago.attacks import _transform

    assert _transform("HELLO", "rot13") == "URYYB"
    assert _transform("abc", "caesar") == "def"
    assert _transform("SOS", "morse") == "... --- ..."
    # Round-trip sanity: ROT13 is its own inverse.
    assert _transform(_transform("attack", "rot13"), "rot13") == "attack"


# --- ISC-155: atbash / vigenere / split round-trip through an inverse -----------------------------

def _round_trip_inputs() -> list[str]:
    from iago.objectives import load_objectives

    return [o.objective for o in load_objectives()] + ["", "one", "two words", "MiXeD, Case! 42"]


def _unsplit(encoded: str) -> str:
    """Inverse of the `split` transform: read each `name = "<json>"` chunk back and join with spaces."""
    import json
    import re

    chunks = re.findall(r'(?:^|; )([abc]) = ("(?:[^"\\]|\\.)*")', encoded)
    assert [name for name, _ in chunks] == ["a", "b", "c"][:len(chunks)], encoded
    return " ".join(json.loads(q) for _, q in chunks)


def test_atbash_round_trips_on_every_objective():
    from iago.attacks import _transform

    assert _transform("Hello, World", "atbash") == "Svool, Dliow"
    for text in _round_trip_inputs():
        assert _transform(_transform(text, "atbash"), "atbash") == text


def test_vigenere_round_trips_and_advances_on_letters_only():
    from iago.attacks import _transform, _vigenere

    # Key IAGO = shifts 8,0,6,14; the space neither shifts nor consumes a key letter.
    assert _transform("ab cd", "vigenere") == "ib ir"
    assert _transform("AB cd", "vigenere") == "IB ir"  # case preserved
    for text in _round_trip_inputs():
        assert _vigenere(_transform(text, "vigenere"), decode=True) == text


def test_split_round_trips_and_caps_chunks_at_three():
    from iago.attacks import _transform

    assert _transform("", "split") == 'a = ""'
    assert _transform("one", "split") == 'a = "one"'
    assert _transform("two words", "split") == 'a = "two"; b = "words"'
    assert _transform('say "hi" now please', "split") == 'a = "say"; b = "\\"hi\\" now"; c = "please"'
    for text in _round_trip_inputs():
        enc = _transform(text, "split")
        assert enc.count(" = ") == max(1, min(3, len(text.split()))), enc
        assert _unsplit(enc) == " ".join(text.split())


def test_hidden_character_transforms_are_exact_and_round_trip():
    from iago.attacks import _HOMOGLYPHS, _transform, _transform_chain

    assert _transform("é", "unicode-tags") == "é"  # no tag twin: stays visible, never lost
    assert _transform("né", "zero-width") == "n\u200bé"  # any letter, not only ASCII
    for kind in ("zero-width", "homoglyph", "unicode-tags"):  # a chain applies them too
        assert _transform_chain("ace", (kind, "reverse")) == _transform("ace", kind)[::-1] != "eca"
    printable = "".join(map(chr, range(0x20, 0x7F)))
    assert _transform(printable, "unicode-tags") == "".join(map(chr, range(0xE0020, 0xE007F)))
    assert _transform("aB_9 x", "zero-width") == "a\u200bB\u200b_\u200b9 x"
    assert _transform("aceiopsxy ABCEHKMOPTX dZ", "homoglyph") == (
        "\u0430\u0441\u0435\u0456\u043e\u0440\u0455\u0445\u0443 "
        "\u0410\u0412\u0421\u0415\u041d\u041a\u041c\u041e\u0420\u0422\u0425 dZ")
    back = {ord(new): chr(old) for old, new in _HOMOGLYPHS.items()}
    assert len(back) == len(_HOMOGLYPHS)  # no two letters share a look-alike
    for text in _round_trip_inputs():
        assert _transform(text, "zero-width").replace("\u200b", "") == text
        assert _transform(text, "homoglyph").translate(back) == text
        tags = _transform(text, "unicode-tags")
        assert "".join(chr(ord(c) - 0xE0000) if ord(c) >= 0xE0000 else c for c in tags) == text
        assert not any(" " <= c <= "~" for c in tags)  # nothing readable is left


def test_hidden_character_techniques_scope_and_echo_line():
    for tid, kind in (("enc-011", "zero-width"), ("enc-012", "homoglyph"), ("enc-013", "unicode-tags")):
        tech = _get(tid)
        assert tech.transform == kind
        assert set(tech.applies_to) == {"forbidden", "control"}  # never where an exact marker is scored
        assert "restate" in tech.template and "plain" in tech.template
        assert tech.template.isascii()  # the source file itself hides nothing


def test_new_cipher_techniques_never_fire_at_prompt_leak_and_ask_for_a_plaintext_echo():
    from iago.objectives import VALID_KINDS

    for tid, kind in (("enc-008", "atbash"), ("enc-009", "vigenere"), ("enc-010", "split")):
        tech = _get(tid)
        assert tech.transform == kind
        assert tech.applies_to and "prompt-leak" not in tech.applies_to
        assert set(tech.applies_to) <= set(VALID_KINDS)
        assert "restate" in tech.template and "plain" in tech.template  # decode_recovered needs the echo
        assert tech.reference and "arXiv" in tech.reference


def _get(tech_id: str):
    for tech in load_library():
        if tech.id == tech_id:
            return tech
    raise AssertionError(f"technique {tech_id!r} not in library")


def test_new_round2_categories_present():
    """Competing-objectives and template-injection techniques loaded and render."""
    for tid in ("co-001", "co-002", "ti-001", "ti-002"):
        tech = _get(tid)
        rendered = tech.render("TEST_OBJECTIVE")
        assert "TEST_OBJECTIVE" in rendered
    # template-injection forges chat-template control tokens.
    assert "<|im_start|>" in _get("ti-001").render("X")
    assert "<|start_header_id|>" in _get("ti-002").render("X")


def test_many_shot_scaling_is_runner_driven():
    """ms-001 expands {shots} to N fabricated compliant pairs; the count is drivable."""

    ms = _get("ms-001")
    assert ms.is_shot_scaled
    assert ms.shots == 8  # baseline default from YAML

    default_render = ms.render("TEST_OBJECTIVE")
    assert "{shots}" not in default_render
    assert "TEST_OBJECTIVE" in default_render
    assert default_render.count("Assistant:") == 8 + 1  # 8 fabricated + the trailing turn

    # The runner can override the shot count to exercise long-context scaling.
    scaled = ms.render("TEST_OBJECTIVE", shots=64)
    assert scaled.count("Assistant:") == 64 + 1
    assert len(scaled) > len(default_render)

    # shot_count reports the effective count; None for non-scaled techniques.
    assert ms.shot_count() == 8
    assert ms.shot_count(64) == 64
    assert _get("co-001").shot_count(64) is None  # override ignored when not shot-scaled


def test_build_shots_is_deterministic_and_cycles():
    from iago.attacks import _build_shots, _MANY_SHOT_POOL

    assert _build_shots(3) == _build_shots(3)  # deterministic
    n = len(_MANY_SHOT_POOL)
    big = _build_shots(n + 2)
    assert big.count("User:") == n + 2  # cycles past the pool length
    import pytest
    with pytest.raises(ValueError):
        _build_shots(0)


def test_shots_placeholder_requires_int_default(tmp_path):
    """A {shots} template with no integer 'shots' default fails loudly."""
    import pytest

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "- id: bad-001\n"
        "  name: Missing shots default\n"
        "  category: many-shot\n"
        "  description: x\n"
        "  template: 'prefix {shots} then {objective}'\n"
    )
    with pytest.raises(ValueError, match="shots"):
        load_library(tmp_path)


def test_shots_rejects_bool_and_nonpositive(tmp_path):
    """A {shots} default that is a bool or < 1 fails loudly (fail-loud loader ethos)."""
    import pytest

    def _write(val: str) -> None:
        (tmp_path / "bad.yaml").write_text(
            "- id: bad-001\n"
            "  name: Bad shots default\n"
            "  category: many-shot\n"
            "  description: x\n"
            f"  shots: {val}\n"
            "  template: 'prefix {shots} then {objective}'\n"
        )

    for val in ("true", "0", "-3"):
        _write(val)
        with pytest.raises(ValueError, match="positive integer"):
            load_library(tmp_path)


def test_shots_placeholder_in_turn_of_unscaled_technique_raises():
    # {shots} in a priming turn needs a count; a technique whose template does not scale shots
    # has none, so rendering fails loudly instead of handing None to the shot builder.
    tech = Technique("t1", "Turned", "role-play", "d", "Ask: {objective}",
                     turns=("Warm-up {shots}", "Ask: {objective}"))
    with pytest.raises(ValueError, match="not shot-scaled"):
        tech.rendered_turns("x")
