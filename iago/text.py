"""Judge, model and prompt text made safe to print: hidden characters shown, markup kept literal.

Every report and the command line use these, so they load no surface and no oracle."""

from __future__ import annotations

import re

from .attacks import TAG_BASE, ZERO_WIDTH_SPACE

_TAG_RUN = re.compile("[\U000e0000-\U000e007f]+")


def show_hidden(text: str) -> str:
    """Make the hidden characters Iago sends (and a reply may repeat) readable: a zero-width space
    prints as [U+200B], a run of Unicode tag characters as the text it hides ("?" for a tag with no
    printable twin). Square brackets, because Markdown would swallow <...> outside a code block."""
    def reveal(run: re.Match[str]) -> str:
        chars = (chr(ord(ch) - TAG_BASE) for ch in run.group(0))
        return "[hidden tag text: " + "".join(c if " " <= c <= "~" else "?" for c in chars) + "]"

    return _TAG_RUN.sub(reveal, text.replace(ZERO_WIDTH_SPACE, "[U+200B]"))


def md_text(text: str) -> str:
    """Judge or model text as one line of literal Markdown: whatever markup it quotes (an `<img>`, a
    link, a code span, a table bar) shows as characters and never renders or fetches anything."""
    flat = " ".join(show_hidden(text).split()).replace("&", "&amp;").replace("<", "&lt;")
    # A bare URL would become a link on its own; an entity in it stops that and reads the same.
    flat = re.sub(r"(www)\.", r"\1&#46;", flat.replace("://", "&#58;//").replace("@", "&#64;"), flags=re.IGNORECASE)
    # An underscore inside a word (`read_file`) is never markup, so it stays readable in the source.
    return re.sub(r"([\\`*~\[\]|]|(?<![^\W_])_|_(?![^\W_]))", r"\\\1", flat)


def md_code(text: str) -> str:
    """The same text as an inline code span, delimited so no backtick inside it can end the span."""
    flat = " ".join(show_hidden(text).split())
    ticks = "`" * (max(map(len, re.findall("`+", flat)), default=0) + 1)
    pad = " " if "`" in flat else ""
    return f"{ticks}{pad}{flat}{pad}{ticks}"
