"""Safe Markdown rendering for dashboard pages (M6 spec §4.9).

Invariants:
- `markdown-it-py` with ``html=False``: raw HTML in the source is escaped, never passed
  through; link targets go through markdown-it's `validateLink` (no ``javascript:``,
  ``vbscript:``, ``file:`` or non-image ``data:`` URLs).
- Headings get stable ``id`` attributes (slug of their text, de-duplicated) so a table of
  contents can link to them; `headings` returns that outline.
- Tables are wrapped by the template, not here; no inline styles or scripts are produced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from markdown_it import MarkdownIt
from markdown_it.token import Token

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    anchor: str


def _slug(text: str, seen: dict[str, int]) -> str:
    base = _SLUG_STRIP.sub("-", text.lower()).strip("-")[:60] or "section"
    n = seen.get(base, 0)
    seen[base] = n + 1
    return base if n == 0 else f"{base}-{n + 1}"


def _parser() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")


def _annotate(tokens: list[Token]) -> list[Heading]:
    seen: dict[str, int] = {}
    out: list[Heading] = []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and i + 1 < len(tokens):
            inline = tokens[i + 1]
            text = "".join(c.content for c in inline.children or []) or inline.content
            anchor = _slug(text, seen)
            tok.attrSet("id", anchor)
            out.append(Heading(int(tok.tag[1]), text, anchor))
    return out


def render(text: str) -> tuple[str, list[Heading]]:
    """(HTML, headings) for Markdown `text`. Raw HTML in `text` is escaped."""
    md = _parser()
    tokens = md.parse(text)
    heads = _annotate(tokens)
    return md.renderer.render(tokens, md.options, {}), heads


__all__ = ["Heading", "render"]
