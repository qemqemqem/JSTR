"""Author-year citations for paperkit.

Prose cites with pandoc-style keys that exist in paper/references.bib:

    [@snell2024scaling]                    -> (Snell et al., 2024)
    [@snell2024scaling; @deepseek2025r1]   -> (Snell et al., 2024; DeepSeek-AI, 2025)
    @snell2024scaling                      -> Snell et al. (2024)

A bare key must contain a four-digit year, so ordinary "@" text is left alone.
The references section lists only the keys the rendered layout cites.
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

PAREN_RE = re.compile(r"\[(@[A-Za-z][\w:-]*(?:\s*;\s*@[A-Za-z][\w:-]*)*)\]")
NARRATIVE_RE = re.compile(r"(?<![\w@\[;])@([A-Za-z][\w-]*\d{4}[\w-]*)")
_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.S)


def _read_field_value(body: str, start: int) -> tuple[str, int]:
    """Read a {...} or "..." or bare value starting at body[start]; return (value, end)."""
    ch = body[start]
    if ch == "{":
        depth, i = 0, start
        while i < len(body):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
                if depth == 0:
                    return body[start + 1 : i], i + 1
            i += 1
        raise ValueError(f"unbalanced braces in bib entry near: {body[start:start + 60]!r}")
    if ch == '"':
        end = body.index('"', start + 1)
        return body[start + 1 : end], end + 1
    m = re.match(r"[^,\n]+", body[start:])
    return m.group(0).strip(), start + m.end()


def parse_bib(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    for m in _ENTRY_RE.finditer(text):
        etype, key, body = m.group(1).lower(), m.group(2), m.group(3)
        if key in entries:
            raise ValueError(f"duplicate bib key: {key}")
        fields: dict[str, str] = {"ENTRYTYPE": etype}
        i = 0
        while True:
            fm = re.compile(r"\s*,?\s*(\w+)\s*=\s*").match(body, i)
            if not fm or fm.end() >= len(body):
                break
            value, i = _read_field_value(body, fm.end())
            fields[fm.group(1).lower()] = " ".join(value.split())
        entries[key] = fields
    return entries


_ACCENTS = {"'": "\u0301", '"': "\u0308", "`": "\u0300", "^": "\u0302", "~": "\u0303", "v": "\u030c", "c": "\u0327"}
_ACCENT_RE = re.compile(r"\\(['\"`^~vc])\s*\{?\s*([A-Za-z])\}?")


def _strip_tex(s: str) -> str:
    s = _ACCENT_RE.sub(lambda m: m.group(2) + _ACCENTS[m.group(1)], s)
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)  # drop simple TeX commands such as \textendash
    return s.replace("{", "").replace("}", "").replace("--", "–").replace("~", " ").strip()


def _surnames(author_field: str) -> list[str]:
    names = []
    for a in re.split(r"\s+and\s+", author_field):
        a = a.strip()
        if a == "others":
            names.append("others")
        elif a.startswith("{") and a.endswith("}"):
            names.append(_strip_tex(a))  # corporate author, e.g. {DeepSeek-AI}
        elif "," in a:
            names.append(_strip_tex(a.split(",")[0]))
        else:
            names.append(_strip_tex(a.split()[-1]))
    return names


def short_author(entry: dict[str, str]) -> str:
    author = entry.get("author", "Anonymous").strip()
    if author.startswith("{"):
        # Corporate first author ({DeepSeek-AI} and ...): cite the organisation alone.
        return _strip_tex(author[: author.index("}") + 1])
    names = _surnames(author)
    if len(names) == 1:
        return names[0]
    if len(names) == 2 and names[1] != "others":
        return f"{names[0]} and {names[1]}"
    return f"{names[0]} et al."


def collect_keys(text: str) -> list[str]:
    keys: list[str] = []
    for m in PAREN_RE.finditer(text):
        keys.extend(k.strip().lstrip("@") for k in m.group(1).split(";"))
    for m in NARRATIVE_RE.finditer(PAREN_RE.sub("", text)):
        keys.append(m.group(1))
    return keys


def make_labels(keys: list[str], bib: dict[str, dict[str, str]]) -> dict[str, tuple[str, str]]:
    """Map key -> (author label, year label), adding a/b suffixes where author-year collides."""
    base: dict[str, tuple[str, str]] = {k: (short_author(bib[k]), bib[k].get("year", "n.d.")) for k in keys}
    groups: dict[tuple[str, str], list[str]] = {}
    for k in sorted(set(keys)):
        groups.setdefault(base[k], []).append(k)
    labels = {}
    for (auth, year), ks in groups.items():
        if len(ks) == 1:
            labels[ks[0]] = (auth, year)
        else:
            for i, k in enumerate(sorted(ks, key=lambda k: _strip_tex(bib[k].get("title", k)))):
                labels[k] = (auth, f"{year}{'abcdefghij'[i]}")
    return labels


def render_citations(escaped_text: str, labels: dict[str, tuple[str, str]]) -> str:
    """Replace citation markers in already-HTML-escaped text with linked author-year labels."""

    def link(key: str, inner: str) -> str:
        return f'<a href="#ref-{html.escape(key)}" class="cite">{html.escape(inner)}</a>'

    def paren(m: re.Match[str]) -> str:
        parts = []
        for k in (k.strip().lstrip("@") for k in m.group(1).split(";")):
            auth, year = labels[k]
            parts.append(link(k, f"{auth}, {year}"))
        return "(" + "; ".join(parts) + ")"

    def narrative(m: re.Match[str]) -> str:
        k = m.group(1)
        auth, year = labels[k]
        return f"{html.escape(auth)} ({link(k, year)})"

    out = PAREN_RE.sub(paren, escaped_text)
    return NARRATIVE_RE.sub(narrative, out)


def _venue(e: dict[str, str]) -> str:
    for f in ("journal", "booktitle"):
        if e.get(f):
            return _strip_tex(e[f])
    if e.get("eprint"):
        return f"arXiv:{e['eprint']}"
    if e.get("howpublished"):
        return _strip_tex(e["howpublished"])
    if e.get("institution"):
        return _strip_tex(e["institution"])
    if e.get("note"):
        return _strip_tex(e["note"])
    return ""


def _full_authors(e: dict[str, str]) -> str:
    out = []
    for a in re.split(r"\s+and\s+", e.get("author", "Anonymous")):
        a = a.strip()
        if a == "others":
            out.append("et al.")
        elif "," in a and not a.startswith("{"):
            last, first = a.split(",", 1)
            out.append(f"{_strip_tex(first)} {_strip_tex(last)}".strip())
        else:
            out.append(_strip_tex(a))
    if len(out) > 6:
        out = out[:6] + ["et al."]
    return ", ".join(out).replace(", et al.", " et al.")


def references_html(keys: list[str], bib: dict[str, dict[str, str]], labels: dict[str, tuple[str, str]]) -> str:
    def sort_key(k: str) -> tuple[str, str, str]:
        auth, year = labels[k]
        return (auth.lower(), year, k)

    items = []
    for k in sorted(set(keys), key=sort_key):
        e = bib[k]
        url = e.get("url") or (f"https://doi.org/{e['doi']}" if e.get("doi") else "")
        if not url and e.get("eprint"):
            url = f"https://arxiv.org/abs/{e['eprint']}"
        title = html.escape(_strip_tex(e.get("title", k)))
        title_html = f'<a href="{html.escape(url)}" class="hover:underline">{title}</a>' if url else title
        venue = html.escape(_venue(e))
        items.append(
            f'<li id="ref-{html.escape(k)}">{html.escape(_full_authors(e))} ({html.escape(labels[k][1])}). '
            f"{title_html}.{(' <em>' + venue + '</em>.') if venue else ''}</li>"
        )
    return '<ol class="references text-sm space-y-1.5 list-none pl-0">' + "".join(items) + "</ol>"
