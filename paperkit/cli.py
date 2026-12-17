"""CLI for validating, inspecting approval status, and building paper HTML from YAML.

Usage:
    python3 -m paperkit check
    python3 -m paperkit status
    python3 -m paperkit build [--layout default] [--review] [--approved-only] [--out paper/paper_draft.html]
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
from pathlib import Path
from typing import Any

import yaml

from paperkit.citations import collect_keys, make_labels, parse_bib, references_html, render_citations

BANNED_TERMS = ("CoT-RASP", "RASP-L", "2×2", "2x2")

DEFAULT_CONTENT = Path("paper/content.yaml")
DEFAULT_OUTLINE = Path("paper/outline.yaml")
DEFAULT_STATUS_MD = Path("paper/PROSE_STATUS.md")
DEFAULT_OUT_HTML = Path("paper/paper_draft.html")
BIB_NAME = "references.bib"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    return data


def iter_layout_blocks(
    content: dict[str, Any], outline: dict[str, Any], layout_name: str | None = None
) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    """Return ordered list of (section, block_id, block_dict) for a layout."""
    layouts = outline.get("layouts") or {}
    lname = layout_name or outline.get("default_layout") or "default"
    if lname not in layouts:
        raise KeyError(f"Layout '{lname}' not found in outline.yaml (available: {sorted(layouts)})")
    blocks = content.get("blocks") or {}
    ordered: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for sec in layouts[lname].get("sections") or []:
        for bid in sec.get("blocks") or []:
            if bid not in blocks:
                raise KeyError(f"Section '{sec.get('id')}' references unknown block '{bid}'")
            ordered.append((sec, bid, blocks[bid]))
    return ordered


def check_paper(
    content_path: Path = DEFAULT_CONTENT, outline_path: Path = DEFAULT_OUTLINE
) -> list[str]:
    """Validate schema, approval flags, outline references, figure paths, and banned terms."""
    errors: list[str] = []
    content = load_yaml(content_path)
    outline = load_yaml(outline_path)

    meta = content.get("metadata") or {}
    for key in ("title", "authors", "badge"):
        item = meta.get(key)
        if not isinstance(item, dict) or not isinstance(item.get("approved"), bool):
            errors.append(f"metadata.{key} must have a boolean 'approved' field")

    sections_cfg = content.get("sections") or {}
    if not isinstance(sections_cfg, dict) or not sections_cfg:
        errors.append("content.yaml must define a non-empty 'sections' mapping for section headers")
    else:
        for sid, sdef in sections_cfg.items():
            if not isinstance(sdef, dict) or not isinstance(sdef.get("approved"), bool) or not sdef.get("text"):
                errors.append(f"sections.{sid} must have boolean 'approved' and non-empty 'text'")

    bib_path = content_path.parent / BIB_NAME
    bib = parse_bib(bib_path) if bib_path.exists() else {}

    blocks = content.get("blocks") or {}
    if not isinstance(blocks, dict) or not blocks:
        errors.append("content.yaml must define a non-empty 'blocks' mapping")
        return errors

    valid_kinds = {"prose", "equation", "figure", "table", "code", "note", "list"}
    for bid, blk in blocks.items():
        if not isinstance(blk, dict):
            errors.append(f"block '{bid}' must be a mapping")
            continue
        if not isinstance(blk.get("approved"), bool):
            errors.append(f"block '{bid}' missing boolean 'approved' field")
        kind = blk.get("kind")
        if kind not in valid_kinds:
            errors.append(f"block '{bid}' has invalid kind '{kind}' (expected one of {sorted(valid_kinds)})")
        if kind == "figure":
            src = blk.get("src")
            if not src:
                errors.append(f"figure block '{bid}' missing 'src'")
            else:
                fig_path = content_path.parent / src
                if not fig_path.exists():
                    errors.append(f"figure block '{bid}' points to missing file: {fig_path}")
        elif kind == "table":
            if not blk.get("headers") or not blk.get("rows"):
                errors.append(f"table block '{bid}' must define non-empty 'headers' and 'rows'")
        elif kind == "list":
            if not blk.get("items"):
                errors.append(f"list block '{bid}' must define non-empty 'items'")
        else:
            if not blk.get("text"):
                errors.append(f"block '{bid}' missing 'text'")

        # Check rendered text fields for banned jargon (do not scan ai_notes)
        rendered_chunks: list[str] = []
        for field in ("text", "title", "caption"):
            if isinstance(blk.get(field), str):
                rendered_chunks.append(blk[field])
        if isinstance(blk.get("items"), list):
            rendered_chunks.extend(str(x) for x in blk["items"])
        if isinstance(blk.get("rows"), list):
            for row in blk["rows"]:
                rendered_chunks.extend(str(x) for x in row)
        joined = "\n".join(rendered_chunks)
        for key in collect_keys(joined):
            if key not in bib:
                errors.append(f"block '{bid}' cites unknown key '@{key}' (not in {bib_path})")
        for bad in BANNED_TERMS:
            if bad in joined:
                errors.append(f"block '{bid}' contains unapproved/banned term '{bad}'")

    # Check all layouts reference valid blocks & flag orphan blocks in default layout
    layouts = outline.get("layouts") or {}
    default_name = outline.get("default_layout") or "default"
    if default_name not in layouts:
        errors.append(f"default_layout '{default_name}' missing from outline.yaml")
    referenced_in_default: set[str] = set()
    for lname, ldef in layouts.items():
        seen: set[str] = set()
        for sec in ldef.get("sections") or []:
            sid = sec.get("id")
            if sid not in sections_cfg:
                errors.append(f"layout '{lname}' references unknown section header '{sid}' in content.yaml")
            for bid in sec.get("blocks") or []:
                if bid not in blocks:
                    errors.append(f"layout '{lname}' section '{sec.get('id')}' references unknown block '{bid}'")
                if bid in seen:
                    errors.append(f"layout '{lname}' includes duplicate block '{bid}'")
                seen.add(bid)
                if lname == default_name:
                    referenced_in_default.add(bid)

    orphans = sorted(set(blocks.keys()) - referenced_in_default)
    if orphans:
        errors.append(f"blocks not placed in default layout '{default_name}': {orphans}")

    return errors


def write_status_report(
    content_path: Path = DEFAULT_CONTENT,
    outline_path: Path = DEFAULT_OUTLINE,
    status_md_path: Path = DEFAULT_STATUS_MD,
    layout_name: str | None = None,
) -> tuple[int, int, str]:
    """Generate paper/PROSE_STATUS.md listing every unapproved piece with notes and ai_notes."""
    content = load_yaml(content_path)
    outline = load_yaml(outline_path)
    ordered = iter_layout_blocks(content, outline, layout_name)

    meta = content.get("metadata") or {}
    meta_items = [(f"metadata.{k}", meta[k]) for k in ("badge", "title", "authors") if k in meta]

    sections_cfg = content.get("sections") or {}
    lname = layout_name or outline.get("default_layout") or "default"
    layout_secs = (outline.get("layouts") or {})[lname].get("sections") or []
    sec_items = [(f"sections.{s['id']}", sections_cfg[s["id"]]) for s in layout_secs if s["id"] in sections_cfg]

    total = len(meta_items) + len(sec_items) + len(ordered)
    approved = (
        sum(1 for _, m in meta_items if m.get("approved"))
        + sum(1 for _, s in sec_items if s.get("approved"))
        + sum(1 for _, _, b in ordered if b.get("approved"))
    )

    lines: list[str] = [
        "# Paper Prose Approval Status (`paper/PROSE_STATUS.md`)",
        "",
        f"Generated by `python3 -m paperkit status` from `paper/content.yaml` + `paper/outline.yaml`.",
        "",
        f"**Approved:** `{approved} / {total}` pieces (`{total - approved}` remaining unapproved).",
        "",
        "To approve a piece, edit `paper/content.yaml` and change `approved: false` to `approved: true` (and optionally add your comments in `notes:`). To reorder or drop pieces, edit `paper/outline.yaml`.",
        "",
        "---",
        "",
        "## Unapproved Metadata & Section Headers",
        "",
    ]
    unapp_meta = [(k, m) for k, m in meta_items + sec_items if not m.get("approved")]
    if not unapp_meta:
        lines.append("*(All metadata and section headers approved.)*")
        lines.append("")
    else:
        for key, m in unapp_meta:
            lines.append(f"### `{key}`")
            lines.append(f"- **Text:** {m.get('text', '').strip()}")
            if m.get("notes"):
                lines.append(f"- **Andrew's notes:** {m['notes'].strip()}")
            if m.get("ai_notes"):
                lines.append(f"- **AI notes:** {m['ai_notes'].strip()}")
            lines.append("")

    lines.append("## Unapproved Blocks (in Outline Order)")
    lines.append("")

    current_sec = None
    any_unapp = False
    for sec, bid, blk in ordered:
        if blk.get("approved"):
            continue
        any_unapp = True
        sec_heading = sections_cfg.get(sec["id"], {}).get("text") or sec.get("heading") or sec["id"]
        if sec_heading != current_sec:
            current_sec = sec_heading
            lines.append(f"### {current_sec}")
            lines.append("")
        preview = (blk.get("text") or blk.get("caption") or blk.get("title") or "").strip().replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:157] + "..."
        lines.append(f"- **`{bid}`** (`{blk.get('kind')}`): {preview}")
        if blk.get("notes"):
            lines.append(f"  - *Andrew's notes:* {blk['notes'].strip()}")
        if blk.get("ai_notes"):
            lines.append(f"  - *AI notes:* {blk['ai_notes'].strip()}")
    if not any_unapp:
        lines.append("*(All body and appendix blocks approved!)*")

    report = "\n".join(lines).rstrip() + "\n"
    status_md_path.write_text(report, encoding="utf-8")
    return approved, total, report


def _render_block_inner(
    bid: str, blk: dict[str, Any], paper_dir: Path, embed_images: bool, fmt: Any = html.escape
) -> str:
    """Render one block; `fmt` escapes reader-facing text and expands citations."""
    kind = blk["kind"]
    title = blk.get("title")
    title_html = f'<div class="font-bold text-sm mb-1.5">{html.escape(title)}</div>' if title else ""

    if kind == "prose":
        return f"<p>{fmt(blk['text'].strip())}</p>"
    if kind == "equation":
        return f'<div class="math-display">{html.escape(blk["text"].strip())}</div>'
    if kind == "code":
        return f'{title_html}<div class="code-block">{html.escape(blk["text"].rstrip())}</div>'
    if kind == "note":
        return f'<div class="note-box rounded p-3.5 text-xs sm:text-sm">{title_html}<p class="mb-0">{fmt(blk["text"].strip())}</p></div>'
    if kind == "list":
        lis = "".join(f"<li>{fmt(str(item))}</li>" for item in blk.get("items") or [])
        return f'{title_html}<ul class="list-disc pl-6 text-sm space-y-1">{lis}</ul>'
    if kind == "table":
        ths = "".join(f"<th>{html.escape(str(h))}</th>" for h in blk["headers"])
        rows_html = []
        for row in blk["rows"]:
            tds = "".join(f"<td>{fmt(str(c))}</td>" for c in row)
            rows_html.append(f"<tr>{tds}</tr>")
        return (
            f"{title_html}"
            f'<div class="overflow-x-auto text-xs">'
            f"<table><thead><tr class=\"text-left text-[var(--muted-foreground)]\">{ths}</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        )
    if kind == "figure":
        src = blk["src"]
        if embed_images:
            raw = (paper_dir / src).read_bytes()
            src_attr = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        else:
            src_attr = html.escape(src)
        cap = fmt((blk.get("caption") or "").strip())
        return (
            f'<figure class="fig-card">'
            f'<div class="fig-canvas-wrap"><img src="{src_attr}" alt="{html.escape(bid)}" /></div>'
            f'<figcaption class="fig-caption">{cap}</figcaption>'
            f"</figure>"
        )
    raise ValueError(f"Unsupported block kind: {kind}")


def build_html(
    content_path: Path = DEFAULT_CONTENT,
    outline_path: Path = DEFAULT_OUTLINE,
    out_path: Path = DEFAULT_OUT_HTML,
    layout_name: str | None = None,
    review: bool = True,
    approved_only: bool = False,
    embed_images: bool = False,
) -> Path:
    """Render paper/content.yaml + paper/outline.yaml to HTML."""
    content = load_yaml(content_path)
    outline = load_yaml(outline_path)
    layouts = outline["layouts"]
    lname = layout_name or outline.get("default_layout") or "default"
    ldef = layouts[lname]
    blocks = content["blocks"]
    meta = content["metadata"]
    sections_cfg = content["sections"]

    bib_path = content_path.parent / BIB_NAME
    bib = parse_bib(bib_path) if bib_path.exists() else {}
    cited: list[str] = []
    for sec in ldef["sections"]:
        for bid in sec.get("blocks") or []:
            blk = blocks[bid]
            if approved_only and not blk.get("approved"):
                continue
            chunks = [blk.get("text") or "", blk.get("caption") or ""]
            chunks += [str(x) for x in blk.get("items") or []]
            chunks += [str(c) for row in blk.get("rows") or [] for c in row]
            cited.extend(collect_keys("\n".join(chunks)))
    missing = sorted({k for k in cited if k not in bib})
    if missing:
        raise KeyError(f"cited keys missing from {bib_path}: {missing}")
    labels = make_labels(cited, bib)

    def fmt(text: str) -> str:
        return render_citations(html.escape(text), labels)

    def wrap_approval(item_id: str, approved: bool, inner: str) -> str:
        if approved:
            return inner
        if review:
            return (
                f'<div class="unapproved-block unapproved-text" data-block-id="{html.escape(item_id)}" title="{html.escape(item_id)}">'
                f"{inner}</div>"
            )
        return f'<div class="unapproved-text" data-block-id="{html.escape(item_id)}">{inner}</div>'

    all_ids = [bid for sec in ldef["sections"] for bid in sec.get("blocks") or []]
    n_app = (
        sum(1 for bid in all_ids if blocks[bid].get("approved"))
        + sum(1 for sec in ldef["sections"] if sections_cfg[sec["id"]].get("approved"))
    )
    n_tot = len(all_ids) + len(ldef["sections"])

    nav_links = []
    sec_htmls = []
    for sec in ldef["sections"]:
        sec_id = sec["id"]
        sec_meta = sections_cfg[sec_id]
        heading = sec_meta["text"].strip()
        heading_approved = bool(sec_meta.get("approved"))
        is_abs = bool(sec.get("is_abstract"))
        is_app = bool(sec.get("appendix"))

        rendered_blocks = []
        for bid in sec.get("blocks") or []:
            blk = blocks[bid]
            if approved_only and not blk.get("approved"):
                continue
            inner = _render_block_inner(bid, blk, content_path.parent, embed_images, fmt)
            rendered_blocks.append(wrap_approval(bid, bool(blk.get("approved")), inner))
        if sec.get("references") and cited:
            rendered_blocks.append(references_html(cited, bib, labels))

        if not rendered_blocks:
            continue

        if not is_abs:
            nav_cls = "hover:underline" if heading_approved else "hover:underline unapproved-nav"
            nav_links.append(f'<a href="#{html.escape(sec_id)}" class="{nav_cls}">{html.escape(heading)}</a>')

        if is_abs:
            hdr_html = wrap_approval(
                f"sections.{sec_id}",
                heading_approved,
                f'<h2 class="text-sm font-bold uppercase tracking-wider text-[var(--muted-foreground)]">{html.escape(heading)}</h2>',
            )
            sec_htmls.append(
                f'<section id="{html.escape(sec_id)}" class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-5 space-y-2">'
                f"{hdr_html}{''.join(rendered_blocks)}</section>"
            )
        else:
            extra_cls = "pt-6 border-t-2 border-[var(--border)] " if is_app else ""
            hdr_html = wrap_approval(
                f"sections.{sec_id}",
                heading_approved,
                f'<h2 class="text-xl font-bold border-b border-[var(--border)] pb-1">{html.escape(heading)}</h2>',
            )
            sec_htmls.append(
                f'<section id="{html.escape(sec_id)}" class="{extra_cls}space-y-4">'
                f"{hdr_html}{''.join(rendered_blocks)}</section>"
            )

    badge_html = wrap_approval(
        "metadata.badge",
        bool(meta["badge"]["approved"]),
        f'<div class="inline-block px-2.5 py-0.5 rounded-full text-xs font-medium bg-[var(--card)] border border-[var(--border)] text-[var(--muted-foreground)]">'
        f'{html.escape(meta["badge"]["text"].strip())} · Approved: {n_app}/{n_tot} blocks</div>',
    )
    title_html = wrap_approval(
        "metadata.title",
        bool(meta["title"]["approved"]),
        f'<h1 class="text-2xl sm:text-3xl font-bold tracking-tight leading-tight">{html.escape(meta["title"]["text"].strip())}</h1>',
    )
    authors_html = wrap_approval(
        "metadata.authors",
        bool(meta["authors"]["approved"]),
        f'<p class="text-sm text-[var(--muted-foreground)]">{html.escape(meta["authors"]["text"].strip())}</p>',
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(meta["title"]["text"].strip())}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .paper-prose p {{ margin-bottom: 0.85rem; line-height: 1.65; }}
    .math-display {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      text-align: center;
      padding: 0.7rem 1rem;
      margin: 0.5rem 0;
      border-radius: 0.5rem;
      background: color-mix(in srgb, var(--foreground, #f3f4f6) 5%, transparent);
      border: 1px solid var(--border, #374151);
      font-size: 0.88rem;
      overflow-x: auto;
    }}
    .code-block {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      line-height: 1.5;
      padding: 0.8rem 0.95rem;
      border-radius: 0.5rem;
      background: #0f172a;
      color: #e2e8f0;
      border: 1px solid #334155;
      overflow-x: auto;
      white-space: pre;
    }}
    .note-box {{
      border-left: 3px solid var(--primary, #3b82f6);
      background: color-mix(in srgb, var(--primary, #3b82f6) 8%, transparent);
    }}
    .unapproved-text,
    .unapproved-text p,
    .unapproved-text li,
    .unapproved-text td,
    .unapproved-text th,
    .unapproved-text h1,
    .unapproved-text h2,
    .unapproved-text figcaption,
    .unapproved-text .math-display,
    .unapproved-text .note-box,
    .unapproved-text .font-bold,
    .unapproved-nav {{
      color: #ef4444 !important;
    }}
    .unapproved-text .code-block {{
      border-color: #ef4444 !important;
      color: #fca5a5 !important;
    }}
    .unapproved-block {{
      position: relative;
      border-left: 3px solid #ef4444;
      padding-left: 0.75rem;
    }}
    .unapproved-block::before {{
      content: "\\25B8";
      position: absolute;
      left: -0.95rem;
      top: 0.1rem;
      color: #ef4444;
      font-size: 0.8rem;
      line-height: 1;
    }}
    .fig-card {{
      border: 1px solid var(--border, #374151);
      border-radius: 0.65rem;
      overflow: hidden;
      background: var(--card, #111827);
    }}
    .fig-canvas-wrap {{
      background: #ffffff;
      padding: 0.75rem 0.75rem 0.5rem 0.75rem;
      display: flex;
      justify-content: center;
    }}
    .fig-canvas-wrap img {{ width: 100%; height: auto; display: block; }}
    .fig-caption {{
      padding: 0.75rem 1rem;
      font-size: 0.82rem;
      line-height: 1.5;
      color: var(--muted-foreground, #9ca3af);
      border-top: 1px solid var(--border, #374151);
    }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid var(--border, #374151); padding: 0.45rem 0.6rem; }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased">
  <main class="max-w-4xl mx-auto px-5 py-8 space-y-8 paper-prose">
    <header class="text-center pb-6 border-b border-[var(--border)] space-y-3">
      {badge_html}
      {title_html}
      {authors_html}
      <nav class="flex flex-wrap justify-center gap-x-3.5 gap-y-1 text-xs text-blue-400 pt-1">
        {"".join(nav_links)}
      </nav>
    </header>
    {"".join(sec_htmls)}
  </main>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m paperkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Validate paper/content.yaml and paper/outline.yaml")

    p_stat = sub.add_parser("status", help="Show approval counts and rewrite paper/PROSE_STATUS.md")
    p_stat.add_argument("--layout", default=None)

    p_bld = sub.add_parser("build", help="Render paper HTML from YAML source")
    p_bld.add_argument("--layout", default=None)
    p_bld.add_argument("--review", action="store_true", help="Highlight unapproved blocks in red with margin chevrons")
    p_bld.add_argument("--approved-only", action="store_true", help="Render only approved: true blocks")
    p_bld.add_argument("--embed-images", action="store_true", help="Inline PNG figures as base64 data URIs")
    p_bld.add_argument("--out", default=str(DEFAULT_OUT_HTML))

    args = parser.parse_args(argv)
    if args.cmd == "check":
        errs = check_paper()
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print("OK: paper/content.yaml and paper/outline.yaml passed all checks.")
        return 0
    if args.cmd == "status":
        app, tot, _ = write_status_report(layout_name=args.layout)
        print(f"Approved: {app}/{tot} pieces ({tot - app} unapproved). Updated {DEFAULT_STATUS_MD}.")
        return 0
    if args.cmd == "build":
        out = build_html(
            layout_name=args.layout,
            review=args.review,
            approved_only=args.approved_only,
            embed_images=args.embed_images,
            out_path=Path(args.out),
        )
        print(f"Built {out} (review={args.review}, approved_only={args.approved_only})")
        return 0
    return 1
