"""Unit tests for the approval-gated paperkit system."""

from __future__ import annotations

from pathlib import Path

from paperkit.cli import build_html, check_paper, load_yaml, write_status_report


def test_content_and_outline_pass_check() -> None:
    errs = check_paper()
    assert errs == [], f"paperkit check failed: {errs}"


def test_all_initial_blocks_marked_unapproved() -> None:
    content = load_yaml(Path("paper/content.yaml"))
    for k, m in content["metadata"].items():
        assert m["approved"] is False, f"metadata.{k} should start unapproved"
    for sid, sdef in content["sections"].items():
        assert sdef["approved"] is False, f"sections.{sid} should start unapproved"
    for bid, blk in content["blocks"].items():
        assert blk["approved"] is False, f"block '{bid}' should start unapproved"
        assert "notes" not in blk, f"AI must never write Andrew's 'notes' field in '{bid}'"


def test_status_and_review_build(tmp_path: Path) -> None:
    status_path = tmp_path / "PROSE_STATUS.md"
    approved, total, report = write_status_report(status_md_path=status_path)
    assert approved == 0
    assert total >= 20
    assert "Unapproved Blocks" in report
    assert status_path.exists()

    out_review = tmp_path / "review.html"
    build_html(out_path=out_review, review=True, approved_only=False)
    html_text = out_review.read_text(encoding="utf-8")
    assert "UNAPPROVED" not in html_text
    assert "unapproved-block" in html_text
    assert "unapproved-text" in html_text
    assert "abs_problem" in html_text

    # Even without --review, unapproved blocks still render red (`unapproved-text`)
    out_plain = tmp_path / "plain.html"
    build_html(out_path=out_plain, review=False, approved_only=False)
    plain_text = out_plain.read_text(encoding="utf-8")
    assert 'class="unapproved-text"' in plain_text
    assert 'class="unapproved-block' not in plain_text

    out_app_only = tmp_path / "approved_only.html"
    build_html(out_path=out_app_only, review=False, approved_only=True)
    app_text = out_app_only.read_text(encoding="utf-8")
    assert "abs_problem" not in app_text
    assert "<section" not in app_text
