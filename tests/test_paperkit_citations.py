"""Tests for paperkit author-year citations."""

from __future__ import annotations

from pathlib import Path

from paperkit.citations import collect_keys, make_labels, parse_bib, references_html, render_citations

BIB = r"""
@inproceedings{snell2024scaling,
  title     = {Scaling {LLM} Test-Time Compute Optimally},
  author    = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
  booktitle = {ICLR},
  year      = {2025}
}

@article{deepseek2025r1,
  title   = {{DeepSeek-R1}: Incentivizing Reasoning},
  author  = {{DeepSeek-AI} and Guo, Daya and others},
  journal = {Nature},
  year    = {2025}
}

@misc{lawsen2025comment,
  title  = {Comment on the Illusion of Thinking},
  author = {Lawsen, A.},
  year   = {2025},
  eprint = {2506.09250}
}

@misc{lawsen2025illusion,
  title  = {The Illusion of the Illusion of Thinking},
  author = {Lawsen, A.},
  year   = {2025},
  eprint = {2506.00001}
}

@article{hordijk1998amplitude,
  title   = {Amplitude Spectra of Fitness Landscapes},
  author  = {Hordijk, Wim and Stadler, Peter F.},
  journal = {Advances in Complex Systems},
  year    = {1998}
}

@misc{marjanovic2025thoughtology,
  title  = {Thoughtology},
  author = {Marjanovi{\'c}, Sara Vera and Patel, Arkil and Reddy, Siva},
  year   = {2025}
}
"""


def _bib(tmp_path: Path) -> dict:
    p = tmp_path / "references.bib"
    p.write_text(BIB, encoding="utf-8")
    return parse_bib(p)


def test_parse_bib_fields(tmp_path: Path) -> None:
    bib = _bib(tmp_path)
    assert set(bib) == {
        "snell2024scaling",
        "deepseek2025r1",
        "lawsen2025comment",
        "lawsen2025illusion",
        "hordijk1998amplitude",
        "marjanovic2025thoughtology",
    }
    assert bib["snell2024scaling"]["year"] == "2025"
    assert bib["snell2024scaling"]["title"] == "Scaling {LLM} Test-Time Compute Optimally"


def test_collect_keys_parenthetical_and_narrative() -> None:
    text = "As shown [@a2020x; @b2021y], and @c2022z argues; email me@host.com is not a key."
    assert collect_keys(text) == ["a2020x", "b2021y", "c2022z"]


def test_labels_and_rendering(tmp_path: Path) -> None:
    bib = _bib(tmp_path)
    keys = list(bib)
    labels = make_labels(keys, bib)
    assert labels["snell2024scaling"] == ("Snell et al.", "2025")
    assert labels["deepseek2025r1"] == ("DeepSeek-AI", "2025")
    assert labels["hordijk1998amplitude"] == ("Hordijk and Stadler", "1998")
    assert labels["marjanovic2025thoughtology"] == ("Marjanović et al.", "2025")
    # Same author and year: suffixes ordered by title.
    assert labels["lawsen2025comment"] == ("Lawsen", "2025a")
    assert labels["lawsen2025illusion"] == ("Lawsen", "2025b")

    out = render_citations("Tokens grow [@snell2024scaling; @deepseek2025r1]. @hordijk1998amplitude define B1.", labels)
    assert "(<a href=\"#ref-snell2024scaling\" class=\"cite\">Snell et al., 2025</a>; " in out
    assert "Hordijk and Stadler (<a href=\"#ref-hordijk1998amplitude\" class=\"cite\">1998</a>) define" in out


def test_references_list_only_cited_sorted(tmp_path: Path) -> None:
    bib = _bib(tmp_path)
    cited = ["snell2024scaling", "hordijk1998amplitude", "snell2024scaling"]
    labels = make_labels(cited, bib)
    out = references_html(cited, bib, labels)
    assert out.count("<li ") == 2
    assert out.index("ref-hordijk1998amplitude") < out.index("ref-snell2024scaling")
    assert "Scaling LLM Test-Time Compute Optimally" in out
