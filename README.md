# JSTR: How LLM Compute Scales on NP-Hard Joint Selection

Empirical benchmark, evaluation runner, and approval-gated paper pipeline investigating **how test-time compute in reasoning LLMs scales with search-space size (`2^n`), per-function evaluation depth (`s`), and tool-output token cost** on procedurally generated NP-hard Python subset-selection problems.

- **Full Project State, Results, Open Questions & Next-Step Budgets:** [`PROJECT_STATE.md`](./PROJECT_STATE.md)
- **Complete Chronological Run Ledger (`13,288` evals, `$79.53`):** [`LOG.md`](./LOG.md)
- **Paper Draft 2 & Approval Tracker (`0/76` approved):** [`paper/paper_draft.html`](./paper/paper_draft.html) · [`paper/PROSE_STATUS.md`](./paper/PROSE_STATUS.md) · frozen draft 1: [`paper/drafts/draft1/`](./paper/drafts/draft1/)
- **Draft-2 pre-registration:** [`paper/PREREG_v3_followups.md`](./paper/PREREG_v3_followups.md) · follow-up analysis: `python3 -m jstr.analysis.v3_followups` then `python3 -m jstr.analysis.v3_followups_figures`
- **Insights & Parking Lot:** [`paper/INSIGHTS.md`](./paper/INSIGHTS.md) · [`paper/OUT_OF_SCOPE.md`](./paper/OUT_OF_SCOPE.md)

---

## Repository Structure

```text
JSTR/
├── PROJECT_STATE.md                # Comprehensive project status, verified results, open questions & cost estimates
├── LOG.md                          # Chronological ledger of all 14 experimental runs
├── jstr/
│   ├── tasks/
│   │   ├── python_binary.py        # Active v3 Full Binary 2^n Python subset-selection task & exact O(2^n) solver
│   │   ├── python_subset.py        # Phase 2 fixed-cardinality C(n, k) generator + Trap 1 & Trap 2
│   │   └── ...                     # Earlier prototype tasks (match_k, sequential_depth, zebra, transform_portfolio)
│   ├── runner/
│   │   ├── openrouter.py           # Budget-capped OpenRouter runner (provider pinning, shared tool budgets, 512-tok fallback)
│   │   └── parallel.py             # High-concurrency multi-model pool runner
│   └── analysis/
│       ├── v3_figures.py           # Reproducible 300-DPI main paper & Appendix A figures
│       └── v2_figures.py           # Reproducible 300-DPI Appendix B cross-model C(n, k) figures
├── paperkit/                       # Approval-gated YAML-to-HTML paper compiler (`check`, `status`, `build`)
├── paper/
│   ├── content.yaml                # Single source of truth for all approval-gated manuscript pieces
│   ├── outline.yaml                # Section/block ordering and layout definitions
│   ├── paper_draft.html            # Rendered manuscript (unapproved pieces shown in red)
│   ├── PROSE_STATUS.md             # Auto-generated approval checklist
│   ├── references.bib              # Bibliography for [@key] citations (research notes in related_work/)
│   ├── data/                       # Draft-2 analysis summary and per-instance interaction spectra (JSON)
│   └── figures/                    # All generated 300-DPI PNG figures
├── tests/                          # Automated pytest suite
└── legacy/                         # Original 2024 exploratory tasks (dinner_party, game_of_set)
```

---

## Quick Start

1. **Configure OpenRouter API key** (gitignored):
   ```bash
   echo 'OPENROUTER_API_KEY=sk-or-v1-...' > .env
   ```

2. **Check and build the approval-gated manuscript:**
   ```bash
   python3 -m paperkit check
   python3 -m paperkit status
   python3 -m paperkit build --review
   ```

3. **Run the full unit test suite:**
   ```bash
   python3 -m pytest -q tests/
   ```
