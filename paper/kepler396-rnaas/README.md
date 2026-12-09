# Kepler-396 d: Research Note of the AAS

**Status:** submitted to Research Notes of the AAS on 2026-12-09; this is the submitted version.

AASTeX v7 source for a short research note on Kepler-396's third planet (research log §20 and §23,
PRs #24–#27). Sole author: Victoria Lopatynska.

- `kepler396_rnaas.tex`: the note (RNAAS limits: 1,500 words incl. references, abstract ≤ 150, one figure).
- `kepler396.bib`: references.
- `make_figure.py`: Figure 1 from `docs/predictions/kepler396_predictions_2026-12.csv`
  (`uv run --extra plots python paper/kepler396-rnaas/make_figure.py`).

Build with `aastex701.cls` and `aasjournalv7.bst` (CTAN `aastex`, or Overleaf):

```bash
latexmk -pdf kepler396_rnaas.tex
```
