# Changelog

## 0.3.0 (22 December 2026)

- Extra-planet check with Kepler + TESS times: separate error scale for each mission, and
  every warning is tested again with a free timing offset between the missions.
- Renamed in code: import package `ttvcompanion`, command `ttvcompanion`, PyPI distribution
  `ttv-companion-finder` (earlier versions: `umbra-ttv`). `umbra` still works as a command
  alias and, with a deprecation warning, as an import name; models saved before the
  rename load unchanged.
- Documentation site.

## 0.2.0 (10 December 2026)

- Public name **TTV Companion Finder** in the web app and docs (package `umbra-ttv` and
  command `umbra` unchanged).
- Web app: works on phones; plainer words for first-time visitors.
- Web app: joint fit when both planets transit; the Kepler-396 demo uses it.
- Physics check: warns when another planet is likely; the orbit view draws the possible
  extra planet (or known candidate orbits, e.g. Kepler-396 d).
- Free static demo on Hugging Face Spaces.
- Kepler-396: dated transit predictions per candidate planet d (December 2026 to
  September 2027), Hill pre-filter check and relaxed-filter period profiles.
- `CITATION.cff`.

## Kepler-396 predictions (9 December 2026)

Archived on Zenodo: [doi:10.5281/zenodo.25021272](https://doi.org/10.5281/zenodo.25021272).

## 0.1.0

First release on PyPI (`umbra-ttv`).
