# Citing

If you use TTV Companion Finder, please cite the software. GitHub's **Cite this
repository** button (from [`CITATION.cff`](https://github.com/victoria-lpt/umbra/blob/main/CITATION.cff))
gives APA and BibTeX.

```bibtex
@software{lopatynska_ttv_companion_finder,
  author  = {Lopatynska, Victoria},
  title   = {TTV Companion Finder: inference of hidden exoplanets from transit timing variations},
  url     = {https://github.com/victoria-lpt/umbra},
  license = {MIT}
}
```

The Kepler-396 transit predictions have their own archived release:
[doi:10.5281/zenodo.25021272](https://doi.org/10.5281/zenodo.25021272).

## Data

The Kepler transit times come from Holczer et al. (2016, ApJS 225, 9) via VizieR;
light curves from MAST (Kepler, TESS); stellar and planet parameters from the NASA
Exoplanet Archive. N-body integrations use REBOUND and TTVFast; the neural posterior
uses `sbi` and PyTorch.

## License

MIT, see [LICENSE](https://github.com/victoria-lpt/umbra/blob/main/LICENSE).
