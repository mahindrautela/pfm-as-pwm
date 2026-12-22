# Phase I manuscript

[Compiled draft](main.pdf) · [Source](main.tex) · [Analysis data](../reports/phase1/results.json) · [Design](../EXPERIMENT_DESIGN.md)

The draft uses the [official ICML 2026 style files](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip) with the preprint option. Author details remain anonymous. All empirical inputs come from the Phase I collection. The recorded study contains 36 complete pairs. On new partial runs, the manuscript labels incomplete comparisons. Its paired estimates use one seed and apply to a fixed schedule and in-range coefficients.

## Rebuild from distributed files

Run from `phase-1/` with TeX Live or MiKTeX, latexmk, pdfLaTeX, BibTeX and TikZ. To compile the supplied tables and figures, use

```sh
latexmk -cd -pdf -halt-on-error -interaction=nonstopmode paper/main.tex
```

To regenerate figures and tables from the portable evidence first, install the [Python dependencies](../requirements.txt) and run

```sh
python paper/generate.py
latexmk -cd -pdf -halt-on-error -interaction=nonstopmode paper/main.tex
```

The paper references `../reports/wave_response.pdf` relative to the TeX file. Keep the Phase I directory structure intact. No model weights or trajectory arrays are needed for these two build paths.

## Rebuild from local training artifacts

```sh
python src/report.py --paper
python src/report.py --paper --require-complete
```

The first command allows partial results. The second requires a full matrix. Both rebuild the portable evidence, manuscript tables and PDF from the local runs and persistence baselines. Always run from the Phase I directory.

- `main.tex` contains the narrative, measurement definitions and numerical protocol.
- `generate.py` reads `reports/phase1/results.json`, `reports/datasets.json`, `reports/smoke.json` and `reports/checks/summary.json`. It checks data fingerprints and updates claims, counts, solver summaries and paired outcome tables.
- `interpretation.tex` discusses the recorded Phase I measurements. The generator includes these paragraphs only if the portable `results.json` matches the reviewed SHA-256 digest. For a new run with different results, it calculates the descriptive comparisons from that run and leaves the recorded interpretation out.
- `diagnostics.py` plots forecast gains, response errors, error under incorrect parameters and training cost once matched outcomes exist.
- `figures/design.tex` and `figures/architecture.tex` are source drawings. The solver figure uses two new vectors for IC 20, with all coordinates held fixed except damping. The field comparison uses the first joint-holdout trajectory for the three-coefficient AD fields model, selected by ID.
- Files under `tables/` are generated. Update their inputs or the generator to change them. The queue refreshes local evidence and the draft after matched pairs when launched with `--publish`.

Before public release, check the completeness count and review the interpretation, author information and final figure placement. Numerical differences across devices may change the evidence and pagination.
