# Core-Weighted Tucker Kernels for Scalable Tensor Classification

Reproducibility repository for the manuscript by **Yanjie Wang** and **Yang Shun**.

This repository contains the experiment code, machine-readable result tables, split/model-selection audits, numerical regression tests, and manuscript figures used in the final submission package. Raw third-party benchmark data are **not redistributed**.

## Main contributions reproduced here

- signed core-weighted Tucker kernels with Gaussian and Mexican-Hat base kernels;
- deterministic HOSVD conventions and numerical invariance checks;
- exact dense-core tensor contractions;
- mode-coupled random Fourier features (CRFF);
- vector, Tucker-linear, WSEK, DuSK, and samplewise K-STTM baselines;
- spatially disjoint Indian Pines and Pavia University experiments;
- Signed / Magnitude / Energy / Uniform core-weight ablation;
- second- and third-order random-feature diagnostics;
- controlled sample-size scaling from `n=250` to `n=2000`.

## Quick integrity check

Reference environment: Python 3.13.5. Install the pinned packages:

```bash
python -m pip install -r requirements.txt
```

Then run the two numerical regression suites:

```bash
python code/verify_v10_regressions.py
python code/verify_v12_regressions.py
```

The expected checks include machine-precision deterministic-HOSVD agreement, full-rank TT reconstruction, the K-STTM linear-product identity, positive-semidefinite Gaussian Prod/Sum Gram matrices, and positive-semidefinite V12 core-weight controls.

## Public benchmark data

See [`DATA_SOURCES.md`](DATA_SOURCES.md) and [`data/README.md`](data/README.md). The HSI scripts verify exact SHA256 hashes before formal runs.

## Re-running experiments

See [`REPRODUCE.md`](REPRODUCE.md). Development identifiers such as `v8`, `v10_2`, `v11`, and `v12` are retained in script/result names because they point to the exact outputs generated during the project. They do **not** denote different submitted scientific formulations; the final formulation is the one described in the accompanying manuscript.

## Repository structure

- `code/` - experiment, audit, figure, and regression-test scripts
- `results/` - raw/repeat-level metrics, model selections, timing, split audits, and ablations
- `figures/` - figures generated from the supplied results
- `data/` - data-placement instructions only; no third-party raw data
- `requirements.txt`, `environment.yml`, `environment.json` - reference environment
- `CITATION.cff` - citation metadata
- `.zenodo.json` - Zenodo-ready metadata template

## AI-assisted code disclosure

As disclosed in the manuscript, ChatGPT assisted with drafting portions of experimental/reproducibility code. Retained code was manually reviewed and accepted only after applicable analytic-identity checks, numerical regression tests, fixed-seed reruns, and agreement between raw outputs and manuscript tables. AI was not used to alter labels/data, suppress unfavorable baselines, or select outcomes after inspecting test performance.

## License

No software license is imposed in this prepared archive. Before making the GitHub repository public, the authors should choose and add an appropriate license (for example MIT/BSD for code if desired) after considering institutional and co-author requirements.
