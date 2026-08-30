# Reproduction guide

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Reference Python version: `3.13.5`.

## 2. Fast numerical verification (no HSI raw files required)

```bash
python code/verify_v10_regressions.py
python code/verify_v12_regressions.py
```

These tests verify deterministic HOSVD, samplewise TT/K-STTM identities, PSD properties, and the V12 core-weight transforms.

## 3. Base real-data / mechanism experiments

The historical driver is retained as:

```bash
python code/run_eswa_v7.py
```

It regenerates the non-HSI baseline/mechanism outputs used by later build scripts. Exact output paths are relative to the repository root unless overridden by the scripts.

## 4. Indian Pines

After placing the verified files in `data/`:

```bash
python code/preflight_hsi_v8.py --data-dir data
```

Formal HSI scripts are retained separately so that each method/split can be audited. See:

- `code/run_hsi_indian_pines_v8.py`
- `code/run_hsi_method.py`
- `code/run_v102_hsi_guard_sensitivity.py`
- `code/eval_v102_hsi_guard_cached.py`

Machine-readable split audits and selections are under `results/hsi_v8/` and `results/v10_2/` when generated.

## 5. Pavia University

After placing `PaviaU.mat` and `PaviaU_gt.mat` in `data/`:

```bash
bash code/run_pavia_v11_all.sh
```

The method-specific scripts are also retained for auditable reruns:

- `code/run_hsi_pavia_v11.py`
- `code/run_pavia_method_v11.py`
- `code/run_pavia_ksttm_v11.py`

## 6. V12 diagnostics

```bash
python code/run_v12_core_ablation.py
python code/run_v12_large_n_scaling.py
```

The core-weight HSI component requires the public HSI data/cached tensors used by the formal scene protocol; the controlled large-`n` scaling experiment is synthetic and self-contained.

## 7. Figures and manuscript build helpers

Figure/build scripts are retained under `code/` for traceability. They consume machine-readable CSV/JSON results rather than manually entered table values.

## Important scope note

The repository contains development-stage script names (`v8`, `v10`, `v10_2`, `v11`, `v12`). These names are provenance labels only. The final submitted mathematical formulation is the signed core-weighted kernel defined in the manuscript.
