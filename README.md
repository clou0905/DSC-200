# Global $\text{PM}_{2.5}$ Advection–Diffusion Model

A course project for UCSD DSC-200 (Fall 2026) implementing a hybrid physics–machine learning model that forecasts global surface $\text{PM}_{2.5}$ concentrations on a $0.75^\circ \times 0.75^\circ$ spherical grid by coupling a weak-form finite-element transport solver with neural sub-grid closures.

## Overview

Forecasting global fine particulate matter ($\text{PM}_{2.5}$, airborne particles with diameter $\le 2.5\,\mu\text{m}$) requires capturing both large-scale atmospheric transport and local chemical and emission processes. Purely statistical machine learning models do not enforce conservation or wind-driven transport laws across shifting weather regimes, whereas standalone numerical solvers struggle to represent unresolved local emissions, deposition, and turbulent mixing without manual parameter tuning.

This implementation pairs a **weak-form** (integral) spherical **finite-element method (FEM)** discretization on a $0.75^\circ \times 0.75^\circ$ triangulated globe with lightweight pointwise neural parameterizations:

- **Spherical FEM transport:** Using an integral formulation over triangular elements avoids singular second derivatives and polar cell distortion near $\pm 90^\circ$ latitude. **Row-sum mass lumping** (diagonalizing the mass matrix) and matrix-free tensor assembly eliminate large sparse linear solves.
- **Neural sub-grid closures:** Rather than replacing the governing partial differential equation (PDE), two **multilayer perceptrons (MLPs)** and per-grid-cell scaling maps predict only physically constrained sub-grid diffusivity and net source/sink rates.

For the physical principles and mathematical derivation, see [Theory](theory.md).

## Prerequisites

- **Supported Operating Systems:** Linux, macOS, and Windows.
- **Python Runtime:** Python `3.12` or `3.13`.
- **Dependencies** (pinned in [requirements.txt](requirements.txt)):
  - `numpy==2.5.4`
  - `pandas==3.0.6`
  - `xarray==2026.9.0`
  - `netCDF4==1.7.4`
  - `torch==2.14.1+cu130` (installed via `--extra-index-url https://download.pytorch.org/whl/cu130`; use standard PyPI `torch` on CPU-only or macOS systems).
- **Hardware:** NVIDIA GPU with CUDA 13.0 for GPU acceleration, or CPU fallback (`Model` automatically selects `cuda` when available, otherwise `cpu`).
- **External Accounts (Optional):** A free Copernicus Climate Data Store (CDS) / Atmosphere Data Store (ADS) account and API key (`~/.cdsapirc`) are required only if downloading raw **reanalysis** data (historical gridded reconstructions combining observations with atmospheric models) via `cdsapi`.

## Data Sources

The model consumes two global gridded reanalysis products from ECMWF (European Centre for Medium-Range Weather Forecasts) on an identical $0.75^\circ \times 0.75^\circ$ regular latitude–longitude grid (`241` latitudes from $90.0^\circ$ to $-90.0^\circ$, `480` longitudes from $0.0^\circ$ to $359.25^\circ$) at 3-hourly UTC intervals (`00:00`, `03:00`, …, `21:00` UTC):

1. **ERA5 Single-Level Reanalysis:** <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download>
   - Provides 10 m wind components (`u10`, `v10`), near-surface meteorology (`t2m`, `d2m`, `blh`, `ssrd`, plus unused `tp`), and the static land-sea mask (`lsm`).
2. **CAMS Global Reanalysis (EAC4):** <https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4?tab=overview>
   - Provides near-surface $\text{PM}_{2.5}$ mass concentration (`pm2p5`), used as the initial state $C_t$ and ground-truth target $C_{t+1}$.

## Setup

From the project root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

`requirements.txt` pins the CUDA 13.0 wheel (`torch==2.14.1+cu130`) via PyTorch's `cu130` index. On CPU-only or macOS systems where CUDA wheels are unavailable, install the remaining dependencies and standard PyPI `torch` instead.

## Usage

Run all commands from the project root. Dataset paths are resolved relative to the directory containing `read_datasets.py`, and the corresponding NetCDF files must already be present in `datasets/`.

### Training

```bash
python main.py
```

Training uses CUDA when available and falls back to CPU. The script prints the active device, step count, chosen learning rates, and a running loss and mass-weighted MAE every 50 steps. Upon completion, it writes `checkpoint.pt` next to `main.py` containing the model `state_dict` and the month range `(2022, 1, 2024, 12)`.

To train on a different date range, update the `train_datasets(2022, 1, 2024, 12)` call in `main.py`.

### Dataset Inspection

```bash
python read_datasets.py
```

This loads January 2022 and prints the first rows of the merged ERA5 and $\text{PM}_{2.5}$ table.
