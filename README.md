# Global $\text{PM}\_{2.5}$ Advection–Diffusion Model

A course project for UCSD DSC-200 (Fall 2026) implementing a hybrid physics–machine learning model that forecasts global surface $\text{PM}\_{2.5}$ concentrations on a $0.75^\circ \times 0.75^\circ$ spherical grid by coupling a weak-form finite-element transport solver with neural sub-grid closures.

## Overview

Forecasting global fine particulate matter ($\text{PM}\_{2.5}$, airborne particles with diameter $\le 2.5\,\mu\text{m}$) requires capturing both large-scale atmospheric transport and local chemical and emission processes. Purely statistical machine learning models do not enforce conservation or wind-driven transport laws across shifting weather regimes, whereas standalone numerical solvers struggle to represent unresolved local emissions, deposition, and turbulent mixing without manual parameter tuning.

This implementation pairs a **weak-form** (integral) spherical **finite-element method (FEM)** discretization on a $0.75^\circ \times 0.75^\circ$ triangulated globe with lightweight pointwise neural parameterizations:

- **Spherical FEM transport:** Using an integral formulation over triangular elements avoids singular second derivatives and polar cell distortion near $\pm 90^\circ$ latitude. **Row-sum mass lumping** (diagonalizing the mass matrix) and matrix-free tensor assembly eliminate large sparse linear solves.
- **Neural sub-grid closures:** Rather than replacing the governing partial differential equation (PDE), two **multilayer perceptrons (MLPs)** and per-grid-cell scaling maps predict only physically constrained sub-grid diffusivity and net source/sink rates.

## Modules

The forecast is the model files below. `test.py` and `visualization.py` are separate scripts: they call the trained model from outside and do not define the PDE, the encoders, or the training update.

### Model

| File | Role |
| --- | --- |
| `read_datasets.py` | Opens one month of ERA5 and EAC4 NetCDF files, plus the static land-sea mask `lsm.nc`. |
| `utilize.py` | Converts units (EAC4 kg/m³ to μg/m³, ERA5 `ssrd` from J/m² over 3 hours to W/m²), walks a month range, and stacks the series into `train_datasets` and `test_datasets`. |
| `encoder.py` | Pointwise closures: `SourceSink` (emission minus removal) and `Diffusivity`, each an MLP on boundary-layer height, temperature, dewpoint, solar radiation, wind speed, and the land-sea mask. Also stores the training-period feature mean and standard deviation. |
| `model.py` | Spherical grid, weak-form advection and diffusion, lumped mass, and `Model.C_predict`, the explicit 3-hour step. |
| `SUPG.py` | Streamline-upwind Petrov–Galerkin stabilization added to the residual when `SUPG=True`. |
| `evaluation.py` | Scores a forecast against observations: spherical $L^2$, $H^1$ seminorm, and area-weighted RMSE, MAE, NMB, and $R^2$. |
| `main.py` | Trains on `(2022, 1)`–`(2024, 12)`, writes `checkpoint.pt` (weights, Adam state, step, training months, and the evaluation range), then scores the held-out year 2025. |

### Scripts

`test.py` and `visualization.py` sit outside the model. Neither one is imported by `main.py`.

- **`test.py`** runs unit tests (`UT-*`) on synthetic inputs and functional tests (`FT-*`) on the NetCDF files. `FT4` and `FT5` load `checkpoint.pt`. Without that file they are skipped.
- **`visualization.py`** draws the publication figures from saved `.pt` files. It does not train and does not read `checkpoint.pt`.

## Prerequisites

- **Supported Operating Systems:** Linux, macOS, and Windows.
- **Python Runtime:** Python `3.12` or `3.13`.
- **Dependencies** (pinned in [requirements.txt](requirements.txt)):
  - `numpy==2.5.4`
  - `pandas==3.0.6`
  - `xarray==2026.9.0`
  - `netCDF4==1.7.4`
  - `torch==2.14.1+cu130` (installed via `--extra-index-url https://download.pytorch.org/whl/cu130`; use standard PyPI `torch` on CPU-only or macOS systems).
  - `matplotlib==3.10.8` and `cartopy==0.26.0`, used only by `visualization.py`.
- **Hardware:** NVIDIA GPU with CUDA 13.0 for GPU acceleration, or CPU fallback. `main.py` selects `cuda` when available, otherwise `cpu`.
- **Data:** The NetCDF files are not in this repository. Download them yourself (see [Data Sources](#data-sources)) and place them where `read_datasets.py` already looks.

## Data Sources

The model consumes two global gridded reanalysis products from ECMWF (European Centre for Medium-Range Weather Forecasts) on an identical $0.75^\circ \times 0.75^\circ$ regular latitude–longitude grid (`241` latitudes from $90.0^\circ$ to $-90.0^\circ$, `480` longitudes from $0.0^\circ$ to $359.25^\circ$) at 3-hourly UTC intervals (`00:00`, `03:00`, …, `21:00` UTC):

1. **ERA5 Single-Level Reanalysis:** <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download>
   - Provides 10 m wind components (`u10`, `v10`), near-surface meteorology (`t2m`, `d2m`, `blh`, `ssrd`, plus unused `tp`), and the static land-sea mask (`lsm`).
2. **CAMS Global Reanalysis (EAC4):** <https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4?tab=overview>
   - Provides near-surface $\text{PM}\_{2.5}$ mass concentration (`pm2p5`), used as the initial state $C\_t$ and ground-truth target $C\_{t+1}$.

These files are not shipped with the code. Download them from CDS and ADS. `read_datasets.py` reads them from:

```text
datasets/era5_3h_0p75/era5_3h_0p75_YYYYMM.nc
datasets/eac4_pm2p5/pm2p5_YYYYMM.nc
datasets/eac4_pm2p5/lsm.nc
```

Those paths are relative to the directory that contains `read_datasets.py`.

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

Run all commands from the project root.

### Training

```bash
python main.py
```

`main.py` selects CUDA when it is available and otherwise uses the CPU. The script prints the active device, step count, chosen learning rates, and a running loss and mass-weighted scores every 50 steps. Upon completion, it writes `checkpoint.pt` next to `main.py`. The file contains the model `state_dict`, the Adam state, the step count, the training months `(2022, 1, 2024, 12)`, and the evaluation range `(2025, 1, 2025, 12)`.

To train or score a different date range, change `TRAIN` and `EVAL` at the top of `main.py`.

### Dataset Inspection

```bash
python read_datasets.py
```

This loads January 2022 and prints the first rows of the merged ERA5 and $\text{PM}\_{2.5}$ table.

### Tests

```bash
python test.py -v
```

`test.py` is a script, not part of the model. The unit tests do not read NetCDF files. The functional tests do. `FT4` and `FT5` also need `checkpoint.pt` from a finished `python main.py` run.

### Visualization

`visualization.py` is a script, not part of the model. It does not train. Run it after a completed pass has written the checkpoint `.pt` files:

```bash
python visualization.py
```

`--checkpoints` and `--figures` override the default directories for the saved `.pt` files and the output figures.
