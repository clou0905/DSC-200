"""Publication figures from saved evaluation files. This module does not train."""
import os

# Torch and Cartopy each ship an OpenMP runtime. On Windows the second load
# aborts unless this is set before either native library initializes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
FIGURE_DIR = ROOT / "figures"
SPATIAL_MAE_PT = "spatial_mae.pt"
TEST_METRICS_LAST_PT = "test_metrics_last.pt"
TRAINING_HISTORY_PT = "training_history.pt"
COMPARISON_PT = "comparison.pt"
TEST_PREDICTIONS_LAST = "test_predictions_last.pt"
FIG_SPATIAL_PNG = "spatial_mae.png"
FIG_SPATIAL_PDF = "spatial_mae.pdf"
FIG_TEST_PNG = "test_metrics.png"
FIG_TEST_PDF = "test_metrics.pdf"
FIG_TRAIN_PNG = "training_history.png"
FIG_TRAIN_PDF = "training_history.pdf"
FIG_COMPARE_PNG = "comparison.png"
FIG_COMPARE_PDF = "comparison.pdf"
FIG_PRED_PNG = "pred_vs_obs_last120.png"
FIG_PRED_PDF = "pred_vs_obs_last120.pdf"


def pair_metrics(measured, estimated):
    """Scores of estimated against measured, plus the ordinary-least-squares line."""
    x = np.asarray(measured, dtype=np.float64).ravel()
    y = np.asarray(estimated, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"measured length {x.shape[0]} does not match estimated {y.shape[0]}")
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if x.size < 2:
        raise ValueError("pair_metrics needs at least two finite pairs")
    slope, intercept = np.polyfit(x, y, 1)
    error = y - x
    mse = float(np.mean(error ** 2))
    variance = float(np.mean((x - x.mean()) ** 2))
    mean_measured = float(np.mean(x))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(1.0 - mse / variance) if variance > 0.0 else float("nan"),
        "rmse": float(np.sqrt(mse)),
        "nrmse": float(np.sqrt(mse) / mean_measured) if mean_measured != 0.0 else float("nan"),
        "mae": float(np.mean(np.abs(error))),
    }

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.geoaxes import GeoAxes
    from cartopy.util import add_cyclic_point
except ImportError as exc:
    raise ImportError("Cartopy is required. Install it with pip install cartopy.") from exc


PANELS = (
    ("r2", "R²", "R²"),
    ("rmse", "RMSE", "μg/m³"),
    ("mae", "MAE", "μg/m³"),
    ("nmb", "NMB", "%"),
    ("l2", "L² error", "μg/m³·m"),
    ("h1", "H¹ seminorm error", "μg/m³"),
)


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_saved(path, required):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Place the saved evaluation file in the checkpoint directory; plotting does not retrain."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    return data


def as_numpy(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def as_timestamps(value):
    value = as_numpy(value)
    if np.issubdtype(value.dtype, np.datetime64):
        return value.astype("datetime64[ns]")
    return np.asarray(value, dtype="datetime64[ns]")


def pretty_time(value):
    text = np.datetime_as_string(np.datetime64(value, "s"), unit="m")
    return text.replace("T", " ")


def save_figure(fig, png_path, pdf_path):
    png_path = Path(png_path)
    pdf_path = Path(pdf_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {png_path}", flush=True)
    print(f"saved {pdf_path}", flush=True)


def add_boundaries(ax):
    errors = []
    for scale in ("50m", "110m"):
        try:
            ax.coastlines(resolution=scale, linewidth=0.45, color="black", zorder=4)
            ax.add_feature(
                cfeature.BORDERS.with_scale(scale),
                linewidth=0.25,
                edgecolor="0.1",
                zorder=4,
            )
            return scale
        except Exception as exc:
            errors.append(f"{scale}: {exc}")
    raise RuntimeError("Cartopy coastline and border data are unavailable\n" + "\n".join(errors))


def display_field(field, latitude, longitude, mask):
    """Reorder a dataset-ordered field for a continuous Plate Carrée map.

    The returned array is for display only. Longitude is shifted so the periodic
    boundary lies at the date line, and the first column is repeated at +360°.
    """
    data = np.array(as_numpy(field), dtype=np.float64, copy=True)
    lat = np.array(as_numpy(latitude), dtype=np.float64, copy=True)
    lon = np.array(as_numpy(longitude), dtype=np.float64, copy=True)
    valid = np.array(as_numpy(mask), dtype=bool, copy=True)
    if data.shape != valid.shape:
        raise ValueError(f"mask shape {valid.shape} does not match the field {data.shape}")
    if data.shape != (lat.shape[0], lon.shape[0]):
        raise ValueError(
            f"field shape {data.shape} does not match coordinates "
            f"{(int(lat.shape[0]), int(lon.shape[0]))}"
        )
    data[~valid] = np.nan
    shifted = np.where(lon > 180.0, lon - 360.0, lon)
    order = np.argsort(shifted, kind="mergesort")
    data = data[:, order]
    shifted = shifted[order]
    if np.any(np.diff(shifted) <= 0):
        raise ValueError("longitudes are not strictly increasing after the periodic shift")
    data, cyclic_lon = add_cyclic_point(data, coord=shifted)
    return np.asarray(data), lat, np.asarray(cyclic_lon)


def plot_spatial_mae(data, png_path, pdf_path):
    apply_style()
    field, latitude, longitude = display_field(
        data["mae"], data["latitude"], data["longitude"], data["valid_mask"]
    )
    stamps = as_timestamps(data["timestamp"])
    finite = field[np.isfinite(field)]
    if finite.size == 0:
        raise RuntimeError("the MAE field has no finite cells")
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    cmap = plt.get_cmap("YlOrRd").copy()
    # Cartopy can close the date-line seam only when masked cells are transparent.
    cmap.set_bad((0, 0, 0, 0))
    fig = plt.figure(figsize=(12.4, 6.6))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    if not isinstance(ax, GeoAxes):
        raise RuntimeError("the spatial axes are not a Cartopy map")
    mesh = ax.pcolormesh(
        longitude,
        latitude,
        field,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        shading="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    add_boundaries(ax)
    ax.set_global()
    grid = ax.gridlines(
        draw_labels=True, linewidth=0.3, color="0.35", alpha=0.55, linestyle="--"
    )
    grid.top_labels = False
    grid.right_labels = False
    grid.xlabel_style = {"size": 8}
    grid.ylabel_style = {"size": 8}
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046, extend="neither")
    colorbar.set_label("MAE (μg/m³)")
    start = pretty_time(stamps[0])
    end = pretty_time(stamps[-1])
    ax.set_title(f"Spatial MAE of PM2.5\n{start} to {end}", fontsize=13, pad=8)
    protocol = data.get(
        "forecast_protocol",
        "Each prediction is initialized with the observed PM2.5 concentration and advanced one 3-hour step.",
    )
    fig.text(0.5, 0.01, protocol, ha="center", va="bottom", fontsize=8, color="0.25")
    fig.text(0.5, 0.045, "Longitude", ha="center", va="bottom", fontsize=11)
    fig.text(0.01, 0.55, "Latitude", ha="left", va="center", rotation="vertical", fontsize=11)
    save_figure(fig, png_path, pdf_path)


def _metric_array(table, key):
    values = np.asarray(as_numpy(table[key]), dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{key} is not a per-step series")
    return values


def _y_formatter(ax):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    ax.yaxis.set_major_formatter(formatter)


def configure_time_axis(ax, timestamps):
    stamps = as_timestamps(timestamps)
    span = np.datetime64(stamps.max(), "ns") - np.datetime64(stamps.min(), "ns")
    if span > np.timedelta64(180, "D"):
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelrotation=30)
    else:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def _format_mean(key, value):
    if key in ("l2", "h1"):
        return f"{value:.4g}"
    if key == "nmb":
        return f"{value:.2f}"
    if key == "r2":
        return f"{value:.4f}"
    return f"{value:.3f}"


def plot_test_metrics(data, png_path, pdf_path):
    apply_style()
    stamps = as_timestamps(data["timestamp"])
    if stamps.shape[0] < 1:
        raise RuntimeError("the test metric file has no time steps")
    protocol = data.get(
        "forecast_protocol",
        "Each prediction is initialized with the observed PM2.5 concentration and advanced one 3-hour step.",
    )
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.4), sharex=True, constrained_layout=True)
    flat = axes.ravel()
    count = int(stamps.shape[0])
    for ax, (key, title, unit) in zip(flat, PANELS):
        values = _metric_array(data, key)
        if values.shape[0] != count:
            raise ValueError(f"{key} has {values.shape[0]} values for {count} times")
        mean = float(np.mean(values))
        ax.plot(stamps, values, color="#1f4e79", linewidth=1.2, zorder=2, label="Test step")
        ax.axhline(
            mean,
            color="#c45c26",
            linestyle="--",
            linewidth=1.1,
            zorder=3,
            label=f"Mean of the {count} steps ({_format_mean(key, mean)})",
        )
        ax.set_title(title)
        ax.set_ylabel(unit)
        _y_formatter(ax)
        configure_time_axis(ax, stamps)
        ax.legend(loc="best", frameon=True, framealpha=0.9)
    for ax in axes[-1]:
        ax.set_xlabel("Time of predicted frame (UTC)")
    fig.suptitle(
        f"Independent test, {pretty_time(stamps[0])} to {pretty_time(stamps[-1])}\n{protocol}",
        fontsize=12,
    )
    save_figure(fig, png_path, pdf_path)


def monthly_means(timestamps, values):
    """Calendar-month means. Each point is placed on the 15th of that month."""
    stamps = as_timestamps(timestamps)
    values = np.asarray(values, dtype=np.float64)
    months = stamps.astype("datetime64[M]")
    centers = []
    means = []
    seen = []
    for month in months:
        if len(seen) == 0 or month != seen[-1]:
            seen.append(month)
    for month in seen:
        day = np.datetime64(month, "D") + np.timedelta64(14, "D")
        centers.append(np.datetime64(day, "ns"))
        means.append(float(np.mean(values[months == month])))
    return np.asarray(centers, dtype="datetime64[ns]"), np.asarray(means, dtype=np.float64)


def add_year_boundaries(ax, timestamps):
    stamps = as_timestamps(timestamps)
    start_day = np.datetime64(stamps.min(), "D")
    end_day = np.datetime64(stamps.max(), "D")
    if (end_day - start_day) > np.timedelta64(180, "D"):
        left = np.datetime64("2021-12-20")
        right = np.datetime64("2025-01-12")
    else:
        pad = stamps.max() - stamps.min()
        if pad < np.timedelta64(3, "h"):
            pad = np.timedelta64(3, "h")
        left = stamps.min() - pad / 10
        right = stamps.max() + pad / 10
    drawn = False
    for year in (2022, 2023, 2024):
        boundary = np.datetime64(f"{year}-01-01")
        if left <= boundary <= right:
            ax.axvline(boundary, color="0.25", linestyle="--", linewidth=0.8, zorder=2)
            drawn = True
    ax.set_xlim(left, right)
    return drawn


def plot_training_history(data, png_path, pdf_path):
    """Monthly means of the training R² and RMSE from January 2022 to December 2024."""
    apply_style()
    stamps = as_timestamps(data["timestamp"])
    panels = (
        ("r2", "R²", "#3d7a52"),
        ("rmse", "RMSE", "#4c78b0"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.7), sharex=True)
    ticks = [
        np.datetime64("2022-01-01"),
        np.datetime64("2023-01-01"),
        np.datetime64("2024-01-01"),
        np.datetime64("2024-12-01"),
    ]
    for ax, (key, title, color) in zip(axes, panels):
        values = _metric_array(data, key)
        if values.shape[0] != stamps.shape[0]:
            raise ValueError(f"{key} has {values.shape[0]} values for {stamps.shape[0]} times")
        centers, means = monthly_means(stamps, values)
        if means.shape[0] != 36:
            raise RuntimeError(f"expected 36 monthly means, found {means.shape[0]}")
        ax.plot(centers, means, color=color, linewidth=2.15, solid_capstyle="round", zorder=3)
        ax.margins(y=0.12)
        for year in (2023, 2024):
            ax.axvline(
                np.datetime64(f"{year}-01-01"),
                color="#cfcfcf",
                linestyle=(0, (4, 4)),
                linewidth=0.9,
                zorder=1,
            )
        ax.set_xlim(np.datetime64("2021-12-15"), np.datetime64("2025-01-08"))
        ax.set_xticks(ticks)
        ax.set_xticklabels(["Jan 2022", "Jan 2023", "Jan 2024", "Dec 2024"])
        ax.grid(axis="y", color="#ececec", linewidth=1.05, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, labelsize=10, colors="#4d4d4d")
        ax.set_title(title, loc="left", fontsize=16, pad=9, color="#1c1c1c")
        for spine in ax.spines.values():
            spine.set_color("#d8d8d8")
            spine.set_linewidth(0.8)
        if key == "rmse":
            ax.set_ylabel("μg/m³", fontsize=10, color="#4d4d4d")
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Training date", fontsize=12, labelpad=8, color="#222222")
    fig.suptitle(
        "Figure 3 — Training and Evaluation History",
        x=0.095,
        ha="left",
        fontsize=15,
        color="#1c1c1c",
    )
    fig.subplots_adjust(left=0.095, right=0.975, top=0.88, bottom=0.12, hspace=0.48)
    save_figure(fig, png_path, pdf_path)


def _stroke(artist):
    artist.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
    return artist


def _skill_cmap():
    cmap = plt.get_cmap("RdYlBu_r").copy()
    cmap.set_bad((0, 0, 0, 0))
    return cmap


def _color_limits(values):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise RuntimeError("the map has no finite cells")
    full_lo = float(finite.min())
    full_hi = float(finite.max())
    if full_hi <= full_lo:
        return full_lo, full_lo + 1e-6, "neither"
    low = float(np.percentile(finite, 2))
    high = float(np.percentile(finite, 98))
    if full_hi - full_lo <= 1.35 * max(high - low, 1e-6):
        return full_lo, full_hi, "neither"
    return low, high, "both"


def _nice_ceiling(value):
    if value <= 0:
        return 1.0
    exponent = int(np.floor(np.log10(value)))
    fraction = value / 10 ** exponent
    for step in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= step + 1e-9:
            return step * 10 ** exponent
    return 10.0 * 10 ** exponent


def _axis_limit(measured, estimated):
    """Round limit past the extreme tail, without leaving the panel mostly empty."""
    hi = max(float(np.percentile(measured, 99.99)), float(np.percentile(estimated, 99.99)))
    raw = _nice_ceiling(max(hi, 1.0))
    if raw > 1.5 * max(hi, 1.0):
        lower = raw / 2.0
        covered = max(float(np.percentile(measured, 99.9)), float(np.percentile(estimated, 99.9)))
        if lower >= covered:
            return lower
    return raw


def _equation(slope, intercept):
    if intercept >= 0:
        return f"Y = {slope:.2f}X + {intercept:.2f}"
    return f"Y = {slope:.2f}X - {abs(intercept):.2f}"


def _frequency_cmap():
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad((1, 1, 1, 1))
    return cmap


def plot_comparison(data, png_path, pdf_path):
    """Five-panel figure: spatial R², spatial NRMSE, and three density scatters."""
    apply_style()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.linewidth": 0.6})
    land = np.array(as_numpy(data["land_mask"]), dtype=bool)
    latitude = data["latitude"]
    longitude = data["longitude"]
    fig = plt.figure(figsize=(13.6, 8.35))
    grid = fig.add_gridspec(
        2, 6,
        height_ratios=[1.08, 1.0],
        left=0.04, right=0.985, top=0.90, bottom=0.07,
        hspace=0.46, wspace=0.78,
    )
    map_axes = [
        fig.add_subplot(grid[0, 0:3], projection=ccrs.PlateCarree()),
        fig.add_subplot(grid[0, 3:6], projection=ccrs.PlateCarree()),
    ]
    panels = (
        ("r2", "(a) R²", None),
        ("nrmse", "(b) NRMSE", None),
    )
    for ax, (key, label, _) in zip(map_axes, panels):
        field, lat, lon = display_field(data[key], latitude, longitude, land)
        vmin, vmax, extend = _color_limits(field)
        mesh = ax.pcolormesh(
            lon, lat, field,
            transform=ccrs.PlateCarree(),
            cmap=_skill_cmap(),
            shading="nearest",
            vmin=vmin,
            vmax=vmax,
        )
        add_boundaries(ax)
        ax.set_extent([-180, 180, -62, 84], crs=ccrs.PlateCarree())
        ax.set_facecolor("white")
        lines = ax.gridlines(
            draw_labels=True,
            linewidth=0.25,
            color="0.45",
            alpha=0.7,
            linestyle="-",
            x_inline=False,
            y_inline=False,
        )
        lines.top_labels = False
        lines.right_labels = False
        lines.xlocator = mticker.FixedLocator([-120, -60, 0, 60, 120])
        lines.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])
        lines.xlabel_style = {"size": 7}
        lines.ylabel_style = {"size": 7}
        _stroke(ax.text(
            0.012, 0.035, label,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11, fontweight="bold", color="black", zorder=5,
        ))
        position = ax.get_position()
        color_ax = fig.add_axes([
            position.x0 + 0.22 * position.width,
            position.y0 - 0.018,
            0.56 * position.width,
            0.014,
        ])
        bar = fig.colorbar(mesh, cax=color_ax, orientation="horizontal", extend=extend)
        bar.ax.tick_params(labelsize=7, length=2, width=0.4)
        bar.outline.set_linewidth(0.4)

    scatter_axes = [
        fig.add_subplot(grid[1, 0:2]),
        fig.add_subplot(grid[1, 2:4]),
        fig.add_subplot(grid[1, 4:6]),
    ]
    scales = (
        ("daily", "(c) Daily"),
        ("monthly", "(d) Monthly"),
        ("annual", "(e) Annual"),
    )
    cmap = _frequency_cmap()
    for ax, (scale, label) in zip(scatter_axes, scales):
        measured = np.asarray(as_numpy(data[f"{scale}_measured"]), dtype=np.float64).ravel()
        estimated = np.asarray(as_numpy(data[f"{scale}_estimated"]), dtype=np.float64).ravel()
        stats = pair_metrics(measured, estimated)
        limit = _axis_limit(measured, estimated)
        counts, x_edges, y_edges = np.histogram2d(
            measured, estimated, bins=120, range=[[0.0, limit], [0.0, limit]]
        )
        painted = np.ma.masked_less(counts.T, 0.5)
        peak = float(painted.max()) if painted.count() else 1.0
        image = ax.pcolormesh(
            x_edges, y_edges, painted,
            cmap=cmap, shading="flat",
            norm=LogNorm(vmin=1.0, vmax=max(peak, 10.0)),
        )
        ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=0.9, zorder=3)
        x_line = np.linspace(0, limit, 200)
        ax.plot(
            x_line,
            stats["slope"] * x_line + stats["intercept"],
            color="#d62728",
            linewidth=1.15,
            zorder=4,
        )
        summary = "\n".join([
            _equation(stats["slope"], stats["intercept"]),
            f"R² = {stats['r2']:.2f}",
            f"RMSE = {stats['rmse']:.2f}",
            f"NRMSE = {stats['nrmse']:.2f}",
            f"MAE = {stats['mae']:.2f}",
        ])
        _stroke(ax.text(
            0.04, 0.97, summary,
            transform=ax.transAxes, ha="left", va="top", fontsize=8, color="black", zorder=5,
        ))
        ax.text(
            0.04, 0.045, label,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11, fontweight="bold", color="black", zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.4},
        )
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Measured PM$_{2.5}$ (μg m$^{-3}$)")
        ax.set_ylabel(r"Estimated PM$_{2.5}$ (μg m$^{-3}$)")
        ax.tick_params(direction="in", top=True, right=True, labelsize=7, width=0.5, length=2.5)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        bar.set_label("Frequency", fontsize=8)
        bar.ax.tick_params(labelsize=7, length=2, width=0.4)
        bar.outline.set_linewidth(0.4)

    start = pretty_time(np.datetime64(data["timestamp_start"]))
    end = pretty_time(np.datetime64(data["timestamp_end"]))
    fig.suptitle(
        f"Independent test, {start} to {end} UTC",
        fontsize=12, y=0.975,
    )
    fig.text(
        0.5, 0.955,
        "Land grid cells. Daily, monthly, and annual values are means of the 3-hour forecasts.",
        ha="center", va="top", fontsize=8, color="0.25",
    )
    save_figure(fig, png_path, pdf_path)


def _score_lines(scores):
    return "\n".join([
        f"R²  =  {scores['r2']:.3f}",
        f"RMSE  =  {scores['rmse']:.2f} μg/m³",
        f"MAE  =  {scores['mae']:.2f} μg/m³",
        f"NMB  =  {scores['nmb']:.2f}%",
        f"L²  =  {scores['l2']:.3e} μg/m³·m",
        f"H¹  =  {scores['h1']:.3e} μg/m³",
    ])


def plot_pred_obs_last120(predictions, metrics, png_path, pdf_path):
    """Predicted and measured concentrations for the last 120 forecasts.

    The annotated scores are the mean of the per-step evaluation.py metrics.
    """
    apply_style()
    predicted = np.asarray(as_numpy(predictions["prediction"]), dtype=np.float64)
    measured = np.asarray(as_numpy(predictions["reference"]), dtype=np.float64)
    weight = np.asarray(as_numpy(predictions["area_weight"]), dtype=np.float64)
    if predicted.shape != measured.shape or predicted.ndim != 3:
        raise ValueError("prediction and reference must be (time, latitude, longitude)")
    if predicted.shape[0] != 120:
        raise ValueError(f"expected 120 forecasts, found {predicted.shape[0]}")
    if weight.shape != predicted.shape[1:]:
        raise ValueError("area weights do not match the grid")
    if abs(float(weight.sum()) - 1.0) > 1e-6:
        raise RuntimeError("area weights are not normalized")
    stamps = as_timestamps(predictions["timestamp"])
    if stamps.shape[0] != 120:
        raise ValueError("timestamps do not match the 120 forecasts")
    scores = metrics["mean_valid"]
    missing = [key for key in ("r2", "rmse", "mae", "nmb", "l2", "h1") if key not in scores]
    if missing:
        raise KeyError(f"mean scores are missing {missing}")

    predicted_mean = (predicted * weight).sum(axis=(1, 2))
    measured_mean = (measured * weight).sum(axis=(1, 2))
    fig, scatter = plt.subplots(figsize=(6.5, 5.8))
    low = float(min(measured_mean.min(), predicted_mean.min()))
    high = float(max(measured_mean.max(), predicted_mean.max()))
    pad = 0.12 * (high - low if high > low else 1.0)
    low -= pad
    high += pad
    colors = mdates.date2num(stamps.astype("datetime64[s]").astype(object))
    points = scatter.scatter(
        measured_mean, predicted_mean,
        c=colors, cmap="viridis", s=42, zorder=3, edgecolors="white", linewidths=0.4,
    )
    scatter.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1.0, zorder=2)
    scatter.set_xlim(low, high)
    scatter.set_ylim(low, high)
    scatter.set_aspect("equal", adjustable="box")
    scatter.set_xlabel(r"Measured PM$_{2.5}$ (μg m$^{-3}$)")
    scatter.set_ylabel(r"Predicted PM$_{2.5}$ (μg m$^{-3}$)")
    scatter.set_title("120 forecasts", loc="left", fontsize=14, pad=8)
    scatter.grid(True, linestyle=":", linewidth=0.6, alpha=0.8)
    scatter.set_axisbelow(True)
    scatter.text(
        0.04, 0.97, _score_lines(scores),
        transform=scatter.transAxes, ha="left", va="top", fontsize=9,
        family="monospace", zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 3.0},
    )
    bar = fig.colorbar(points, ax=scatter, fraction=0.046, pad=0.03)
    bar.set_label("Time (UTC)", fontsize=10)
    tick_dates = [stamps[0], stamps[len(stamps) // 2], stamps[-1]]
    bar.set_ticks(mdates.date2num(np.asarray(tick_dates).astype("datetime64[s]").astype(object)))
    bar.set_ticklabels([pretty_time(item)[5:16] for item in tick_dates])
    bar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_figure(fig, png_path, pdf_path)


def plot_all(checkpoint_dir=CHECKPOINT_DIR, figure_dir=FIGURE_DIR):
    checkpoint_dir = Path(checkpoint_dir)
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    spatial = load_saved(
        checkpoint_dir / SPATIAL_MAE_PT,
        ("mae", "latitude", "longitude", "valid_mask", "timestamp"),
    )
    test = load_saved(
        checkpoint_dir / TEST_METRICS_LAST_PT,
        ("timestamp", "r2", "rmse", "mae", "nmb", "l2", "h1"),
    )
    training = load_saved(
        checkpoint_dir / TRAINING_HISTORY_PT,
        ("timestamp", "r2", "rmse", "mae", "nmb", "l2", "h1"),
    )
    comparison = load_saved(
        checkpoint_dir / COMPARISON_PT,
        (
            "r2", "nrmse", "latitude", "longitude", "land_mask",
            "daily_measured", "daily_estimated",
            "monthly_measured", "monthly_estimated",
            "annual_measured", "annual_estimated",
            "timestamp_start", "timestamp_end",
        ),
    )
    forecasts = load_saved(
        checkpoint_dir / TEST_PREDICTIONS_LAST,
        ("prediction", "reference", "timestamp", "area_weight", "valid_mask"),
    )
    plot_spatial_mae(spatial, figure_dir / FIG_SPATIAL_PNG, figure_dir / FIG_SPATIAL_PDF)
    plot_test_metrics(test, figure_dir / FIG_TEST_PNG, figure_dir / FIG_TEST_PDF)
    plot_training_history(training, figure_dir / FIG_TRAIN_PNG, figure_dir / FIG_TRAIN_PDF)
    plot_comparison(comparison, figure_dir / FIG_COMPARE_PNG, figure_dir / FIG_COMPARE_PDF)
    plot_pred_obs_last120(
        forecasts, test, figure_dir / FIG_PRED_PNG, figure_dir / FIG_PRED_PDF
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot saved PM2.5 training and test results. Does not train."
    )
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)
    plot_all(args.checkpoints, args.figures)


if __name__ == "__main__":
    main()
