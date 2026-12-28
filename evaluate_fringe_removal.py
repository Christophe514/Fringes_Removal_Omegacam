"""Evaluate fringe-removal performance using OmegaCAM control pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypeAlias, TypedDict

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

import remove_fringes as rf


FloatArray: TypeAlias = NDArray[np.float64]
JsonValue: TypeAlias = (
    dict[str, "JsonValue"] | list["JsonValue"] | str | int | float | bool | None
)


class ControlPairRow(TypedDict, total=False):
    pair: int
    d_bright: float
    d_dark: float
    c_bright: float
    c_dark: float
    m_bright: float
    m_dark: float
    d_d: float
    d_c: float
    d_m: float
    ccd_id: int
    ext_idx: int
    image_name: str


class EvaluationSummary(TypedDict, total=False):
    n_pairs: int
    median_d_d: float
    mean_d_d: float
    std_d_d: float
    median_d_c: float
    mean_d_c: float
    std_d_c: float
    correlation: float
    slope: float
    intercept: float
    ccd_id: int
    ext_idx: int
    image_name: str


def _json_safe(value: JsonValue) -> JsonValue:
    """
    Convert NumPy and non-finite values to JSON-safe values.

    Args:
        value: Value to convert.

    Returns:
        JSON-safe value.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _restore_json_values(value: JsonValue) -> JsonValue:
    """
    Restore JSON null values to NumPy NaN values.

    Args:
        value: Value loaded from JSON.

    Returns:
        Restored value.
    """
    if isinstance(value, dict):
        return {key: _restore_json_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_json_values(item) for item in value]
    if value is None:
        return np.nan
    return value


def save_evaluation_data(
    path: Path,
    rows: list[ControlPairRow],
    summaries: list[EvaluationSummary],
) -> None:
    """
    Save evaluation rows and summaries to a JSON cache.

    Args:
        path: Cache file path.
        rows: Control-pair measurement rows.
        summaries: Per-CCD summary rows.
    """
    payload = {
        "format_version": 1,
        "rows": rows,
        "summaries": summaries,
    }
    with path.open("w", encoding="utf-8") as cache_file:
        json.dump(_json_safe(payload), cache_file, allow_nan=False)


def load_evaluation_data(
    path: Path,
) -> tuple[list[ControlPairRow], list[EvaluationSummary]]:
    """
    Load evaluation rows and summaries from a JSON cache.

    Args:
        path: Cache file path.

    Returns:
        Evaluation rows and per-CCD summaries.
    """
    with path.open("r", encoding="utf-8") as cache_file:
        payload = json.load(cache_file)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported evaluation data format in: {path}")
    return _restore_json_values(payload["rows"]), _restore_json_values(payload["summaries"])


def median_iqr_by_ccd(
    rows: list[ControlPairRow],
    field: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Calculate median values and IQR error bars by CCD extension.

    Args:
        rows: Control-pair measurement rows.
        field: Row field to summarize.

    Returns:
        Median values and lower/upper error arrays.
    """
    medians = []
    lower_errors = []
    upper_errors = []
    for ccd_idx in range(1, 33):
        values = np.array([
            row[field]
            for row in rows
            if row["ext_idx"] == ccd_idx and np.isfinite(row[field])
        ])
        if len(values):
            median = np.median(values)
            lower_quartile, upper_quartile = np.percentile(values, [25, 75])
            medians.append(median)
            lower_errors.append(median - lower_quartile)
            upper_errors.append(upper_quartile - median)
        else:
            medians.append(np.nan)
            lower_errors.append(np.nan)
            upper_errors.append(np.nan)
    return (
        np.array(medians),
        np.array([lower_errors, upper_errors]),
    )


def rms_from_zero(
    values: Sequence[float] | NDArray[np.float64],
) -> float:
    """
    Measure the RMS distance of finite values from the ideal value zero.

    Args:
        values: Values to summarize.

    Returns:
        Root mean square, or NaN when no finite values remain.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else np.nan


def _bootstrap_percentile_interval(
    samples: NDArray[np.float64],
    statistic: Callable[
        [NDArray[np.float64]],
        float | NDArray[np.float64] | None,
    ],
    confidence_level: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> NDArray[np.float64] | None:
    """
    Calculate a percentile bootstrap confidence interval.

    Args:
        samples: Bootstrap sample source.
        statistic: Function that calculates the estimate.
        confidence_level: Central confidence probability.
        n_bootstrap: Number of bootstrap samples.
        rng: NumPy random number generator.

    Returns:
        Percentile interval, or None when no estimates are valid.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")

    samples = np.asarray(samples)
    bootstrap_statistics = []
    for _ in range(n_bootstrap):
        sample_indices = rng.integers(0, len(samples), size=len(samples))
        estimate = statistic(samples[sample_indices])
        if estimate is not None:
            bootstrap_statistics.append(estimate)

    if not bootstrap_statistics:
        return None

    tail_probability = (1 - confidence_level) / 2
    return np.percentile(
        bootstrap_statistics,
        [100 * tail_probability, 100 * (1 - tail_probability)],
        axis=0,
    )


def median_bootstrap_ci_by_ccd(
    rows: list[ControlPairRow],
    field: str,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Calculate median values and bootstrap confidence intervals by CCD.

    Args:
        rows: Control-pair measurement rows.
        field: Row field to summarize.
        confidence_level: Central confidence probability.
        n_bootstrap: Number of bootstrap samples.

    Returns:
        Median values and lower/upper error arrays.
    """
    medians = []
    lower_errors = []
    upper_errors = []
    rng = np.random.default_rng(0)
    for ccd_idx in range(1, 33):
        values = np.array([
            row[field]
            for row in rows
            if row["ext_idx"] == ccd_idx and np.isfinite(row[field])
        ])
        if len(values) >= 2:
            median = np.median(values)
            interval = _bootstrap_percentile_interval(
                values, np.median, confidence_level, n_bootstrap, rng
            )
            if interval is None:
                raise RuntimeError("No valid bootstrap estimates for the median.")
            lower_bound, upper_bound = interval
            medians.append(median)
            lower_errors.append(median - lower_bound)
            upper_errors.append(upper_bound - median)
        else:
            medians.append(np.median(values) if len(values) else np.nan)
            lower_errors.append(np.nan)
            upper_errors.append(np.nan)
    return (
        np.array(medians),
        np.array([lower_errors, upper_errors]),
    )


def linear_fit_confidence_band(
    x_values: Sequence[float] | NDArray[np.float64],
    y_values: Sequence[float] | NDArray[np.float64],
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
) -> tuple[
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
] | None:
    """
    Return an OLS line and pointwise pairs-bootstrap confidence band.

    Args:
        x_values: Independent variable values.
        y_values: Dependent variable values.
        confidence_level: Central confidence probability.
        n_bootstrap: Number of bootstrap samples.

    Returns:
        Fit and confidence-band values, or None when fitting is not possible.
    """
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    if len(x_values) < 3 or np.ptp(x_values) == 0:
        return None

    slope, intercept = np.polyfit(x_values, y_values, 1)
    x_line = np.linspace(np.min(x_values), np.max(x_values), 100)
    y_line = slope * x_line + intercept
    rng = np.random.default_rng(0)

    def fitted_line(
        sample: NDArray[np.float64],
    ) -> NDArray[np.float64] | None:
        x_sample = sample[:, 0]
        if np.ptp(x_sample) == 0:
            return None
        y_sample = sample[:, 1]
        sample_slope, sample_intercept = np.polyfit(x_sample, y_sample, 1)
        return sample_slope * x_line + sample_intercept

    bootstrap_band = _bootstrap_percentile_interval(
        np.column_stack((x_values, y_values)),
        fitted_line,
        confidence_level,
        n_bootstrap,
        rng,
    )
    if bootstrap_band is None:
        return None

    lower_band, upper_band = bootstrap_band
    return slope, intercept, x_line, y_line, lower_band, upper_band


def evaluate_ccd_control_pairs(
    defringed_data: NDArray[np.float64],
    calibrated_data: NDArray[np.float64],
    fringe_data: NDArray[np.float64],
    control_pairs: list[str],
    box_size: int,
) -> tuple[list[ControlPairRow], EvaluationSummary]:
    """
    Measure residual and original fringe-map contrast across control pairs.

    Args:
        defringed_data: Defringed CCD image data.
        calibrated_data: Calibrated CCD image data.
        fringe_data: Fringe-map CCD image data.
        control_pairs: Control-pair coordinate strings.
        box_size: Local flux measurement box size.

    Returns:
        Control-pair measurements and the per-CCD summary.
    """
    rows = []
    for pair_num, pair in enumerate(control_pairs, start=1):
        parts = pair.split()
        if len(parts) < 4:
            continue
        xb, yb, xd, yd = int(float(parts[0])), int(float(parts[1])), int(float(parts[2])), int(float(parts[3]))

        if box_size == 1:
            d_bright = defringed_data[yb, xb]
            d_dark = defringed_data[yd, xd]
            c_bright = calibrated_data[yb, xb]
            c_dark = calibrated_data[yd, xd]
            m_bright = fringe_data[yb, xb]
            m_dark = fringe_data[yd, xd]
        else:
            d_bright = rf.get_local_flux(defringed_data, xb, yb, box_size)
            d_dark = rf.get_local_flux(defringed_data, xd, yd, box_size)
            c_bright = rf.get_local_flux(calibrated_data, xb, yb, box_size)
            c_dark = rf.get_local_flux(calibrated_data, xd, yd, box_size)
            m_bright = rf.get_local_flux(fringe_data, xb, yb, box_size)
            m_dark = rf.get_local_flux(fringe_data, xd, yd, box_size)

        d_d = d_bright - d_dark
        d_c = c_bright - c_dark
        d_m = m_bright - m_dark
        if d_c < 0 or d_d > 100:
            continue

        rows.append({
            "pair": pair_num,
            "d_bright": d_bright,
            "d_dark": d_dark,
            "c_bright": c_bright,
            "c_dark": c_dark,
            "m_bright": m_bright,
            "m_dark": m_dark,
            "d_d": d_d,
            "d_c": d_c,
            "d_m": d_m,
        })

    d_d_arr = np.array([r["d_d"] for r in rows])
    d_c_arr = np.array([r["d_c"] for r in rows])
    d_m_arr = np.array([r["d_m"] for r in rows])

    if len(d_c_arr) >= 2 and np.std(d_m_arr) > 0 and np.std(d_c_arr) > 0:
        corr = float(np.corrcoef(d_m_arr, d_c_arr)[0, 1])
        slope, intercept = np.polyfit(d_m_arr, d_c_arr, 1)
    else:
        corr, slope, intercept = np.nan, np.nan, np.nan

    summary = {
        "n_pairs": len(rows),
        "median_d_d": np.nanmedian(d_d_arr) if len(d_d_arr) else np.nan,
        "mean_d_d": np.nanmean(d_d_arr) if len(d_d_arr) else np.nan,
        "std_d_d": np.nanstd(d_d_arr) if len(d_d_arr) else np.nan,
        "median_d_c": np.nanmedian(d_c_arr) if len(d_c_arr) else np.nan,
        "mean_d_c": np.nanmean(d_c_arr) if len(d_c_arr) else np.nan,
        "std_d_c": np.nanstd(d_c_arr) if len(d_c_arr) else np.nan,
        "correlation": corr,
        "slope": slope,
        "intercept": intercept,
    }
    return rows, summary


def plot_summary(
    all_rows: list[ControlPairRow],
    all_summaries: list[EvaluationSummary],
    out_png: str | Path | None = None,
    image_name: str | None = None,
) -> None:
    """
    Display or save diagnostic plots using per-CCD medians.

    Args:
        all_rows: Control-pair measurement rows.
        all_summaries: Per-CCD summary rows.
        out_png: Optional PNG output path.
        image_name: Optional image name for a per-image plot.
    """
    if out_png is not None:
        out_png = Path(out_png)
        if out_png.suffix.lower() != ".png":
            out_png = out_png.with_name(f"{out_png.name}.png")

    d_m_by_image_ccd = {}
    for row in all_rows:
        key = (row.get("image_name", image_name), row["ext_idx"])
        d_m_by_image_ccd.setdefault(key, []).append(row["d_m"])
    median_d_m_by_image_ccd = {
        key: np.nanmedian(values)
        for key, values in d_m_by_image_ccd.items()
    }

    def summary_value(
        summary: EvaluationSummary,
        field: str,
    ) -> float:
        """Get a summary field, including calculated median fringe contrast."""
        if field == "median_d_m":
            key = (summary.get("image_name", image_name), summary["ext_idx"])
            return median_d_m_by_image_ccd.get(key, np.nan)
        return summary[field]

    ccd_ticks = np.arange(1, 33)

    fig, axes = plt.subplots(3, 1, figsize=(12, 14.4))

    axes[0].axhline(0.0, color="k", linestyle="--", linewidth=1)
    if image_name:
        ccd_positions = np.array([s["ext_idx"] for s in all_summaries])
        ccd_d_d_medians = np.array([s["median_d_d"] for s in all_summaries])
        ccd_d_c_medians = np.array([s["median_d_c"] for s in all_summaries])
        axes[0].scatter(ccd_positions, ccd_d_d_medians, color="C0", alpha=0.7, label="Defringed")
        axes[0].scatter(ccd_positions, ccd_d_c_medians, color="C1", alpha=0.7, label="Calibrated")
        axes[0].set_ylabel(r"Median $\delta D = D_{\mathrm{bright}} - D_{\mathrm{dark}}$")
        axes[0].set_title("Median Residual Contrast by CCD")
    else:
        d_medians, d_iqr = median_iqr_by_ccd(all_rows, "d_d")
        r_medians, r_iqr = median_iqr_by_ccd(all_rows, "d_c")
        axes[0].errorbar(
            ccd_ticks + 0.08, d_medians, yerr=d_iqr, fmt="o", capsize=3,
            color="C0", label="Defringed",
        )
        axes[0].errorbar(
            ccd_ticks - 0.08, r_medians, yerr=r_iqr, fmt="o", capsize=3,
            color="C1", label="Calibrated",
        )
        axes[0].set_ylabel(r"Median contrast $\delta D$ (error bars: 25/75 percentiles IQR)")
        axes[0].set_title("Median Contrast by CCD Across All Files")
    axes[0].set_xticks(ccd_ticks)
    axes[0].set_xticklabels(
        [f"{idx}\n{rf.IDX_TO_ID[idx]}" for idx in ccd_ticks],
        ha="center",
        fontsize=8,
    )
    axes[0].set_xlabel("CCD EXT IDX / CCD ID")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    median_d_d, median_d_d_ci = median_bootstrap_ci_by_ccd(all_rows, "d_d")
    rms_median_d_d = rms_from_zero(median_d_d)
    axes[1].errorbar(
        ccd_ticks,
        median_d_d,
        yerr=median_d_d_ci,
        fmt="o",
        capsize=3,
        color="C0",
        label="Median defringed contrast (95% bootstrap CI)",
    )
    if np.isfinite(rms_median_d_d):
        axes[1].text(
            0.80,
            0.96,
            f"RMS = {rms_median_d_d:.3f}",
            transform=axes[1].transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    axes[1].axhline(0.0, color="k", linestyle="--", linewidth=1)
    axes[1].set_xticks(ccd_ticks)
    axes[1].set_xticklabels(
        [f"{idx}\n{rf.IDX_TO_ID[idx]}" for idx in ccd_ticks],
        ha="center",
        fontsize=8,
    )
    axes[1].set_xlabel("CCD EXT IDX / CCD ID")
    axes[1].set_ylabel(r"Median defringed contrast $\delta D$")
    axes[1].set_title("Median Defringed Contrast")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    if image_name:
        d_m_plot = np.array([
            summary_value(summary, "median_d_m")
            for summary in all_summaries
        ])
        d_d_plot = np.array([summary["median_d_d"] for summary in all_summaries])
        ccd_labels = np.array([
            rf.IDX_TO_ID[summary["ext_idx"]]
            for summary in all_summaries
        ])
        ccd_ext_indices = np.array([
            summary["ext_idx"]
            for summary in all_summaries
        ])
        x_label = r"Per-CCD median fringe-map contrast $\delta M$"
        y_label = r"Per-CCD median residual contrast $\delta D$"
    else:
        d_m_plot, _ = median_iqr_by_ccd(all_rows, "d_m")
        d_d_plot, _ = median_iqr_by_ccd(all_rows, "d_d")
        ccd_labels = np.array([rf.IDX_TO_ID[idx] for idx in ccd_ticks])
        ccd_ext_indices = ccd_ticks
        x_label = r"Median control-pair fringe-map contrast $\delta M$"
        y_label = r"Median control-pair residual contrast $\delta D$"

    valid_points = np.isfinite(d_m_plot) & np.isfinite(d_d_plot)
    d_m_plot = d_m_plot[valid_points]
    d_d_plot = d_d_plot[valid_points]
    ccd_labels = ccd_labels[valid_points]
    ccd_ext_indices = ccd_ext_indices[valid_points]

    axes[2].axhline(0.0, color="k", linestyle="--", linewidth=1)
    axes[2].scatter(
        d_m_plot,
        d_d_plot,
        alpha=0.75,
        color="C0",
        label="CCD EXT IDX / CCD ID",
    )
    for x_value, y_value, ccd_ext_idx, ccd_label in zip(
        d_m_plot, d_d_plot, ccd_ext_indices, ccd_labels
    ):
        axes[2].annotate(
            f"{ccd_ext_idx}/{ccd_label}",
            (x_value, y_value),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    if len(d_m_plot) >= 2 and np.std(d_m_plot) > 0:
        fit = linear_fit_confidence_band(d_m_plot, d_d_plot)
        if fit is None:
            slope, intercept = np.polyfit(d_m_plot, d_d_plot, 1)
            x_line = np.linspace(np.min(d_m_plot), np.max(d_m_plot), 100)
            y_line = slope * x_line + intercept
        else:
            slope, intercept, x_line, y_line, lower_band, upper_band = fit
            axes[2].fill_between(
                x_line,
                lower_band,
                upper_band,
                color="C3",
                alpha=0.2,
                label="95% pointwise pairs-bootstrap band",
            )
        axes[2].plot(
            x_line,
            y_line,
            color="C3",
            label=f"Slope = {slope:.3f}",
        )
    axes[2].legend()
    axes[2].set_xlabel(x_label)
    axes[2].set_ylabel(y_label)
    axes[2].set_title("Per-CCD Residual vs. Fringe Contrast")
    axes[2].grid(True, alpha=0.3)

    if image_name:
        fig.suptitle(image_name)
        plt.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        plt.tight_layout()
    if out_png is None:
        plt.show()
    else:
        plt.savefig(out_png, dpi=150, format="png")
    plt.close(fig)


def save_per_image_plot(
    rows: list[ControlPairRow],
    summaries: list[EvaluationSummary],
    output_plot: Path | None,
    image_name: str,
) -> None:
    """
    Save or display a diagnostic plot for one image.

    Args:
        rows: Control-pair rows for the image.
        summaries: Per-CCD summaries for the image.
        output_plot: Optional output plot path.
        image_name: Image filename.
    """
    if output_plot is None:
        plot_summary(rows, summaries, image_name=image_name)
        return

    image_stem = Path(image_name).name
    if image_stem.endswith(".fits.fz"):
        image_stem = image_stem[:-len(".fits.fz")]
    output_stem = (
        output_plot.stem if output_plot.suffix.lower() == ".png" else output_plot.name
    )
    image_output = output_plot.with_name(f"{output_stem}_{image_stem}.png")
    plot_summary(rows, summaries, image_output, image_name)
    print(f"Successfully saved diagnostic plot to: {image_output}")


def plot_per_image_results(
    rows: list[ControlPairRow],
    summaries: list[EvaluationSummary],
    output_plot: Path | None,
) -> None:
    """
    Plot each input image separately.

    Args:
        rows: Control-pair measurement rows.
        summaries: Per-CCD summary rows.
        output_plot: Optional output plot path.
    """
    image_names = dict.fromkeys(summary["image_name"] for summary in summaries)
    for image_name in image_names:
        image_rows = [row for row in rows if row["image_name"] == image_name]
        image_summaries = [
            summary for summary in summaries if summary["image_name"] == image_name
        ]
        save_per_image_plot(image_rows, image_summaries, output_plot, image_name)


def evaluate_residual_file(
    defringed_path: Path,
    fringe_map_path: Path,
    calibrated_path: Path,
    box_size: int,
    per_image_output: Path | None = None,
) -> tuple[list[ControlPairRow], list[EvaluationSummary]]:
    """
    Evaluate control pairs across all CCD extensions of residual FITS files.

    Args:
        defringed_path: Directory containing defringed FITS files.
        fringe_map_path: Master fringe-map FITS path.
        calibrated_path: Directory containing calibrated FITS files.
        box_size: Local flux measurement box size.
        per_image_output: Optional output path for per-image plots.

    Returns:
        Control-pair measurement rows and per-CCD summaries.
    """
    if not defringed_path.is_dir():
        raise FileNotFoundError(f"Defringed input directory does not exist: {defringed_path}")
    if not calibrated_path.is_dir():
        raise FileNotFoundError(f"Calibrated input directory does not exist: {calibrated_path}")

    all_rows = []
    all_summaries = []
    defringed_files = sorted([str(p) for p in defringed_path.glob("*.fits.fz")])
    calibrated_files = sorted([str(p) for p in calibrated_path.glob("*.fits.fz")])
    if not defringed_files:
        raise FileNotFoundError(f"No '*.fits.fz' defringed images found in: {defringed_path}")
    if not calibrated_files:
        raise FileNotFoundError(f"No '*.fits.fz' calibrated images found in: {calibrated_path}")
    if len(defringed_files) != len(calibrated_files):
        raise ValueError(
            "The number of defringed and calibrated FITS images differs: "
            f"{len(defringed_files)} in {defringed_path}, "
            f"{len(calibrated_files)} in {calibrated_path}."
        )

    for defringed_file, calibrated_file in zip(defringed_files, calibrated_files):
        image_rows = []
        image_summaries = []
        image_name = Path(defringed_file).name
        with fits.open(defringed_file) as defringed_hdul, fits.open(fringe_map_path) as fringe_hdul, fits.open(calibrated_file) as calibrated_hdul:
            for idx in range(1, 33):
                ccd_id = rf.IDX_TO_ID[idx]
                defringed_data = defringed_hdul[idx].data
                fringe_header = fringe_hdul[idx].header
                fringe_data = fringe_hdul[idx].data
                calibrated_data = calibrated_hdul[idx].data

                control_pairs, _ = rf.get_control_pairs_from_header(fringe_header)
                rows, summary = evaluate_ccd_control_pairs(defringed_data, calibrated_data, fringe_data, control_pairs, box_size)
                summary["ccd_id"] = ccd_id
                summary["ext_idx"] = idx
                summary["image_name"] = image_name

                for r in rows:
                    r["ccd_id"] = ccd_id
                    r["ext_idx"] = idx
                    r["image_name"] = image_name
                    all_rows.append(r)
                    image_rows.append(r)
                all_summaries.append(summary)
                image_summaries.append(summary)

                print(
                    f"CCD #{ccd_id:2d} (ext {idx:2d}): pairs={summary['n_pairs']:2d} | "
                    f"med(dD)={summary['median_d_d']:+8.3f} | "
                    f"med(dR)={summary['median_d_c']:+8.3f} | "
                    f"corr={summary['correlation']:+6.3f}"
                )

        if per_image_output is not None:
            save_per_image_plot(
                image_rows, image_summaries, per_image_output, image_name
            )

    return all_rows, all_summaries


def main() -> None:
    """
    Run fringe-removal evaluation from command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate defringing performance on a combined residual MEF file using control pairs."
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        help="Name of the batch name to evaluate.",
    )
    parser.add_argument(
        "--fmap", "-m",
        type=Path,
        help="Filename of the master fringe map.",
    )
    parser.add_argument(
        "--box", "-b",
        type=int,
        default=5,
        help="Odd box size (in pixels) for local flux measurement (default: 5).",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help=(
            "Path to save the diagnostic plot (.png); omit to display it "
            "interactively."
        ),
    )
    parser.add_argument(
        "--per-image",
        action="store_true",
        help="Save a separate diagnostic plot for each input image.",
    )
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--save-data",
        type=Path,
        help="Save calculated pair data and summaries to a JSON file.",
    )
    data_group.add_argument(
        "--load-data",
        type=Path,
        help="Load previously calculated JSON data and skip FITS processing.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    input_name = args.input
    output_plot: Path | None = None
    if args.output is not None:
        evaluation_dir = script_dir / "data" / "evaluation"
        if input_name is not None:
            evaluation_dir = evaluation_dir / input_name
        output_plot = (
            args.output
            if args.output.is_absolute()
            else evaluation_dir / args.output
        )
        output_plot.parent.mkdir(parents=True, exist_ok=True)

    if args.load_data:
        cache_path = args.load_data
        if not cache_path.is_absolute():
            cache_dir = script_dir / "data" / "evaluation"
            if input_name is not None:
                cache_dir = cache_dir / input_name
            cache_path = cache_dir / cache_path
        rows, summaries = load_evaluation_data(cache_path)
        if args.per_image:
            plot_per_image_results(rows, summaries, output_plot)
        else:
            plot_summary(rows, summaries, output_plot)
            if output_plot is not None:
                print(f"\nSuccessfully saved diagnostic plot to: {output_plot}")
    else:
        missing_inputs = [
            option
            for option, value in (
                ("--input", args.input),
                ("--fmap", args.fmap),
            )
            if value is None
        ]
        if missing_inputs:
            parser.error(
                f"{', '.join(missing_inputs)} are required unless --load-data is used."
            )

        if args.input is None or args.fmap is None:
            parser.error("--input and --fmap are required.")

        defringed_path = script_dir / "data" / "defringed" / args.input
        calibrated_path = script_dir / "data" / "calibrated" / args.input
        fmap_path = script_dir / "data" / "fringe_map" / args.fmap
        rows, summaries = evaluate_residual_file(
            defringed_path,
            fmap_path,
            calibrated_path,
            args.box,
            per_image_output=output_plot if args.per_image else None,
        )
        if args.save_data:
            cache_path = args.save_data
            if not cache_path.is_absolute():
                cache_path = (
                    script_dir
                    / "data"
                    / "evaluation"
                    / args.input
                    / cache_path
                )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_evaluation_data(cache_path, rows, summaries)
            print(f"Saved calculated data to: {cache_path}")

        if not args.per_image:
            plot_summary(rows, summaries, output_plot)
            if output_plot is not None:
                print(f"\nSuccessfully saved diagnostic plot to: {output_plot}")
        elif output_plot is None:
            plot_per_image_results(rows, summaries, output_plot)


if __name__ == "__main__":
    main()