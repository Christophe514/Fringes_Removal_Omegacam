"""Cross-filter ECSV metadata and plot feature distributions."""

from __future__ import annotations

import argparse
import io
import math
import operator
import re
import textwrap
from pathlib import Path

from astropy.table import Table, vstack
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from skyfield.api import Topos, load
from astroquery.gaia import Gaia


OPS: dict[str, Callable[[object, object], bool]] = {
    "<=": operator.le,
    ">=": operator.ge,
    "!=": operator.ne,
    "==": operator.eq,
    "=": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
}

MISSING_TOKENS: set[str] = {"", "n/a", "na", "nan", "none", "null"}
MOON_RADIUS_KM: float = 1737.4
GAIA_ARI_TAP_SYNC_URL: str = "https://gaia.ari.uni-heidelberg.de/tap/sync"


def _http_error_status(error: requests.exceptions.RequestException) -> int | None:
    """
    Extract an HTTP status from a Requests or Astroquery exception.

    Args:
        error: HTTP request exception.

    Returns:
        HTTP status code, or None when no status can be extracted.
    """
    response = getattr(error, "response", None)
    if response is not None:
        return response.status_code
    status_match = re.search(r"\b(?:Error|HTTP Status)\s+(\d{3})\b", str(error))
    return int(status_match.group(1)) if status_match else None


def _query_gaia_ari(adql: str, upload_table: Table) -> pd.DataFrame:
    """
    Run an uploaded-table query through the ARI Gaia DR4 TAP mirror.

    Args:
        adql: Query string.
        upload_table: Coordinates to upload to the TAP service.

    Returns:
        DataFrame containing target IDs and Gaia source counts.
    """
    votable = io.BytesIO()
    upload_table.write(votable, format="votable")
    response = requests.post(
        GAIA_ARI_TAP_SYNC_URL,
        data={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "QUERY": adql,
            "UPLOAD": "coordinates,param:coordinates",
            "PHASE": "RUN",
        },
        files=[
            (
                "coordinates",
                ("coordinates", votable.getvalue(), "application/x-votable+xml"),
            )
        ],
        timeout=(15, 300),
    )
    response.raise_for_status()
    if "csv" not in response.headers.get("Content-Type", "").lower():
        raise RuntimeError(
            "ARI Gaia TAP returned a non-CSV response: "
            f"{response.text[:500]}"
        )
    result = pd.read_csv(io.StringIO(response.text))
    if not {"target_id", "n_stars"}.issubset(result.columns):
        raise RuntimeError(
            "ARI Gaia TAP response is missing target_id or n_stars columns."
        )
    return result


def load_dataframe(patterns: list[str | Path]) -> pd.DataFrame:
    """
    Load ECSV files from folders, file paths, or glob patterns.

    Args:
        patterns: Folder names, file paths, or glob patterns.

    Returns:
        Combined DataFrame containing all matched metadata rows.
    """
    script_dir = Path(__file__).parent
    paths: list[Path] = []
    for pattern in patterns:
        pattern_path = Path(pattern)
        input_path = (
            pattern_path
            if pattern_path.is_absolute()
            else script_dir / "data" / "metadata" / pattern_path
        )
        if input_path.is_dir():
            matched_paths = sorted(input_path.glob("*.ecsv"))
            if not matched_paths:
                raise FileNotFoundError(f"No ECSV files found in folder: {input_path}")
            paths.extend(matched_paths)
        else:
            matched_paths = sorted(input_path.parent.glob(input_path.name))
            if matched_paths:
                paths.extend(matched_paths)
            elif input_path.is_file():
                paths.append(input_path)
            else:
                raise FileNotFoundError(
                    f"No ECSV files matched: {pattern_path}"
                )

    unique_paths = list(dict.fromkeys(p.resolve() for p in paths if p.is_file()))
    if not unique_paths:
        raise FileNotFoundError("No ECSV files found in the provided input.")
    tables = [Table.read(str(p), format="ascii.ecsv") for p in unique_paths]
    combined = tables[0] if len(tables) == 1 else vstack(tables, metadata_conflicts="silent")
    return combined.to_pandas()


def parse_value(raw: str) -> int | float | bool | None | str:
    """
    Parse a CLI value into a typed Python value.

    Args:
        raw: Raw CLI value.

    Returns:
        Parsed integer, float, boolean, missing value, or string.
    """
    s = raw.strip().strip("'\"")
    if s.lower() in MISSING_TOKENS:
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    try:
        return float(s)
    except ValueError:
        return s


def _missing_mask(series: pd.Series[object]) -> pd.Series[bool]:
    """
    Identify null values and common text representations of missing values.

    Args:
        series: Pandas series to inspect.

    Returns:
        Boolean mask identifying missing values.
    """
    values = series.astype("string").str.strip().str.lower()
    return series.isna() | values.isin(MISSING_TOKENS)


def numeric_series(df: pd.DataFrame, col: str) -> pd.Series[float]:
    """
    Convert a column to numeric values.

    Args:
        df: DataFrame containing the column.
        col: Column name to convert.

    Returns:
        Numeric series with invalid and infinite values replaced by NaN.
    """
    s = df[col]
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        cleaned = s.astype("string").str.strip()
        cleaned = cleaned.mask(cleaned.str.lower().isin(MISSING_TOKENS))
        vals = pd.to_numeric(cleaned, errors="coerce")
    else:
        vals = pd.to_numeric(s, errors="coerce")
    return vals.replace([np.inf, -np.inf], np.nan)


def add_moon_calculations(
    df: pd.DataFrame, requested_columns: set[str]
) -> pd.DataFrame:
    """
    Calculate requested Moon properties from OBS START using Skyfield.

    Args:
        df: DataFrame containing observation timestamps.
        requested_columns: Moon properties to calculate.

    Returns:
        Copy of the DataFrame with requested Moon properties added.
    """
    if "OBS START" not in df.columns:
        raise KeyError("Cannot calculate Moon properties: missing 'OBS START' column.")

    observation_times = pd.to_datetime(df["OBS START"], errors="coerce", utc=True)
    time_codes, unique_times = pd.factorize(observation_times)
    valid_times = time_codes >= 0
    if not valid_times.any():
        raise ValueError(
            "Cannot calculate Moon properties: no valid 'OBS START' timestamps."
        )

    ts = load.timescale()
    ephemeris = load("de421.bsp")
    earth, moon, sun = ephemeris["earth"], ephemeris["moon"], ephemeris["sun"]
    skyfield_times = ts.from_datetimes(unique_times.to_pydatetime())
    result = df.copy()

    altitude_columns = {"Moon Center Altitude", "Moon Altitude"}
    if requested_columns.intersection(altitude_columns):
        paranal = earth + Topos("24.6275 S", "70.4044 W", elevation_m=2635)
        apparent_moon = paranal.at(skyfield_times).observe(moon).apparent()
        altitude, _, distance = apparent_moon.altaz()
        unique_altitudes = altitude.degrees
        unique_semidiameters = np.degrees(np.arcsin(MOON_RADIUS_KM / distance.km))

        center_altitudes = np.full(time_codes.shape, np.nan)
        upper_limb_altitudes = np.full(time_codes.shape, np.nan)
        center_altitudes[valid_times] = unique_altitudes[time_codes[valid_times]]
        upper_limb_altitudes[valid_times] = (
            unique_altitudes[time_codes[valid_times]]
            + unique_semidiameters[time_codes[valid_times]]
        )
        result["Moon Center Altitude"] = center_altitudes
        result["Moon Altitude"] = upper_limb_altitudes

    if "Moon Illumination" in requested_columns:
        geocentric_moon = earth.at(skyfield_times).observe(moon).apparent()
        unique_illumination = geocentric_moon.fraction_illuminated(sun)
        illumination = np.full(time_codes.shape, np.nan)
        illumination[valid_times] = unique_illumination[time_codes[valid_times]]
        result["Moon Illumination"] = illumination

    return result


def add_star_density(
    df: pd.DataFrame,
    *,
    radius_arcmin: float = 1.0,
    mag_limit: float | None = None,
) -> pd.DataFrame:
    """
    Add Gaia DR4 source density around each row's RA/DEC.

    Args:
        df: DataFrame containing RA and DEC columns.
        radius_arcmin: Gaia search radius in arcminutes.
        mag_limit: Optional Gaia G-band magnitude limit.

    Returns:
        Copy of the DataFrame with the Star Density column added.
    """
    if "RA" not in df.columns or "DEC" not in df.columns:
        raise KeyError("Cannot calculate Star Density: missing 'RA' and/or 'DEC'.")
    if not math.isfinite(radius_arcmin) or radius_arcmin <= 0:
        raise ValueError("--gaia-radius-arcmin must be a positive number.")
    if mag_limit is not None and not math.isfinite(mag_limit):
        raise ValueError("--gaia-mag-limit must be a finite number.")

    ra_values = pd.to_numeric(df["RA"], errors="coerce")
    dec_values = pd.to_numeric(df["DEC"], errors="coerce")
    valid_coords = (
        ra_values.between(0, 360)
        & dec_values.between(-90, 90)
    )
    skipped_coords = int((~valid_coords).sum())
    if skipped_coords:
        print(
            f"Skipping {skipped_coords} rows with missing or invalid RA/DEC "
            "for Gaia Star Density."
        )

    counts = np.full(len(df), np.nan, dtype=float)
    area_arcmin2 = np.pi * radius_arcmin**2
    radius_deg = radius_arcmin / 60.0
    coordinate_keys: list[tuple[float, float] | None] = []
    unique_keys: list[tuple[float, float]] = []
    seen_keys: set[tuple[float, float]] = set()
    for ra_value, dec_value, is_valid in zip(ra_values, dec_values, valid_coords):
        if not is_valid:
            coordinate_keys.append(None)
            continue

        key = (round(float(ra_value), 5), round(float(dec_value), 5))
        coordinate_keys.append(key)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_keys.append(key)

    cache: dict[tuple[float, float], int] = {}
    if unique_keys:
        upload_table = Table(
            {
                "target_id": np.arange(len(unique_keys), dtype=np.int64),
                "ra": [key[0] for key in unique_keys],
                "dec": [key[1] for key in unique_keys],
            }
        )
        upload_mag_clause = (
            f" AND gaia.phot_g_mean_mag <= {mag_limit:.8g}"
            if mag_limit is not None
            else ""
        )
        adql = (
            "SELECT coords.target_id, COUNT(gaia.source_id) AS n_stars "
            "FROM TAP_UPLOAD.coordinates AS coords "
            "LEFT OUTER JOIN gaiadr4.gaia_source AS gaia "
            "ON 1 = CONTAINS(POINT('ICRS', gaia.ra, gaia.dec), "
            f"CIRCLE('ICRS', coords.ra, coords.dec, {radius_deg:.8f}))"
            f"{upload_mag_clause} "
            "GROUP BY coords.target_id"
        )
        try:
            result = Gaia.launch_job(
                adql,
                upload_resource=upload_table,
                upload_table_name="coordinates",
            ).get_results()
            result_df = result.to_pandas()
        except requests.exceptions.RequestException as primary_error:
            response_status = _http_error_status(primary_error)
            if (
                response_status is not None
                and response_status not in {401, 403, 408, 429}
                and not 500 <= response_status < 600
            ):
                raise
            try:
                result_df = _query_gaia_ari(adql, upload_table)
            except (requests.exceptions.RequestException, RuntimeError) as mirror_error:
                if response_status == 408:
                    explanation = (
                        "The Gaia ESA TAP request timed out, and the ARI DR4 "
                        "mirror fallback failed."
                    )
                elif response_status == 429:
                    explanation = (
                        "The Gaia ESA and ARI TAP services rejected the request. "
                        "Their public job queues may be full; wait for them to clear."
                    )
                elif response_status in {401, 403}:
                    explanation = (
                        "The Gaia ESA TAP request was unauthorized, and the ARI "
                        "public mirror also failed."
                    )
                elif response_status is not None and 500 <= response_status < 600:
                    explanation = (
                        f"Gaia ESA TAP is unavailable (HTTP {response_status}), "
                        "and the ARI DR4 mirror fallback failed."
                    )
                else:
                    explanation = (
                        "The Gaia ESA TAP request failed and the ARI DR4 mirror "
                        "could not be reached."
                    )
                raise RuntimeError(
                    f"{explanation} ESA error: {primary_error}. "
                    f"ARI error: {mirror_error}"
                ) from mirror_error
            print(
                "Gaia ESA TAP failed; retrieved Star Density using the ARI "
                "public Gaia DR4 mirror."
            )

        returned_ids: set[int] = set()
        for _, result_row in result_df.iterrows():
            target_id = int(result_row["target_id"])
            cache[unique_keys[target_id]] = int(result_row["n_stars"])
            returned_ids.add(target_id)
        expected_ids = set(range(len(unique_keys)))
        if returned_ids != expected_ids:
            missing_ids = sorted(expected_ids - returned_ids)
            raise RuntimeError(
                f"Gaia returned no star count for coordinate result IDs {missing_ids}."
            )

    for row_index, key in enumerate(coordinate_keys):
        if key is not None:
            counts[row_index] = cache[key]

    result_df = df.copy()
    result_df["Star Density"] = counts / area_arcmin2
    return result_df


def _parse_condition(expr: str) -> tuple[str, str, str]:
    """
    Parse a column, operator, and raw value from a --fix expression.

    Args:
        expr: Filter expression.

    Returns:
        Column name, operator, and raw comparison value.
    """
    contains_match = re.fullmatch(
        r"(.+?)\s+(not\s+)?contains\s+(.+)",
        expr.strip(),
        flags=re.IGNORECASE,
    )
    if contains_match:
        col = contains_match.group(1).strip().strip("'\"")
        op = "not contains" if contains_match.group(2) else "contains"
        raw_value = contains_match.group(3).strip()
        return col, op, raw_value

    null_match = re.fullmatch(
        r"(.+?)\s+is\s+(not\s+)?null$", expr.strip(), flags=re.IGNORECASE
    )
    if null_match:
        col = null_match.group(1).strip().strip("'\"")
        op = "!=" if null_match.group(2) else "=="
        return col, op, "null"

    comparison_match = re.fullmatch(
        r"(.+?)\s*(<=|>=|!=|==|=|<|>)\s*(.+)", expr.strip()
    )
    if not comparison_match:
        raise ValueError(
            f"Invalid filter '{expr}'. Use e.g. 'Airmass < 1.5', "
            "'1 < Airmass <= 2', 'band = R', or 'OBS.NAME contains ATLAS'."
        )

    col = comparison_match.group(1).strip().strip("'\"")
    op = comparison_match.group(2)
    raw_value = comparison_match.group(3).strip()
    return col, op, raw_value


def _parse_interval_condition(
    expr: str,
) -> tuple[str, str, float, str, float] | None:
    """
    Parse a numeric chained comparison with the feature in the middle.

    Args:
        expr: Filter expression.

    Returns:
        Column, lower operator, lower value, upper operator, and upper value.
    """
    match = re.fullmatch(
        r"\s*(.+?)\s*(<=|>=|<|>)\s*(.+?)\s*(<=|>=|<|>)\s*(.+?)\s*",
        expr,
    )
    if not match:
        return None

    lower_raw, lower_op, col, upper_op, upper_raw = match.groups()
    lower = parse_value(lower_raw)
    upper = parse_value(upper_raw)
    if (
        not isinstance(lower, (int, float))
        or isinstance(lower, bool)
        or not isinstance(upper, (int, float))
        or isinstance(upper, bool)
    ):
        return None
    return col.strip().strip("'\""), lower_op, float(lower), upper_op, float(upper)


def _condition_column(expr: str) -> str:
    """
    Get the feature column referenced by a condition.

    Args:
        expr: Normal or chained filter expression.

    Returns:
        Referenced column name.
    """
    interval = _parse_interval_condition(expr)
    if interval is not None:
        return interval[0]
    return _parse_condition(expr)[0]


def condition_mask(df: pd.DataFrame, expr: str) -> pd.Series[bool]:
    """
    Build a mask for a numeric, exact-string, or contains filter.

    Args:
        df: DataFrame to filter.
        expr: Filter expression.

    Returns:
        Boolean mask for matching rows.
    """
    expr = expr.strip()
    if not expr:
        return pd.Series(True, index=df.index)

    interval = _parse_interval_condition(expr)
    if interval is not None:
        col, lower_op, lower, upper_op, upper = interval
        if col not in df.columns:
            raise KeyError(
                f"Column '{col}' not in DataFrame. Available: {list(df.columns)}"
            )
        values = numeric_series(df, col)
        valid = values.notna()
        mask = pd.Series(False, index=df.index)
        mask.loc[valid] = OPS[lower_op](lower, values.loc[valid]) & OPS[
            upper_op
        ](values.loc[valid], upper)
        return mask

    col, op_str, rhs_raw = _parse_condition(expr)
    if col not in df.columns:
        raise KeyError(
            f"Column '{col}' not in DataFrame. Available: {list(df.columns)}"
        )

    rhs = parse_value(rhs_raw)
    if op_str in {"contains", "not contains"}:
        if rhs is None:
            raise ValueError(f"Filter '{expr}' needs a non-missing search value.")
        values = df[col].astype("string")
        matches = values.str.contains(str(rhs), case=False, regex=False, na=False)
        if op_str == "not contains":
            return ~matches & ~_missing_mask(df[col])
        return matches

    op_fn = OPS[op_str]

    if rhs is None:
        is_missing = _missing_mask(df[col])
        return is_missing if op_str in {"==", "="} else ~is_missing

    if isinstance(rhs, (int, float)) and not isinstance(rhs, bool):
        vals = numeric_series(df, col)
        valid = vals.notna()
        out = pd.Series(False, index=df.index)
        out.loc[valid] = op_fn(vals.loc[valid], float(rhs))
        return out

    lhs_str = df[col].astype(str).str.strip()
    not_missing = ~_missing_mask(df[col])
    out = pd.Series(False, index=df.index)
    out.loc[not_missing] = op_fn(lhs_str.loc[not_missing], str(rhs))
    return out


def cross_filter(df: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    """
    Combine all --fix conditions with logical AND.

    Args:
        df: DataFrame to filter.
        conditions: Filter expressions.

    Returns:
        Filtered copy of the DataFrame.
    """
    mask = pd.Series(True, index=df.index)
    for cond in conditions:
        mask &= condition_mask(df, cond)
    return df.loc[mask].copy()


def equal_count_boundaries(
    values: pd.Series[float],
    parts: int,
) -> tuple[list[float], list[int]]:
    """
    Return equal-count boundaries and observed interval counts.

    Args:
        values: Numeric values to divide.
        parts: Number of intervals to calculate.

    Returns:
        Boundary values and observed count for each interval.
    """
    data = values.dropna().sort_values()
    if parts < 1:
        raise ValueError("--parts must be a positive integer.")
    if len(data) < parts:
        raise ValueError(
            f"Cannot divide {len(data)} values into {parts} non-empty parts."
        )

    cut_fractions = np.linspace(0, 1, parts + 1)
    boundaries = data.quantile(cut_fractions).drop_duplicates().tolist()
    if len(boundaries) == 1:
        return [float(boundaries[0])], [len(data)]

    counts = pd.cut(data, bins=boundaries, include_lowest=True).value_counts(sort=False)
    return [float(boundary) for boundary in boundaries], [int(count) for count in counts]


def plot_histograms(
    df: pd.DataFrame,
    feature: list[str],
    bins: int = 20,
    parts: int | None = None,
    ncols: int = 1,
    output: str | Path | None = None,
    show: bool = True,
    conditions: list[str] | None = None,
) -> None:
    """
    Plot histograms with feature values on the x-axis.

    Args:
        df: DataFrame containing histogram features.
        feature: Feature columns to plot.
        bins: Number of histogram bins.
        parts: Optional number of equal-count intervals.
        ncols: Number of subplot columns.
        output: Optional output image path.
        show: Whether to display the interactive plot.
        conditions: Applied filter expressions.
    """
    if df.empty:
        raise ValueError("No rows remain after cross-filtering.")
    if not feature:
        raise ValueError("No numeric feature to plot. Specify columns with --feature.")
    if bins < 1:
        raise ValueError("--bins must be a positive integer.")
    if parts is not None and parts < 1:
        raise ValueError("--parts must be a positive integer.")
    if ncols < 1:
        raise ValueError("--ncols must be a positive integer.")

    rows = math.ceil(len(feature) / ncols)
    cols = ncols
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False
    )
    axes_flat = axes.ravel()

    for idx, feat in enumerate(feature):
        ax = axes_flat[idx]
        data = numeric_series(df, feat).dropna()

        if data.empty:
            ax.set_title(f"{feat} (no numeric data)")
            ax.set_xlabel(feat)
            ax.set_ylabel("Count")
            continue

        ax.hist(data, bins=bins, edgecolor="black", linewidth=0.5, alpha=0.8)
        ax.set_title(f"{feat} (N={len(data)})", fontsize=10)
        ax.set_xlabel(feat, fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

        if parts is not None:
            boundaries, counts = equal_count_boundaries(data, parts)
            boundary_name = "equal-count boundaries"
            print(f"{feat}: {boundary_name} (requested parts: {parts})")
            if len(boundaries) == 1:
                print(
                    f"  All {len(data)} values are equal to {boundaries[0]:.6g}; "
                    "the distribution cannot be split by value."
                )
            else:
                actual_parts = len(boundaries) - 1
                if actual_parts < parts:
                    print(
                        f"  Tied values reduce the number of distinct intervals "
                        f"to {actual_parts}."
                    )
                for part_index, count in enumerate(counts):
                    lower = boundaries[part_index]
                    upper = boundaries[part_index + 1]
                    print(
                        f"  Part {part_index + 1}: {lower:.6g} to {upper:.6g} "
                        f"(N={count})"
                    )

            cut_values = data.quantile(
                [cut_index / parts for cut_index in range(1, parts)]
            )
            labels_by_value: dict[float, list[str]] = {}
            for cut_index, value in enumerate(cut_values, start=1):
                boundary_label = f"B{cut_index}"
                labels_by_value.setdefault(float(value), []).append(boundary_label)

            for label_index, (boundary, labels) in enumerate(labels_by_value.items()):
                ax.axvline(boundary, color="crimson", linestyle="--", linewidth=1)
                ax.annotate(
                    f"{'/'.join(labels)} = {boundary:.6g}",
                    xy=(boundary, 1),
                    xycoords=("data", "axes fraction"),
                    xytext=(4 + 10 * (label_index % 2), -4 - 16 * (label_index % 2)),
                    textcoords="offset points",
                    rotation=90,
                    va="top",
                    ha="left",
                    fontsize=8,
                    color="crimson",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75},
                )

    for j in range(len(feature), len(axes_flat)):
        axes_flat[j].set_visible(False)

    title = "Distribution Histogram"
    if conditions:
        filter_text = textwrap.fill(
            "Fix: " + " AND ".join(conditions),
            width=100,
            subsequent_indent="     ",
        )
        title = f"{title}\n{filter_text}"
    title_lines = title.count("\n") + 1
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, max(0.75, 1 - 0.04 * title_lines)])

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Saved figure to {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    """
    Run the metadata filtering and histogram plotting command.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Cross-filter ECSV DataFrame and plot feature histograms."
        )
    )
    parser.add_argument(
        "-d",
        "--data",
        nargs="+",
        required=True,
        type=Path,
        help="Folder(s) containing ECSV files, ECSV file path(s), or glob pattern(s)",
    )
    parser.add_argument(
        "-f",
        "--feature",
        nargs="+",
        default=None,
        help="Columns to plot (default: numeric columns not fixed by --fix)",
    )
    parser.add_argument(
        "--fix",
        dest="conditions",
        action="append",
        default=[],
        help=(
            "Filter condition (repeatable), e.g. 'OBS.NAME contains KIDS' "
            "or 'OBS TARG NAME contains ATLAS'; contains matching ignores case. "
            "Moon Center Altitude, Moon Altitude, and Moon Illumination are "
            "calculated from OBS START when requested. Star Density is queried "
            "from Gaia DR4 using RA and DEC when requested."
        ),
    )
    parser.add_argument(
        "--gaia-radius-arcmin",
        type=float,
        default=1.0,
        help="Radius of the Gaia DR4 search cone in arcminutes (default: 1)",
    )
    parser.add_argument(
        "--gaia-mag-limit",
        type=float,
        default=None,
        help="Optional maximum Gaia G-band magnitude for Star Density",
    )
    parser.add_argument("--bins", type=int, default=20, help="Number of histogram bins")
    parser.add_argument(
        "--parts",
        type=int,
        default=None,
        help=(
            "Print equal-count boundaries (quartiles when parts=4) and label "
            "them on each histogram"
        ),
    )
    parser.add_argument("--ncols", type=int, default=1, help="Number of subplot columns")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive window")
    parser.add_argument("--list-cols", action="store_true", help="Print DataFrame column names and dtypes")

    args = parser.parse_args()
    df = load_dataframe(args.data)

    requested_columns = set(args.feature or [])
    requested_columns.update(
        _condition_column(condition)
        for condition in args.conditions
        if condition.strip()
    )
    moon_columns = {
        "Moon Center Altitude",
        "Moon Altitude",
        "Moon Illumination",
    }
    if requested_columns.intersection(moon_columns):
        df = add_moon_calculations(df, requested_columns)
    if "Star Density" in requested_columns:
        gaia_candidates = cross_filter(
            df,
            [
                condition
                for condition in args.conditions
                if _condition_column(condition) != "Star Density"
            ],
        )
        density_df = add_star_density(
            gaia_candidates,
            radius_arcmin=args.gaia_radius_arcmin,
            mag_limit=args.gaia_mag_limit,
        )
        df = df.copy()
        df["Star Density"] = np.nan
        df.loc[density_df.index, "Star Density"] = density_df["Star Density"]

    if args.list_cols:
        for col in df.columns:
            print(f"  {col}: {df[col].dtype}")
        return
    filtered_df = cross_filter(df, args.conditions)
    print(f"Total rows: {len(df)} -> Cross-filtered rows: {len(filtered_df)}")
    fixed_columns = {
        _condition_column(condition)
        for condition in args.conditions
        if condition.strip()
    }

    if args.feature:
        missing = [c for c in args.feature if c not in filtered_df.columns]
        if missing:
            raise KeyError(
                f"Unknown feature: {missing}. "
                f"Available: {list(filtered_df.columns)}"
            )
        feature = args.feature
    else:
        feature = [
            col
            for col in filtered_df.columns
            if col not in fixed_columns
            and not numeric_series(filtered_df, col).dropna().empty
        ]

    output_path = None
    if args.output is not None:
        script_dir = Path(__file__).parent
        output_path = (
            args.output
            if args.output.is_absolute()
            else script_dir / args.output
        )

    plot_histograms(
        df=filtered_df,
        feature=feature,
        bins=args.bins,
        parts=args.parts,
        ncols=args.ncols,
        output=output_path,
        show=not args.no_show,
        conditions=args.conditions,
    )


if __name__ == "__main__":
    main()