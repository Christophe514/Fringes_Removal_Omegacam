"""Get a batch of FITS files with features filtering"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from data_distribution import (
    _condition_column,
    add_moon_calculations,
    add_star_density,
    cross_filter,
)


def load_master_df(metadata_path: Path) -> pd.DataFrame:
    """
    Load one ECSV file or combine the matching annual ECSV files in a folder.

    Args:
        metadata_path: Path to a single ECSV file or a folder containing annual ECSV files.

    Returns:
        A pandas DataFrame containing the combined metadata from the ECSV files.
    """
    if metadata_path.is_dir():
        ecsv_files = sorted(metadata_path.glob("*.ecsv"))
    else:
        raise FileNotFoundError(
            f"ECSV file or directory does not exist: {metadata_path}"
        )

    if not ecsv_files:
        raise FileNotFoundError(
            f"No ECSV files found in: {metadata_path}"
        )

    print(f"Found {len(ecsv_files)} ECSV file(s) to process.")
    dfs = [
        Table.read(file, format="ascii.ecsv").to_pandas()
        for file in ecsv_files
    ]
    master_df = pd.concat(dfs, ignore_index=True)
    print(f"Total raw records loaded: {len(master_df)}")
    return master_df


def export_batch(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Save the selected data-product filenames as an ECSV batch file.

    Args:
        df: DataFrame containing the selected rows to export.
        output_path: Path to the output ECSV file.
    """
    if "DP.ID" not in df.columns:
        raise KeyError("Cannot export batch: missing 'DP.ID' column.")

    export_df = df.replace({"": pd.NA, "N/A": pd.NA, "None": pd.NA})
    ext = output_path.suffix.lower()
    if ext != ".ecsv":
        raise ValueError(
            f"Unsupported output extension '{ext or '(none)'}'. Use .ecsv."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    Table.from_pandas(export_df).write(
        output_path, format="ascii.ecsv", overwrite=True
    )


def sample_per_year_month(
    df: pd.DataFrame,
    count_per_month: int,
    *,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Select up to N matching rows for each year-month in OBS START.

    Args:
        df: DataFrame containing the filtered rows to sample from.
        count_per_month: Maximum number of rows to select for each year-month.
        random_seed: Seed for the random number generator.

    Returns:
        A DataFrame containing the selected rows.
    """
    if count_per_month < 1:
        raise ValueError("--per-month must be a positive integer.")
    if random_seed < 0:
        raise ValueError("--random-seed must be a non-negative integer.")
    if "OBS START" not in df.columns:
        raise KeyError("Cannot sample per month: missing 'OBS START' column.")

    observation_times = pd.to_datetime(
        df["OBS START"], errors="coerce", utc=True
    )
    valid_times = observation_times.notna()
    invalid_count = int((~valid_times).sum())
    if invalid_count:
        print(
            f"Warning: excluding {invalid_count} matching row(s) with missing or "
            "invalid 'OBS START' timestamps from monthly sampling."
        )

    valid_positions = np.flatnonzero(valid_times.to_numpy())
    month_labels = observation_times.iloc[valid_positions].dt.strftime("%Y-%m")
    grouped_positions: dict[str, list[int]] = {}
    for position, month_label in zip(valid_positions, month_labels):
        grouped_positions.setdefault(str(month_label), []).append(int(position))

    rng = np.random.default_rng(random_seed)
    selected_positions: list[int] = []
    for month_label, positions in sorted(grouped_positions.items()):
        available = len(positions)
        if available < count_per_month:
            print(
                f"Warning: {month_label} has {available} matching row(s), fewer "
                f"than requested {count_per_month}; including all available rows."
            )
            selected_positions.extend(positions)
            continue
        selected_positions.extend(
            rng.choice(positions, size=count_per_month, replace=False).tolist()
        )

    return df.iloc[sorted(selected_positions)].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-filter the master ECSV using --fix conditions and export "
            "the selected metadata rows."
        )
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="ECSV file or folder containing ECSV files",
    )
    parser.add_argument(
        "--fix",
        dest="conditions",
        action="append",
        required=True,
        help=(
            "Filter condition (repeatable, combined with AND), e.g. "
            "'Airmass < 1.5', 'OBS TARG NAME contains ATLAS', or "
            "'Moon Altitude < 0' or 'Star Density < 1'."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output ECSV file path.",
    )
    parser.add_argument(
        "--gaia-radius-arcmin",
        type=float,
        default=1.0,
        help="Gaia DR4 search radius in arcminutes (default: 1)",
    )
    parser.add_argument(
        "--gaia-mag-limit",
        type=float,
        default=None,
        help="Optional maximum Gaia DR4 G-band magnitude for Star Density",
    )
    parser.add_argument(
        "--per-month",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Select N matching rows per OBS START year-month; if fewer are "
            "available, warn and include all"
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Seed for reproducible --per-month random sampling (default: 42)",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    metadata_dir = script_dir / "data" / "metadata" / args.metadata
    master_df = load_master_df(metadata_dir)

    moon_features = {
        "Moon Center Altitude",
        "Moon Altitude",
        "Moon Illumination",
    }
    derived_features = moon_features | {"Star Density"}
    requested_columns = {
        _condition_column(condition) for condition in args.conditions
    }
    base_conditions = [
        condition
        for condition in args.conditions
        if _condition_column(condition) not in derived_features
    ]

    filtered_df = cross_filter(master_df, base_conditions)
    print(
        f"Rows after input-feature filters: "
        f"{len(master_df)} -> {len(filtered_df)}"
    )
    if filtered_df.empty:
        raise ValueError(
            "No rows remain after applying the input-feature --fix filters."
        )

    requested_moon_features = requested_columns & moon_features
    if requested_moon_features:
        filtered_df = add_moon_calculations(
            filtered_df, requested_moon_features
        )

    if "Star Density" in requested_columns:
        gaia_prefilters = [
            condition
            for condition in args.conditions
            if _condition_column(condition) != "Star Density"
        ]
        rows_before_gaia_filters = len(filtered_df)
        filtered_df = cross_filter(filtered_df, gaia_prefilters)
        print(
            "Rows sent to Gaia after non-Gaia filters: "
            f"{rows_before_gaia_filters} -> {len(filtered_df)}"
        )
        if filtered_df.empty:
            raise ValueError(
                "No rows remain after applying non-Gaia --fix filters."
            )

        density_df = add_star_density(
            filtered_df,
            radius_arcmin=args.gaia_radius_arcmin,
            mag_limit=args.gaia_mag_limit,
        )
        filtered_df["Star Density"] = density_df["Star Density"]

    result = cross_filter(filtered_df, args.conditions)
    if result.empty:
        raise ValueError("No rows remain after applying all --fix filters.")

    if args.per_month is not None:
        result = sample_per_year_month(
            result,
            args.per_month,
            random_seed=args.random_seed,
        )
        if result.empty:
            raise ValueError(
                "No rows with valid 'OBS START' timestamps remain for "
                "monthly sampling."
            )

    output_path = script_dir / "data" / "batches" / args.output
    export_batch(result, output_path)
    print(f"Selected {len(result)} row(s); exported to {output_path}.")


if __name__ == "__main__":
    main()
