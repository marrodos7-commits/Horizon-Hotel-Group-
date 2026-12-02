#%%
"""
Horizon Hotels Group — Master ETL pipeline

Reads the original CSV without modifying it, removes the two agreed ADR anomaly
types, preserves all original columns, adds derived/encoded columns and
standardised numeric versions, reports missingness, and saves one master CSV.

Dependencies: pandas, scikit-learn
Run: python hotel_etl_cleaned.py
"""
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "horizon_hotel_original.csv"
OUTPUT_FILE = BASE_DIR / "horizon_group_hotel_cleaned_masterfile.csv"

CATEGORICAL_COLUMNS = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "assigned_room_type", "deposit_type", "customer_type",
]
NUMERIC_COLUMNS_TO_STANDARDISE = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
    "required_car_parking_spaces", "total_of_special_requests",
]
BINARY_COLUMNS_TO_PRESERVE = ["is_repeated_guest", "is_canceled"]


def load_source(path):
    """Load source data and validate the columns required by this ETL."""
    if not path.exists():
        raise FileNotFoundError(
            f"Original CSV not found: {path}\n"
            "Place horizon_hotel_original.csv next to this script."
        )
    frame = pd.read_csv(path)
    required = {
        "hotel", "adr", "arrival_date_year", "arrival_date_month",
        "arrival_date_day_of_month", "meal", "market_segment",
        "distribution_channel", "reserved_room_type", "assigned_room_type",
        "deposit_type", "customer_type", "lead_time",
        "stays_in_weekend_nights", "stays_in_week_nights", "adults",
        "children", "babies", "is_repeated_guest", "previous_cancellations",
        "previous_bookings_not_canceled", "booking_changes",
        "days_in_waiting_list", "required_car_parking_spaces",
        "total_of_special_requests", "is_canceled",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Source is missing required columns: {missing}")
    return frame


def source_audit(frame):
    missing = frame.isna().sum()

    return {
        "original_rows": len(frame),
        "original_columns": len(frame.columns),
        "duplicates": int(frame.duplicated().sum()),
        "missing_cells": int(missing.sum()),
        "missing_by_column": missing[missing > 0].to_dict()
    }


def remove_adr_anomalies(frame):
    """Remove negative ADR and ADR exactly equal to 5400."""
    negative = frame["adr"] < 0
    high = frame["adr"] == 5400
    mask = negative | high
    report = {
        "negative": int(negative.sum()),
        "adr_5400": int(high.sum()),
        "removed": int(mask.sum()),
    }
    return frame.loc[~mask].copy(), report


def add_hotel_columns(frame):
    """Add hotel type and city without replacing the original hotel label."""
    parts = frame["hotel"].astype("string").str.split(" - ", n=1, expand=True)
    if parts.shape[1] != 2 or parts[1].isna().any():
        raise ValueError("Hotel labels must follow '<hotel type> - <city>'.")
    frame["hotel_type"] = parts[0].str.strip()
    frame["hotel_city"] = parts[1].str.strip()
    return frame


def add_one_hot_columns(frame):
    """Add one-hot categorical indicators while retaining original categories."""
    missing = [col for col in CATEGORICAL_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Categorical columns not found: {missing}")
    encoded = pd.get_dummies(
        frame[CATEGORICAL_COLUMNS],
        prefix=CATEGORICAL_COLUMNS,
        prefix_sep="_",
        dummy_na=False,
        dtype="int8",
    )
    encoded = encoded.loc[:, ~encoded.columns.isin(frame.columns)]
    return pd.concat([frame, encoded], axis=1)


def add_standardised_columns(frame):
    """Add standardised copies; never scale binary flags or overwrite originals."""
    columns = [
        col for col in NUMERIC_COLUMNS_TO_STANDARDISE
        if col in frame.columns and frame[col].nunique(dropna=True) > 1
    ]
    if not columns:
        return frame
    scaler = StandardScaler()
    values = scaler.fit_transform(frame[columns])
    for index, column in enumerate(columns):
        frame[f"{column}_standardized"] = values[:, index]
    return frame





def validate_master(frame, original):
    """Check retained rows, ADR rules and target/binary integrity."""
    if len(frame) != len(original) - 2:
        raise ValueError(
            f"Expected 2 rows removed but found {len(original) - len(frame)}. "
            "Review the ADR anomaly counts."
        )
    if frame["adr"].lt(0).any() or frame["adr"].eq(5400).any():
        raise ValueError("Agreed ADR anomalies remain.")
    for column in BINARY_COLUMNS_TO_PRESERVE:
        if column in frame.columns:
            values = set(frame[column].dropna().unique())
            if not values.issubset({0, 1}):
                raise ValueError(f"{column} contains non-binary values: {values}")


def run_etl(input_file, output_file):
    input_file = Path(input_file)
    output_file = Path(output_file)
    original = load_source(input_file)
    audit = source_audit(original)

    cleaned, report = remove_adr_anomalies(original)

    transformed = add_hotel_columns(cleaned)
    transformed = add_one_hot_columns(transformed)
    transformed = add_standardised_columns(transformed)

    validate_master(transformed, original)

    transformed.to_csv(output_file, index=False)

    summary = {
        **audit,
        "negative_adr_removed": report["negative"],
        "adr_5400_removed": report["adr_5400"],
        "total_removed": report["removed"],
        "rows_remaining": len(transformed),
        "master_columns": len(transformed.columns),
        "missing_master_cells": int(transformed.isna().sum().sum()),
        "target_values": sorted(
            transformed["is_canceled"].dropna().unique().tolist()
        ),
        "output_file": str(output_file)
    }

    return transformed, summary


if __name__ == "__main__":
    data, summary = run_etl(INPUT_FILE, OUTPUT_FILE)
    print(summary)

# %%
