#%%
"""
Horizon Hotels Group
City Hotel - Pune: Business Profile Overbooking Example

Purpose:
Reproduce the business-profile overbooking analysis using
existing Random Forest holdout predictions.

Input:
power_bi_outputs/booking_predictions.csv

Output:
power_bi_outputs/business_id_overbooking_summary.csv

The script does not retrain the Random Forest, modify the
master dataset, or overwrite existing analytical outputs.
"""



import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================



HOTEL_NAME = "City Hotel - Pune"

THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]


# Preserve the exact column names and order used by Power BI.

OUTPUT_COLUMNS = [
    "hotel",
    "arrival_date",
    "arrival_week_start",
    "business_id",
    "cancellation_threshold",
    "reservations",
    "historical_cancellations",
    "historical_cancellation_rate",
    "average_ADR",
    "booked_room_value",
    "expected_cancellations",
    "expected_stays",
    "predicted_cancellations",
    "TP_correct_cancellations",
    "TN_correct_stays",
    "FP_unexpected_arrivals",
    "FN_missed_cancellations",
    "precision",
    "recall",
    "cancellation_surplus_FN_minus_FP",
    "FP_booked_room_value_exposure",
    "FN_booked_room_value_exposure"
]



# ============================================================
# 3. FILTER PUNE HOLDOUT BOOKINGS
# ============================================================

def prepare_pune_data(predictions):

    data = predictions.copy()

    data = data.loc[
        data["split"].astype("string").str.casefold().eq("test")
        &
        data["hotel"].astype("string").str.strip().eq(
            HOTEL_NAME
        )
    ].copy()

    if data.empty:
        raise ValueError(
            f"No test reservations found for {HOTEL_NAME}."
        )

    data["arrival_date"] = pd.to_datetime(
        data["arrival_date"],
        errors="coerce"
    ).dt.normalize()

    if data["arrival_date"].isna().any():
        raise ValueError("Invalid arrival dates found.")

    numeric_columns = [
        "actual_canceled",
        "cancellation_probability",
        "adr",
        "stays_in_week_nights",
        "stays_in_weekend_nights"
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        if (
            data[column].isna().any()
            or not np.isfinite(data[column]).all()
        ):
            raise ValueError(
                f"Invalid numeric values in {column}."
            )

    if not data["actual_canceled"].isin([0, 1]).all():
        raise ValueError(
            "actual_canceled must contain only 0 and 1."
        )

    if not data["cancellation_probability"].between(0, 1).all():
        raise ValueError(
            "Cancellation probabilities must be between 0 and 1."
        )

    if data["business_id"].isna().any():
        raise ValueError("Missing business IDs found.")

    if (data["adr"] < 0).any():
        raise ValueError("ADR cannot be negative.")

    if (
        data[
            ["stays_in_week_nights",
             "stays_in_weekend_nights"]
        ] < 0
    ).any().any():

        raise ValueError("Stay-night values cannot be negative.")

    

    return data


# ============================================================
# 4. CALCULATE BOOKED ROOM VALUE
# ============================================================

def calculate_room_value(data):

    result = data.copy()

    result["stay_nights"] = (
        result["stays_in_week_nights"]
        +
        result["stays_in_weekend_nights"]
    )

    result["booked_room_value"] = (
        result["adr"] * result["stay_nights"]
    )

    return result


# ============================================================
# 5. BUILD BUSINESS PROFILE OVERBOOKING SUMMARY
# ============================================================

def build_overbooking_summary(data):

    rows = []

    # Group by individual arrival date and business profile.

    grouped = data.groupby(
        ["arrival_date", "business_id"],
        sort=True
    )

    for (arrival_date, business_id), group in grouped:

        actual = group["actual_canceled"].astype(int).to_numpy()

        probabilities = (
            group["cancellation_probability"].to_numpy()
        )

        room_values = group["booked_room_value"].to_numpy()

        adr_values = group["adr"].to_numpy()

        reservations = len(group)

        # Expected outcomes are probability-weighted values.
        expected_cancellations = float(probabilities.sum())

        expected_stays = float(
            (1 - probabilities).sum()
        )

        historical_cancellations = int(actual.sum())

        historical_rate = float(actual.mean())

        average_adr = float(adr_values.mean())

        booked_room_value = float(room_values.sum())

        # Calculate each cancellation threshold separately.

        for threshold in THRESHOLDS:

            predicted = probabilities >= threshold

            # Confusion matrix outcomes.

            tp_mask = predicted & (actual == 1)

            tn_mask = (~predicted) & (actual == 0)

            fp_mask = predicted & (actual == 0)

            fn_mask = (~predicted) & (actual == 1)

            tp = int(tp_mask.sum())

            tn = int(tn_mask.sum())

            fp = int(fp_mask.sum())

            fn = int(fn_mask.sum())

            predicted_cancellations = int(predicted.sum())

            # Prediction performance.

            precision = (
                tp / (tp + fp)
                if (tp + fp) > 0 else 0.0
            )

            recall = (
                tp / (tp + fn)
                if (tp + fn) > 0 else 0.0
            )

            # Financial exposure estimates.

            fp_exposure = float(
                room_values[fp_mask].sum()
            )

            fn_exposure = float(
                room_values[fn_mask].sum()
            )

            # Monday of the relevant arrival week.

            arrival_week_start = (
                arrival_date
                - pd.Timedelta(days=arrival_date.weekday())
            )

            rows.append({

                "hotel": HOTEL_NAME,

                "arrival_date": arrival_date,

                "arrival_week_start": arrival_week_start,

                "business_id": business_id,

                "cancellation_threshold": threshold,

                "reservations": int(reservations),

                "historical_cancellations": (
                    historical_cancellations
                ),

                "historical_cancellation_rate": (
                    historical_rate
                ),

                "average_ADR": average_adr,

                "booked_room_value": booked_room_value,

                "expected_cancellations": (
                    expected_cancellations
                ),

                "expected_stays": expected_stays,

                "predicted_cancellations": (
                    predicted_cancellations
                ),

                "TP_correct_cancellations": tp,

                "TN_correct_stays": tn,

                "FP_unexpected_arrivals": fp,

                "FN_missed_cancellations": fn,

                "precision": precision,

                "recall": recall,

                "cancellation_surplus_FN_minus_FP": (
                    fn - fp
                ),

                "FP_booked_room_value_exposure": (
                    fp_exposure
                ),

                "FN_booked_room_value_exposure": (
                    fn_exposure
                )
            })

    summary = pd.DataFrame(rows)

    summary = summary[OUTPUT_COLUMNS]

    # --------------------------------------------------------
    # Integrity checks
    # --------------------------------------------------------

    if not (
        summary["TP_correct_cancellations"]
        + summary["TN_correct_stays"]
        + summary["FP_unexpected_arrivals"]
        + summary["FN_missed_cancellations"]
        == summary["reservations"]
    ).all():

        raise AssertionError(
            "Confusion matrix counts do not reconcile."
        )

    if not (
        summary["predicted_cancellations"]
        ==
        summary["TP_correct_cancellations"]
        + summary["FP_unexpected_arrivals"]
    ).all():

        raise AssertionError(
            "Predicted cancellation counts do not reconcile."
        )

    if not (
        summary["cancellation_surplus_FN_minus_FP"]
        ==
        summary["FN_missed_cancellations"]
        - summary["FP_unexpected_arrivals"]
    ).all():

        raise AssertionError(
            "Cancellation surplus calculation is incorrect."
        )

    return summary


# ============================================================
# 6. OVERBOOKING WORKER ENTRY POINT
# ============================================================

def run_overbooking(predictions: pd.DataFrame) -> pd.DataFrame:

    pune_data = prepare_pune_data(predictions)

    pune_data = calculate_room_value(pune_data)

    summary = build_overbooking_summary(pune_data)

    return summary




# %%
