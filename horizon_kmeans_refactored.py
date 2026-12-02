#%%
"""
Horizon Hotels Group: K-means booking segmentation.

Receives the dataset from the Pipeline Manager.
Performs clustering, evaluation, profiling and business labelling.
Returns results to the Pipeline Manager.
Does not independently load or save datasets.
"""






import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------



RANDOM_STATE = 42
N_INIT = 10
CANDIDATE_K_VALUES = range(2, 13)
SELECTED_K = 10
SILHOUETTE_SAMPLE_SIZE = 10_000

REQUIRED_COLUMNS = (
    "lead_time",
    "market_segment",
    "deposit_type",
    "customer_type",
    "is_canceled",
    "adr",
)

CLUSTERING_FEATURES = (
    "lead_time",
    "market_segment",
    "deposit_type",
    "customer_type",
)

CATEGORICAL_FEATURES = ("market_segment", "deposit_type", "customer_type")
GENERATED_COLUMNS = ("cluster_id", "business_id")

BUSINESS_CLUSTER_MAPPING = {
    0: {
        "business_id": "group_booking_safe_zone",
        "business_name": "Group Booking Safe Zone",
        "risk_level": "SAFE",
        "business_priority": "Maintain performance and identify successful practices",
    },
    1: {
        "business_id": "online_booking_watchlist",
        "business_name": "Online Booking Watchlist",
        "risk_level": "MEDIUM",
        "business_priority": "Monitor the largest booking segment",
    },
    2: {
        "business_id": "long_lead_group_planners",
        "business_name": "Long-Lead Group Planners",
        "risk_level": "MEDIUM",
        "business_priority": "Monitor long booking horizons",
    },
    3: {
        "business_id": "non_refundable_red_alert",
        "business_name": "Non-Refundable Red Alert",
        "risk_level": "CRITICAL",
        "business_priority": "Investigate cancellation patterns and validate recorded outcomes",
    },
    4: {
        "business_id": "direct_booking_champions",
        "business_name": "Direct Booking Champions",
        "risk_level": "SAFE",
        "business_priority": "Maintain performance and identify success factors",
    },
    5: {
        "business_id": "early_bird_cancellation_hotspot",
        "business_name": "Early-Bird Cancellation Hotspot",
        "risk_level": "HIGH",
        "business_priority": "Prioritise cancellation monitoring",
    },
    6: {
        "business_id": "offline_booking_safe_zone",
        "business_name": "Offline Booking Safe Zone",
        "risk_level": "SAFE",
        "business_priority": "Maintain performance and identify successful practices",
    },
    7: {
        "business_id": "offline_group_opportunity",
        "business_name": "Offline Group Opportunity",
        "risk_level": "MEDIUM",
        "business_priority": "Explore opportunities to improve performance",
    },
    8: {
        "business_id": "corporate_booking_champions",
        "business_name": "Corporate Booking Champions",
        "risk_level": "SAFE",
        "business_priority": "Maintain performance and examine segment characteristics",
    },
    9: {
        "business_id": "non_refundable_revenue_red_alert",
        "business_name": "Non-Refundable Revenue Red Alert",
        "risk_level": "CRITICAL",
        "business_priority": "Investigate cancellation patterns and validate recorded outcomes",
    },
}


# ---------------------------------------------------------------------------
# 2. Input validation and feature preparation
# ---------------------------------------------------------------------------

def load_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the dataset supplied by the Pipeline Manager."""

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]

    if missing:
        raise ValueError(f"Required columns missing from dataset: {missing}")

    if data.empty:
        raise ValueError("The master dataset contains no rows.")

    data = data.drop(columns=list(GENERATED_COLUMNS), errors="ignore")

    missing_feature_values = data[list(CLUSTERING_FEATURES)].isna().sum()

    if missing_feature_values.any():
        problem_columns = missing_feature_values[missing_feature_values > 0].to_dict()
        raise ValueError(
            "Missing values found in clustering features. Resolve these before "
            f"fitting K-means: {problem_columns}"
        )

    if data["is_canceled"].isna().any():
        raise ValueError(
            "is_canceled contains missing values; cancellation KPIs cannot "
            "be calculated safely."
        )

    return data.copy()


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Encode categories and standardise lead time for K-means."""
    absent = [column for column in CLUSTERING_FEATURES if column not in data.columns]
    if absent:
        raise ValueError(f"Clustering columns missing: {absent}")
    if data[list(CLUSTERING_FEATURES)].isna().any().any():
        raise ValueError("Clustering features contain missing values.")

    categorical = pd.get_dummies(data[list(CATEGORICAL_FEATURES)], dtype=int)
    scaler = StandardScaler()
    lead_time_scaled = pd.DataFrame(
        scaler.fit_transform(data[["lead_time"]]),
        columns=["lead_time"],
        index=data.index,
    )
    features = pd.concat([lead_time_scaled, categorical], axis=1)

    if features.empty or features.isna().any().any():
        raise ValueError("Prepared feature matrix is empty or contains missing values.")
    return features, scaler


# ---------------------------------------------------------------------------
# 3. Model evaluation and fitting
# ---------------------------------------------------------------------------

def evaluate_cluster_counts(features: pd.DataFrame) -> pd.DataFrame:
    """Evaluate K=2..12 using inertia and a reproducible silhouette sample."""
    if len(features) <= 2:
        raise ValueError("At least three bookings are required to evaluate K-means.")

    evaluation_rows = []
    for k in CANDIDATE_K_VALUES:
        if k >= len(features):
            continue
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        labels = model.fit_predict(features)
        score = silhouette_score(
            features,
            labels,
            sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(features)),
            random_state=RANDOM_STATE,
        )
        evaluation_rows.append({
            "K": k,
            "Inertia": round(model.inertia_, 2),
            "Silhouette Score": round(score, 4),
        })

    if not evaluation_rows:
        raise ValueError("No candidate K values could be evaluated for this dataset.")
    return pd.DataFrame(evaluation_rows)


def fit_final_model(features: pd.DataFrame, n_clusters: int = SELECTED_K) -> tuple[KMeans, pd.Series]:
    """Fit the final K-means model and return its model and booking labels."""
    if not 2 <= n_clusters < len(features):
        raise ValueError(f"n_clusters must be between 2 and {len(features) - 1}.")

    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = pd.Series(model.fit_predict(features), index=features.index, name="cluster_id")
    if labels.nunique() != n_clusters:
        raise RuntimeError(
            f"Expected {n_clusters} clusters but model produced {labels.nunique()}."
        )
    return model, labels


# ---------------------------------------------------------------------------
# 4. Cluster profiling and business interpretation
# ---------------------------------------------------------------------------

def build_cluster_profiles(data: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, float]:
    """Calculate booking, cancellation, lead-time, ADR and dominant-category KPIs."""
    if len(data) != len(labels) or not data.index.equals(labels.index):
        raise ValueError("Cluster labels must align one-to-one with dataset rows and index.")

    profile_data = data[list(REQUIRED_COLUMNS)].copy()
    profile_data["cluster_id"] = labels.astype(int)
    overall_cancellation_rate = float(profile_data["is_canceled"].mean() * 100)

    kpis = (
        profile_data.groupby("cluster_id", sort=True)
        .agg(
            Bookings=("cluster_id", "size"),
            Cancellations=("is_canceled", "sum"),
            Mean_Lead_Time=("lead_time", "mean"),
            Cancellation_Rate=("is_canceled", lambda values: values.mean() * 100),
            Average_ADR=("adr", "mean"),
        )
        .reset_index()
    )
    kpis["Booking_Share"] = kpis["Bookings"] / len(profile_data) * 100
    kpis["Difference_vs_Overall_pp"] = kpis["Cancellation_Rate"] - overall_cancellation_rate

    characteristic_rows = []
    for cluster_id, group in profile_data.groupby("cluster_id", sort=True):
        row = {"cluster_id": int(cluster_id)}
        for column, label_name, consistency_name in (
            ("market_segment", "Dominant Market Segment", "Market Consistency (%)"),
            ("deposit_type", "Dominant Deposit Type", "Deposit Consistency (%)"),
            ("customer_type", "Dominant Customer Type", "Customer Consistency (%)"),
        ):
            frequencies = group[column].value_counts(normalize=True, dropna=False)
            row[label_name] = frequencies.index[0]
            row[consistency_name] = frequencies.iloc[0] * 100
        characteristic_rows.append(row)

    characteristics = pd.DataFrame(characteristic_rows)
    profiles = kpis.merge(characteristics, on="cluster_id", how="left", validate="one_to_one")

    # Integrity checks ensure that aggregation has not lost or duplicated bookings.
    assert int(profiles["Bookings"].sum()) == len(data)
    assert int(profiles["Cancellations"].sum()) == int(profile_data["is_canceled"].sum())
    assert abs(profiles["Booking_Share"].sum() - 100) < 0.01
    assert profiles["cluster_id"].is_unique
    assert profiles["Dominant Market Segment"].notna().all()

    numeric_columns = profiles.select_dtypes(include="number").columns.difference(
        ["cluster_id", "Bookings", "Cancellations"]
    )
    profiles[numeric_columns] = profiles[numeric_columns].round(2)
    return profiles, overall_cancellation_rate


def attach_business_labels(profiles: pd.DataFrame) -> pd.DataFrame:
    """Attach approved business IDs, names, risk levels and priorities."""
    actual_ids = set(profiles["cluster_id"].astype(int))
    mapped_ids = set(BUSINESS_CLUSTER_MAPPING)
    if actual_ids != mapped_ids:
        raise ValueError(
            f"Cluster mapping mismatch. Actual: {sorted(actual_ids)}; "
            f"mapped: {sorted(mapped_ids)}"
        )

    mapping_table = pd.DataFrame([
        {"cluster_id": cluster_id, **details}
        for cluster_id, details in BUSINESS_CLUSTER_MAPPING.items()
    ])
    result = profiles.merge(
        mapping_table,
        on="cluster_id",
        how="left",
        validate="one_to_one",
    )
    if result[["business_id", "business_name", "risk_level", "business_priority"]].isna().any().any():
        raise ValueError("One or more clusters do not have complete business labels.")
    return result


def build_business_kpi_table(profiles: pd.DataFrame) -> pd.DataFrame:
    """Create a presentation-ready table of cluster KPIs and priorities."""
    table = profiles[[
        "cluster_id", "business_name", "Bookings", "Booking_Share",
        "Mean_Lead_Time", "Cancellation_Rate", "Difference_vs_Overall_pp",
        "Average_ADR", "risk_level", "business_priority",
    ]].copy()
    table = table.rename(columns={
        "cluster_id": "Cluster",
        "business_name": "Business Name",
        "Booking_Share": "Booking Share (%)",
        "Mean_Lead_Time": "Mean Lead Time (days)",
        "Cancellation_Rate": "Cancellation Rate (%)",
        "Difference_vs_Overall_pp": "Difference vs Overall (pp)",
        "Average_ADR": "Average ADR",
        "risk_level": "Risk Level",
        "business_priority": "Business Priority",
    })
    return table.sort_values("Cluster").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5.Adding cluster and business identifiers
# ---------------------------------------------------------------------------

def add_business_identifiers(data: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Return a copy of the input data with cluster_id and business_id added."""
    if len(data) != len(labels) or not data.index.equals(labels.index):
        raise ValueError("Cluster labels do not align with the input dataset.")

    result = data.copy()
    result["cluster_id"] = labels.astype(int)
    id_lookup = {
        cluster_id: details["business_id"]
        for cluster_id, details in BUSINESS_CLUSTER_MAPPING.items()
    }
    result["business_id"] = result["cluster_id"].map(id_lookup)

    if result["cluster_id"].isna().any() or result["business_id"].isna().any():
        raise ValueError("Generated cluster/business identifiers contain missing values.")
    if len(result) != len(data):
        raise RuntimeError("Row count changed while adding business identifiers.")
    return result






# ---------------------------------------------------------------------------
# 6. Worker entry point
# ---------------------------------------------------------------------------

def run_kmeans(data: pd.DataFrame) -> dict:
    """Run the approved K-means workflow on data supplied by the Manager."""

    data = load_dataset(data)

    features, scaler = prepare_features(data)

    evaluation = evaluate_cluster_counts(features)

    selected_score = evaluation.loc[
        evaluation["K"] == SELECTED_K, "Silhouette Score"
    ]

    if selected_score.empty:
        raise RuntimeError(f"K={SELECTED_K} was not evaluated successfully.")

    model, labels = fit_final_model(features, SELECTED_K)

    profiles, overall_rate = build_cluster_profiles(data, labels)

    labelled_profiles = attach_business_labels(profiles)

    final_kpi_table = build_business_kpi_table(labelled_profiles)

    final_data = add_business_identifiers(data, labels)

    return {
        "data": final_data,
        "features": features,
        "scaler": scaler,
        "model": model,
        "labels": labels,
        "evaluation": evaluation,
        "profiles": profiles,
        "labelled_profiles": labelled_profiles,
        "business_kpi_table": final_kpi_table,
        "overall_cancellation_rate": overall_rate,
    }

# %%
