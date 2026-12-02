"""
# Horizon Hotels Group — Exploratory Data Analysis
# Receives the cleaned dataset from the Pipeline Manager.
# Performs exploratory analysis and displays summary tables.
# Does not modify the source dataset or export files independently.
"""

import pandas as pd

def print_table(title, table):
    print(f"\n{title}")
    print(table.to_string(index=False))


def load_dataset(data):
    
    dataset_overview = pd.DataFrame([{
         "Rows": data.shape[0],
         "Columns": data.shape[1],
         "Duplicate rows": data.duplicated().sum()
    }])

    print_table("TABLE 1. DATASET OVERVIEW", dataset_overview)

    hotel_counts = (
        data["hotel_type"].value_counts()
        .rename_axis("Hotel Type").reset_index(name="Bookings")
    )
    hotel_counts["Share (%)"] = (
        hotel_counts["Bookings"] / len(data) * 100
    ).round(2)
    print_table("TABLE 2. BOOKINGS BY HOTEL TYPE", hotel_counts)

    columns_overview = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isna().sum().values,
    })
    print_table("AVAILABLE DATASET COLUMNS AND MISSING VALUES", columns_overview)

    return data


def arrival_date_range(data):
    month_numbers = {
        month: number for number, month in enumerate([
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ], start=1)
    }
    arrival_dates = pd.to_datetime(
        data["arrival_date_year"].astype(str) + "-"
        + data["arrival_date_month"].map(month_numbers).astype(str) + "-"
        + data["arrival_date_day_of_month"].astype(str),
        errors="raise"
    )
    summary = pd.DataFrame({
        "Measure": ["Earliest arrival date", "Latest arrival date"],
        "Date": [arrival_dates.min().strftime("%d %B %Y"),
                 arrival_dates.max().strftime("%d %B %Y")]
    })
    print_table("TABLE 3. ARRIVAL DATE RANGE", summary)


def overall_descriptive_statistics(data):
    summary = pd.DataFrame({
        "Metric": ["Average ADR", "Median ADR", "Average lead time (days)",
                   "Average length of stay (nights)"],
        "Value": [
            data["adr"].mean(), data["adr"].median(), data["lead_time"].mean(),
            (data["stays_in_weekend_nights"] + data["stays_in_week_nights"]).mean()
        ]
    })
    summary["Value"] = summary["Value"].round(2)
    print_table("TABLE 4. OVERALL DESCRIPTIVE STATISTICS", summary)


def bookings_and_cancellations_by_hotel_type(data):
    summary = data.groupby("hotel_type").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancellations=("is_canceled", "sum")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancellations"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "hotel_type": "Hotel Type", "Total_Bookings": "Total Bookings",
        "Cancellations": "Cancelled Bookings",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    })
    print_table("TABLE 5. BOOKINGS AND CANCELLATIONS BY HOTEL TYPE", summary)


def booking_statistics_by_market_segment(data):
    summary = data.groupby("market_segment").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean"),
        Median_ADR=("adr", "median"),
        Average_Lead_Time=("lead_time", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "market_segment": "Market Segment", "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings", "Average_ADR": "Average ADR",
        "Median_ADR": "Median ADR", "Average_Lead_Time": "Average Lead Time (days)",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    })
    numeric_columns = ["Average ADR", "Median ADR", "Average Lead Time (days)"]
    summary[numeric_columns] = summary[numeric_columns].round(2)
    summary = summary[[
        "Market Segment", "Total Bookings", "Cancelled Bookings",
        "Cancellation Rate (%)", "Average ADR", "Median ADR",
        "Average Lead Time (days)"
    ]].sort_values("Total Bookings", ascending=False)
    print_table("TABLE 6. BOOKING AND ADR STATISTICS BY MARKET SEGMENT", summary)


def booking_statistics_by_customer_type(data):
    summary = data.groupby("customer_type").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean"),
        Average_Lead_Time=("lead_time", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "customer_type": "Customer Type", "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Cancellation_Rate (%)": "Cancellation Rate (%)",
        "Average_ADR": "Average ADR", "Average_Lead_Time": "Average Lead Time (days)"
    })
    summary[["Average ADR", "Average Lead Time (days)"]] = (
        summary[["Average ADR", "Average Lead Time (days)"]].round(2)
    )
    summary = summary.sort_values("Total Bookings", ascending=False)
    print_table("TABLE 7. BOOKING STATISTICS BY CUSTOMER TYPE", summary)


def booking_statistics_by_deposit_type(data):
    summary = data.groupby("deposit_type").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean"),
        Average_Lead_Time=("lead_time", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "deposit_type": "Deposit Type", "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Cancellation_Rate (%)": "Cancellation Rate (%)",
        "Average_ADR": "Average ADR", "Average_Lead_Time": "Average Lead Time (days)"
    })
    summary[["Average ADR", "Average Lead Time (days)"]] = (
        summary[["Average ADR", "Average Lead Time (days)"]].round(2)
    )
    summary = summary.sort_values("Total Bookings", ascending=False)
    print_table("TABLE 8. BOOKING STATISTICS BY DEPOSIT TYPE", summary)


def booking_statistics_by_distribution_channel(data):
    summary = data.groupby("distribution_channel").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean"),
        Average_Lead_Time=("lead_time", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "distribution_channel": "Distribution Channel",
        "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Cancellation_Rate (%)": "Cancellation Rate (%)",
        "Average_ADR": "Average ADR", "Average_Lead_Time": "Average Lead Time (days)"
    })
    summary[["Average ADR", "Average Lead Time (days)"]] = (
        summary[["Average ADR", "Average Lead Time (days)"]].round(2)
    )
    summary = summary.sort_values("Total Bookings", ascending=False)
    print_table("TABLE 9. BOOKING STATISTICS BY DISTRIBUTION CHANNEL", summary)


def booking_statistics_by_lead_time(data):
    bins = [-1, 7, 30, 90, 180, float("inf")]
    labels = ["0–7 days", "8–30 days", "31–90 days", "91–180 days", "Over 180 days"]
    lead_time_groups = pd.cut(
        data["lead_time"], bins=bins, labels=labels
    ).rename("Lead-Time Group")
    summary = data.groupby(lead_time_groups, observed=False).agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Average_ADR": "Average ADR",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    })
    summary["Average ADR"] = summary["Average ADR"].round(2)
    print_table("TABLE 10. BOOKING STATISTICS BY LEAD-TIME GROUP", summary)


def booking_statistics_by_special_requests(data):
    summary = data.groupby("total_of_special_requests").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    summary = summary.rename(columns={
        "total_of_special_requests": "Number of Special Requests",
        "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Average_ADR": "Average ADR",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    })
    summary["Average ADR"] = summary["Average ADR"].round(2)
    print_table("TABLE 11. BOOKING STATISTICS BY SPECIAL REQUESTS", summary)


def booking_statistics_by_individual_hotel(data):
    hotel_summary = data.groupby(["hotel_type", "hotel"]).agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum"),
        Average_ADR=("adr", "mean"),
        Median_ADR=("adr", "median")
    ).reset_index()
    hotel_summary["Cancellation_Rate (%)"] = (
        hotel_summary["Cancelled_Bookings"] / hotel_summary["Total_Bookings"] * 100
    ).round(2)
    hotel_summary = hotel_summary.rename(columns={
        "hotel_type": "Hotel Category", "hotel": "Hotel Name",
        "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Average_ADR": "Average ADR", "Median_ADR": "Median ADR",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    })
    hotel_summary[["Average ADR", "Median ADR"]] = (
        hotel_summary[["Average ADR", "Median ADR"]].round(2)
    )
    hotel_summary = hotel_summary.sort_values("Total Bookings", ascending=False)

    city_summary = hotel_summary[
        hotel_summary["Hotel Category"] == "City Hotel"
    ].drop(columns="Hotel Category")
    resort_summary = hotel_summary[
        hotel_summary["Hotel Category"] == "Resort Hotel"
    ].drop(columns="Hotel Category")

    print_table("TABLE 12A. BOOKING STATISTICS FOR CITY HOTELS", city_summary)
    print_table("TABLE 12B. BOOKING STATISTICS FOR RESORT HOTELS", resort_summary)


def booking_and_cancellation_by_arrival_month(data):
    summary = data.groupby("arrival_date_month").agg(
        Total_Bookings=("is_canceled", "size"),
        Cancelled_Bookings=("is_canceled", "sum")
    ).reset_index()
    summary["Cancellation_Rate (%)"] = (
        summary["Cancelled_Bookings"] / summary["Total_Bookings"] * 100
    ).round(2)
    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    month_numbers = {month: number for number, month in enumerate(month_order, start=1)}
    summary["Month_Number"] = summary["arrival_date_month"].map(month_numbers)
    summary = summary.sort_values("Month_Number").rename(columns={
        "arrival_date_month": "Arrival Month",
        "Total_Bookings": "Total Bookings",
        "Cancelled_Bookings": "Cancelled Bookings",
        "Cancellation_Rate (%)": "Cancellation Rate (%)"
    }).drop(columns="Month_Number")
    print_table("TABLE 13. BOOKING AND CANCELLATION STATISTICS BY ARRIVAL MONTH", summary)


def run_eda(data):
    data = load_dataset(data)
    arrival_date_range(data)
    overall_descriptive_statistics(data)
    bookings_and_cancellations_by_hotel_type(data)
    booking_statistics_by_market_segment(data)
    booking_statistics_by_customer_type(data)
    booking_statistics_by_deposit_type(data)
    booking_statistics_by_distribution_channel(data)
    booking_statistics_by_lead_time(data)
    booking_statistics_by_special_requests(data)
    booking_statistics_by_individual_hotel(data)
    booking_and_cancellation_by_arrival_month(data)

    print("\nEDA completed. The source dataset was not modified.")



