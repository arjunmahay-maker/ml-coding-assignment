"""Prepare the CSV files used by the ML coding assignment.

This script converts the downloaded public source files into smaller,
assignment-specific CSV files with clear column names. It is safe to run more
than once and uses a fixed random seed for reproducible derived fields.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def prepare_house_data() -> None:
    # Data source: King County House Sales dataset,
    # https://github.com/aiplanethub/Datasets/tree/master/kc_house_data
    raw = pd.read_csv(DATA_DIR / "house_sales_raw.csv")

    prepared = raw.rename(
        columns={"sqft_living": "square_footage"}
    )
    # ZIP/coordinate groups provide the requested categorical feature. The
    # boundaries are a simple classroom approximation of central, suburban,
    # and lower-density areas in the King County source.
    downtown = (
        prepared["lat"].between(47.45, 47.70)
        & prepared["long"].between(-122.40, -122.25)
    )
    rural = (
        (prepared["sqft_lot"] >= 20000)
        | (prepared["lat"] < 47.30)
        | (prepared["long"] < -122.40)
    ) & ~downtown
    prepared["location"] = np.select(
        [downtown, rural], ["Downtown", "Rural"], default="Suburb"
    )
    prepared = prepared[["price", "square_footage", "location"]].copy()
    prepared = prepared.dropna().reset_index(drop=True)
    prepared["price"] = prepared["price"].round(2)
    prepared["square_footage"] = prepared["square_footage"].astype(int)
    prepared.to_csv(DATA_DIR / "house_prices.csv", index=False)


def prepare_churn_data() -> None:
    # Data source: IBM Telco Customer Churn dataset,
    # https://github.com/IBM/telco-customer-churn-on-icp4d
    raw = pd.read_csv(DATA_DIR / "telco_raw.csv")
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    raw = raw.dropna(subset=["TotalCharges"]).copy()

    # The source does not include region, so a reproducible instructional region
    # field is derived from the customer ID only to demonstrate categorical data.
    regions = np.array(["West", "Northeast", "South", "Midwest"])
    region_index = raw["customerID"].astype(str).map(
        lambda value: sum(ord(character) for character in value) % len(regions)
    )

    prepared = pd.DataFrame(
        {
            "customer_id": raw["customerID"],
            "senior_citizen": raw["SeniorCitizen"].astype(int),
            "tenure_months": raw["tenure"].astype(int),
            "monthly_charges": raw["MonthlyCharges"].astype(float),
            "total_charges": raw["TotalCharges"].astype(float),
            "contract": raw["Contract"],
            "internet_service": raw["InternetService"],
            "payment_method": raw["PaymentMethod"],
            "tech_support": raw["TechSupport"],
            "region": regions[region_index.to_numpy()],
            "churn": raw["Churn"].map({"Yes": 1, "No": 0}).astype(int),
        }
    )
    prepared.to_csv(DATA_DIR / "customer_churn.csv", index=False)


def prepare_segmentation_data() -> None:
    # Data source: Mall Customers dataset,
    # https://github.com/tanishq21/Mall-Customers/blob/main/Mall_Customers.csv
    raw = pd.read_csv(DATA_DIR / "mall_raw.csv")
    rng = np.random.default_rng(42)

    income = raw["Annual Income (k$)"].astype(float)
    score = raw["Spending Score (1-100)"].astype(float)
    # Annual spending and purchase frequency are classroom estimates derived
    # from the source income and spending-score fields.
    annual_spending = income * 1000 * (score / 100) * rng.uniform(0.85, 1.15, len(raw))
    purchase_frequency = np.clip(
        np.rint(2 + score / 8 + rng.normal(0, 1.2, len(raw))), 1, 20
    ).astype(int)
    regions = np.array(["West", "Northeast", "South", "Midwest"])
    numeric_id = raw["CustomerID"].astype(int)

    prepared = pd.DataFrame(
        {
            "customer_id": raw["CustomerID"],
            "annual_spending": annual_spending.round(2),
            "purchase_frequency": purchase_frequency,
            "age": raw["Age"].astype(int),
            "region": regions[(numeric_id.to_numpy() - 1) % len(regions)],
            "gender": raw["Genre"],
            "annual_income_k": income,
            "spending_score": score,
        }
    )
    prepared.to_csv(DATA_DIR / "customer_segments.csv", index=False)


def prepare_demand_data() -> None:
    # Data source: Federal Reserve Economic Data (FRED), Housing Starts:
    # https://fred.stlouisfed.org/series/HOUST
    raw = pd.read_csv(DATA_DIR / "housing_starts_fred.csv", parse_dates=["observation_date"])
    monthly = raw.rename(
        columns={"observation_date": "month", "HOUST": "demand"}
    )[["month", "demand"]].dropna()
    # HOUST is a monthly housing-starts series reported as thousands of units.
    monthly["month"] = monthly["month"].dt.to_period("M").dt.to_timestamp()
    monthly["demand"] = monthly["demand"].astype(float)
    monthly.to_csv(DATA_DIR / "housing_demand.csv", index=False)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    prepare_house_data()
    prepare_churn_data()
    prepare_segmentation_data()
    prepare_demand_data()
    print("Prepared assignment datasets:")
    for filename in [
        "house_prices.csv",
        "customer_churn.csv",
        "customer_segments.csv",
        "housing_demand.csv",
    ]:
        frame = pd.read_csv(DATA_DIR / filename)
        print(f"  {filename}: {len(frame):,} records")


if __name__ == "__main__":
    main()
