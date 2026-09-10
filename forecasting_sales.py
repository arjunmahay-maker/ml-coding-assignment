"""Extra credit: Forecast monthly housing demand for six future months."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression


# Data source: Federal Reserve Economic Data (FRED), Housing Starts,
# https://fred.stlouisfed.org/series/HOUST
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "housing_demand.csv"
OUTPUT_DIR = ROOT / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH, parse_dates=["month"])
    data = data.dropna(subset=["month", "demand"]).sort_values("month").reset_index(drop=True)
    if len(data) < 12:
        raise ValueError("At least 12 months of data are required for forecasting.")

    data["month_index"] = range(len(data))
    model = LinearRegression()
    model.fit(data[["month_index"]], data["demand"])

    future = pd.DataFrame({"month_index": range(len(data), len(data) + 6)})
    future["month"] = pd.date_range(
        data["month"].max() + pd.offsets.MonthBegin(1), periods=6, freq="MS"
    )
    future["predicted_demand"] = model.predict(future[["month_index"]]).clip(min=0).round(2)
    future[["month", "predicted_demand"]].to_csv(
        OUTPUT_DIR / "six_month_housing_demand_forecast.csv", index=False
    )

    fitted = model.predict(data[["month_index"]]).clip(min=0)
    plt.figure(figsize=(10, 5))
    plt.plot(data["month"], data["demand"], label="Historical demand", linewidth=1.8)
    plt.plot(future["month"], future["predicted_demand"], "o--", label="Six-month forecast")
    plt.plot(data["month"], fitted, alpha=0.75, label="Linear trend")
    plt.title("Monthly Housing Demand Forecast")
    plt.xlabel("Month")
    plt.ylabel("Housing starts (thousands of units)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "housing_demand_forecast.png", dpi=160)
    plt.close()

    print("HOUSING DEMAND FORECAST")
    print(f"Historical months used: {len(data)}")
    print(f"Trend coefficient: {model.coef_[0]:.4f} sales per month")
    print("\nNext six months:")
    print(future[["month", "predicted_demand"]].to_string(index=False))
    print("\nSaved: outputs/six_month_housing_demand_forecast.csv")
    print("Saved: outputs/housing_demand_forecast.png")
    print(
        "\nAssumptions and limitations: this is a simple time-trend baseline. It "
        "does not include mortgage rates, seasonality, inventory, or local economic "
        "conditions. A stronger model would use more history, seasonal features, "
        "lagged demand, and external housing-market variables."
    )


if __name__ == "__main__":
    main()
