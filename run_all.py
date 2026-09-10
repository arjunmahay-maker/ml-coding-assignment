"""Prepare data and run every assignment part in sequence."""

from prepare_datasets import main as prepare_data
from house_price_prediction import main as run_house_price
from customer_churn_prediction import main as run_churn
from customer_segmentation import main as run_segmentation
from forecasting_sales import main as run_forecast


if __name__ == "__main__":
    prepare_data()
    print("\n" + "=" * 72 + "\n")
    run_house_price()
    print("\n" + "=" * 72 + "\n")
    run_churn()
    print("\n" + "=" * 72 + "\n")
    run_segmentation()
    print("\n" + "=" * 72 + "\n")
    run_forecast()
