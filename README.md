# Machine Learning Coding Assignment

This project implements the three required machine-learning exercises and the
optional housing-demand forecasting extra credit.

## Project contents

- `house_price_prediction.py` — Part 1, linear regression with one-hot encoded location.
- `customer_churn_prediction.py` — Part 2, scaled numerical features, encoded categorical features, and logistic regression.
- `customer_segmentation.py` — Part 3, StandardScaler, elbow method, K-Means, cluster analysis, and marketing strategies.
- `forecasting_sales.py` — Extra credit, six-month housing-demand forecast using monthly housing starts.
- `prepare_datasets.py` — Converts the source files into the assignment CSV files.
- `run_all.py` — Runs data preparation and every assignment part.
- `data/` — Source and prepared CSV files.
- `outputs/` — Charts, cluster assignments, and forecast results created by the scripts.

## How to run

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete project:

```bash
python run_all.py
```

Individual parts can also be run separately:

```bash
python house_price_prediction.py
python customer_churn_prediction.py
python customer_segmentation.py
python forecasting_sales.py
```

## Data sources and preparation

1. **House prices:** King County House Sales dataset from the public GitHub
   repository `aiplanethub/Datasets`. The source `sqft_living` column is
   renamed to `square_footage`. Latitude, longitude, and lot-size rules create
   the assignment's `Downtown`, `Rural`, and `Suburb` categories.
2. **Customer churn:** IBM Telco Customer Churn dataset. Numerical features
   include tenure and charges; contract, internet service, payment method,
   technical support, and region are categorical features. The source does not
   include a region field, so the preparation script derives a reproducible
   instructional region from each customer ID.
3. **Customer segmentation:** Mall Customers dataset. Annual spending and
   purchase frequency are classroom estimates derived from the source's annual
   income and spending score fields. This allows the project to demonstrate the
   assignment's requested feature names while preserving the original data.

Every model file includes its data-source citation in a code comment.

## Interpretation of results

### House prices

The square-footage coefficient estimates the average change in predicted price
for one additional square foot while holding location constant. Location
coefficients represent differences from the Downtown baseline after one-hot
encoding.

### Customer churn

The model's probability is the estimated chance that a customer will churn. A
probability of at least `0.5` is labeled at risk. A business could prioritize
retention offers, customer-service outreach, or contract recommendations for
customers with higher predicted risk.

### Customer segmentation

The elbow plot supports selecting `K=3`, which provides a useful balance of
interpretability and detail. The cluster summary identifies high-value,
low-engagement, and growth-oriented groups, and the script recommends a
marketing strategy for each group.

### Extra credit forecast

The forecasting script uses the FRED Housing Starts series as a monthly demand
proxy, measured in thousands of units, and a simple linear time trend as a baseline. It does
not model seasonality, mortgage rates, inventory, or economic conditions. A
future improvement would add lagged demand, seasonal variables, and external
housing-market indicators.
