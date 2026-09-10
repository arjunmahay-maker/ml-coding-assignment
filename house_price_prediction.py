"""Part 1: Predict house prices with linear regression."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Data source: King County House Sales dataset,
# https://github.com/aiplanethub/Datasets/tree/master/kc_house_data
DATA_PATH = Path(__file__).resolve().parent / "data" / "house_prices.csv"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    required_columns = {"price", "square_footage", "location"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    features = data[["square_footage", "location"]]
    target = data["price"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "location",
                OneHotEncoder(
                    categories=[["Downtown", "Rural", "Suburb"]],
                    drop="first",
                    handle_unknown="ignore",
                ),
                ["location"],
            )
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    new_house = pd.DataFrame({"square_footage": [2000], "location": ["Downtown"]})
    predicted_price = model.predict(new_house)[0]

    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    coefficients = model.named_steps["regressor"].coef_
    coefficient_table = pd.DataFrame(
        {"feature": feature_names, "coefficient": coefficients}
    ).sort_values("coefficient", ascending=False)

    print("HOUSE PRICE PREDICTION")
    print(f"Records used: {len(data)}")
    print(f"Mean absolute error: ${mean_absolute_error(y_test, predictions):,.2f}")
    print(f"Root mean squared error: ${mean_squared_error(y_test, predictions) ** 0.5:,.2f}")
    print(f"R-squared: {r2_score(y_test, predictions):.3f}")
    print(f"Predicted price for a 2,000 sq ft Downtown house: ${predicted_price:,.2f}")
    print("\nModel coefficients:")
    print(coefficient_table.to_string(index=False, formatters={"coefficient": "${:,.2f}".format}))
    print(f"\nIntercept: ${model.named_steps['regressor'].intercept_:,.2f}")
    print(
        "\nInterpretation: the square-footage coefficient estimates the average "
        "price change for one additional square foot, holding location constant. "
        "The location coefficients compare Rural and Suburb homes with the "
        "Downtown baseline created by one-hot encoding."
    )


if __name__ == "__main__":
    main()
