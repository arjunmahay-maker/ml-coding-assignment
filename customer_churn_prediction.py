"""Part 2: Predict customer churn with logistic regression."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Data source: IBM Telco Customer Churn dataset,
# https://github.com/IBM/telco-customer-churn-on-icp4d
DATA_PATH = Path(__file__).resolve().parent / "data" / "customer_churn.csv"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    numerical_features = [
        "senior_citizen",
        "tenure_months",
        "monthly_charges",
        "total_charges",
    ]
    categorical_features = [
        "contract",
        "internet_service",
        "payment_method",
        "tech_support",
        "region",
    ]
    target_column = "churn"
    required_columns = set(numerical_features + categorical_features + [target_column])
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    x = data[numerical_features + categorical_features]
    y = data[target_column].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numerical_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                categorical_features,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)
    predicted_classes = model.predict(x_test)
    predicted_probabilities = model.predict_proba(x_test)[:, 1]

    new_customer = pd.DataFrame(
        {
            "senior_citizen": [0],
            "tenure_months": [6],
            "monthly_charges": [89.00],
            "total_charges": [534.00],
            "contract": ["Month-to-month"],
            "internet_service": ["Fiber optic"],
            "payment_method": ["Electronic check"],
            "tech_support": ["No"],
            "region": ["West"],
        }
    )
    churn_probability = model.predict_proba(new_customer)[0, 1]
    at_risk = churn_probability >= 0.5

    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    coefficient_table = pd.DataFrame(
        {"feature": feature_names, "coefficient": coefficients}
    ).sort_values("coefficient", ascending=False)

    print("CUSTOMER CHURN PREDICTION")
    print(f"Records used: {len(data)}")
    print(f"Accuracy: {accuracy_score(y_test, predicted_classes):.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, predicted_probabilities):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predicted_classes, digits=3))
    print(f"New-customer churn probability: {churn_probability:.1%}")
    print(f"At-risk classification using 0.5 threshold: {'Yes' if at_risk else 'No'}")
    print("\nModel coefficients:")
    print(coefficient_table.to_string(index=False, formatters={"coefficient": "{:.3f}".format}))
    print(
        "\nInterpretation: a positive logistic-regression coefficient increases the "
        "log-odds of churn, while a negative coefficient is associated with lower "
        "churn risk. A probability of at least 0.5 is classified as at risk. "
        "Businesses can use these scores to prioritize retention calls, plan "
        "support outreach, or offer better plans to customers likely to leave."
    )


if __name__ == "__main__":
    main()
