"""Week 2 Assignment 1: Build a Linear Regression model on the housing dataset to predict price."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


HOUSING_CSV = (
    Path(__file__).resolve().parents[1]
    / "mini project 2"
    / "Housing.csv"
)


def main() -> None:
    df = pd.read_csv(HOUSING_CSV)
    print("=== 1. Housing Dataset Overview ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Missing values:", int(df.isnull().sum().sum()))

    X = df.drop(columns=["price"])
    y = df["price"]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
    ])
    model = make_pipeline(preprocessor, LinearRegression())
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    train_r2 = model.score(X_train, y_train)
    test_r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print("\n=== 2. Linear Regression Performance ===")
    print(f"Train R^2: {train_r2:.4f}")
    print(f"Test  R^2: {test_r2:.4f}")
    print(f"Test  MAE: {mae:,.2f}")
    print(f"Test RMSE: {rmse:,.2f}")

    # Feature coefficients
    feature_names = model.named_steps["columntransformer"].get_feature_names_out()
    coefs = model.named_steps["linearregression"].coef_
    coef_df = pd.DataFrame({
        "Feature": [f.split("__", 1)[1] for f in feature_names],
        "Coefficient": coefs,
    }).sort_values("Coefficient", key=abs, ascending=False)
    print("\n=== 3. Learned Feature Coefficients ===")
    print(coef_df.round(2).to_string(index=False))

    # Sample predictions on test set
    sample_df = pd.DataFrame({
        "Actual_Price": y_test.iloc[:8].to_numpy(),
        "Predicted_Price": y_pred[:8].round(2),
    })
    sample_df["Error"] = (sample_df["Predicted_Price"] - sample_df["Actual_Price"]).round(2)
    print("\n=== 4. Sample Test Predictions ===")
    print(sample_df.to_string(index=False))


if __name__ == "__main__":
    main()
