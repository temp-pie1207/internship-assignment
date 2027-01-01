"""Mini Project 2: House Price Prediction Model using Linear Regression."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_house_price_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Create preprocessing + LinearRegression pipeline for Housing.csv."""
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
    ])
    return make_pipeline(preprocessor, LinearRegression())


def plot_predicted_vs_actual(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    r2: float,
    output_path: Path,
) -> None:
    """Plot Predicted vs. Actual house prices and residual distribution."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Convert prices to millions for cleaner axis labels
    actual_m = y_actual / 1e6
    pred_m = y_pred / 1e6
    residuals_m = (y_actual - y_pred) / 1e6

    # Panel 1: Predicted vs Actual scatter with y = x reference line
    axes[0].scatter(actual_m, pred_m, alpha=0.65, color="#4c72b0", edgecolor="white", linewidth=0.5, s=55)
    min_val = min(actual_m.min(), pred_m.min())
    max_val = max(actual_m.max(), pred_m.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"Predicted vs. Actual House Prices (Test R² = {r2:.4f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Actual Price (Millions)")
    axes[0].set_ylabel("Predicted Price (Millions)")
    axes[0].legend(frameon=True)

    # Panel 2: Residual histogram + zero line
    sns.histplot(residuals_m, bins=24, kde=True, color="#dd8452", alpha=0.6, ax=axes[1])
    axes[1].axvline(0.0, color="#c44e52", linestyle="--", linewidth=1.8, label="Zero Error")
    axes[1].set_title("Prediction Residuals (Actual - Predicted)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual (Millions)")
    axes[1].set_ylabel("House Count")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    raw_csv = project_dir / "Housing.csv"
    predictions_csv = project_dir / "housing_predictions.csv"
    plot_path = project_dir / "predicted_vs_actual.png"

    df = pd.read_csv(raw_csv)
    print("=== 1. Dataset Overview ===")
    print(f"Loaded {raw_csv.name}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Missing values:", int(df.isnull().sum().sum()))

    X = df.drop(columns=["price"])
    y = df["price"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    print("\n=== 2. Training Linear Regression Model ===")
    model = build_house_price_pipeline(num_cols, cat_cols)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = root_mean_squared_error(y_test, y_test_pred)

    # Numeric-only baseline for comparison
    num_baseline = LinearRegression().fit(X_train[num_cols], y_train)
    baseline_r2 = r2_score(y_test, num_baseline.predict(X_test[num_cols]))

    print("\n=== 3. Model Evaluation (R^2 & Error Metrics) ===")
    print(f"Numeric-only Baseline Test R^2: {baseline_r2:.4f}")
    print(f"Full-feature Train R^2:         {train_r2:.4f}")
    print(f"Full-feature Test  R^2:         {test_r2:.4f}")
    print(f"Test MAE:                       {test_mae:,.2f}")
    print(f"Test RMSE:                      {test_rmse:,.2f}")

    # Save test predictions CSV
    pred_df = X_test.copy()
    pred_df["Actual_Price"] = y_test.to_numpy()
    pred_df["Predicted_Price"] = y_test_pred.round(2)
    pred_df["Error"] = (pred_df["Actual_Price"] - pred_df["Predicted_Price"]).round(2)
    pred_df.to_csv(predictions_csv, index=False)

    print("\n=== 4. Sample Predicted vs. Actual Prices (First 10 Test Houses) ===")
    print(
        pred_df[["area", "bedrooms", "bathrooms", "Actual_Price", "Predicted_Price", "Error"]]
        .head(10)
        .to_string(index=False)
    )
    print(f"\nSaved all {len(pred_df)} test predictions to: {predictions_csv.name}")

    print("\n=== 5. Plotting Predicted vs. Actual Values ===")
    plot_predicted_vs_actual(y_test.to_numpy(), y_test_pred, test_r2, plot_path)
    print(f"Saved plot to: {plot_path.name}")


if __name__ == "__main__":
    main()
