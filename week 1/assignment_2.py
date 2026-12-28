"""Assignment 2: Handle missing data using mean/median imputation."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


CURRENCY_COLS = [
    "Units Sold",
    "Manufacturing Price",
    "Sale Price",
    "Gross Sales",
    "Discounts",
    "Sales",
    "COGS",
    "Profit",
]
IMPUTE_TARGET_COLS = ["Discounts", "Profit"]


def load_and_parse_financials(csv_path: Path) -> pd.DataFrame:
    """Load Financials.csv, strip whitespace, and parse currency columns ('$-' -> NaN)."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    for col in CURRENCY_COLS:
        series = df[col].str.replace(r"^\$\((.*)\)$", r"-\1", regex=True)
        series = series.str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
        df[col] = pd.to_numeric(series, errors="coerce")

    return df


def inspect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of columns that contain missing values."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    return pd.DataFrame({
        "Data Type": df.dtypes[missing.index],
        "Missing Count": missing,
        "Missing (%)": (missing / len(df) * 100).round(2),
    })


def impute_numeric_columns(df: pd.DataFrame, columns: list[str], strategy: str) -> pd.DataFrame:
    """Impute numeric columns using Pandas .fillna() and verify against SimpleImputer."""
    result = df.copy()
    if strategy == "mean":
        fill_values = result[columns].mean()
    elif strategy == "median":
        fill_values = result[columns].median()
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    result[columns] = result[columns].fillna(fill_values)

    imputer = SimpleImputer(strategy=strategy)
    sklearn_imputed = imputer.fit_transform(df[columns])
    assert np.allclose(result[columns].to_numpy(), sklearn_imputed), (
        f"Mismatch between pandas {strategy} fillna and SimpleImputer"
    )
    return result


def handle_missing_data(df: pd.DataFrame) -> None:
    """Compare mean vs. median imputation on 'Discounts' and 'Profit'."""
    print("=== 1. Missing Values Before Imputation ===")
    print("(Note: '$-' accounting placeholders parse to NaN in Discounts and Profit.)")
    print(inspect_missing_values(df))

    print("\n=== 2. Distribution Overview (Mean, Median, Skewness) ===")
    dist_summary = pd.DataFrame({
        "Mean": df[IMPUTE_TARGET_COLS].mean(),
        "Median": df[IMPUTE_TARGET_COLS].median(),
        "Skewness": df[IMPUTE_TARGET_COLS].skew(),
    }).round(4)
    print(dist_summary)

    # Mean imputation
    df_mean = impute_numeric_columns(df, IMPUTE_TARGET_COLS, strategy="mean")
    print("\n=== 3. Mean Imputation on 'Discounts' and 'Profit' ===")
    print("Remaining nulls:\n", df_mean[IMPUTE_TARGET_COLS].isnull().sum())

    # Median imputation
    df_median = impute_numeric_columns(df, IMPUTE_TARGET_COLS, strategy="median")
    print("\n=== 4. Median Imputation on 'Discounts' and 'Profit' ===")
    print("Remaining nulls:\n", df_median[IMPUTE_TARGET_COLS].isnull().sum())

    # Before vs. after comparison for both columns
    for col in IMPUTE_TARGET_COLS:
        comparison = pd.DataFrame({
            "Original (non-null)": [
                df[col].count(),
                df[col].mean(),
                df[col].median(),
                df[col].std(),
            ],
            "Mean Imputed": [
                df_mean[col].count(),
                df_mean[col].mean(),
                df_mean[col].median(),
                df_mean[col].std(),
            ],
            "Median Imputed": [
                df_median[col].count(),
                df_median[col].mean(),
                df_median[col].median(),
                df_median[col].std(),
            ],
        }, index=["Count", "Mean", "Median", "Std Dev"])
        print(f"\n=== 5. Statistics Comparison for '{col}' ===")
        print(comparison.round(4))

    print("\n=== 6. Final Missing Value Check (Median-Imputed Dataset, All Columns) ===")
    print("Both columns are strongly right-skewed (skew > 2.5), so median imputation avoids pulling fills toward extreme deals.")
    print(df_median.isnull().sum())


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    dataset_path = Path(__file__).resolve().parent / "Financials.csv"
    df = load_and_parse_financials(dataset_path)
    handle_missing_data(df)


if __name__ == "__main__":
    main()
