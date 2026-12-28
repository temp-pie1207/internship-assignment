"""Assignment 1: Load a dataset using Pandas and summarize basic stats (.info(), .describe())."""

from pathlib import Path
import pandas as pd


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


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    """Load Financials.csv directly as stored on disk."""
    return pd.read_csv(csv_path)


def clean_financial_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column/string whitespace and parse accounting-formatted currency columns."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()

    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in CURRENCY_COLS:
        
        series = cleaned[col].str.replace(r"^\$\((.*)\)$", r"-\1", regex=True)
        series = series.str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
        cleaned[col] = pd.to_numeric(series, errors="coerce")

    return cleaned


def summarize_dataset(raw_df: pd.DataFrame, df: pd.DataFrame) -> None:
    """Display raw and cleaned structure, .info(), .describe(), and missing-value summary."""
    print("=== 1. Raw Dataset Dimensions & .info() ===")
    print(f"Rows: {raw_df.shape[0]}, Columns: {raw_df.shape[1]}")
    print("Raw Columns:", raw_df.columns.tolist())
    raw_df.info()

    print("\n=== 2. First 5 Rows & Last 5 Rows (Cleaned Columns & Numeric Parsing) ===")
    print(df.head())
    print("\nLast 5 rows:")
    print(df.tail())

    print("\n=== 3. Cleaned Dataset Structure (.info()) ===")
    df.info()

    print("\n=== 4. Numerical Summary Statistics (.describe()) ===")
    print(df.describe().round(2))

    print("\n=== 5. Categorical & Date Summary Statistics (.describe(include='object')) ===")
    print(df.describe(include="object"))

    print("\n=== 6. Complete Summary Statistics (.describe(include='all')) ===")
    print(df.describe(include="all"))

    print("\n=== 7. Missing Values (from '$-' placeholders) & Duplicate Rows ===")
    missing_summary = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing (%)": (df.isnull().mean() * 100).round(2),
    })
    print(missing_summary)
    print(f"\nDuplicate rows: {df.duplicated().sum()}")


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    dataset_path = Path(__file__).resolve().parent / "Financials.csv"
    raw_df = load_raw_dataset(dataset_path)
    cleaned_df = clean_financial_dataframe(raw_df)
    summarize_dataset(raw_df, cleaned_df)


if __name__ == "__main__":
    main()
