"""Assignment 3: Encode categorical variables using LabelEncoder & OneHotEncoder."""

from pathlib import Path
import textwrap
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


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
CAT_COLS = ["Segment", "Country", "Product", "Discount Band"]


def load_and_clean_financials(csv_path: Path) -> pd.DataFrame:
    """Load Financials.csv, strip whitespace from headers/strings, and parse currency columns."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    for col in CURRENCY_COLS:
        series = df[col].str.replace(r"^\$\((.*)\)$", r"-\1", regex=True)
        series = series.str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
        df[col] = pd.to_numeric(series, errors="coerce")

    return df


def apply_label_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Demonstrate LabelEncoder on 'Discount Band' and 'Segment'."""
    encoded = df.copy()

    for col in ["Discount Band", "Segment"]:
        le = LabelEncoder()
        encoded_col = f"{col}_LabelEncoded"
        encoded[encoded_col] = le.fit_transform(encoded[col])
        mapping = {
            cls: int(val)
            for cls, val in zip(le.classes_, le.transform(le.classes_))
        }
        print(f"{col} LabelEncoder mapping:", mapping)
        if col == "Discount Band":
            print(
                "Inverse transform sample:",
                le.inverse_transform(encoded[encoded_col].head(5).to_numpy()).tolist(),
            )

    return encoded


def apply_one_hot_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Demonstrate OneHotEncoder on nominal categorical columns (Segment, Country, Product, Discount Band)."""
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded_array = ohe.fit_transform(df[CAT_COLS])
    feature_names = ohe.get_feature_names_out(CAT_COLS)

    ohe_df = pd.DataFrame(encoded_array, columns=feature_names, index=df.index)
    print(f"\nOneHotEncoder produced {len(feature_names)} columns:")
    print(textwrap.fill(", ".join(feature_names.tolist()), width=110))
    print("\nOneHotEncoder sample rows (Segment & Country columns):")
    sample_cols = [c for c in feature_names if c.startswith(("Segment_", "Country_"))]
    print(pd.concat([df[["Segment", "Country"]], ohe_df[sample_cols]], axis=1).head())

    # Also demonstrate drop='first' to avoid dummy-variable multicollinearity for linear models
    ohe_drop_first = OneHotEncoder(sparse_output=False, drop="first")
    dropped_array = ohe_drop_first.fit_transform(df[CAT_COLS])
    print(
        f"\nOneHotEncoder (drop='first') produces {dropped_array.shape[1]} columns "
        f"(shape: {dropped_array.shape})"
    )

    result = pd.concat([df.drop(columns=CAT_COLS), ohe_df], axis=1)
    return result


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    dataset_path = Path(__file__).resolve().parent / "Financials.csv"
    df = load_and_clean_financials(dataset_path)

    print("=== 1. Categorical Columns Overview ===")
    for col in [*CAT_COLS, "Month Name"]:
        print(f"- {col}: {df[col].nunique()} unique values, {df[col].isnull().sum()} nulls")

    print("\n=== 2. LabelEncoder ===")
    df_label = apply_label_encoding(df)
    print("\nSample after LabelEncoder:")
    print(
        df_label[
            ["Segment", "Segment_LabelEncoded", "Discount Band", "Discount Band_LabelEncoded", "Sales", "Profit"]
        ].head()
    )

    print("\n=== 3. OneHotEncoder ===")
    df_ohe = apply_one_hot_encoding(df)
    print("\n=== 4. Final Encoded DataFrame ===")
    print("Shape:", df_ohe.shape)
    print(df_ohe.iloc[:5, :12])


if __name__ == "__main__":
    main()
