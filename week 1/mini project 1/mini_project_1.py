"""Mini Project 1: Titanic Survival Prediction - Data Cleaning Project."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def inspect_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize columns with missing values and percentages."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    return pd.DataFrame({
        "Dtype": df.dtypes[missing.index],
        "Missing Count": missing,
        "Missing (%)": (missing / len(df) * 100).round(2),
    })


def clean_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing Age, Embarked, and Cabin values in the Titanic dataset."""
    cleaned = df.copy()

    # Impute Age with group median by (Pclass, Sex), falling back to overall median
    group_medians = cleaned.groupby(["Pclass", "Sex"])["Age"].transform("median")
    cleaned["Age"] = cleaned["Age"].fillna(group_medians).fillna(cleaned["Age"].median())

    # Impute Embarked with its mode
    embarked_mode = cleaned["Embarked"].mode()[0]
    cleaned["Embarked"] = cleaned["Embarked"].fillna(embarked_mode)

    # Preserve cabin presence signal before dropping sparse Cabin (77.1% missing)
    cleaned["Has_Cabin"] = cleaned["Cabin"].notna().astype(int)
    cleaned = cleaned.drop(columns=["Cabin"])

    print(f"Embarked missing values imputed with mode: '{embarked_mode}'")
    print("Age missing values imputed using (Pclass, Sex) group medians.")
    print("Cabin converted to binary 'Has_Cabin' indicator and raw 'Cabin' dropped.")
    return cleaned


def encode_categorical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Sex with LabelEncoder and Embarked with OneHotEncoder."""
    encoded = df.copy()

    # Binary Sex column via LabelEncoder (female -> 0, male -> 1)
    le_sex = LabelEncoder()
    encoded["Sex_Encoded"] = le_sex.fit_transform(encoded["Sex"])
    sex_map = {cls: int(val) for cls, val in zip(le_sex.classes_, le_sex.transform(le_sex.classes_))}
    print("Sex LabelEncoder mapping:", sex_map)

    # Nominal Embarked column via OneHotEncoder
    ohe_embarked = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    embarked_arr = ohe_embarked.fit_transform(encoded[["Embarked"]])
    embarked_cols = ohe_embarked.get_feature_names_out(["Embarked"])
    embarked_df = pd.DataFrame(embarked_arr, columns=embarked_cols, index=encoded.index).astype(int)
    print("Embarked OneHotEncoder columns:", embarked_cols.tolist())

    # Drop raw Sex/Embarked strings and high-cardinality text identifiers for ML readiness
    encoded = pd.concat([encoded.drop(columns=["Sex", "Embarked", "Name", "Ticket"]), embarked_df], axis=1)
    return encoded


def visualize_age_distribution(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, output_path: Path) -> None:
    """Plot Age distribution before/after imputation and by survival status."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Original vs Imputed Age distribution
    sns.histplot(
        raw_df["Age"].dropna(),
        bins=30,
        kde=True,
        stat="density",
        color="#4c72b0",
        alpha=0.45,
        label=f"Original (n={raw_df['Age'].notna().sum()})",
        ax=axes[0],
    )
    sns.histplot(
        cleaned_df["Age"],
        bins=30,
        kde=True,
        stat="density",
        color="#dd8452",
        alpha=0.35,
        label=f"After Imputation (n={len(cleaned_df)})",
        ax=axes[0],
    )
    axes[0].axvline(raw_df["Age"].median(), color="#4c72b0", linestyle="--", linewidth=1.5, label=f"Original Median ({raw_df['Age'].median():.1f})")
    axes[0].axvline(cleaned_df["Age"].median(), color="#c44e52", linestyle=":", linewidth=1.8, label=f"Imputed Median ({cleaned_df['Age'].median():.1f})")
    axes[0].set_title("Titanic Age Distribution: Before vs. After Imputation", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True, fontsize=9)

    # Panel 2: Cleaned Age distribution by Survival status
    plot_df = cleaned_df.copy()
    plot_df["Survival Status"] = plot_df["Survived"].map({0: "Did Not Survive (0)", 1: "Survived (1)"})
    sns.histplot(
        data=plot_df,
        x="Age",
        hue="Survival Status",
        bins=30,
        kde=True,
        palette={"Did Not Survive (0)": "#c44e52", "Survived (1)": "#55a868"},
        alpha=0.45,
        ax=axes[1],
    )
    axes[1].set_title("Cleaned Age Distribution by Survival Status", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Age (Years)")
    axes[1].set_ylabel("Passenger Count")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved age distribution plot to: {output_path.name}")


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    project_dir = Path(__file__).resolve().parent
    raw_csv = project_dir / "Titanic-Dataset.csv"
    cleaned_csv = project_dir / "titanic_cleaned.csv"
    plot_path = project_dir / "age_distribution.png"

    raw_df = pd.read_csv(raw_csv)
    print("=== 1. Raw Dataset Overview ===")
    print(f"Shape: {raw_df.shape}")
    print("\nMissing values before cleaning:")
    print(inspect_missing(raw_df))

    print("\n=== 2. Cleaning Missing Data ===")
    cleaned_df = clean_missing_data(raw_df)
    print("Remaining missing values after cleaning:", int(cleaned_df.isnull().sum().sum()))

    print("\n=== 3. Encoding 'Sex' & 'Embarked' Columns ===")
    final_df = encode_categorical_columns(cleaned_df)

    print("\n=== 4. Visualizing Age Distribution ===")
    visualize_age_distribution(raw_df, final_df, plot_path)

    print("\n=== 5. Saving Cleaned Dataset ===")
    final_df.to_csv(cleaned_csv, index=False)
    print(f"Saved cleaned dataset to: {cleaned_csv.name} (shape: {final_df.shape})")
    print("Remaining nulls in cleaned CSV:", int(final_df.isnull().sum().sum()))
    print("\nCleaned dataset columns & dtypes:")
    print(final_df.dtypes)
    print("\nFirst 5 rows of cleaned dataset:")
    print(final_df.head())


if __name__ == "__main__":
    main()
