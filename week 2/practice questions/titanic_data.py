"""Shared data loading and model helpers for Week 2 Titanic classification practice questions."""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "week 1"
    / "mini project 1"
    / "titanic_cleaned.csv"
)


def load_titanic_split(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load the cleaned Titanic dataset and return a stratified train/test split."""
    df = pd.read_csv(DATASET_PATH)
    feature_cols = [col for col in df.columns if col not in ("PassengerId", "Survived")]
    X = df[feature_cols]
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, feature_cols


def build_logistic_model(random_state: int = 42) -> Pipeline:
    """Create a scaled Logistic Regression classification pipeline."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=random_state),
    )
