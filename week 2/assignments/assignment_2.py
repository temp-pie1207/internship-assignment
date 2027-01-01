"""Week 2 Assignment 2: Train Logistic Regression on the Titanic dataset for survival prediction."""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TITANIC_CSV = (
    Path(__file__).resolve().parents[2]
    / "week 1"
    / "mini project 1"
    / "titanic_cleaned.csv"
)


def main() -> None:
    df = pd.read_csv(TITANIC_CSV)
    feature_cols = [col for col in df.columns if col not in ("PassengerId", "Survived")]
    X = df[feature_cols]
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("=== 1. Dataset & Split Overview ===")
    print(f"Dataset shape: {df.shape} | Features ({len(feature_cols)}): {feature_cols}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    train_acc = model.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("\n=== 2. Model Evaluation ===")
    print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Test Accuracy:     {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test ROC-AUC:      {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    sample_preds = pd.DataFrame({
        "Actual": y_test.iloc[:10].to_numpy(),
        "Predicted": y_pred[:10],
        "Survival_Prob": y_prob[:10].round(4),
    })
    print("=== 3. Sample Survival Predictions (First 10 Test Rows) ===")
    print(sample_preds.to_string(index=False))


if __name__ == "__main__":
    main()
