"""Practice Question 1: Train a Logistic Regression model on the Titanic dataset."""

import pandas as pd
from titanic_data import build_logistic_model, load_titanic_split


def main() -> None:
    X_train, X_test, y_train, y_test, feature_cols = load_titanic_split()

    print("=== 1. Dataset & Stratified Split Overview ===")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print("Train survival rate:", round(float(y_train.mean()), 4))
    print("Test survival rate: ", round(float(y_test.mean()), 4))

    model = build_logistic_model()
    model.fit(X_train, y_train)

    lr = model.named_steps["logisticregression"]
    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": lr.coef_[0],
        "Abs_Effect": abs(lr.coef_[0]),
    }).sort_values("Abs_Effect", ascending=False).drop(columns=["Abs_Effect"])

    print("\n=== 2. Trained Logistic Regression Parameters ===")
    print(f"Intercept: {lr.intercept_[0]:.4f}")
    print(coef_df.to_string(index=False))

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print("\n=== 3. Training & Test Accuracy ===")
    print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Test Accuracy:     {test_acc:.4f} ({test_acc * 100:.2f}%)")

    sample_preds = pd.DataFrame({
        "Actual": y_test.iloc[:10].to_numpy(),
        "Predicted": model.predict(X_test.iloc[:10]),
        "Survival_Prob": model.predict_proba(X_test.iloc[:10])[:, 1].round(4),
    })
    print("\n=== 4. Sample Test Predictions (First 10 Passengers) ===")
    print(sample_preds.to_string(index=False))


if __name__ == "__main__":
    main()
