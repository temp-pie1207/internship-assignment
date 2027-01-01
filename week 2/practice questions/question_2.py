"""Practice Question 2: Create confusion matrix and accuracy score for Logistic Regression."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from titanic_data import build_logistic_model, load_titanic_split


def save_confusion_matrix_plot(cm, acc: float, output_path: Path) -> None:
    """Render and save a labeled confusion matrix heatmap."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(6.2, 5))
    labels = ["Did Not Survive (0)", "Survived (1)"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Logistic Regression Confusion Matrix\nTest Accuracy = {acc:.4f} ({acc * 100:.2f}%)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    X_train, X_test, y_train, y_test, _ = load_titanic_split()

    model = build_logistic_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("=== 1. Accuracy Score ===")
    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")

    print("\n=== 2. Confusion Matrix ===")
    print(cm)
    print(f"True Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives  (TP): {tp}")

    print("\n=== 3. Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    plot_path = Path(__file__).resolve().parent / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, acc, plot_path)
    print(f"Saved confusion matrix heatmap to: {plot_path.name}")


if __name__ == "__main__":
    main()
