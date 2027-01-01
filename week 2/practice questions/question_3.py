"""Practice Question 3: Compare DecisionTreeClassifier and KNeighborsClassifier accuracy."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from titanic_data import load_titanic_split


def save_comparison_chart(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save grouped bar chart comparing Train and Test accuracy across classifiers."""
    plot_df = summary_df.melt(
        id_vars="Model",
        value_vars=["Train Accuracy", "Test Accuracy"],
        var_name="Split",
        value_name="Accuracy",
    )
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_df, x="Model", y="Accuracy", hue="Split", palette=["#4c72b0", "#55a868"], ax=ax)
    ax.set_ylim(0.65, 1.05)
    ax.set_title("DecisionTreeClassifier vs. KNeighborsClassifier Accuracy", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy Score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    plt.xticks(rotation=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    X_train, X_test, y_train, y_test, _ = load_titanic_split()

    models = {
        "DecisionTree (default)": DecisionTreeClassifier(random_state=42),
        "DecisionTree (max_depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
        "KNN (k=5, scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "KNN (k=7, scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }

    rows = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        rows.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(train_acc - test_acc, 4),
        })

    summary_df = pd.DataFrame(rows)
    print("=== 1. Classifier Accuracy Comparison ===")
    print(summary_df.to_string(index=False))

    # Detailed breakdown of default DecisionTreeClassifier vs KNeighborsClassifier(n_neighbors=5)
    for key in ("DecisionTree (default)", "KNN (k=5, scaled)"):
        preds = models[key].predict(X_test)
        print(f"\n=== {key} — Confusion Matrix & Report ===")
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
        print(classification_report(y_test, preds, target_names=["Did Not Survive", "Survived"]))

    plot_path = Path(__file__).resolve().parent / "model_comparison.png"
    save_comparison_chart(summary_df, plot_path)
    print(f"Saved model comparison chart to: {plot_path.name}")


if __name__ == "__main__":
    main()
