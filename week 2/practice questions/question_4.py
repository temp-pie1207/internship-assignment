"""Practice Question 4: Tune max_depth of DecisionTreeClassifier and note the difference."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from titanic_data import load_titanic_split

DEPTH_CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10, 15, None]


def save_tuning_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot Train vs. Test accuracy across max_depth values."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5))

    x_labels = results_df["max_depth"].tolist()
    x_pos = list(range(len(x_labels)))

    ax.plot(x_pos, results_df["Train Accuracy"], marker="o", linewidth=2, color="#4c72b0", label="Train Accuracy")
    ax.plot(x_pos, results_df["Test Accuracy"], marker="s", linewidth=2, color="#dd8452", label="Test Accuracy")

    best_idx = int(results_df["Test Accuracy"].idxmax())
    best_depth = results_df.loc[best_idx, "max_depth"]
    best_test = results_df.loc[best_idx, "Test Accuracy"]
    ax.axvline(best_idx, color="#55a868", linestyle="--", linewidth=1.5, label=f"Best Test Depth = {best_depth} ({best_test:.4f})")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.70, 1.02)
    ax.set_xlabel("max_depth", fontsize=11, fontweight="bold")
    ax.set_ylabel("Accuracy Score", fontsize=11, fontweight="bold")
    ax.set_title("Decision Tree max_depth Tuning: Train vs. Test Accuracy", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def classify_fit_regime(train_acc: float, test_acc: float, depth_val: int | None) -> str:
    """Label whether a given depth exhibits underfitting, good fit, or overfitting."""
    gap = train_acc - test_acc
    if depth_val is not None and depth_val <= 2:
        return "Underfitting (too shallow)"
    if gap <= 0.055:
        return "Good Generalization"
    return "Overfitting (high variance)"


def main() -> None:
    X_train, X_test, y_train, y_test, _ = load_titanic_split()

    records = []
    for depth in DEPTH_CANDIDATES:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        records.append({
            "max_depth": "None" if depth is None else str(depth),
            "Actual Depth": clf.get_depth(),
            "Leaves": clf.get_n_leaves(),
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Gap (Train - Test)": round(train_acc - test_acc, 4),
            "Observation": classify_fit_regime(train_acc, test_acc, depth),
        })

    results_df = pd.DataFrame(records)
    print("=== 1. DecisionTreeClassifier max_depth Tuning Results ===")
    print(results_df.to_string(index=False))

    best_row = results_df.loc[results_df["Test Accuracy"].idxmax()]
    unbounded_row = results_df.iloc[-1]

    print("\n=== 2. Key Observations ===")
    print(
        f"- Shallow trees (max_depth=1..2) underfit: low tree capacity limits test accuracy "
        f"({results_df.iloc[0]['Test Accuracy']:.4f} at depth 1, {results_df.iloc[1]['Test Accuracy']:.4f} at depth 2)."
    )
    print(
        f"- Optimal depth occurs at max_depth={best_row['max_depth']} "
        f"(Test Accuracy = {best_row['Test Accuracy']:.4f}, Train Accuracy = {best_row['Train Accuracy']:.4f}, "
        f"Gap = {best_row['Gap (Train - Test)']:.4f}, Leaves = {best_row['Leaves']})."
    )
    print(
        f"- Deeper trees (max_depth >= 5 up to None) overfit: training accuracy rises to "
        f"{unbounded_row['Train Accuracy']:.4f} ({unbounded_row['Leaves']} leaves), while test accuracy drops "
        f"to {unbounded_row['Test Accuracy']:.4f} (gap widens to {unbounded_row['Gap (Train - Test)']:.4f})."
    )

    plot_path = Path(__file__).resolve().parent / "max_depth_tuning.png"
    save_tuning_plot(results_df, plot_path)
    print(f"\nSaved tuning curve to: {plot_path.name}")


if __name__ == "__main__":
    main()
