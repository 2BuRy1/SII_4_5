import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    return pd.read_csv(dataset_path)


def replace_zeros_with_nan(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    updated = df.copy()
    for col in columns:
        if col in updated.columns:
            updated[col] = updated[col].replace(0, np.nan)
    return updated


def fill_missing_values(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    filled = df.copy()
    numeric_cols = filled.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    categorical_cols = filled.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in numeric_cols:
        median_value = filled[col].median()
        filled[col] = filled[col].fillna(median_value)

    for col in categorical_cols:
        if filled[col].isna().all():
            continue
        mode_value = filled[col].mode().iloc[0]
        filled[col] = filled[col].fillna(mode_value)

    return filled


def encode_categorical_features(df: pd.DataFrame, exclude: Iterable[str]) -> pd.DataFrame:
    categorical_cols = [
        col for col in df.select_dtypes(include=["object", "category"]).columns
        if col not in exclude
    ]
    if not categorical_cols:
        return df
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


def train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    indices = np.arange(len(X))
    rng.shuffle(indices)
    test_count = int(len(X) * test_size)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    return (
        X.iloc[train_indices].reset_index(drop=True),
        X.iloc[test_indices].reset_index(drop=True),
        y.iloc[train_indices].reset_index(drop=True),
        y.iloc[test_indices].reset_index(drop=True),
    )


def standardize_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    means = train_df.mean()
    stds = train_df.std(ddof=0)
    stds_replaced = stds.replace(0, 1.0)
    train_scaled = (train_df - means) / stds_replaced
    test_scaled = (test_df - means) / stds_replaced
    return train_scaled, test_scaled, means, stds_replaced


def compute_feature_statistics(
    df: pd.DataFrame, target_col: str, percentiles: Sequence[float]
) -> pd.DataFrame:
    numeric_df = df.drop(columns=[target_col], errors="ignore").select_dtypes(include=[np.number])
    stats = numeric_df.describe(percentiles=percentiles).T
    rename_map = {f"{int(p * 100)}%": f"p{int(p * 100)}" for p in percentiles}
    stats = stats.rename(columns=rename_map)
    return stats


def plot_statistics_heatmap(stats: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(12, max(6, len(stats) * 0.4)))
    ax = plt.gca()
    im = ax.imshow(stats.values, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(stats.columns)))
    ax.set_xticklabels(stats.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(stats.index)))
    ax.set_yticklabels(stats.index)
    ax.set_title("Feature Statistics Heatmap")

    max_abs = np.nanmax(np.abs(stats.values)) or 1.0
    for (i, j), value in np.ndenumerate(stats.values):
        if np.isnan(value):
            continue
        text_color = "white" if abs(value) > max_abs * 0.6 else "black"
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_3d_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    output_path: Path,
) -> None:
    if len(feature_cols) != 3:
        raise ValueError("Exactly three feature columns are required for 3D plotting")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    for outcome in sorted(df[target_col].unique()):
        subset = df[df[target_col] == outcome]
        ax.scatter(
            subset[feature_cols[0]],
            subset[feature_cols[1]],
            subset[feature_cols[2]],
            label=f"{target_col}={outcome}",
            s=40,
            alpha=0.7,
        )

    ax.set_xlabel(feature_cols[0])
    ax.set_ylabel(feature_cols[1])
    ax.set_zlabel(feature_cols[2])
    ax.set_title("3D Feature Scatter by Outcome")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()



class KNNClassifier:
    def __init__(self) -> None:
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray, k: int) -> np.ndarray:
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("The classifier has not been fitted yet")
        if k <= 0:
            raise ValueError("k must be a positive integer")
        if k > len(self.X_train):
            raise ValueError("k cannot be greater than the number of training samples")

        predictions = [self._predict_single(x, k) for x in X]
        return np.array(predictions)

    def _predict_single(self, x: np.ndarray, k: int) -> int:
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("The classifier has not been fitted yet")

        distances = np.linalg.norm(self.X_train - x, axis=1)
        neighbor_indices = np.argpartition(distances, k)[:k]
        neighbor_labels = self.y_train[neighbor_indices]
        labels, counts = np.unique(neighbor_labels, return_counts=True)
        max_count = counts.max()
        tied_labels = labels[counts == max_count]
        return int(np.min(tied_labels))


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> pd.DataFrame:
    if labels is None:
        labels = sorted(np.unique(list(y_true) + list(y_pred)))

    matrix = pd.DataFrame(0, index=labels, columns=labels)
    for true_val, pred_val in zip(y_true, y_pred):
        matrix.loc[true_val, pred_val] += 1
    matrix.index.name = "Actual"
    matrix.columns.name = "Predicted"
    return matrix


def plot_confusion_matrices(
    results: List[Dict], model_name: str, output_path: Path
) -> None:
    cols = len(results)
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 4))
    if cols == 1:
        axes = [axes]

    for ax, result in zip(axes, results):
        cm_df: pd.DataFrame = result["confusion_matrix"]
        im = ax.imshow(cm_df.values, cmap="Blues")
        ax.set_title(f"k = {result['k']}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(len(cm_df.columns)))
        ax.set_xticklabels(cm_df.columns)
        ax.set_yticks(range(len(cm_df.index)))
        ax.set_yticklabels(cm_df.index)

        for (i, j), value in np.ndenumerate(cm_df.values):
            ax.text(j, i, int(value), ha="center", va="center", color="black")

        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f"Confusion Matrices - {model_name}")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


# -------------------------------------------------------------
# Main workflow
# -------------------------------------------------------------

def ensure_output_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)


def select_feature_sets(
    columns: Sequence[str],
    rng: np.random.Generator,
    fixed_features: Sequence[str],
    random_subset_size: int = 4,
) -> Tuple[List[str], List[str]]:
    available_columns = list(columns)
    subset_size = min(random_subset_size, len(available_columns))
    random_features = list(rng.choice(available_columns, size=subset_size, replace=False))
    fixed_available = [feature for feature in fixed_features if feature in available_columns]
    if not fixed_available:
        fixed_available = random_features
    return random_features, fixed_available


def evaluate_knn_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_sets: Dict[str, List[str]],
    k_values: Sequence[int],
) -> Dict[str, List[Dict]]:
    results: Dict[str, List[Dict]] = {}
    base_classifier = KNNClassifier()

    for model_name, features in feature_sets.items():
        classifier = KNNClassifier()
        classifier.fit(
            X_train[features].to_numpy(),
            y_train.to_numpy(),
        )
        model_results: List[Dict] = []
        for k in k_values:
            predictions = classifier.predict(X_test[features].to_numpy(), k)
            cm = confusion_matrix(y_test.to_numpy(), predictions, labels=[0, 1])
            accuracy = float(np.mean(predictions == y_test.to_numpy()))
            model_results.append({
                "k": k,
                "features": features,
                "confusion_matrix": cm,
                "accuracy": accuracy,
            })
        results[model_name] = model_results

    return results


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    dataset_path = project_dir / "diabetes.csv"
    figures_dir = project_dir / "figures"
    ensure_output_dir(figures_dir)

    df_raw = load_dataset(dataset_path)

    zero_as_nan_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    df_with_nan = replace_zeros_with_nan(df_raw, zero_as_nan_columns)
    df_filled = fill_missing_values(df_with_nan, target_col="Outcome")
    df_encoded = encode_categorical_features(df_filled, exclude=["Outcome"])

    stats_percentiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    stats_df = compute_feature_statistics(df_filled, target_col="Outcome", percentiles=stats_percentiles)
    stats_output = figures_dir / "feature_statistics_heatmap.png"
    plot_statistics_heatmap(stats_df, stats_output)

    scatter_features = ["Glucose", "BMI", "Age"]
    available_for_scatter = [f for f in scatter_features if f in df_filled.columns]
    if len(available_for_scatter) == 3:
        scatter_output = figures_dir / "feature_scatter_3d.png"
        plot_3d_features(df_filled, available_for_scatter, target_col="Outcome", output_path=scatter_output)
    else:
        scatter_output = None

    target = df_encoded["Outcome"].astype(int)
    features_df = df_encoded.drop(columns=["Outcome"])

    X_train, X_test, y_train, y_test = train_test_split(features_df, target, test_size=0.2, random_state=42)
    X_train_scaled, X_test_scaled, means, stds = standardize_features(X_train, X_test)

    rng = np.random.default_rng(0)
    random_features, fixed_features = select_feature_sets(
        X_train_scaled.columns,
        rng,
        fixed_features=["Glucose", "BMI", "Age", "BloodPressure", "Insulin"],
        random_subset_size=4,
    )

    feature_sets = {
        "Model 1 (Random Features)": random_features,
        "Model 2 (Fixed Features)": fixed_features,
    }

    k_values = [3, 5, 10]
    evaluation_results = evaluate_knn_models(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        feature_sets,
        k_values,
    )

    confusion_paths: Dict[str, Path] = {}
    for model_name, model_results in evaluation_results.items():
        filename = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        output_path = figures_dir / f"{filename}_confusion_matrices.png"
        plot_confusion_matrices(model_results, model_name, output_path)
        confusion_paths[model_name] = output_path

    print("=== Dataset Statistics ===")
    print(stats_df.round(2))
    print(f"Statistics heatmap saved to: {stats_output}")
    if scatter_output:
        print(f"3D scatter plot saved to: {scatter_output}")

    print("\n=== k-NN Evaluation ===")
    for model_name, model_results in evaluation_results.items():
        print(f"\n{model_name}")
        for result in model_results:
            print(f"k={result['k']} | accuracy={result['accuracy']:.3f}")
            print(result["confusion_matrix"])
        print(f"Confusion matrix plot saved to: {confusion_paths[model_name]}")


if __name__ == "__main__":
    main()
