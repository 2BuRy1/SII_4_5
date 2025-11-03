from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Data handling
# ------------------------------------------------------------


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset with UTF-8 BOM handling."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def add_success_label(df: pd.DataFrame, grade_column: str, threshold: int = 3) -> pd.DataFrame:
    """Create binary success label based on grade threshold."""
    labelled = df.copy()
    labelled["Success"] = (labelled[grade_column] >= threshold).astype(int)
    return labelled


def select_random_features(columns: Sequence[str], rng: np.random.Generator) -> List[str]:
    numeric_columns = [col for col in columns if col not in {"STUDENT ID", "GRADE", "Success"}]
    if not numeric_columns:
        raise ValueError("No candidate feature columns found")
    feature_count = max(1, int(np.sqrt(len(numeric_columns))))
    selected = rng.choice(numeric_columns, size=feature_count, replace=False)
    return selected.tolist()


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
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )


# ------------------------------------------------------------
# Decision tree implementation (multiway)
# ------------------------------------------------------------


def entropy(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    counts = np.bincount(values, minlength=2)
    probabilities = counts / counts.sum()
    non_zero = probabilities > 0
    return float(-np.sum(probabilities[non_zero] * np.log2(probabilities[non_zero])))


@dataclass
class DecisionTreeNode:
    prediction: int
    probabilities: np.ndarray
    feature: Optional[str] = None
    children: Dict[int, "DecisionTreeNode"] = field(default_factory=dict)

    def is_leaf(self) -> bool:
        return self.feature is None or not self.children


class DecisionTreeClassifier:
    def __init__(self) -> None:
        self.root: Optional[DecisionTreeNode] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        feature_names = list(X.columns)
        self.root = self._build_tree(X, y.to_numpy(dtype=int), feature_names)

    def _build_tree(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        available_features: List[str],
    ) -> DecisionTreeNode:
        counts = np.bincount(y, minlength=2)
        prediction = int(np.argmax(counts))
        total = counts.sum()
        probabilities = counts / total if total > 0 else np.array([0.5, 0.5])

        if np.all(y == y[0]) or not available_features:
            return DecisionTreeNode(prediction=prediction, probabilities=probabilities)

        parent_entropy = entropy(y)
        best_feature: Optional[str] = None
        best_gain = 0.0
        best_partitions: Dict[int, Tuple[pd.DataFrame, np.ndarray]] = {}

        for feature in available_features:
            feature_values = X[feature].to_numpy()
            unique_values = np.unique(feature_values)
            if len(unique_values) == 1:
                continue

            partitions: Dict[int, np.ndarray] = {}
            expected_entropy = 0.0

            for value in unique_values:
                mask = feature_values == value
                subset_y = y[mask]
                partitions[value] = subset_y
                expected_entropy += (len(subset_y) / len(y)) * entropy(subset_y)

            information_gain = parent_entropy - expected_entropy

            if information_gain > best_gain:
                best_gain = information_gain
                best_feature = feature
                best_partitions = {
                    value: (
                        X[X[feature] == value].drop(columns=[feature]),
                        partitions[value],
                    )
                    for value in partitions
                }

        if best_feature is None or best_gain <= 0:
            return DecisionTreeNode(prediction=prediction, probabilities=probabilities)

        remaining_features = [f for f in available_features if f != best_feature]
        node = DecisionTreeNode(
            prediction=prediction,
            probabilities=probabilities,
            feature=best_feature,
        )

        for value, (subset_X, subset_y) in best_partitions.items():
            child = self._build_tree(subset_X.reset_index(drop=True), subset_y, remaining_features)
            node.children[int(value)] = child

        if not node.children:
            return DecisionTreeNode(prediction=prediction, probabilities=probabilities)

        return node

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Decision tree has not been fitted")
        return np.array([self._predict_row(self.root, row) for _, row in X.iterrows()])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Decision tree has not been fitted")
        probabilities = []
        for _, row in X.iterrows():
            node = self._traverse(self.root, row)
            probabilities.append(node.probabilities)
        return np.array(probabilities)

    def _predict_row(self, node: DecisionTreeNode, row: pd.Series) -> int:
        terminal_node = self._traverse(node, row)
        return int(np.argmax(terminal_node.probabilities))

    def _traverse(self, node: DecisionTreeNode, row: pd.Series) -> DecisionTreeNode:
        current = node
        while current.feature is not None:
            value = int(row[current.feature]) if current.feature in row else None
            if value in current.children:
                current = current.children[value]
            else:
                break
        return current


# ------------------------------------------------------------
# Metrics and curves (manual calculations)
# ------------------------------------------------------------


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def precision_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_positive = np.sum((y_true == 1) & (y_pred == 1))
    predicted_positive = np.sum(y_pred == 1)
    if predicted_positive == 0:
        return 0.0
    return float(true_positive / predicted_positive)


def recall_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_positive = np.sum((y_true == 1) & (y_pred == 1))
    actual_positive = np.sum(y_true == 1)
    if actual_positive == 0:
        return 0.0
    return float(true_positive / actual_positive)


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_true = y_true.astype(int)
    order = np.argsort(-scores)
    sorted_true = y_true[order]
    sorted_scores = scores[order]

    P = np.sum(sorted_true == 1)
    N = np.sum(sorted_true == 0)
    if P == 0 or N == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    tprs: List[float] = [0.0]
    fprs: List[float] = [0.0]
    tp = 0
    fp = 0
    prev_score = None

    for label, score in zip(sorted_true, sorted_scores):
        if prev_score is not None and score != prev_score:
            tprs.append(tp / P)
            fprs.append(fp / N)
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score

    tprs.append(tp / P)
    fprs.append(fp / N)

    tprs.append(1.0)
    fprs.append(1.0)

    return np.array(fprs), np.array(tprs)


def precision_recall_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_true = y_true.astype(int)
    order = np.argsort(-scores)
    sorted_true = y_true[order]
    sorted_scores = scores[order]

    P = np.sum(sorted_true == 1)
    if P == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 1.0])

    precisions: List[float] = [1.0]
    recalls: List[float] = [0.0]
    tp = 0
    fp = 0
    prev_score = None

    for label, score in zip(sorted_true, sorted_scores):
        if prev_score is not None and score != prev_score:
            precision = tp / (tp + fp) if (tp + fp) else 1.0
            recall = tp / P
            precisions.append(precision)
            recalls.append(recall)
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / P
    precisions.append(precision)
    recalls.append(recall)

    precisions.append(np.sum(sorted_true == 1) / len(sorted_true))
    recalls.append(1.0)

    return np.array(recalls), np.array(precisions)


def auc(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    area = 0.0
    for i in range(1, len(x_sorted)):
        width = x_sorted[i] - x_sorted[i - 1]
        height = (y_sorted[i] + y_sorted[i - 1]) / 2
        area += width * height
    return float(area)


def plot_curve(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, title: str, output: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    dataset_path = project_dir / "DATA.csv"
    output_dir = project_dir / "figures"
    output_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(7)

    df_raw = load_dataset(dataset_path)
    df = add_success_label(df_raw, "GRADE", threshold=3)

    selected_features = select_random_features(df.columns, rng)
    print("Выбранные признаки:", selected_features)

    feature_df = df[selected_features]
    target = df["Success"]

    X_train, X_test, y_train, y_test = train_test_split(feature_df, target, test_size=0.2, random_state=42)

    tree = DecisionTreeClassifier()
    tree.fit(X_train, y_train)

    y_pred = tree.predict(X_test)
    proba = tree.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test.to_numpy(), y_pred)
    precision = precision_score(y_test.to_numpy(), y_pred)
    recall = recall_score(y_test.to_numpy(), y_pred)

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")

    fpr, tpr = roc_curve(y_test.to_numpy(), proba)
    roc_auc = auc(fpr, tpr)
    print(f"AUC-ROC: {roc_auc:.3f}")
    plot_curve(fpr, tpr, "False Positive Rate", "True Positive Rate", "ROC Curve", output_dir / "roc_curve.png")

    recall_points, precision_points = precision_recall_curve(y_test.to_numpy(), proba)
    pr_auc = auc(recall_points, precision_points)
    print(f"AUC-PR: {pr_auc:.3f}")
    plot_curve(recall_points, precision_points, "Recall", "Precision", "Precision-Recall Curve", output_dir / "pr_curve.png")


if __name__ == "__main__":
    main()
