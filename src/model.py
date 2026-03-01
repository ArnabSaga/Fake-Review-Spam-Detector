import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split

from .utils import write_pickle

ARTIFACTS_DIR = Path("artifacts")
X_PATH = ARTIFACTS_DIR / "X.npz"
Y_PATH = ARTIFACTS_DIR / "y.npy"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
REPORT_PATH = ARTIFACTS_DIR / "metrics.json"


def _choose_test_size(y: np.ndarray) -> float:
    """
    Ensure test set size is big enough for stratification.
    For very small datasets, increase test_size automatically.
    """
    n = len(y)
    n_classes = len(np.unique(y))

    # We need at least 1 sample per class in the test set when stratifying
    min_test_samples = n_classes

    # Start from 0.2
    test_size = 0.2
    test_count = int(round(n * test_size))

    if test_count < min_test_samples:
        # Increase test_size so test_count >= n_classes (cap at 0.5)
        test_size = min(0.5, (min_test_samples / n) + 0.01)

    return float(test_size)


def main() -> None:
    X = load_npz(X_PATH)
    y = np.load(Y_PATH)

    n = len(y)
    classes, counts = np.unique(y, return_counts=True)
    print(f"[INFO] Total samples: {n}")
    print(f"[INFO] Class distribution: {dict(zip(classes.tolist(), counts.tolist()))}")

    if len(classes) < 2:
        raise ValueError("Dataset has only one class. Need both 0 and 1 labels.")

    test_size = _choose_test_size(y)
    print(f"[INFO] Using test_size={test_size:.2f}")

    # Try stratified split; fallback if it still fails
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError as e:
        print(f"[WARN] Stratified split failed: {e}")
        print("[WARN] Falling back to non-stratified split for tiny dataset.")
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=None
        )

    clf = LogisticRegression(
        max_iter=2000,
        n_jobs=-1,
        class_weight="balanced",
        solver="saga",
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)

    metrics = {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "recall": float(recall_score(y_te, y_pred, zero_division=0)),
        "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
        "classification_report": classification_report(y_te, y_pred, output_dict=True),
    }

    # ROC-AUC only if both classes appear in test set
    if len(np.unique(y_te)) == 2:
        y_proba = clf.predict_proba(X_te)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_te, y_proba))
    else:
        metrics["roc_auc"] = None
        print("[WARN] ROC-AUC skipped (test set has only one class).")

    write_pickle(clf, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("[OK] Model trained and saved.")
    print(f"[OK] Model: {MODEL_PATH}")
    print(f"[OK] Metrics: {REPORT_PATH}")
    print(f"F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']}")


if __name__ == "__main__":
    main()