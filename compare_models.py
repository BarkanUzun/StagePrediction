import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class ModelResult:
    name: str
    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    f1_weighted: float
    roc_auc_ovr_macro: float | None
    confusion: np.ndarray
    report: str


@dataclass
class SkippedModel:
    name: str
    reason: str


@dataclass
class CVMetricSummary:
    mean: float
    std: float


@dataclass
class CVResult:
    name: str
    accuracy: CVMetricSummary
    balanced_accuracy: CVMetricSummary
    f1_macro: CVMetricSummary
    f1_weighted: CVMetricSummary
    roc_auc_ovr_macro: CVMetricSummary | None


def _mean_std(values: list[float]) -> CVMetricSummary:
    arr = np.asarray(values, dtype=np.float64)
    return CVMetricSummary(mean=float(arr.mean()), std=float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


def _format_mean_std(m: CVMetricSummary) -> str:
    return f"{m.mean:.3f}±{m.std:.3f}"


def format_cv_table(results: list[CVResult]) -> str:
    headers = ["model", "accuracy", "balanced_acc", "f1_macro", "f1_weighted", "roc_auc_ovr_macro"]
    rows: list[list[str]] = []
    for r in results:
        rows.append(
            [
                r.name,
                _format_mean_std(r.accuracy),
                _format_mean_std(r.balanced_accuracy),
                _format_mean_std(r.f1_macro),
                _format_mean_std(r.f1_weighted),
                (_format_mean_std(r.roc_auc_ovr_macro) if r.roc_auc_ovr_macro is not None else "n/a"),
            ]
        )

    col_widths = [max(len(h), max(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    sep = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
    body = "\n".join(" | ".join(row[i].ljust(col_widths[i]) for i in range(len(headers))) for row in rows)
    return f"{line}\n{sep}\n{body}"


def rank_models_cv(results: list[CVResult]) -> list[CVResult]:
    # Primary: macro-F1 mean; Tie-breakers: balanced accuracy mean, then accuracy mean, then ROC-AUC mean.
    def key(r: CVResult) -> tuple[float, float, float, float]:
        auc = r.roc_auc_ovr_macro.mean if r.roc_auc_ovr_macro is not None else -1.0
        return (r.f1_macro.mean, r.balanced_accuracy.mean, r.accuracy.mean, auc)

    return sorted(results, key=key, reverse=True)


def load_dataset(counts_csv: Path, labels_csv: Path) -> tuple[pd.DataFrame, pd.Series]:
    # counts: genes x samples -> transpose to samples x genes
    X = pd.read_csv(counts_csv, index_col=0).T
    labels = pd.read_csv(labels_csv)
    y = labels.set_index("sample_id")["stage"]

    # Align
    common = [idx for idx in X.index if idx in y.index]
    X = X.loc[common]
    y = y.loc[common]
    return X, y


def top_variance_features(X: pd.DataFrame, k: int) -> pd.DataFrame:
    if k <= 0 or k >= X.shape[1]:
        return X
    var = X.var(axis=0)
    cols = var.nlargest(k).index
    return X[cols]


def class_weights_from_y(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y)
    weights = {}
    n = len(y)
    for cls, c in enumerate(counts):
        if c == 0:
            continue
        weights[cls] = n / (len(counts) * c)
    return weights


def sample_weights_from_y(y: np.ndarray) -> np.ndarray:
    cw = class_weights_from_y(y)
    return np.array([cw[int(v)] for v in y], dtype=np.float64)


def save_confusion_png(cm: np.ndarray, labels: list[str], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("True")
    ax.set_xlabel("Pred")

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None, target_names: list[str]) -> ModelResult:
    labels = list(range(len(target_names)))
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    f1w = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rep = classification_report(y_true, y_pred, labels=labels, target_names=target_names, zero_division=0)

    auc = None
    if y_proba is not None:
        try:
            auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
        except Exception:
            auc = None

    return ModelResult(
        name=name,
        accuracy=float(acc),
        balanced_accuracy=float(bacc),
        f1_macro=float(f1m),
        f1_weighted=float(f1w),
        roc_auc_ovr_macro=auc,
        confusion=cm,
        report=rep,
    )


def train_logreg(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Scale helps LR; with_mean=False to avoid densifying if sparse.
    scaler = StandardScaler(with_mean=True)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=None,
    )
    clf.fit(X_train_s, y_train)
    pred = clf.predict(X_test_s)
    proba = clf.predict_proba(X_test_s)
    return pred, proba


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, num_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    # Optional dependency; may fail to import on macOS if libomp is missing.
    from xgboost import XGBClassifier

    sw = sample_weights_from_y(y_train)

    clf = XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=1,
        random_state=seed,
        n_jobs=8,
        tree_method="hist",
        eval_metric="mlogloss",
    )

    clf.fit(X_train, y_train, sample_weight=sw)
    proba = clf.predict_proba(X_test)
    pred = np.argmax(proba, axis=1)
    return pred, proba


def try_train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    num_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray] | SkippedModel:
    try:
        return train_xgboost(X_train, y_train, X_test, num_class=num_class, seed=seed)
    except Exception as e:
        return SkippedModel(
            name="xgboost",
            reason=(
                "XGBoost could not run in this environment. "
                f"Error: {confirm_short_error(e)}\n"
                "On macOS, this often means OpenMP runtime is missing. Try: `brew install libomp`."
            ),
        )


def confirm_short_error(e: Exception) -> str:
    s = str(e).strip().replace("\n", " ")
    return (s[:240] + "…") if len(s) > 240 else s


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    clf = RandomForestClassifier(
        n_estimators=600,
        random_state=seed,
        n_jobs=8,
        class_weight="balanced_subsample",
        max_features="sqrt",
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    return pred, proba


def train_hist_gb(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    # Fast, strong baseline (tree boosting) without external deps.
    sw = sample_weights_from_y(y_train)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=6,
        max_iter=300,
        random_state=seed,
    )
    clf.fit(X_train, y_train, sample_weight=sw)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    return pred, proba


def format_table(results: list[ModelResult]) -> str:
    headers = ["model", "accuracy", "balanced_acc", "f1_macro", "f1_weighted", "roc_auc_ovr_macro"]
    rows = []
    for r in results:
        rows.append(
            [
                r.name,
                f"{r.accuracy:.3f}",
                f"{r.balanced_accuracy:.3f}",
                f"{r.f1_macro:.3f}",
                f"{r.f1_weighted:.3f}",
                (f"{r.roc_auc_ovr_macro:.3f}" if r.roc_auc_ovr_macro is not None else "n/a"),
            ]
        )

    col_widths = [max(len(h), max(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    sep = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
    body = "\n".join(" | ".join(row[i].ljust(col_widths[i]) for i in range(len(headers))) for row in rows)
    return f"{line}\n{sep}\n{body}"


def rank_models(results: list[ModelResult]) -> list[ModelResult]:
    # Primary: macro-F1 (treat classes equally) for imbalanced stages.
    # Tie-breakers: balanced accuracy, then accuracy, then ROC-AUC (if present).
    def key(r: ModelResult) -> tuple[float, float, float, float]:
        auc = r.roc_auc_ovr_macro if r.roc_auc_ovr_macro is not None else -1.0
        return (r.f1_macro, r.balanced_accuracy, r.accuracy, auc)

    return sorted(results, key=key, reverse=True)


def cross_validate_models(
    X_df: pd.DataFrame,
    y: np.ndarray,
    *,
    class_names: list[str],
    folds: int,
    seed: int,
    models: list[str],
) -> tuple[list[CVResult], list[SkippedModel]]:
    counts = np.bincount(y)
    if folds < 2:
        raise ValueError("folds must be >= 2")
    if counts.size == 0 or int(counts.min()) < folds:
        raise ValueError(
            f"Not enough samples per class for {folds}-fold CV (min per-class count={int(counts.min()) if counts.size else 0})."
        )

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    # metrics[model][metric] -> list[float]
    metrics: dict[str, dict[str, list[float]]] = {}
    skipped: dict[str, SkippedModel] = {}

    def _ensure(model: str) -> dict[str, list[float]]:
        if model not in metrics:
            metrics[model] = {
                "accuracy": [],
                "balanced_accuracy": [],
                "f1_macro": [],
                "f1_weighted": [],
                "roc_auc_ovr_macro": [],
            }
        return metrics[model]

    X_all = X_df.to_numpy(dtype=np.float32)

    enabled = set(models)
    if not enabled:
        raise ValueError("No models selected for CV")

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_all, y), start=1):
        print(f"[CV] Fold {fold_idx}/{folds}...", flush=True)
        fold_t0 = time.perf_counter()
        X_train = X_all[train_idx]
        X_test = X_all[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        if "logreg" in enabled:
            t0 = time.perf_counter()
            pred_lr, proba_lr = train_logreg(X_train, y_train, X_test)
            r_lr = evaluate("logreg", y_test, pred_lr, proba_lr, class_names)
            m = _ensure("logreg")
            m["accuracy"].append(r_lr.accuracy)
            m["balanced_accuracy"].append(r_lr.balanced_accuracy)
            m["f1_macro"].append(r_lr.f1_macro)
            m["f1_weighted"].append(r_lr.f1_weighted)
            if r_lr.roc_auc_ovr_macro is not None:
                m["roc_auc_ovr_macro"].append(r_lr.roc_auc_ovr_macro)
            print(f"  - logreg done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "random_forest" in enabled:
            t0 = time.perf_counter()
            pred_rf, proba_rf = train_random_forest(X_train, y_train, X_test, seed=seed + fold_idx)
            r_rf = evaluate("random_forest", y_test, pred_rf, proba_rf, class_names)
            m = _ensure("random_forest")
            m["accuracy"].append(r_rf.accuracy)
            m["balanced_accuracy"].append(r_rf.balanced_accuracy)
            m["f1_macro"].append(r_rf.f1_macro)
            m["f1_weighted"].append(r_rf.f1_weighted)
            if r_rf.roc_auc_ovr_macro is not None:
                m["roc_auc_ovr_macro"].append(r_rf.roc_auc_ovr_macro)
            print(f"  - random_forest done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "hist_gb" in enabled:
            t0 = time.perf_counter()
            pred_hgb, proba_hgb = train_hist_gb(X_train, y_train, X_test, seed=seed + fold_idx)
            r_hgb = evaluate("hist_gb", y_test, pred_hgb, proba_hgb, class_names)
            m = _ensure("hist_gb")
            m["accuracy"].append(r_hgb.accuracy)
            m["balanced_accuracy"].append(r_hgb.balanced_accuracy)
            m["f1_macro"].append(r_hgb.f1_macro)
            m["f1_weighted"].append(r_hgb.f1_weighted)
            if r_hgb.roc_auc_ovr_macro is not None:
                m["roc_auc_ovr_macro"].append(r_hgb.roc_auc_ovr_macro)
            print(f"  - hist_gb done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "xgboost" in enabled and "xgboost" not in skipped:
            t0 = time.perf_counter()
            xgb = try_train_xgboost(X_train, y_train, X_test, num_class=len(class_names), seed=seed + fold_idx)
            if isinstance(xgb, SkippedModel):
                skipped["xgboost"] = xgb
                print("  - xgboost skipped", flush=True)
            else:
                pred_xgb, proba_xgb = xgb
                r_xgb = evaluate("xgboost", y_test, pred_xgb, proba_xgb, class_names)
                m = _ensure("xgboost")
                m["accuracy"].append(r_xgb.accuracy)
                m["balanced_accuracy"].append(r_xgb.balanced_accuracy)
                m["f1_macro"].append(r_xgb.f1_macro)
                m["f1_weighted"].append(r_xgb.f1_weighted)
                if r_xgb.roc_auc_ovr_macro is not None:
                    m["roc_auc_ovr_macro"].append(r_xgb.roc_auc_ovr_macro)
                print(f"  - xgboost done ({time.perf_counter() - t0:.1f}s)", flush=True)
        # If xgboost was skipped once, don't keep retrying every fold.

        print(f"[CV] Fold {fold_idx}/{folds} finished ({time.perf_counter() - fold_t0:.1f}s)", flush=True)

    cv_results: list[CVResult] = []
    for model_name, m in metrics.items():
        auc_summary: CVMetricSummary | None
        if m["roc_auc_ovr_macro"]:
            auc_summary = _mean_std(m["roc_auc_ovr_macro"])
        else:
            auc_summary = None
        cv_results.append(
            CVResult(
                name=model_name,
                accuracy=_mean_std(m["accuracy"]),
                balanced_accuracy=_mean_std(m["balanced_accuracy"]),
                f1_macro=_mean_std(m["f1_macro"]),
                f1_weighted=_mean_std(m["f1_weighted"]),
                roc_auc_ovr_macro=auc_summary,
            )
        )

    cv_results = rank_models_cv(cv_results)
    return cv_results, list(skipped.values())


def main() -> None:
    p = argparse.ArgumentParser(description="Train and compare multiple models on TCGA-BRCA stage prediction")
    p.add_argument("--counts", type=Path, default=Path("dataset_counts.csv"))
    p.add_argument("--labels", type=Path, default=Path("dataset_labels.csv"))
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--models",
        type=str,
        default="logreg,random_forest,hist_gb,xgboost",
        help="Comma-separated models to run: logreg,random_forest,hist_gb,xgboost",
    )
    p.add_argument(
        "--cv-only",
        action="store_true",
        help="If set, run CV (if enabled) and skip the hold-out split + confusion matrices.",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Optional: run stratified K-fold cross-validation and report mean±std metrics (0 disables).",
    )
    p.add_argument("--max-features", type=int, default=None, help="Optional: pick top-N genes by variance before training")
    p.add_argument("--out-dir", type=Path, default=Path("ml_outputs"))
    p.add_argument("--report", type=Path, default=Path("report.txt"))
    args = p.parse_args()

    X_df, y_str = load_dataset(args.counts, args.labels)
    if args.max_features is not None:
        X_df = top_variance_features(X_df, int(args.max_features))

    models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    allowed = {"logreg", "random_forest", "hist_gb", "xgboost"}
    unknown = [m for m in models if m not in allowed]
    if unknown:
        raise SystemExit(f"Unknown model(s) in --models: {unknown}. Allowed: {sorted(allowed)}")

    le = LabelEncoder()
    y = le.fit_transform(y_str.to_numpy())

    cv_results: list[CVResult] | None = None
    cv_skipped: list[SkippedModel] = []
    cv_error: str | None = None
    if args.cv_folds and int(args.cv_folds) > 1:
        try:
            cv_results, cv_skipped = cross_validate_models(
                X_df,
                y,
                class_names=list(le.classes_),
                folds=int(args.cv_folds),
                seed=int(args.seed),
                models=models,
            )
        except Exception as e:
            cv_error = confirm_short_error(e)

    if args.cv_only:
        # Still write report+metrics, but no holdout artifacts.
        counts = np.bincount(y)
        results_sorted = []
        skipped = []
        y_train = np.array([], dtype=np.int64)
        y_test = np.array([], dtype=np.int64)
        X_train_df = X_df.iloc[0:0]
        X_test_df = X_df.iloc[0:0]
    else:
        counts = np.bincount(y)

        can_stratify = bool(counts.size) and int(counts.min()) >= 2
        stratify = y if can_stratify else None

        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_df, y, test_size=args.test_size, random_state=args.seed, stratify=stratify
        )

        X_train = X_train_df.to_numpy(dtype=np.float32)
        X_test = X_test_df.to_numpy(dtype=np.float32)

        # Model runs
        results: list[ModelResult] = []
        skipped: list[SkippedModel] = []

        enabled = set(models)

        if "logreg" in enabled:
            print("[Holdout] Training logreg...", flush=True)
            t0 = time.perf_counter()
            pred_lr, proba_lr = train_logreg(X_train, y_train, X_test)
            results.append(evaluate("logreg", y_test, pred_lr, proba_lr, list(le.classes_)))
            print(f"[Holdout] logreg done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "random_forest" in enabled:
            print("[Holdout] Training random_forest...", flush=True)
            t0 = time.perf_counter()
            pred_rf, proba_rf = train_random_forest(X_train, y_train, X_test, seed=args.seed)
            results.append(evaluate("random_forest", y_test, pred_rf, proba_rf, list(le.classes_)))
            print(f"[Holdout] random_forest done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "hist_gb" in enabled:
            print("[Holdout] Training hist_gb...", flush=True)
            t0 = time.perf_counter()
            pred_hgb, proba_hgb = train_hist_gb(X_train, y_train, X_test, seed=args.seed)
            results.append(evaluate("hist_gb", y_test, pred_hgb, proba_hgb, list(le.classes_)))
            print(f"[Holdout] hist_gb done ({time.perf_counter() - t0:.1f}s)", flush=True)

        if "xgboost" in enabled:
            print("[Holdout] Training xgboost...", flush=True)
            t0 = time.perf_counter()
            xgb = try_train_xgboost(X_train, y_train, X_test, num_class=len(le.classes_), seed=args.seed)
            if isinstance(xgb, SkippedModel):
                skipped.append(xgb)
                print("[Holdout] xgboost skipped", flush=True)
            else:
                pred_xgb, proba_xgb = xgb
                results.append(evaluate("xgboost", y_test, pred_xgb, proba_xgb, list(le.classes_)))
                print(f"[Holdout] xgboost done ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Save artifacts
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            save_confusion_png(r.confusion, list(le.classes_), args.out_dir / f"confusion_{r.name}.png", f"Confusion: {r.name}")

        # Rank by macro-F1 (more honest with imbalance)
        results_sorted = rank_models(results)

    model_notes = {
        "logreg": {
            "pros": [
                "Strong, fast baseline for high-dimensional gene expression",
                "Interpretable (feature weights); stable training",
                "Works well with standardized numeric features",
            ],
            "cons": [
                "Linear decision boundary; may miss nonlinear biology",
                "Can underperform when classes overlap nonlinearly",
            ],
        },
        "random_forest": {
            "pros": [
                "Nonlinear model; handles interactions automatically",
                "Robust to feature scaling; good out-of-the-box",
                "Provides feature importance (rough signal)",
            ],
            "cons": [
                "Can struggle in extremely high-dimensional sparse/noisy settings",
                "More memory/CPU; can overfit without tuning",
            ],
        },
        "hist_gb": {
            "pros": [
                "Boosted trees often outperform RF on tabular data",
                "Handles nonlinearities and feature interactions",
                "No external dependencies; reasonably fast",
            ],
            "cons": [
                "Less interpretable than LR; needs tuning for best results",
                "Can still be sensitive to label imbalance",
            ],
        },
        "xgboost": {
            "pros": [
                "Usually very strong on tabular data; handles complex nonlinear patterns",
                "Many regularization options; good performance when tuned",
            ],
            "cons": [
                "Extra system dependency on macOS (often requires OpenMP: libomp)",
                "More hyperparameters; can overfit without validation",
            ],
        },
    }

    summary = []
    summary.append("TCGA-BRCA model comparison")
    summary.append("")
    summary.append(f"Dataset: samples={X_df.shape[0]} genes={X_df.shape[1]}")
    if args.cv_only:
        summary.append("Split: skipped (cv-only)")
        summary.append("Stratified: n/a")
    else:
        summary.append(f"Split: train={len(y_train)} test={len(y_test)} test_size={args.test_size}")
        summary.append(f"Stratified: {bool(stratify is not None)}")
    summary.append(f"Classes: {list(le.classes_)}")
    summary.append(f"Class counts (all): { {le.classes_[i]: int(counts[i]) for i in range(len(counts))} }")
    summary.append("")

    if cv_results is not None:
        summary.append(f"Cross-validation: {int(args.cv_folds)}-fold StratifiedKFold (shuffle=True, seed={int(args.seed)})")
        summary.append("CV metrics (mean±std; higher is better):")
        summary.append(format_cv_table(cv_results))
        summary.append("")
        summary.append("CV ranking (1=best; ranked by mean macro-F1)")
        for i, r in enumerate(cv_results, start=1):
            summary.append(
                f"{i}. {r.name} (f1_macro={_format_mean_std(r.f1_macro)}, balanced_acc={_format_mean_std(r.balanced_accuracy)}, accuracy={_format_mean_std(r.accuracy)})"
            )
        summary.append("")
    elif args.cv_folds and int(args.cv_folds) > 1:
        summary.append(f"Cross-validation: requested {int(args.cv_folds)} folds, but CV could not run")
        summary.append(f"CV error: {cv_error if cv_error else 'unknown error'}")
        summary.append("")

    if not args.cv_only:
        summary.append("Metrics (higher is better):")
        summary.append(format_table(results_sorted))
        summary.append("")

        summary.append("Ranking (1=best)")
        for i, r in enumerate(results_sorted, start=1):
            summary.append(
                f"{i}. {r.name} (f1_macro={r.f1_macro:.3f}, balanced_acc={r.balanced_accuracy:.3f}, accuracy={r.accuracy:.3f})"
            )
        summary.append("")

    best = results_sorted[0] if results_sorted else None
    best_cv: CVResult | None = cv_results[0] if cv_results else None
    summary.append("Recommendation")
    if best_cv is not None:
        summary.append(
            f"- Best overall for this project (given class imbalance): {best_cv.name} "
            f"because it has the highest mean macro-F1 under {int(args.cv_folds)}-fold CV."
        )
        if not args.cv_only:
            summary.append("- Hold-out split metrics below are still useful for confusion matrices, but CV is the more stable summary.")
    else:
        if best is not None:
            summary.append(
                f"- Best overall for this project (given class imbalance): {best.name} "
                f"because it has the highest macro-F1 on the held-out {int(args.test_size * 100)}% test set."
            )
        else:
            summary.append("- Best overall: n/a (no holdout run and no CV results)")
    if best is not None and best.name != "logreg":
        summary.append("- Keep `logreg` as your sanity-check baseline (fast + interpretable).")
    summary.append("- Next improvement: tune hyperparameters + consider class-imbalance strategies (weights, thresholds, maybe merging rare stage iv).")
    summary.append("")

    summary.append("How to read this")
    summary.append("- `accuracy` can be misleading with imbalance; prefer `balanced_acc` and `f1_macro`.")
    summary.append("- We rank by `f1_macro` by default (treats each stage equally).")
    summary.append("")

    summary.append("Models used (pros/cons)")
    for key in ["logreg", "random_forest", "hist_gb", "xgboost"]:
        notes = model_notes.get(key)
        if not notes:
            continue
        summary.append(f"- {key} pros: " + "; ".join(notes["pros"]))
        summary.append(f"- {key} cons: " + "; ".join(notes["cons"]))
    summary.append("")
    summary.append("Artifacts:")
    if not args.cv_only:
        for r in results_sorted:
            summary.append(f"- {args.out_dir / f'confusion_{r.name}.png'}")
    summary.append("")

    if skipped:
        summary.append("Skipped models:")
        for s in skipped:
            summary.append(f"- {s.name}: {s.reason}")
        summary.append("")

    if cv_skipped:
        summary.append("CV skipped models:")
        for s in cv_skipped:
            summary.append(f"- {s.name}: {s.reason}")
        summary.append("")

    # Detailed per-model sections
    if not args.cv_only:
        for r in results_sorted:
            summary.append("=" * 60)
            summary.append(f"Model: {r.name}")
            summary.append(f"accuracy={r.accuracy:.3f} balanced_acc={r.balanced_accuracy:.3f} f1_macro={r.f1_macro:.3f} f1_weighted={r.f1_weighted:.3f}")
            summary.append(f"roc_auc_ovr_macro={('n/a' if r.roc_auc_ovr_macro is None else f'{r.roc_auc_ovr_macro:.3f}')}")
            summary.append("Confusion matrix (rows=true, cols=pred):")
            summary.append(str(r.confusion))
            summary.append("Report:")
            summary.append(r.report.strip())
            summary.append("")

    args.report.write_text("\n".join(summary) + "\n", encoding="utf-8")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "samples": int(X_df.shape[0]),
        "genes": int(X_df.shape[1]),
        "test_size": float(args.test_size),
        "seed": int(args.seed),
        "cv_folds": int(args.cv_folds),
        "classes": list(le.classes_),
        "results": [
            {
                "name": r.name,
                "accuracy": r.accuracy,
                "balanced_accuracy": r.balanced_accuracy,
                "f1_macro": r.f1_macro,
                "f1_weighted": r.f1_weighted,
                "roc_auc_ovr_macro": r.roc_auc_ovr_macro,
            }
            for r in results_sorted
        ],
        "cv_results": (
            [
                {
                    "name": r.name,
                    "accuracy": {"mean": r.accuracy.mean, "std": r.accuracy.std},
                    "balanced_accuracy": {"mean": r.balanced_accuracy.mean, "std": r.balanced_accuracy.std},
                    "f1_macro": {"mean": r.f1_macro.mean, "std": r.f1_macro.std},
                    "f1_weighted": {"mean": r.f1_weighted.mean, "std": r.f1_weighted.std},
                    "roc_auc_ovr_macro": (
                        None
                        if r.roc_auc_ovr_macro is None
                        else {"mean": r.roc_auc_ovr_macro.mean, "std": r.roc_auc_ovr_macro.std}
                    ),
                }
                for r in cv_results
            ]
            if cv_results is not None
            else None
        ),
        "cv_error": cv_error,
        "skipped": [{"name": s.name, "reason": s.reason} for s in skipped],
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote report: {args.report}")
    print(f"Wrote metrics: {args.out_dir / 'metrics.json'}")
    print(f"Wrote plots in: {args.out_dir}")


if __name__ == "__main__":
    main()
