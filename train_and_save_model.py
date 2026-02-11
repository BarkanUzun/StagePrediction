import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


def load_dataset(counts_csv: Path, labels_csv: Path) -> tuple[pd.DataFrame, pd.Series]:
    # counts: genes x samples -> transpose to samples x genes
    X = pd.read_csv(counts_csv, index_col=0).T
    labels = pd.read_csv(labels_csv)
    y = labels.set_index("sample_id")["stage"]

    common = [idx for idx in X.index if idx in y.index]
    X = X.loc[common]
    y = y.loc[common]
    return X, y


def top_variance_features(X: pd.DataFrame, k: int | None) -> pd.DataFrame:
    if k is None or k <= 0 or k >= X.shape[1]:
        return X
    var = X.var(axis=0)
    cols = var.nlargest(int(k)).index
    return X[cols]


def class_weights_from_y(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y)
    weights: dict[int, float] = {}
    n = len(y)
    for cls, c in enumerate(counts):
        if c == 0:
            continue
        weights[cls] = n / (len(counts) * c)
    return weights


def sample_weights_from_y(y: np.ndarray) -> np.ndarray:
    cw = class_weights_from_y(y)
    return np.array([cw[int(v)] for v in y], dtype=np.float64)


def build_model(model_name: str, *, seed: int, num_class: int) -> object:
    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler(with_mean=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        solver="lbfgs",
                        n_jobs=None,
                    ),
                ),
            ]
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=600,
            random_state=seed,
            n_jobs=8,
            class_weight="balanced_subsample",
            max_features="sqrt",
        )

    if model_name == "hist_gb":
        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=6,
            max_iter=300,
            random_state=seed,
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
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

    raise ValueError(f"Unknown model: {model_name}")


def fit_model(model: object, model_name: str, X: np.ndarray, y: np.ndarray) -> object:
    if model_name in {"hist_gb", "xgboost"}:
        sw = sample_weights_from_y(y)
        model.fit(X, y, sample_weight=sw)
        return model

    model.fit(X, y)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Train a model on the full dataset and save artifacts for prediction/UI")
    p.add_argument("--counts", type=Path, default=Path("dataset_counts.csv"))
    p.add_argument("--labels", type=Path, default=Path("dataset_labels.csv"))
    p.add_argument("--model", type=str, default="logreg", choices=["logreg", "random_forest", "hist_gb", "xgboost"])
    p.add_argument("--max-features", type=int, default=5000, help="Top-N genes by variance (default: 5000)")
    p.add_argument(
        "--holdout-size",
        type=float,
        default=0.0,
        help="Optional: fraction of samples to hold out as unseen test set (default: 0.0 = train on all).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = p.parse_args()

    t0 = time.perf_counter()
    X_df, y_str = load_dataset(args.counts, args.labels)
    X_df = top_variance_features(X_df, int(args.max_features) if args.max_features is not None else None)

    le = LabelEncoder()
    y = le.fit_transform(y_str.to_numpy())

    sample_ids = X_df.index.astype(str).to_numpy()

    holdout_size = float(args.holdout_size)
    if holdout_size < 0.0 or holdout_size >= 1.0:
        raise SystemExit("--holdout-size must be in [0.0, 1.0).")

    if holdout_size > 0.0:
        counts = np.bincount(y)
        can_stratify = bool(counts.size) and int(counts.min()) >= 2
        stratify = y if can_stratify else None

        X_train_df, X_holdout_df, y_train, y_holdout, ids_train, ids_holdout = train_test_split(
            X_df,
            y,
            sample_ids,
            test_size=holdout_size,
            random_state=int(args.seed),
            stratify=stratify,
        )
        X_train = X_train_df.to_numpy(dtype=np.float32)
        y_fit = y_train
    else:
        X_train = X_df.to_numpy(dtype=np.float32)
        y_fit = y
        ids_train = sample_ids
        ids_holdout = np.array([], dtype=str)

    model = build_model(args.model, seed=int(args.seed), num_class=len(le.classes_))
    model = fit_model(model, args.model, X_train, y_fit)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.out_dir / "model.joblib"
    dump(model, model_path)

    features_path = args.out_dir / "features.json"
    features_path.write_text(json.dumps({"features": list(X_df.columns)}, indent=2) + "\n", encoding="utf-8")

    classes_path = args.out_dir / "classes.json"
    classes_path.write_text(json.dumps({"classes": list(le.classes_)}, indent=2) + "\n", encoding="utf-8")

    (args.out_dir / "train_sample_ids.json").write_text(
        json.dumps({"sample_ids": [str(x) for x in ids_train]}, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "holdout_sample_ids.json").write_text(
        json.dumps({"sample_ids": [str(x) for x in ids_holdout]}, indent=2) + "\n", encoding="utf-8"
    )

    meta = {
        "model": str(args.model),
        "seed": int(args.seed),
        "samples": int(X_df.shape[0]),
        "genes": int(X_df.shape[1]),
        "counts_csv": str(args.counts),
        "labels_csv": str(args.labels),
        "max_features": int(args.max_features) if args.max_features is not None else None,
        "holdout_size": float(holdout_size),
        "train_samples": int(len(ids_train)),
        "holdout_samples": int(len(ids_holdout)),
        "trained_seconds": float(time.perf_counter() - t0),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote: {model_path}")
    print(f"Wrote: {features_path}")
    print(f"Wrote: {classes_path}")
    print(f"Wrote: {args.out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
