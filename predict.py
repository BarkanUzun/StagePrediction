import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load


def load_artifacts(artifacts_dir: Path) -> tuple[object, list[str], list[str]]:
    model_path = artifacts_dir / "model.joblib"
    features_path = artifacts_dir / "features.json"
    classes_path = artifacts_dir / "classes.json"

    missing = [p.name for p in [model_path, features_path, classes_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing artifacts in '{artifacts_dir}': {missing}. "
            "Create them by running: python train_and_save_model.py --out-dir artifacts"
        )

    model = load(model_path)
    features = json.loads(features_path.read_text(encoding="utf-8"))["features"]
    classes = json.loads(classes_path.read_text(encoding="utf-8"))["classes"]
    return model, list(features), list(classes)


def vector_from_counts(counts_csv: Path, *, sample_id: str, features: list[str]) -> np.ndarray:
    # Read as genes x samples; pick one column for sample and only needed genes.
    counts = pd.read_csv(counts_csv, index_col=0)
    if sample_id not in counts.columns:
        raise SystemExit(f"sample_id not found in counts columns: {sample_id}")

    # Ensure feature order matches training.
    v = counts[sample_id]
    v = v.reindex(features).fillna(0.0)
    x = v.to_numpy(dtype=np.float32).reshape(1, -1)
    return x


def main() -> None:
    p = argparse.ArgumentParser(description="Predict tumor stage for a sample using saved artifacts")
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="Directory with model.joblib + features.json + classes.json")
    p.add_argument("--counts", type=Path, default=Path("dataset_counts.csv"))
    p.add_argument("--sample-id", type=str, required=True)
    args = p.parse_args()

    try:
        model, features, classes = load_artifacts(args.artifacts)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    X = vector_from_counts(args.counts, sample_id=args.sample_id, features=features)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = classes[pred_idx]
        print(f"sample_id: {args.sample_id}")
        print(f"predicted_stage: {pred_label}")
        print("probabilities:")
        for cls, p_ in sorted(zip(classes, proba), key=lambda t: t[1], reverse=True):
            print(f"  {cls}: {float(p_):.4f}")
    else:
        pred_idx = int(model.predict(X)[0])
        pred_label = classes[pred_idx]
        print(f"sample_id: {args.sample_id}")
        print(f"predicted_stage: {pred_label}")


if __name__ == "__main__":
    main()
