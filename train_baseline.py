import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_dataset(counts_csv: Path, labels_csv: Path) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.read_csv(counts_csv, index_col=0)
    labels = pd.read_csv(labels_csv)
    y = labels.set_index("sample_id")["stage"]

    # Align to intersection
    common = [c for c in X.columns if c in y.index]
    X = X[common]
    y = y.loc[common]

    # samples x features
    X = X.T
    return X, y


def analyze_proteins(X: pd.DataFrame, y: pd.Series, output_path: Path) -> None:
    """
    Analyze proteins by calculating their mean and ratios for each stage.
    Save the top 50 proteins with the highest ratios for each stage.

    Args:
        X (pd.DataFrame): Protein expression data (samples x proteins).
        y (pd.Series): Corresponding stages for each sample.
        output_path (Path): Path to save the analysis results.
    """
    results = []

    # Iterate over each unique stage
    for stage in y.unique():
        stage_samples = X[y == stage]  # Subset samples for the current stage
        mean_expression = stage_samples.mean(axis=0)  # Mean expression per protein

        # Calculate ratios of each protein to others
        ratios = mean_expression / mean_expression.mean()
        top_proteins = ratios.nlargest(50)  # Select top 50 proteins by ratio

        # Store results
        for protein, ratio in top_proteins.items():
            results.append({"stage": stage, "protein": protein, "ratio": ratio})

    # Convert results to DataFrame and save
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"Protein analysis saved to {output_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Baseline stage classifier from dataset_counts.csv + dataset_labels.csv")
    p.add_argument("--counts", type=Path, default=Path("dataset_counts.csv"))
    p.add_argument("--labels", type=Path, default=Path("dataset_labels.csv"))
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-features", type=int, default=5000, help="Use top-N genes by variance (speed + regularization)")
    p.add_argument("--report-out", type=Path, default=None, help="Optional: write a text report to this path")
    p.add_argument(
        "--protein-analysis-out",
        type=Path,
        default=Path("protein_analysis.csv"),
        help="Write stage-wise top proteins (ratio) CSV to this path",
    )
    args = p.parse_args()

    X, y_str = load_dataset(args.counts, args.labels)

    # Optional: pick top genes by variance
    if args.max_features is not None and X.shape[1] > args.max_features:
        var = X.var(axis=0).to_numpy()
        top_idx = np.argsort(var)[::-1][: args.max_features]
        X = X.iloc[:, top_idx]

    le = LabelEncoder()
    y = le.fit_transform(y_str.to_numpy())

    # Stratification needs at least 2 samples per class.
    class_counts = np.bincount(y)
    can_stratify = bool(class_counts.size) and int(class_counts.min()) >= 2
    stratify = y if can_stratify else None
    if not can_stratify:
        print(
            "Warning: dataset too small/imbalanced for stratified split "
            f"(min class count={int(class_counts.min()) if class_counts.size else 0}). "
            "Proceeding without stratify."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=stratify
    )

    # Numeric matrix already, but keep a robust pipeline.
    numeric_cols = list(X.columns)
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric_cols,
            )
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None,
        solver="lbfgs",
    )

    model = Pipeline(steps=[("pre", pre), ("clf", clf)])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    all_labels = list(range(len(le.classes_)))

    def _counts(arr: np.ndarray) -> dict[str, int]:
        c = np.bincount(arr, minlength=len(le.classes_))
        return {le.classes_[i]: int(c[i]) for i in range(len(le.classes_))}

    cm = confusion_matrix(y_test, pred, labels=all_labels)
    report = classification_report(y_test, pred, labels=all_labels, target_names=le.classes_, zero_division=0)

    summary_lines = [
        f"Samples: {X.shape[0]} | Genes: {X.shape[1]}",
        f"Split: train={len(y_train)} test={len(y_test)} (test_size={args.test_size})",
        f"Stratified: {bool(stratify is not None)}",
        f"Class counts (all):  {_counts(y)}",
        f"Class counts (train): {_counts(y_train)}",
        f"Class counts (test):  {_counts(y_test)}",
        f"Accuracy: {acc:.3f}",
        "",
        "Confusion matrix (rows=true, cols=pred):",
        str(cm),
        "",
        "Report:",
        report,
    ]

    print("\n".join(summary_lines))

    if args.report_out is not None:
        args.report_out.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        print(f"\nWrote report: {args.report_out}")

    # Perform protein analysis
    analyze_proteins(X, y_str, args.protein_analysis_out)


if __name__ == "__main__":
    main()
