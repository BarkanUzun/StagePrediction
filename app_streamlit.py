import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load


def load_artifacts(artifacts_dir: Path):
    model = load(artifacts_dir / "model.joblib")
    features = json.loads((artifacts_dir / "features.json").read_text(encoding="utf-8"))["features"]
    classes = json.loads((artifacts_dir / "classes.json").read_text(encoding="utf-8"))["classes"]
    return model, list(features), list(classes)


def try_load_sample_split(artifacts_dir: Path) -> tuple[set[str], set[str]]:
    train_path = artifacts_dir / "train_sample_ids.json"
    holdout_path = artifacts_dir / "holdout_sample_ids.json"
    if not train_path.exists() or not holdout_path.exists():
        return set(), set()
    train_ids = set(json.loads(train_path.read_text(encoding="utf-8")).get("sample_ids", []))
    holdout_ids = set(json.loads(holdout_path.read_text(encoding="utf-8")).get("sample_ids", []))
    return train_ids, holdout_ids


def vector_from_counts(counts_df: pd.DataFrame, *, sample_id: str, features: list[str]) -> np.ndarray:
    if sample_id not in counts_df.columns:
        raise KeyError(sample_id)
    v = counts_df[sample_id].reindex(features).fillna(0.0)
    return v.to_numpy(dtype=np.float32).reshape(1, -1)


def vector_from_uploaded_table(df: pd.DataFrame, *, gene_col: str, value_col: str, features: list[str]) -> np.ndarray:
    gene = df[gene_col].astype(str)
    values = pd.to_numeric(df[value_col], errors="coerce").fillna(0.0)

    s = pd.Series(values.to_numpy(dtype=np.float32), index=gene.to_list())
    s = s.groupby(level=0).sum()
    s = s.reindex(features).fillna(0.0)
    return s.to_numpy(dtype=np.float32).reshape(1, -1)


st.set_page_config(page_title="BRCA Stage Demo", layout="centered")

st.title("BRCA Tumor Stage Prediction (Demo)")
st.caption("Pick an existing sample or upload a single-sample counts file.")

artifacts_dir = Path(st.sidebar.text_input("Artifacts dir", value="artifacts"))
counts_path = Path(st.sidebar.text_input("Counts CSV", value="dataset_counts.csv"))
labels_path = Path(st.sidebar.text_input("Labels CSV", value="dataset_labels.csv"))

if not artifacts_dir.exists():
    st.warning("Artifacts directory not found. Run train_and_save_model.py first.")
    st.stop()

try:
    model, features, classes = load_artifacts(artifacts_dir)
except Exception as e:
    st.error(f"Failed to load artifacts: {e}")
    st.stop()

train_ids, holdout_ids = try_load_sample_split(artifacts_dir)
has_holdout = len(holdout_ids) > 0

try:
    labels_df = pd.read_csv(labels_path)
    sample_ids = labels_df["sample_id"].astype(str).tolist()
except Exception as e:
    st.error(f"Failed to read labels: {e}")
    st.stop()

try:
    counts_df = pd.read_csv(counts_path, index_col=0)
except Exception as e:
    st.error(f"Failed to read counts: {e}")
    st.stop()

mode = st.radio("Input", options=["Use existing sample", "Upload counts file"], horizontal=True)

col1, col2 = st.columns(2)

if mode == "Use existing sample":
    only_unseen = False
    if has_holdout:
        only_unseen = st.checkbox("Only unseen (holdout) samples", value=True)

    if only_unseen and has_holdout:
        picker_ids = [s for s in sample_ids if s in holdout_ids]
        if not picker_ids:
            st.warning("No holdout samples found in labels file for these artifacts.")
            picker_ids = sample_ids
    else:
        picker_ids = sample_ids

    sample_id = st.selectbox("Sample", options=picker_ids)

    true_stage = None
    row = labels_df[labels_df["sample_id"].astype(str) == str(sample_id)]
    if not row.empty:
        true_stage = str(row.iloc[0]["stage"])

    with col1:
        st.metric("True stage (label)", true_stage if true_stage is not None else "n/a")

    split = "unknown"
    if sample_id in holdout_ids:
        split = "holdout (unseen)"
    elif sample_id in train_ids:
        split = "train (seen)"
    with col2:
        st.metric("Split", split)

    if st.button("Predict"):
        try:
            X = vector_from_counts(counts_df, sample_id=str(sample_id), features=features)
        except Exception as e:
            st.error(f"Failed to build feature vector: {e}")
            st.stop()

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            pred_idx = int(np.argmax(proba))
            pred_label = classes[pred_idx]

            with col2:
                st.metric("Predicted stage", pred_label)

            proba_df = pd.DataFrame({"stage": classes, "probability": [float(x) for x in proba]}).sort_values(
                "probability", ascending=False
            )
            st.bar_chart(proba_df.set_index("stage"))
        else:
            pred_idx = int(model.predict(X)[0])
            pred_label = classes[pred_idx]
            with col2:
                st.metric("Predicted stage", pred_label)

else:
    uploaded = st.file_uploader("Upload a single-sample counts file (.tsv or .csv)", type=["tsv", "csv", "txt"])
    with col1:
        st.metric("True stage (label)", "n/a")

    if uploaded is not None:
        name = uploaded.name.lower()
        sep = "\t" if name.endswith(".tsv") or name.endswith(".txt") else ","
        try:
            df = pd.read_csv(uploaded, sep=sep)
        except Exception as e:
            st.error(f"Failed to read uploaded file: {e}")
            st.stop()

        if df.shape[1] < 2:
            st.error("Uploaded file must have at least 2 columns (gene id + value).")
            st.stop()

        # Guess columns; user can override.
        cols = list(df.columns)
        default_gene = None
        for c in cols:
            if str(c).lower() in {"gene", "gene_id", "geneid", "id", "name"}:
                default_gene = c
                break
        if default_gene is None:
            default_gene = cols[0]

        numeric_candidates = [c for c in cols if c != default_gene]
        default_val = None
        preferred = ["unstranded", "count", "counts", "value"]
        for p in preferred:
            for c in numeric_candidates:
                if str(c).lower() == p:
                    default_val = c
                    break
            if default_val is not None:
                break
        if default_val is None:
            default_val = numeric_candidates[0]

        gene_col = st.selectbox("Gene column", options=cols, index=cols.index(default_gene))
        value_col = st.selectbox("Value column", options=cols, index=cols.index(default_val))

        st.write("Preview:")
        st.dataframe(df.head(10), use_container_width=True)

        if st.button("Predict"):
            try:
                X = vector_from_uploaded_table(df, gene_col=gene_col, value_col=value_col, features=features)
            except Exception as e:
                st.error(f"Failed to build feature vector: {e}")
                st.stop()

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                pred_idx = int(np.argmax(proba))
                pred_label = classes[pred_idx]
                with col2:
                    st.metric("Predicted stage", pred_label)

                proba_df = pd.DataFrame({"stage": classes, "probability": [float(x) for x in proba]}).sort_values(
                    "probability", ascending=False
                )
                st.bar_chart(proba_df.set_index("stage"))
            else:
                pred_idx = int(model.predict(X)[0])
                pred_label = classes[pred_idx]
                with col2:
                    st.metric("Predicted stage", pred_label)
