# Cancer Stage Prediction from TCGA-BRCA RNA-seq

Applied bioinformatics + machine learning project for multiclass breast cancer stage prediction using TCGA-BRCA gene expression data.

## Project Type
- Bioinformatics pipeline (clinical + RNA-seq parsing)
- Supervised multiclass machine learning
- Streamlit demo app for inference

## What This Repository Does
- Parses TCGA-BRCA clinical XML and RNA-seq count files
- Builds training-ready datasets (`sample x gene` + stage labels)
- Trains and compares multiple models:
  - Logistic Regression
  - Random Forest
  - Histogram Gradient Boosting
  - XGBoost (optional dependency)
- Supports stratified cross-validation and holdout evaluation
- Exports model artifacts for CLI and Streamlit predictions

## Repository Structure
- `brca_pipeline.py`: Build `dataset_counts.csv` and `dataset_labels.csv` from raw BRCA files
- `balanced_pipeline.py`: Build balanced-stage dataset variants
- `compare_models.py`: Train/evaluate models, create reports and confusion matrices
- `train_and_save_model.py`: Train one selected model and export artifacts
- `predict.py`: CLI prediction for a single sample ID
- `app_streamlit.py`: Minimal UI for prediction and probability visualization
- `train_baseline.py`: Baseline training and feature-level reporting
- `protein_report.py`: Report generator for protein analysis outputs
- `requirements.txt`: Python dependencies
- `example_clinical.xml`, `example_counts.tsv`: Small example inputs

## Tech Stack
- Python
- NumPy, Pandas
- scikit-learn
- XGBoost (optional)
- Matplotlib
- Joblib
- Streamlit

## Quick Start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1) Build Dataset (from local BRCA files)
```bash
python brca_pipeline.py \
  --root brca_data \
  --cart brca_cart.json \
  --counts-out dataset_counts.csv \
  --labels-out dataset_labels.csv
```

## 2) Compare Models
Holdout + optional CV:
```bash
python compare_models.py \
  --counts dataset_counts.csv \
  --labels dataset_labels.csv \
  --cv-folds 5 \
  --seed 42 \
  --report report.txt \
  --out-dir ml_outputs
```

Faster run (fewer models):
```bash
python compare_models.py --models logreg,hist_gb --cv-folds 5
```

## 3) Train and Save Deployment Artifacts
```bash
python train_and_save_model.py \
  --model logreg \
  --max-features 5000 \
  --out-dir artifacts
```

Artifacts include:
- `model.joblib`
- `features.json`
- `classes.json`
- `metadata.json`

## 4) Predict a Sample from CLI
```bash
python predict.py \
  --artifacts artifacts \
  --counts dataset_counts.csv \
  --sample-id "TCGA-XX-XXXX"
```

## 5) Run Streamlit Demo
```bash
streamlit run app_streamlit.py
```

## Notes
- This repository is for research/education.
- It is not a clinical decision-support system.
- Raw TCGA files, local environments, and generated outputs are gitignored by default.

## Suggested GitHub Topics
`bioinformatics`, `machine-learning`, `cancer-stage-prediction`, `tcga`, `rna-seq`, `scikit-learn`, `xgboost`, `streamlit`
