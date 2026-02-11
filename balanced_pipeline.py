#!/usr/bin/env python3
"""
TCGA-BRCA Balanced Pipeline
===========================
This pipeline uses clinical.tsv from GDC (instead of XML files) to match
RNA-seq counts with clinical stage labels. Designed for balanced sampling
with 50 samples per stage (Stage I, II, III, IV).

Usage:
    python balanced_pipeline.py --samples-per-stage 50 --top-genes 5000
"""

import re
import time
import argparse
import random
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np


# Default paths for balanced data
BALANCED_DATA_ROOT = Path("balanced_data/rna_seq_data")
CLINICAL_TSV = Path("balanced_data/clinical.tsv")
MANIFEST_PATH = Path("balanced_data/gdc_manifest.2025-12-31.014506.txt")

TCGA_PATIENT_BARCODE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def normalize_stage(text: str | None) -> str | None:
    """Normalize stage string to 'stage i', 'stage ii', 'stage iii', or 'stage iv'."""
    if not text or text == "'--":
        return None
    t = text.strip().lower()
    if not t:
        return None

    # Skip Stage 0 or non-standard stages
    if "stage 0" in t or t == "stage 0":
        return None

    # Roman numerals (handle suffixes like IIA/IIB by checking longest first)
    if "iv" in t:
        return "stage iv"
    if "iii" in t:
        return "stage iii"
    if "ii" in t:
        return "stage ii"
    # Stage I (be careful not to match 'ii' or 'iii')
    if re.search(r"\bstage\s*i[^iv]", t) or t.endswith("stage i") or re.search(r"\bi[ab]?\b", t):
        return "stage i"
    if t == "stage i":
        return "stage i"

    return None


def load_clinical_tsv(clinical_path: Path) -> pd.DataFrame:
    """Load clinical.tsv and extract relevant columns."""
    print(f"Loading clinical data from: {clinical_path}")
    df = pd.read_csv(clinical_path, sep="\t", low_memory=False)
    
    # Key columns we need
    required_cols = ["cases.case_id", "cases.submitter_id", "diagnoses.ajcc_pathologic_stage"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # Select and rename columns
    clinical = df[required_cols].copy()
    clinical.columns = ["case_id", "submitter_id", "pathologic_stage"]
    
    # Normalize stages
    clinical["stage"] = clinical["pathologic_stage"].apply(normalize_stage)
    
    # Drop duplicates (same case_id with different treatments shows up multiple times)
    clinical = clinical.drop_duplicates(subset=["case_id"])
    
    # Filter to only valid stages
    clinical = clinical[clinical["stage"].notna()].copy()
    
    print(f"  Loaded {len(clinical)} unique cases with valid stages")
    print(f"  Stage distribution:")
    print(clinical["stage"].value_counts().to_string(header=False))
    
    return clinical


def load_manifest(manifest_path: Path) -> dict[str, str]:
    """Load manifest file and return {file_id: filename} mapping."""
    print(f"Loading manifest from: {manifest_path}")
    df = pd.read_csv(manifest_path, sep="\t")
    
    mapping = {}
    for _, row in df.iterrows():
        file_id = row["id"]
        filename = row["filename"]
        mapping[file_id] = filename
    
    print(f"  Found {len(mapping)} files in manifest")
    return mapping


def find_rna_files(data_root: Path) -> dict[str, Path]:
    """Find all RNA-seq TSV files, return {file_id: path} mapping."""
    print(f"Scanning for RNA-seq files in: {data_root}")
    
    mapping = {}
    for folder in data_root.iterdir():
        if not folder.is_dir():
            continue
        file_id = folder.name
        # Look for the TSV file inside
        for tsv in folder.glob("*.rna_seq.augmented_star_gene_counts.tsv"):
            mapping[file_id] = tsv
            break
    
    print(f"  Found {len(mapping)} RNA-seq files")
    return mapping


def load_star_counts(tsv_path: Path, count_column: str = "unstranded") -> pd.Series:
    """Load STAR gene counts, filtering out non-gene rows."""
    df = pd.read_csv(tsv_path, sep="\t", comment="#")
    if df.empty:
        return pd.Series(dtype="float64")

    gene_col = df.columns[0]
    chosen = count_column if count_column in df.columns else df.columns[-1]

    df = df[[gene_col, chosen]].copy()
    df.columns = ["gene_id", "count"]

    # Filter out non-gene rows
    gene_ids = df["gene_id"].astype(str)
    df = df[~gene_ids.str.startswith("__")]
    df = df[~gene_ids.str.startswith("N_")]
    df = df.set_index("gene_id")
    
    return df["count"]


def match_samples_from_tsv(
    clinical_path: Path = CLINICAL_TSV,
    data_root: Path = BALANCED_DATA_ROOT,
) -> dict[str, dict]:
    """
    Match RNA-seq files with clinical stage labels using clinical.tsv.
    
    Returns: {submitter_id: {"rna": path, "stage": stage, "case_id": case_id}}
    """
    t0 = time.perf_counter()
    
    # Load clinical data
    clinical = load_clinical_tsv(clinical_path)
    
    # Find RNA files
    rna_files = find_rna_files(data_root)
    
    if not rna_files:
        print("WARNING: No RNA files found. Download may still be in progress.")
        print("Run the download first, then re-run this script.")
        return {}
    
    # The folder names in rna_seq_data ARE the file_ids from the manifest
    # We need to match file_id -> case_id (from clinical.tsv indirectly)
    
    # Actually, the clinical.tsv has case_id (patient UUID), not file_id
    # We need to use the manifest which maps file_id to case_id via the original cart
    # 
    # Simpler approach: The rna file contains a barcode in its content header
    # Or we match by reading the folder structure
    
    # Let me check if there's a mapping available
    # The file_id in manifest corresponds to folder name in rna_seq_data
    # We need to figure out which case_id each file_id belongs to
    
    # Check if we have the cart file with file_id -> case_id mapping
    cart_path = Path("brca_cart.json")
    file_to_case: dict[str, str] = {}
    
    if cart_path.exists():
        import json
        with open(cart_path) as f:
            cart = json.load(f)
        for entry in cart:
            file_id = entry.get("file_id", "")
            cases = entry.get("cases", [])
            if cases and file_id:
                case_id = cases[0].get("case_id", "").lower()
                if case_id:
                    file_to_case[file_id] = case_id
        print(f"  Loaded {len(file_to_case)} file->case mappings from cart")
    
    # Build case_id -> clinical info lookup
    case_to_clinical = {}
    for _, row in clinical.iterrows():
        case_id = row["case_id"].lower()
        case_to_clinical[case_id] = {
            "submitter_id": row["submitter_id"],
            "stage": row["stage"],
        }
    
    # Match RNA files with clinical data
    matched: dict[str, dict] = {}
    unmatched = 0
    
    for file_id, rna_path in rna_files.items():
        case_id = file_to_case.get(file_id)
        if not case_id:
            unmatched += 1
            continue
        
        clin = case_to_clinical.get(case_id)
        if not clin:
            unmatched += 1
            continue
        
        submitter_id = clin["submitter_id"]
        # Avoid duplicates (same patient, multiple files)
        if submitter_id in matched:
            continue
        
        matched[submitter_id] = {
            "rna": str(rna_path),
            "stage": clin["stage"],
            "case_id": case_id,
        }
    
    print(f"\nMatched samples: {len(matched)}")
    if unmatched:
        print(f"Unmatched files: {unmatched}")
    print(f"Match step time: {time.perf_counter() - t0:.1f}s")
    
    # Show stage distribution of matched samples
    stages = [v["stage"] for v in matched.values()]
    stage_counts = pd.Series(stages).value_counts()
    print(f"\nMatched stage distribution:")
    print(stage_counts.to_string())
    
    return matched


def balanced_sample(
    sample_map: dict[str, dict],
    samples_per_stage: int,
    seed: int = 42,
) -> dict[str, dict]:
    """
    Balance the dataset by sampling N samples from each stage.
    
    If a stage has fewer than N samples, all samples from that stage are kept.
    """
    print(f"\nBalancing dataset: {samples_per_stage} samples per stage (seed={seed})")
    
    # Group by stage
    by_stage: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for barcode, info in sample_map.items():
        by_stage[info["stage"]].append((barcode, info))
    
    # Sample from each stage
    random.seed(seed)
    balanced: dict[str, dict] = {}
    
    for stage in sorted(by_stage.keys()):
        items = by_stage[stage]
        n_available = len(items)
        n_sample = min(samples_per_stage, n_available)
        
        if n_available < samples_per_stage:
            print(f"  {stage}: only {n_available} available (taking all)")
        else:
            print(f"  {stage}: sampling {n_sample} from {n_available}")
        
        sampled = random.sample(items, n_sample)
        for barcode, info in sampled:
            balanced[barcode] = info
    
    print(f"\nTotal balanced samples: {len(balanced)}")
    return balanced


def build_dataset(
    sample_map: dict[str, dict],
    out_counts_csv: Path = Path("dataset_counts_balanced.csv"),
    out_labels_csv: Path = Path("dataset_labels_balanced.csv"),
    *,
    count_column: str = "unstranded",
    top_genes: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build count matrix and labels CSV from matched samples."""
    
    items = sorted(sample_map.items(), key=lambda kv: kv[0])
    
    if not items:
        raise RuntimeError("No samples to build dataset from!")
    
    sample_ids = [barcode for barcode, _ in items]
    stages = [info["stage"] for _, info in items]
    rna_paths = [Path(info["rna"]) for _, info in items]
    
    print(f"\nBuilding dataset with {len(items)} samples...")
    
    if top_genes is None:
        # Load all genes
        counts_list = []
        kept_sample_ids = []
        kept_stages = []
        
        for i, (barcode, info) in enumerate(items, start=1):
            if i % 20 == 0:
                print(f"  Loaded counts: {i}/{len(items)} samples...")
            series = load_star_counts(Path(info["rna"]), count_column=count_column)
            if series.empty:
                continue
            series.name = barcode
            counts_list.append(series)
            kept_sample_ids.append(barcode)
            kept_stages.append(info["stage"])
        
        if not counts_list:
            raise RuntimeError("No samples produced count vectors!")
        
        X = pd.concat(counts_list, axis=1).fillna(0)
        sample_ids = kept_sample_ids
        stages = kept_stages
    else:
        # Two-pass: compute variance, then select top genes
        top_genes = int(top_genes)
        print(f"  Selecting top {top_genes} genes by variance...")
        
        ref_index = None
        mean = None
        m2 = None
        n_seen = 0
        
        # Pass 1: compute variance
        for i, rna_path in enumerate(rna_paths, start=1):
            if i % 20 == 0:
                print(f"  Pass 1/2 variance: {i}/{len(rna_paths)} samples...")
            s = load_star_counts(rna_path, count_column=count_column)
            if s.empty:
                continue
            if ref_index is None:
                ref_index = s.index
                mean = np.zeros(len(ref_index), dtype=np.float64)
                m2 = np.zeros(len(ref_index), dtype=np.float64)
            
            x = s.reindex(ref_index, fill_value=0).to_numpy(dtype=np.float64)
            n_seen += 1
            delta = x - mean
            mean += delta / n_seen
            delta2 = x - mean
            m2 += delta * delta2
        
        if n_seen < 2:
            raise RuntimeError("Need at least 2 samples for variance calculation!")
        
        var = m2 / (n_seen - 1)
        k = min(top_genes, len(ref_index))
        top_idx = np.argpartition(var, -k)[-k:]
        top_idx = top_idx[np.argsort(var[top_idx])[::-1]]
        selected_genes = ref_index[top_idx]
        print(f"  Selected {len(selected_genes)} genes")
        
        # Pass 2: build reduced matrix
        counts_list = []
        kept_sample_ids = []
        kept_stages = []
        
        for i, (barcode, info) in enumerate(items, start=1):
            if i % 20 == 0:
                print(f"  Pass 2/2 matrix: {i}/{len(items)} samples...")
            s = load_star_counts(Path(info["rna"]), count_column=count_column)
            if s.empty:
                continue
            s2 = s.reindex(selected_genes, fill_value=0)
            s2.name = barcode
            counts_list.append(s2)
            kept_sample_ids.append(barcode)
            kept_stages.append(info["stage"])
        
        if not counts_list:
            raise RuntimeError("No samples produced count vectors in pass 2!")
        
        X = pd.concat(counts_list, axis=1).fillna(0)
        sample_ids = kept_sample_ids
        stages = kept_stages
    
    # Convert to int if possible
    try:
        X = X.astype("int64")
    except Exception:
        pass
    
    y = pd.Series(stages, index=sample_ids, name="stage")
    labels_df = pd.DataFrame({"sample_id": sample_ids, "stage": stages})
    
    # Save
    X.to_csv(out_counts_csv, index=True)
    labels_df.to_csv(out_labels_csv, index=False)
    
    return X, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TCGA-BRCA Balanced Pipeline: Build balanced dataset from clinical.tsv and RNA-seq files"
    )
    parser.add_argument("--data-root", type=Path, default=BALANCED_DATA_ROOT,
                        help="Path to RNA-seq data folder")
    parser.add_argument("--clinical", type=Path, default=CLINICAL_TSV,
                        help="Path to clinical.tsv")
    parser.add_argument("--counts-out", type=Path, default=Path("dataset_counts_balanced.csv"),
                        help="Output counts CSV")
    parser.add_argument("--labels-out", type=Path, default=Path("dataset_labels_balanced.csv"),
                        help="Output labels CSV")
    parser.add_argument("--count-column", type=str, default="unstranded",
                        help="Count column from STAR TSV")
    parser.add_argument("--top-genes", type=int, default=5000,
                        help="Keep only top-N most variable genes")
    parser.add_argument("--samples-per-stage", type=int, default=None,
                        help="Balance dataset: N samples per stage")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for balanced sampling")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TCGA-BRCA Balanced Pipeline")
    print("=" * 60)
    
    t0 = time.perf_counter()
    
    # Match samples
    sample_map = match_samples_from_tsv(
        clinical_path=args.clinical,
        data_root=args.data_root,
    )
    
    if not sample_map:
        print("\nNo matched samples found. Make sure:")
        print("  1. RNA-seq data is downloaded to balanced_data/rna_seq_data/")
        print("  2. clinical.tsv is in balanced_data/")
        print("  3. brca_cart.json exists (for file_id -> case_id mapping)")
        exit(1)
    
    # Balance if requested
    if args.samples_per_stage:
        sample_map = balanced_sample(sample_map, args.samples_per_stage, seed=args.seed)
    
    # Build dataset
    X, y = build_dataset(
        sample_map,
        out_counts_csv=args.counts_out,
        out_labels_csv=args.labels_out,
        count_column=args.count_column,
        top_genes=args.top_genes,
    )
    
    dt = time.perf_counter() - t0
    
    print("\n" + "=" * 60)
    print(f"Wrote: {args.counts_out}")
    print(f"Wrote: {args.labels_out}")
    print(f"\nCount matrix shape: {X.shape}")
    print(f"Stage distribution:\n{y.value_counts().to_string()}")
    print(f"\nTotal time: {dt/60:.2f} min")
    print("=" * 60)
