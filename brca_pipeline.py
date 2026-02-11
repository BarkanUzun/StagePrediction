import json
import re
import time
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import numpy as np

BRCA_ROOT = Path("brca_data")
CART_PATH = Path("brca_cart.json")

TCGA_PATIENT_BARCODE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def _local_tag(tag: str) -> str:
    return tag.split("}")[-1].lower() if tag else ""


def normalize_stage(text: str | None) -> str | None:
    if not text:
        return None
    t = text.strip().lower()
    if not t:
        return None

    # Common formats: "Stage IIA", "stage ii", "STAGE 2"
    t = t.replace("ajcc", " ")
    t = re.sub(r"\s+", " ", t)

    # Numeric stages
    m = re.search(r"\bstage\s*([0-9]+)\b", t)
    if m:
        n = m.group(1)
        if n in {"1", "2", "3", "4"}:
            return f"stage {['', 'i', 'ii', 'iii', 'iv'][int(n)]}"
        return None

    # Roman numerals (handle suffixes like IIA/IIB by checking longest first)
    if "iv" in t:
        return "stage iv"
    if "iii" in t:
        return "stage iii"
    if "ii" in t:
        return "stage ii"
    if re.search(r"\bstage\s*i\b", t) or re.search(r"\bi\b", t):
        return "stage i"

    return None


def extract_barcode_from_clinical_filename(xml_path: Path) -> str | None:
    m = TCGA_PATIENT_BARCODE_RE.search(xml_path.name)
    return m.group(0) if m else None


def extract_patient_uuid_and_barcode_and_stage(xml_path: Path) -> tuple[str | None, str | None, str | None]:
    """Returns (patient_uuid, patient_barcode, stage) from a clinical XML."""
    patient_uuid: str | None = None
    patient_barcode: str | None = extract_barcode_from_clinical_filename(xml_path)
    stage: str | None = None

    # Speed: stream parse and early-exit once we have all fields.
    try:
        for event, elem in ET.iterparse(xml_path, events=("end",)):
            tag = _local_tag(elem.tag)
            if tag not in {
                "bcr_patient_uuid",
                "bcr_patient_barcode",
                "pathologic_stage",
                "ajcc_pathologic_tumor_stage",
            } and "pathologic_stage" not in tag and "stage" not in tag:
                elem.clear()
                continue

            text = (elem.text or "").strip()
            if not text:
                elem.clear()
                continue

            if tag == "bcr_patient_uuid":
                patient_uuid = text.lower()
            elif tag == "bcr_patient_barcode":
                m = TCGA_PATIENT_BARCODE_RE.search(text)
                if m:
                    patient_barcode = m.group(0)
            elif stage is None and (tag in {"pathologic_stage", "ajcc_pathologic_tumor_stage"} or "pathologic_stage" in tag or "stage" in tag):
                stage = normalize_stage(text) or stage

            elem.clear()
            if patient_uuid and patient_barcode and stage:
                break
    except Exception:
        return None, None, None

    return patient_uuid, patient_barcode, stage


def load_star_counts(tsv_path: Path, count_column: str = "unstranded") -> pd.Series:
    """Loads STAR gene count TSV into a pandas Series.

    Default count column is "unstranded" (raw counts). Falls back to the last column.
    """
    df = pd.read_csv(tsv_path, sep="\t", comment="#")
    if df.empty:
        return pd.Series(dtype="float64")

    gene_col = df.columns[0]
    chosen = count_column if count_column in df.columns else df.columns[-1]

    df = df[[gene_col, chosen]].copy()
    df.columns = ["gene_id", "count"]

    gene_ids = df["gene_id"].astype(str)
    df = df[~gene_ids.str.startswith("__")]
    df = df[~gene_ids.str.startswith("N_")]
    df = df.set_index("gene_id")
    return df["count"]


def load_rna_file_to_case_id(cart_path: Path) -> dict[str, str]:
    """Build {rna_file_name: case_id} from `brca_cart.json`."""
    with cart_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    mapping: dict[str, str] = {}
    for entry in data:
        file_name = entry.get("file_name")
        if not file_name or not isinstance(file_name, str):
            continue
        if not file_name.endswith(".rna_seq.augmented_star_gene_counts.tsv"):
            continue

        cases = entry.get("cases") or []
        if not cases or not isinstance(cases, list):
            continue

        case_id = cases[0].get("case_id") if isinstance(cases[0], dict) else None
        if not case_id or not isinstance(case_id, str):
            continue

        mapping[file_name] = case_id.lower()

    return mapping


def extract_barcode_from_rna_path(rna_path: Path, rna_file_to_case_id: dict[str, str], clinical_by_case_id: dict[str, dict]) -> str | None:
    """Extract TCGA patient barcode for an RNA TSV using cart metadata + clinical XML.

    RNA filenames in this dataset are UUID-based (no TCGA barcode). We map:
      RNA file_name -> case_id (from brca_cart.json) -> patient_barcode (from clinical XML)
    """
    case_id = rna_file_to_case_id.get(rna_path.name)
    if not case_id:
        return None
    clin = clinical_by_case_id.get(case_id)
    if not clin:
        return None
    return clin.get("barcode")


def collect_clinical_by_case_id(brca_root: Path, *, max_files: int | None = None, progress_every: int = 100) -> dict[str, dict]:
    """Collect clinical XMLs keyed by patient UUID (case_id)."""
    out: dict[str, dict] = {}
    n = 0
    kept = 0
    for xml_path in brca_root.rglob("nationwidechildrens.org_clinical.*.xml"):
        n += 1
        if max_files is not None and n > max_files:
            break
        if progress_every and (n % progress_every == 0):
            print(f"  Clinical parsed: {n} files…")

        patient_uuid, barcode, stage = extract_patient_uuid_and_barcode_and_stage(xml_path)
        if not patient_uuid or not barcode or not stage:
            continue

        out[patient_uuid.lower()] = {
            "barcode": barcode,
            "xml": str(xml_path),
            "stage": stage,
        }
        kept += 1

    print(f"  Clinical kept: {kept} (from {n} files)")
    return out


def collect_rna_by_case_id(
    brca_root: Path,
    rna_file_to_case_id: dict[str, str],
    *,
    max_files: int | None = None,
    progress_every: int = 200,
) -> dict[str, str]:
    """Collect RNA count TSVs keyed by case_id (patient UUID)."""
    out: dict[str, str] = {}
    n = 0
    for tsv_path in brca_root.rglob("*.rna_seq.augmented_star_gene_counts.tsv"):
        n += 1
        if max_files is not None and n > max_files:
            break
        if progress_every and (n % progress_every == 0):
            print(f"  RNA indexed: {n} files…")
        case_id = rna_file_to_case_id.get(tsv_path.name)
        if not case_id:
            continue
        # If multiple files map to the same case_id, keep the first.
        out.setdefault(case_id, str(tsv_path))
    print(f"  RNA kept: {len(out)} (from {n} files)")
    return out


def match_samples(
    brca_root: Path = BRCA_ROOT,
    cart_path: Path = CART_PATH,
    *,
    max_clinical_files: int | None = None,
    max_rna_files: int | None = None,
) -> dict[str, dict]:
    """Build {TCGA-XX-XXXX: {rna, xml, stage}} mapping."""
    if not cart_path.exists():
        raise FileNotFoundError(f"Missing cart file: {cart_path}")

    t0 = time.perf_counter()
    rna_file_to_case_id = load_rna_file_to_case_id(cart_path)
    print(f"Cart RNA entries: {len(rna_file_to_case_id)}")

    clinical_by_case_id = collect_clinical_by_case_id(brca_root, max_files=max_clinical_files)
    rna_by_case_id = collect_rna_by_case_id(brca_root, rna_file_to_case_id, max_files=max_rna_files)

    matched_case_ids = sorted(set(rna_by_case_id) & set(clinical_by_case_id))
    mapping: dict[str, dict] = {}

    dup = 0
    for case_id in matched_case_ids:
        clin = clinical_by_case_id[case_id]
        barcode = clin["barcode"]
        if barcode in mapping:
            dup += 1
            continue
        mapping[barcode] = {
            "rna": rna_by_case_id[case_id],
            "xml": clin["xml"],
            "stage": clin["stage"],
        }

    print(f"RNA samples found: {len(rna_by_case_id)}")
    print(f"Clinical samples found: {len(clinical_by_case_id)}")
    print(f"Matched case_ids: {len(matched_case_ids)}")
    if dup:
        print(f"Warning: skipped {dup} duplicate barcodes")

    print(f"Match step time: {time.perf_counter() - t0:.1f}s")

    return mapping


def build_dataset(
    sample_map: dict[str, dict],
    out_counts_csv: Path = Path("dataset_counts.csv"),
    out_labels_csv: Path = Path("dataset_labels.csv"),
    *,
    count_column: str = "unstranded",
    limit: int | None = None,
    top_genes: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build and write dataset CSVs.

    - dataset_counts.csv: genes x samples count matrix
    - dataset_labels.csv: sample_id -> stage label
    """
    items = sorted(sample_map.items(), key=lambda kv: kv[0])
    if limit is not None:
        items = items[:limit]

    sample_ids: list[str] = [barcode for barcode, _ in items]
    stages: list[str] = [info["stage"] for _, info in items]
    rna_paths: list[Path] = [Path(info["rna"]) for _, info in items]

    if not rna_paths:
        raise RuntimeError("No matched samples to build.")

    if top_genes is None:
        counts_list: list[pd.Series] = []
        kept_sample_ids: list[str] = []
        kept_stages: list[str] = []
        for i, (barcode, info) in enumerate(items, start=1):
            if i % 50 == 0:
                print(f"  Loaded counts: {i}/{len(items)} samples…")
            series = load_star_counts(Path(info["rna"]), count_column=count_column)
            if series.empty:
                continue
            series.name = barcode
            counts_list.append(series)
            kept_sample_ids.append(barcode)
            kept_stages.append(info["stage"])

        if not counts_list:
            raise RuntimeError("No matched samples produced a count vector.")

        X = pd.concat(counts_list, axis=1).fillna(0)
        sample_ids = kept_sample_ids
        stages = kept_stages
    else:
        # Two-pass to avoid building a huge matrix:
        # 1) compute per-gene variance across samples
        # 2) rebuild matrix using only top-N variable genes
        top_genes = int(top_genes)
        if top_genes <= 0:
            raise ValueError("top_genes must be a positive integer")

        ref_index: pd.Index | None = None
        mean: np.ndarray | None = None
        m2: np.ndarray | None = None
        n_seen = 0

        for i, rna_path in enumerate(rna_paths, start=1):
            if i % 50 == 0:
                print(f"  Pass 1/2 variance: {i}/{len(rna_paths)} samples…")
            s = load_star_counts(rna_path, count_column=count_column)
            if s.empty:
                continue
            if ref_index is None:
                ref_index = s.index
                mean = np.zeros(len(ref_index), dtype=np.float64)
                m2 = np.zeros(len(ref_index), dtype=np.float64)

            assert ref_index is not None and mean is not None and m2 is not None
            x = s.reindex(ref_index, fill_value=0).to_numpy(dtype=np.float64)
            n_seen += 1
            delta = x - mean
            mean += delta / n_seen
            delta2 = x - mean
            m2 += delta * delta2

        if ref_index is None or mean is None or m2 is None or n_seen == 0:
            raise RuntimeError("No samples produced counts during variance pass.")

        if n_seen < 2:
            raise RuntimeError("Need at least 2 samples to compute variance for top_genes selection.")

        var = m2 / (n_seen - 1)
        k = min(top_genes, len(ref_index))
        top_idx = np.argpartition(var, -k)[-k:]
        # stable-ish ordering by descending variance
        top_idx = top_idx[np.argsort(var[top_idx])[::-1]]
        selected_genes = ref_index[top_idx]
        print(f"Selected top genes: {len(selected_genes)} (from {len(ref_index)})")

        # Pass 2: build reduced matrix
        counts_list2: list[pd.Series] = []
        kept_sample_ids2: list[str] = []
        kept_stages2: list[str] = []
        for i, (barcode, info) in enumerate(items, start=1):
            if i % 50 == 0:
                print(f"  Pass 2/2 matrix: {i}/{len(items)} samples…")
            s = load_star_counts(Path(info["rna"]), count_column=count_column)
            if s.empty:
                continue
            s2 = s.reindex(selected_genes, fill_value=0)
            s2.name = barcode
            counts_list2.append(s2)
            kept_sample_ids2.append(barcode)
            kept_stages2.append(info["stage"])

        if not counts_list2:
            raise RuntimeError("No matched samples produced a count vector in pass 2.")

        X = pd.concat(counts_list2, axis=1).fillna(0)
        sample_ids = kept_sample_ids2
        stages = kept_stages2

    # keep ints if possible
    try:
        X = X.astype("int64")
    except Exception:
        pass

    y = pd.Series(stages, index=sample_ids, name="stage")
    labels_df = pd.DataFrame({"sample_id": sample_ids, "stage": stages})

    X.to_csv(out_counts_csv, index=True)
    labels_df.to_csv(out_labels_csv, index=False)

    return X, y


#########################################
# MAIN
#########################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TCGA-BRCA: match RNA counts to clinical stages and build ML-ready CSVs")
    parser.add_argument("--root", type=Path, default=BRCA_ROOT, help="Path to brca_data directory")
    parser.add_argument("--cart", type=Path, default=CART_PATH, help="Path to brca_cart.json")
    parser.add_argument("--counts-out", type=Path, default=Path("dataset_counts.csv"), help="Output counts CSV")
    parser.add_argument("--labels-out", type=Path, default=Path("dataset_labels.csv"), help="Output labels CSV")
    parser.add_argument("--count-column", type=str, default="unstranded", help="Count column to use from STAR TSV")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of matched samples to build (for quick tests)")
    parser.add_argument("--top-genes", type=int, default=None, help="Optional: keep only top-N most variable genes (recommended for ML)")
    parser.add_argument("--max-clinical-files", type=int, default=None, help="Debug: only parse first N clinical XML files")
    parser.add_argument("--max-rna-files", type=int, default=None, help="Debug: only index first N RNA TSV files")
    args = parser.parse_args()

    print("Scanning BRCA dataset…")
    t0 = time.perf_counter()
    sample_map = match_samples(
        args.root,
        args.cart,
        max_clinical_files=args.max_clinical_files,
        max_rna_files=args.max_rna_files,
    )
    print(f"Valid matched barcodes: {len(sample_map)}")
    if sample_map:
        first = next(iter(sample_map.items()))
        print(f"Example match: {first[0]} -> stage={first[1]['stage']}")

    X, y = build_dataset(
        sample_map,
        out_counts_csv=args.counts_out,
        out_labels_csv=args.labels_out,
        count_column=args.count_column,
        limit=args.limit,
        top_genes=args.top_genes,
    )

    dt = time.perf_counter() - t0
    print(f"\nWrote: {args.counts_out}")
    print(f"Wrote: {args.labels_out}")
    print(f"\nCount matrix shape: {X.shape}")
    print(f"Stage distribution:\n{y.value_counts()}")
    print(f"Total time: {dt/60:.2f} min")