import argparse
from pathlib import Path

import pandas as pd


def _stage_sort_key(stage: str) -> tuple[int, str]:
    s = str(stage).strip().lower()
    mapping = {
        "stage i": 1,
        "stage ii": 2,
        "stage iii": 3,
        "stage iv": 4,
    }
    return (mapping.get(s, 999), s)


def build_report(df: pd.DataFrame, *, top_n: int) -> str:
    df = df.copy()
    df["stage"] = df["stage"].astype(str)
    df["protein"] = df["protein"].astype(str)
    df["ratio"] = pd.to_numeric(df["ratio"], errors="coerce")
    df = df.dropna(subset=["ratio", "stage", "protein"])

    stages = sorted(df["stage"].unique().tolist(), key=_stage_sort_key)

    lines: list[str] = []
    lines.append("# Protein Ratio Analiz Raporu")
    lines.append("")
    lines.append("Bu rapor `protein_analysis.csv` dosyasından otomatik üretilmiştir.")
    lines.append("")
    lines.append("## Ratio ne demek?")
    lines.append(
        "`ratio` = (o stage içindeki ilgili proteinin ortalama ifadesi) / (o stage içindeki tüm proteinlerin ortalama ifadesi)."
    )
    lines.append("Bu yüzden `ratio=1` stage içi ortalamaya eşit, `ratio=10` yaklaşık 10 kat yüksek demektir.")
    lines.append("")

    # Summary stats per stage
    lines.append("## Stage Bazlı Özet")
    lines.append("Aşağıdaki değerler sadece top-50 listesinin dağılımıdır (tüm proteinler değil).")
    lines.append("")
    lines.append("| stage | kayıt | min | median | mean | max |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for stage in stages:
        s = df[df["stage"] == stage]["ratio"]
        lines.append(
            f"| {stage} | {len(s)} | {s.min():.3f} | {s.median():.3f} | {s.mean():.3f} | {s.max():.3f} |"
        )
    lines.append("")

    # Top lists
    lines.append(f"## Her Stage için Top-{top_n} Protein")
    for stage in stages:
        sub = df[df["stage"] == stage].sort_values("ratio", ascending=False).head(top_n)
        lines.append("")
        lines.append(f"### {stage}")
        lines.append("| sıra | protein | ratio |")
        lines.append("|---:|---|---:|")
        for i, row in enumerate(sub.itertuples(index=False), start=1):
            lines.append(f"| {i} | {row.protein} | {row.ratio:.3f} |")

    # Overlap analysis
    lines.append("")
    lines.append("## Stage'ler Arası Ortak Proteinler")
    stage_sets = {stage: set(df[df["stage"] == stage]["protein"].tolist()) for stage in stages}

    if len(stages) >= 2:
        lines.append("| stage A | stage B | ortak (adet) |")
        lines.append("|---|---|---:|")
        for i in range(len(stages)):
            for j in range(i + 1, len(stages)):
                a, b = stages[i], stages[j]
                lines.append(f"| {a} | {b} | {len(stage_sets[a] & stage_sets[b])} |")
        lines.append("")

    common_all = set.intersection(*stage_sets.values()) if stage_sets else set()
    lines.append(f"Tüm stage'lerde ortak olan protein sayısı: **{len(common_all)}**")
    if common_all:
        # list a few in deterministic order
        preview = sorted(common_all)[: min(20, len(common_all))]
        lines.append("")
        lines.append("İlk birkaç ortak protein (en fazla 20):")
        lines.append("- " + ", ".join(preview))

    lines.append("")
    lines.append("## Not")
    lines.append(
        "Bu çıktıda `protein` alanı Ensembl gen ID (ENSG...) gibi görünüyor. Eğer hocanız gen sembolü (TP53, EGFR gibi) isterse, ayrıca bir ID→Sembol eşleme dosyası gerekir."
    )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a markdown report from protein_analysis.csv")
    p.add_argument("--in", dest="in_path", type=Path, default=Path("protein_analysis.csv"))
    p.add_argument("--out", dest="out_path", type=Path, default=Path("protein_analysis_report.md"))
    p.add_argument("--top", dest="top_n", type=int, default=10)
    args = p.parse_args()

    df = pd.read_csv(args.in_path)
    report = build_report(df, top_n=args.top_n)
    args.out_path.write_text(report, encoding="utf-8")
    print(f"Wrote report: {args.out_path}")


if __name__ == "__main__":
    main()
