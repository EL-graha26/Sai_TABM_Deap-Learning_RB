"""Tujuan: Runner otomatis end-to-end untuk menjalankan seluruh eksperimen dan membuat analisis hasil.

Fungsi utama:
1. Benchmark utama (`main`): melanjutkan atau menjalankan MLP dan TabM pada 4 dataset (5 seed).
2. Ablasi jumlah submodel (`k-sweep`) pada `adult` (`k = 1, 4, 8, 16, 32`, `seeds = 0, 1, 2`).
3. Ablasi varian (`variant-ablation`) pada `adult` (`tabm`, `tabm-shared-batches`, `tabm-mini`, `tabm-naive`).
4. Generasi tabel perbandingan vs paper (`results/analysis_tables.md`) dan grafik PNG (`results/figures/`).

Seluruh output dicatat ke stdout sekaligus ke `results/pipeline.log`.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

if __package__:
    from .experiments import (
        PROJECT_ROOT,
        run_k_sweep,
        run_main_experiments,
        run_variant_ablation,
    )
else:
    from experiments import (
        PROJECT_ROOT,
        run_k_sweep,
        run_main_experiments,
        run_variant_ablation,
    )


PAPER_SINGLE_MODEL_TARGETS: dict[tuple[str, str], dict[str, object]] = {
    ("adult", "mlp"): {"score": 0.8540, "higher_is_better": True},
    ("adult", "tabm"): {"score": 0.8575, "higher_is_better": True},
    ("higgs-small", "mlp"): {"score": 0.7180, "higher_is_better": True},
    ("higgs-small", "tabm"): {"score": 0.7394, "higher_is_better": True},
    ("california", "mlp"): {"score": 0.4948, "higher_is_better": False},
    ("california", "tabm"): {"score": 0.4414, "higher_is_better": False},
    ("otto", "mlp"): {"score": 0.8175, "higher_is_better": True},
    ("otto", "tabm"): {"score": 0.8275, "higher_is_better": True},
}


class _TeeStream(io.TextIOBase):
    """Meneruskan output stdout/stderr ke terminal dan file log secara real-time."""

    def __init__(self, primary: io.TextIOBase, log_file: io.TextIOBase) -> None:
        self.primary = primary
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.primary.flush()
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.log_file.flush()


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame ke tabel Markdown tanpa bergantung pada paket tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = [
            f"{v:.4f}" if isinstance(v, float) else str(v)
            for v in row.tolist()
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def generate_analysis_outputs(results_dir: Path) -> Path:
    """Membuat grafik (`results/figures/`) dan tabel ringkasan (`results/analysis_tables.md`)."""
    plots_dir = results_dir / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)

    main_path = results_dir / "selected_datasets_main_summary.csv"
    k_sweep_path = results_dir / "adult_k_sweep_summary.csv"
    variant_path = results_dir / "variant_ablation_summary.csv"

    main_df = pd.read_csv(main_path) if main_path.is_file() else None
    k_sweep_df = pd.read_csv(k_sweep_path) if k_sweep_path.is_file() else None
    variant_df = pd.read_csv(variant_path) if variant_path.is_file() else None

    md_sections: list[str] = [
        "# Ringkasan Hasil Eksperimen & Analisis TabM",
        f"_Dibuat otomatis pada {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
    ]

    if main_df is not None:
        enriched_rows = []
        for _, row in main_df.iterrows():
            target = PAPER_SINGLE_MODEL_TARGETS.get((row["dataset"], row["model"]))
            rec = row.to_dict()
            if target is not None:
                paper_score = float(target["score"])
                higher = bool(target["higher_is_better"])
                ratio = (
                    (row["test_mean"] / paper_score)
                    if higher
                    else (paper_score / row["test_mean"])
                )
                rec["paper_15seed"] = paper_score
                rec["capaian_pct"] = round(ratio * 100.0, 2)
                rec["status_tubes"] = (
                    "Tercapai (>=95%)"
                    if ratio >= 0.95
                    else ("Mendekati (90-95%)" if ratio >= 0.90 else "<90%")
                )
            enriched_rows.append(rec)

        main_enriched = pd.DataFrame(enriched_rows)
        main_enriched.to_csv(
            results_dir / "selected_datasets_main_vs_paper.csv", index=False
        )
        md_sections.extend(
            [
                "## 1. Benchmark Utama vs Target Paper",
                _df_to_markdown(main_enriched),
                "",
            ]
        )

        for dataset, group in main_df.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(
                group["model"],
                group["test_mean"],
                yerr=group["test_std"],
                capsize=4,
            )
            ax.set(
                title=f"{dataset}: test score",
                ylabel=group["metric"].iloc[0],
            )
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(plots_dir / f"main_{dataset}.png", dpi=160)
            plt.close(fig)

    if k_sweep_df is not None:
        md_sections.extend(
            [
                "## 2. Ablation Jumlah Submodel (k-sweep pada Adult)",
                _df_to_markdown(k_sweep_df),
                "",
            ]
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.errorbar(
            k_sweep_df["k"],
            k_sweep_df["test_mean"],
            yerr=k_sweep_df["test_std"],
            marker="o",
            label="ensemble",
        )
        ax.plot(
            k_sweep_df["k"],
            k_sweep_df["mean_individual_metric"],
            marker="s",
            label="rata-rata submodel",
        )
        ax.set(
            title="Adult: pengaruh jumlah submodel",
            xlabel="k",
            ylabel=k_sweep_df["metric"].iloc[0],
        )
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "adult_k_sweep.png", dpi=160)
        plt.close(fig)

    if variant_df is not None:
        md_sections.extend(
            [
                "## 3. Ablation Varian TabM (Adult)",
                _df_to_markdown(variant_df),
                "",
            ]
        )
        for dataset, group in variant_df.groupby("dataset"):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            axes[0].bar(
                group["variant"],
                group["test_mean"],
                yerr=group["test_std"],
                capsize=4,
            )
            axes[0].set(
                title=f"{dataset}: skor test",
                ylabel=group["metric"].iloc[0],
            )
            axes[1].bar(group["variant"], group["mean_seconds"])
            axes[1].set(title="durasi rata-rata", ylabel="detik per run")
            for ax in axes:
                ax.tick_params(axis="x", rotation=25)
                ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(plots_dir / f"variants_{dataset}.png", dpi=160)
            plt.close(fig)

    report_path = results_dir / "analysis_tables.md"
    report_path.write_text("\n".join(md_sections), encoding="utf-8")
    return report_path


def run_pipeline(
    device: str = "cuda",
    results_dir: Path | None = None,
    analysis_only: bool = False,
) -> None:
    results_dir = Path(results_dir or PROJECT_ROOT / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "pipeline.log"

    with open(log_path, "a", encoding="utf-8") as log_file:
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(orig_stdout, log_file)
        sys.stderr = _TeeStream(orig_stderr, log_file)
        try:
            t_start = time.perf_counter()
            _log("=== MEMULAI PIPELINE EKSPERIMEN & ANALISIS TABM ===")
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA tidak tersedia pada interpreter ini.")
            if torch.cuda.is_available():
                _log(f"GPU aktif: {torch.cuda.get_device_name(0)}")

            if not analysis_only:
                _log("[Tahap 1/4] Menjalankan/melanjutkan benchmark utama (main)...")
                run_main_experiments(
                    seeds=range(5),
                    datasets=("adult", "higgs-small", "california", "otto"),
                    device=device,
                    output_dir=results_dir,
                )

                _log("[Tahap 2/4] Menjalankan k-sweep pada Adult (k=1,4,8,16,32; 3 seeds)...")
                run_k_sweep(
                    dataset="adult",
                    k_values=(1, 4, 8, 16, 32),
                    seeds=(0, 1, 2),
                    device=device,
                    output_dir=results_dir,
                )

                _log("[Tahap 3/4] Menjalankan variant ablation pada Adult (4 varian; 3 seeds)...")
                run_variant_ablation(
                    datasets=("adult",),
                    variants=("tabm", "tabm-shared-batches", "tabm-mini", "tabm-naive"),
                    seeds=(0, 1, 2),
                    device=device,
                    output_dir=results_dir,
                )
            else:
                _log("Mode --analysis-only: melewati training.")

            _log("[Tahap 4/4] Membuat tabel ringkasan & grafik analisis...")
            report_path = generate_analysis_outputs(results_dir)
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            _log(f"SELESAI! Laporan tabel: {report_path} | Total durasi: {elapsed_min:.1f} menit")
        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline otomatis eksperimen & analisis TabM")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run_pipeline(device=device, analysis_only=args.analysis_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
