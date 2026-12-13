"""Tujuan: Mengorkestrasi benchmark utama, k-sweep, dan ablasi varian TabM lewat fungsi atau CLI.

Fungsi utama:
- Menyimpan konfigurasi hyperparameter tetap (`MLP_CONFIGS`, `TABM_CONFIGS`) untuk 4 dataset.
- Menjalankan benchmark utama (`run_main_experiments`), sweep submodel (`run_k_sweep`),
  dan perbandingan varian (`run_variant_ablation`).
- Menyimpan progres tiap seed ke JSON/CSV sehingga eksperimen dapat dilanjutkan jika terhenti.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from .data import load_dataset
    from .train import train_one_run
else:
    from data import load_dataset
    from train import train_one_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABM_CONFIGS = {
    "adult": {
        "batch_size": 256,
        "lr": 0.0009176025148173867,
        "weight_decay": 0.0,
        "n_blocks": 4,
        "d_block": 320,
        "dropout": 0.3865104245869764,
    },
    "higgs-small": {
        "batch_size": 512,
        "lr": 0.0027423564168318343,
        "weight_decay": 0.07870011882106881,
        "n_blocks": 4,
        "d_block": 944,
        "dropout": 0.3973669652985402,
    },
    "california": {
        "batch_size": 256,
        "lr": 0.000872489003621806,
        "weight_decay": 0.03777165108799435,
        "n_blocks": 3,
        "d_block": 400,
        "dropout": 0.20769705860329654,
    },
    "otto": {
        "batch_size": 512,
        "lr": 0.0011460201522603196,
        "weight_decay": 0.0,
        "n_blocks": 3,
        "d_block": 976,
        "dropout": 0.14971802724152009,
    },
}

MLP_CONFIGS = {
    "adult": {
        "batch_size": 256,
        "lr": 0.00010632258766605092,
        "weight_decay": 0.07951092079903721,
        "n_blocks": 4,
        "d_block": 400,
        "dropout": 0.23115082929957356,
    },
    "higgs-small": {
        "batch_size": 512,
        "lr": 0.00018500465432848707,
        "weight_decay": 0.0027971359970154624,
        "n_blocks": 4,
        "d_block": 272,
        "dropout": 0.4835965246078274,
    },
    "california": {
        "batch_size": 256,
        "lr": 0.0005635553682721966,
        "weight_decay": 0.028758690586743314,
        "n_blocks": 2,
        "d_block": 208,
        "dropout": 0.17186995074626696,
    },
    "otto": {
        "batch_size": 512,
        "lr": 0.00034676112935664113,
        "weight_decay": 0.00861080448524957,
        "n_blocks": 2,
        "d_block": 800,
        "dropout": 0.4429102323002982,
    },
}

DEFAULT_SEEDS = tuple(range(5))
DEFAULT_MAX_EPOCHS = 1000
DEFAULT_PATIENCE = 16
VARIANT_CONFIGS = {
    "tabm": {"arch_type": "tabm", "share_batches": False},
    "tabm-shared-batches": {"arch_type": "tabm", "share_batches": True},
    "tabm-mini": {"arch_type": "tabm-mini", "share_batches": False},
    "tabm-naive": {"arch_type": "tabm-naive", "share_batches": False},
}


def _resolve_device(device):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta, tetapi GPU tidak tersedia.")
    return device


def _read_or_initialize(path, metadata):
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("metadata") != metadata:
            raise ValueError(
                f"{path} sudah berisi eksperimen dengan konfigurasi berbeda. "
                "Pilih nama output baru sebelum memulai eksperimen lain."
            )
        return payload
    return {"metadata": metadata, "runs": []}


def _save_runs(payload, json_path, csv_path):
    temporary_path = json_path.with_suffix(json_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(json_path)
    pd.DataFrame(payload["runs"]).to_csv(csv_path, index=False)


def _summary(runs, group_keys):
    frame = pd.DataFrame(runs)
    rows = []
    for group_values, group in frame.groupby(group_keys, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        values = group["test"].to_numpy(dtype=float)
        row = dict(zip(group_keys, group_values))
        row.update(
            n_seeds=len(values),
            test_mean=float(values.mean()),
            test_std=float(values.std()),
            mean_individual_metric=float(
                group["test_individual_mean"].mean()
            ),
            mean_seconds=float(group["seconds"].mean()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_main_experiments(
    seeds=DEFAULT_SEEDS,
    datasets=None,
    device=None,
    output_dir=None,
):
    """jalankan mlp dan tabm dengan konfigurasi tetap, simpan tiap seed."""
    seeds = [int(seed) for seed in seeds]
    datasets = list(TABM_CONFIGS) if datasets is None else list(datasets)
    if not seeds:
        raise ValueError("Pilih setidaknya satu seed.")
    if not datasets:
        raise ValueError("Pilih setidaknya satu dataset.")
    unknown = set(datasets) - set(TABM_CONFIGS)
    if unknown:
        raise ValueError(f"Dataset tidak didukung: {sorted(unknown)}")

    device = _resolve_device(device)
    output_dir = Path(output_dir or PROJECT_ROOT / "results")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "selected_datasets_main.json"
    csv_path = output_dir / "selected_datasets_main_runs.csv"
    metadata = {
        "datasets": datasets,
        "seeds": seeds,
        "max_epochs_safety_cap": DEFAULT_MAX_EPOCHS,
        "patience": DEFAULT_PATIENCE,
        "share_batches": False,
        "preprocessing": "current src.data loader",
        "mlp_configs": {name: MLP_CONFIGS[name] for name in datasets},
        "tabm_configs": {name: TABM_CONFIGS[name] for name in datasets},
    }
    payload = _read_or_initialize(json_path, metadata)
    completed = {
        (run["dataset"], run["model"], run["seed"])
        for run in payload["runs"]
    }

    for dataset in datasets:
        data, task, n_classes = load_dataset(
            dataset, data_dir=PROJECT_ROOT / "data"
        )
        for model_name, model_configs in (
            ("mlp", MLP_CONFIGS),
            ("tabm", TABM_CONFIGS),
        ):
            for seed in seeds:
                key = (dataset, model_name, seed)
                if key in completed:
                    print(f"Lewati {key}: hasil sudah tersimpan.")
                    continue

                cfg = {
                    **copy.deepcopy(model_configs[dataset]),
                    "arch_type": model_name,
                    "k": 32 if model_name == "tabm" else 1,
                    "patience": DEFAULT_PATIENCE,
                    "max_epochs": DEFAULT_MAX_EPOCHS,
                    "share_batches": False,
                }
                result = train_one_run(
                    data,
                    task,
                    n_classes=n_classes,
                    cfg=cfg,
                    seed=seed,
                    device=device,
                )
                record = {
                    "dataset": dataset,
                    "task": task,
                    "model": model_name,
                    "seed": seed,
                    "metric": "RMSE" if task == "regression" else "accuracy",
                    "val": float(result["val"]),
                    "test": float(result["test"]),
                    "test_individual_mean": float(
                        result["test_individual_mean"]
                    ),
                    "best_epoch": int(result["best_epoch"]),
                    "epochs_run": int(result["epochs_run"]),
                    "seconds": float(result["seconds"]),
                    "n_params": int(result["n_params"]),
                }
                payload["runs"].append(record)
                completed.add(key)
                _save_runs(payload, json_path, csv_path)
                print(
                    f"{dataset:12s} {model_name:4s} seed={seed} "
                    f"{record['metric']}={record['test']:.4f} "
                    f"best_epoch={record['best_epoch']} "
                    f"time={record['seconds']:.1f}s"
                )

    selected_runs = [
        run
        for run in payload["runs"]
        if run["dataset"] in datasets and run["seed"] in seeds
    ]
    summary = _summary(selected_runs, ["dataset", "task", "model", "metric"])
    summary_path = output_dir / "selected_datasets_main_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Hasil per seed: {json_path}")
    print(f"Ringkasan: {summary_path}")
    return summary


def run_k_sweep(
    dataset="adult",
    k_values=(1, 4, 8, 16, 32),
    seeds=(0, 1, 2),
    device=None,
    output_dir=None,
):
    """jalankan ablation jumlah submodel dan simpan tiap seed."""
    if dataset not in TABM_CONFIGS:
        raise ValueError(f"Dataset tidak didukung: {dataset}")
    k_values = [int(k) for k in k_values]
    seeds = [int(seed) for seed in seeds]
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values harus berisi bilangan positif.")
    if not seeds:
        raise ValueError("Pilih setidaknya satu seed.")

    device = _resolve_device(device)
    output_dir = Path(output_dir or PROJECT_ROOT / "results")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{dataset}_k_sweep.json"
    csv_path = output_dir / f"{dataset}_k_sweep_runs.csv"
    base_config = copy.deepcopy(TABM_CONFIGS[dataset])
    metadata = {
        "dataset": dataset,
        "k_values": k_values,
        "seeds": seeds,
        "base_config": base_config,
        "max_epochs_safety_cap": DEFAULT_MAX_EPOCHS,
        "patience": DEFAULT_PATIENCE,
        "share_batches": False,
        "preprocessing": "current src.data loader",
    }
    payload = _read_or_initialize(json_path, metadata)
    completed = {(run["k"], run["seed"]) for run in payload["runs"]}
    data, task, n_classes = load_dataset(
        dataset, data_dir=PROJECT_ROOT / "data"
    )

    for k in k_values:
        for seed in seeds:
            if (k, seed) in completed:
                print(f"Lewati k={k}, seed={seed}: hasil sudah tersimpan.")
                continue
            cfg = {
                **base_config,
                "arch_type": "tabm",
                "k": k,
                "patience": DEFAULT_PATIENCE,
                "max_epochs": DEFAULT_MAX_EPOCHS,
                "share_batches": False,
            }
            result = train_one_run(
                data,
                task,
                n_classes=n_classes,
                cfg=cfg,
                seed=seed,
                device=device,
            )
            record = {
                "dataset": dataset,
                "task": task,
                "k": k,
                "seed": seed,
                "metric": "RMSE" if task == "regression" else "accuracy",
                "val": float(result["val"]),
                "test": float(result["test"]),
                "test_individual_mean": float(
                    result["test_individual_mean"]
                ),
                "best_epoch": int(result["best_epoch"]),
                "epochs_run": int(result["epochs_run"]),
                "seconds": float(result["seconds"]),
                "n_params": int(result["n_params"]),
            }
            payload["runs"].append(record)
            completed.add((k, seed))
            _save_runs(payload, json_path, csv_path)
            print(
                f"{dataset} TabM k={k:2d} seed={seed} "
                f"{record['metric']}={record['test']:.4f} "
                f"best_epoch={record['best_epoch']} "
                f"time={record['seconds']:.1f}s"
            )

    summary = _summary(payload["runs"], ["dataset", "task", "k", "metric"])
    summary_path = output_dir / f"{dataset}_k_sweep_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Hasil per seed: {json_path}")
    print(f"Ringkasan: {summary_path}")
    return summary


def run_variant_ablation(
    datasets=None,
    variants=None,
    seeds=DEFAULT_SEEDS,
    device=None,
    output_dir=None,
):
    """bandingkan varian tabm dan simpan hasil setelah setiap seed."""
    seeds = [int(seed) for seed in seeds]
    datasets = list(TABM_CONFIGS) if datasets is None else list(datasets)
    variants = list(VARIANT_CONFIGS) if variants is None else list(variants)
    if not seeds:
        raise ValueError("pilih setidaknya satu seed.")
    if not datasets:
        raise ValueError("pilih setidaknya satu dataset.")
    if not variants:
        raise ValueError("pilih setidaknya satu varian.")
    unknown_datasets = set(datasets) - set(TABM_CONFIGS)
    if unknown_datasets:
        raise ValueError(f"dataset tidak didukung: {sorted(unknown_datasets)}")
    unknown_variants = set(variants) - set(VARIANT_CONFIGS)
    if unknown_variants:
        raise ValueError(f"varian tidak didukung: {sorted(unknown_variants)}")

    device = _resolve_device(device)
    output_dir = Path(output_dir or PROJECT_ROOT / "results")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "variant_ablation.json"
    csv_path = output_dir / "variant_ablation_runs.csv"
    metadata = {
        "datasets": datasets,
        "variants": {name: VARIANT_CONFIGS[name] for name in variants},
        "seeds": seeds,
        "k": 32,
        "device": str(device),
        "max_epochs_safety_cap": DEFAULT_MAX_EPOCHS,
        "patience": DEFAULT_PATIENCE,
        "tabm_configs": {name: TABM_CONFIGS[name] for name in datasets},
        "preprocessing": "current src.data loader",
    }
    payload = _read_or_initialize(json_path, metadata)
    completed = {
        (run["dataset"], run["variant"], run["seed"])
        for run in payload["runs"]
    }

    for dataset in datasets:
        data, task, n_classes = load_dataset(
            dataset, data_dir=PROJECT_ROOT / "data"
        )
        for variant in variants:
            variant_config = VARIANT_CONFIGS[variant]
            for seed in seeds:
                key = (dataset, variant, seed)
                if key in completed:
                    print(f"lewati {key}: hasil sudah tersimpan.")
                    continue
                cfg = {
                    **copy.deepcopy(TABM_CONFIGS[dataset]),
                    **variant_config,
                    "k": 32,
                    "patience": DEFAULT_PATIENCE,
                    "max_epochs": DEFAULT_MAX_EPOCHS,
                }
                result = train_one_run(
                    data,
                    task,
                    n_classes=n_classes,
                    cfg=cfg,
                    seed=seed,
                    device=device,
                )
                record = {
                    "dataset": dataset,
                    "task": task,
                    "variant": variant,
                    "seed": seed,
                    "metric": "RMSE" if task == "regression" else "accuracy",
                    "val": float(result["val"]),
                    "test": float(result["test"]),
                    "test_individual_mean": float(
                        result["test_individual_mean"]
                    ),
                    "best_epoch": int(result["best_epoch"]),
                    "epochs_run": int(result["epochs_run"]),
                    "seconds": float(result["seconds"]),
                    "n_params": int(result["n_params"]),
                }
                payload["runs"].append(record)
                completed.add(key)
                _save_runs(payload, json_path, csv_path)
                print(
                    f"{dataset:12s} {variant:22s} seed={seed} "
                    f"{record['metric']}={record['test']:.4f} "
                    f"time={record['seconds']:.1f}s"
                )

    summary = _summary(
        payload["runs"], ["dataset", "task", "variant", "metric"]
    )
    summary_path = output_dir / "variant_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"hasil per seed: {json_path}")
    print(f"ringkasan: {summary_path}")
    return summary


def _build_parser():
    parser = argparse.ArgumentParser(
        description="jalankan benchmark dan ablation tabm"
    )
    parser.add_argument(
        "--mode",
        choices=("main", "k-sweep", "variant-ablation"),
        default="main",
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(TABM_CONFIGS), default=None
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS)
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[1, 4, 8, 16, 32]
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANT_CONFIGS),
        default=None,
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    device = None if args.device == "auto" else args.device

    if args.mode == "main":
        if args.variants is not None:
            parser.error("--variants hanya berlaku untuk --mode variant-ablation")
        run_main_experiments(
            seeds=args.seeds,
            datasets=args.datasets,
            device=device,
            output_dir=args.output_dir,
        )
    elif args.mode == "k-sweep":
        if args.datasets is None or len(args.datasets) != 1:
            parser.error("--mode k-sweep membutuhkan tepat satu --datasets")
        if args.variants is not None:
            parser.error("--variants hanya berlaku untuk --mode variant-ablation")
        run_k_sweep(
            dataset=args.datasets[0],
            k_values=args.k_values,
            seeds=args.seeds,
            device=device,
            output_dir=args.output_dir,
        )
    else:
        run_variant_ablation(
            datasets=args.datasets,
            variants=args.variants,
            seeds=args.seeds,
            device=device,
            output_dir=args.output_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
