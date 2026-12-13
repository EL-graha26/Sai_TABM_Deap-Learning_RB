"""Tujuan: Pengujian unit untuk runner ablasi varian TabM (`src/experiments.py`).

Fungsi utama:
- Memverifikasi 4 varian dijalankan dengan `share_batches` dan `arch_type` yang benar.
- Memastikan fitur resume melewati run yang sudah tersimpan di JSON/CSV.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.experiments import run_variant_ablation


class VariantAblationTests(unittest.TestCase):
    def test_runs_and_resumes_each_variant(self):
        data = {
            split: (torch.zeros(2, 1), torch.zeros(2))
            for split in ("train", "val", "test")
        }
        result = {
            "val": 0.7,
            "test": 0.6,
            "test_individual_mean": 0.5,
            "best_epoch": 1,
            "epochs_run": 2,
            "seconds": 0.25,
            "n_params": 10,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch(
                    "src.experiments.load_dataset",
                    return_value=(data, "binary", 2),
                ),
                patch(
                    "src.experiments.train_one_run", return_value=result
                ) as train,
            ):
                summary = run_variant_ablation(
                    datasets=("adult",),
                    seeds=(0,),
                    device="cpu",
                    output_dir=temporary_directory,
                )
                self.assertEqual(len(train.call_args_list), 4)
                self.assertEqual(len(summary), 4)
                configs = [
                    call.kwargs["cfg"] for call in train.call_args_list
                ]
                self.assertEqual(
                    [config["share_batches"] for config in configs],
                    [False, True, False, False],
                )
                self.assertEqual(
                    [config["arch_type"] for config in configs],
                    ["tabm", "tabm", "tabm-mini", "tabm-naive"],
                )
                run_variant_ablation(
                    datasets=("adult",),
                    seeds=(0,),
                    device="cpu",
                    output_dir=temporary_directory,
                )
                self.assertEqual(len(train.call_args_list), 4)

            payload = json.loads(
                (Path(temporary_directory) / "variant_ablation.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(len(payload["runs"]), 4)
            self.assertTrue(
                (Path(temporary_directory) / "variant_ablation_summary.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
