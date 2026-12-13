"""Tujuan: Memuat file split `.npy` dan melakukan preprocessing fitur serta target tanpa data leakage.

Fungsi utama:
- Membaca fitur numerik, biner, kategorikal, dan label untuk split `train`, `val`, dan `test`.
- Melakukan imputasi dan transformasi (`QuantileTransformer` normal untuk numerik,
  `OneHotEncoder` untuk kategorikal) yang di-fit hanya pada split `train`.
- Mengembalikan dataset dalam bentuk tensor PyTorch beserta tipe task dan jumlah kelas.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer


_SPLITS = ("train", "val", "test")
_TASKS = {
    "adult": "binary",
    "higgs-small": "binary",
    "california": "regression",
    "otto": "multiclass",
}
_FEATURE_PREFIXES = {
    "num": ("X_num", "N", "x_num"),
    "bin": ("X_bin", "B", "x_bin"),
    "cat": ("X_cat", "C", "x_cat"),
}


def _find_array(folder: Path, prefixes: tuple[str, ...], split: str, required: bool):
    matches = [folder / f"{prefix}_{split}.npy" for prefix in prefixes]
    matches = [path for path in matches if path.is_file()]
    unique_matches = []
    for path in matches:
        if not any(os.path.samefile(path, existing) for existing in unique_matches):
            unique_matches.append(path)
    matches = unique_matches
    if len(matches) > 1:
        raise ValueError(f"Lebih dari satu file cocok untuk {split}: {matches}")
    if not matches:
        if required:
            raise FileNotFoundError(
                f"File {prefixes[0]}_{split}.npy tidak ditemukan di {folder}"
            )
        return None
    return np.load(matches[0], allow_pickle=False)


def _as_2d(array: np.ndarray, name: str) -> np.ndarray:
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} harus berdimensi 1 atau 2; bentuk ditemukan {array.shape}")
    return array


def _prepare_numeric(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    train = arrays["train"].astype(np.float64, copy=True)
    if not np.isfinite(train[~np.isnan(train)]).all():
        raise ValueError("Fitur numerik train mengandung nilai tak hingga.")

    medians = np.empty(train.shape[1], dtype=np.float64)
    for column in range(train.shape[1]):
        observed = train[:, column][~np.isnan(train[:, column])]
        if observed.size == 0:
            raise ValueError(f"Kolom numerik {column} seluruhnya kosong pada train.")
        medians[column] = np.median(observed)

    filled = {}
    for split, array in arrays.items():
        values = array.astype(np.float64, copy=True)
        if np.isinf(values).any():
            raise ValueError(f"Fitur numerik {split} mengandung nilai tak hingga.")
        rows, columns = np.where(np.isnan(values))
        values[rows, columns] = medians[columns]
        filled[split] = values

    transformer = QuantileTransformer(
        n_quantiles=min(1000, len(train)),
        output_distribution="normal",
        subsample=1_000_000_000,
        random_state=0,
    )
    transformer.fit(filled["train"])
    return {
        split: transformer.transform(values).astype(np.float32)
        for split, values in filled.items()
    }


def _prepare_binary(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    train = arrays["train"].astype(np.float64, copy=True)
    modes = np.empty(train.shape[1], dtype=np.float32)
    for column in range(train.shape[1]):
        observed = train[:, column][~np.isnan(train[:, column])]
        if observed.size == 0:
            raise ValueError(f"Kolom biner {column} seluruhnya kosong pada train.")
        if not np.isin(observed, (0, 1)).all():
            raise ValueError(f"Kolom biner {column} harus berisi 0/1.")
        counts = np.bincount(observed.astype(np.int64), minlength=2)
        modes[column] = int(counts[1] > counts[0])

    result = {}
    for split, array in arrays.items():
        values = array.astype(np.float64, copy=True)
        if np.isinf(values).any() or not np.isin(values[~np.isnan(values)], (0, 1)).all():
            raise ValueError(f"Fitur biner {split} harus berisi nilai 0/1 atau NaN.")
        rows, columns = np.where(np.isnan(values))
        values[rows, columns] = modes[columns]
        result[split] = values.astype(np.float32)
    return result


def _prepare_categorical(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    token_arrays = {}
    for column in range(arrays["train"].shape[1]):
        raw_values = [
            value
            for values in arrays.values()
            for value in values[:, column]
            if not pd.isna(value)
        ]
        missing_token = "__TABM_MISSING__"
        while missing_token in {str(value) for value in raw_values}:
            missing_token += "_"
        for split, values in arrays.items():
            if split not in token_arrays:
                token_arrays[split] = []
            token_arrays[split].append(
                np.asarray(
                    [
                        missing_token if pd.isna(value) else str(value)
                        for value in values[:, column]
                    ],
                    dtype=str,
                )
            )

    encoded_input = {
        split: np.column_stack(columns)
        for split, columns in token_arrays.items()
    }
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    encoder.fit(encoded_input["train"])
    return {
        split: encoder.transform(values).toarray().astype(np.float32, copy=False)
        for split, values in encoded_input.items()
    }


def _encode_targets(
    targets: dict[str, np.ndarray], task: str
) -> tuple[dict[str, np.ndarray], int | None]:
    flattened = {}
    for split, target in targets.items():
        if target.ndim == 2 and target.shape[1] > 1:
            if not np.isin(target, (0, 1)).all() or not np.all(target.sum(axis=1) == 1):
                raise ValueError(f"Target {split} 2D harus berupa one-hot.")
            target = target.argmax(axis=1)
        else:
            target = target.reshape(-1)
        flattened[split] = target

    if task == "regression":
        return {
            split: target.astype(np.float32)
            for split, target in flattened.items()
        }, None

    classes, train_encoded = np.unique(flattened["train"], return_inverse=True)
    if task == "binary" and len(classes) != 2:
        raise ValueError(f"Target binary harus memiliki 2 kelas di train; ditemukan {len(classes)}.")
    if task == "multiclass" and len(classes) < 2:
        raise ValueError("Target multiclass harus memiliki setidaknya 2 kelas di train.")
    class_to_index = {value: index for index, value in enumerate(classes.tolist())}

    encoded = {"train": train_encoded.astype(np.int64)}
    for split in ("val", "test"):
        try:
            encoded[split] = np.asarray(
                [class_to_index[value] for value in flattened[split].tolist()],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError(f"Target {split} memiliki kelas yang tidak ada di train: {error}") from error

    if task == "binary":
        return {
            split: target.astype(np.float32)
            for split, target in encoded.items()
        }, 2
    return encoded, len(classes)


def load_dataset(dataset: str, data_dir: str | Path | None = None):
    """kembalikan ``(splits, task, n_classes)`` untuk satu dataset.

    ``splits`` memakai format yang dibutuhkan ``train_one_run``:
    ``{"train": (X, y), "val": (X, y), "test": (X, y)}``.
    transform numerik dan kamus kategori hanya dipelajari dari train.
    """
    key = dataset.lower().replace("_", "-")
    if key not in _TASKS:
        raise ValueError(f"Dataset harus salah satu dari {tuple(_TASKS)}; diterima {dataset!r}.")

    root = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[1] / "data"
    folder = root / key
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {folder}")

    targets = {}
    features = {kind: {} for kind in _FEATURE_PREFIXES}
    row_counts = {}
    for split in _SPLITS:
        target = _find_array(folder, ("Y", "y"), split, required=True)
        targets[split] = np.asarray(target)
        row_counts[split] = len(targets[split])
        for kind, prefixes in _FEATURE_PREFIXES.items():
            array = _find_array(folder, prefixes, split, required=False)
            if array is None:
                array = np.empty((row_counts[split], 0), dtype=np.float32)
            array = _as_2d(np.asarray(array), f"{kind} {split}")
            if len(array) != row_counts[split]:
                raise ValueError(
                    f"Jumlah baris {kind} {split} ({len(array)}) tidak sama dengan "
                    f"target ({row_counts[split]})."
                )
            features[kind][split] = array

    for kind, arrays in features.items():
        expected_columns = arrays["train"].shape[1]
        if any(values.shape[1] != expected_columns for values in arrays.values()):
            raise ValueError(f"Jumlah kolom fitur {kind} berbeda antar-split.")

    processed = {
        "num": _prepare_numeric(features["num"])
        if features["num"]["train"].shape[1]
        else {split: np.empty((row_counts[split], 0), dtype=np.float32) for split in _SPLITS},
        "bin": _prepare_binary(features["bin"])
        if features["bin"]["train"].shape[1]
        else {split: np.empty((row_counts[split], 0), dtype=np.float32) for split in _SPLITS},
        "cat": _prepare_categorical(features["cat"])
        if features["cat"]["train"].shape[1]
        else {split: np.empty((row_counts[split], 0), dtype=np.float32) for split in _SPLITS},
    }

    if not any(features[kind]["train"].shape[1] for kind in features):
        raise ValueError(f"Tidak ada fitur yang ditemukan untuk {key}.")
    encoded_targets, n_classes = _encode_targets(targets, _TASKS[key])

    data = {}
    for split in _SPLITS:
        parts = [processed[kind][split] for kind in ("num", "bin", "cat")]
        X = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
        y = encoded_targets[split]
        data[split] = (
            torch.from_numpy(np.ascontiguousarray(X)),
            torch.from_numpy(np.ascontiguousarray(y)),
        )
    return data, _TASKS[key], n_classes