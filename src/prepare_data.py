"""Tujuan: Mengunduh arsip benchmark TabM dan mengekstrak 4 dataset terpilih ke folder `data/`.

Fungsi utama:
- Mengunduh `data.tar` dari Hugging Face jika folder dataset lokal belum lengkap.
- Memvalidasi isi arsip agar aman dari path traversal sebelum ekstraksi.
- Mengekstrak split train/val/test untuk `adult`, `higgs-small`, `california`, dan `otto`.
"""

from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


ARCHIVE_URL = (
    "https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar"
)
DATASET_ALIASES = {
    "adult": {"adult"},
    "higgs-small": {"higgs-small", "higgs"},
    "california": {"california", "california-housing"},
    "otto": {"otto", "otto-group-products"},
}
FEATURE_PREFIXES = {
    "adult": (
        ("X_num", "N", "x_num"),
        ("X_bin", "B", "x_bin"),
        ("X_cat", "C", "x_cat"),
    ),
    "higgs-small": (("X_num", "N", "x_num"),),
    "california": (("X_num", "N", "x_num"),),
    "otto": (("X_num", "N", "x_num"),),
}
SPLITS = ("train", "val", "test")


def _normalise(name: str) -> str:
    return name.lower().replace("_", "-")


def _has_complete_dataset(folder: Path, dataset: str) -> bool:
    if not folder.is_dir():
        return False
    for split in SPLITS:
        if not any(
            (folder / f"{prefix}_{split}.npy").is_file()
            for prefix in ("Y", "y")
        ):
            return False
        for prefixes in FEATURE_PREFIXES[dataset]:
            if not any(
                (folder / f"{prefix}_{split}.npy").is_file()
                for prefix in prefixes
            ):
                return False
    return True


def _dataset_roots(archive: tarfile.TarFile) -> dict[str, str]:
    roots = {
        PurePosixPath(member.name).parts[0]
        for member in archive.getmembers()
        if PurePosixPath(member.name).parts
    }
    result = {}
    for dataset, aliases in DATASET_ALIASES.items():
        matches = [root for root in roots if _normalise(root) in aliases]
        if len(matches) != 1:
            raise ValueError(
                f"arsip harus berisi satu folder untuk {dataset}; ditemukan {matches}"
            )
        result[dataset] = matches[0]
    return result


def _safe_members(
    archive: tarfile.TarFile, selected_roots: set[str], destination: Path
) -> list[tarfile.TarInfo]:
    destination = destination.resolve()
    members = []
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if not path.parts or path.parts[0] not in selected_roots:
            continue
        windows_path = PureWindowsPath(member.name)
        if (
            path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or "\\" in member.name
            or ".." in path.parts
            or any(":" in part for part in path.parts)
        ):
            raise ValueError(f"jalur arsip tidak aman: {member.name}")
        if not (member.isdir() or member.isfile()):
            raise ValueError(f"tipe file arsip tidak didukung: {member.name}")
        target = (destination / Path(*path.parts)).resolve()
        if not target.is_relative_to(destination):
            raise ValueError(f"jalur arsip keluar dari folder ekstraksi: {member.name}")
        members.append(member)
    if not members:
        raise ValueError("arsip tidak memiliki file untuk dataset terpilih")
    return members


def _download_archive(archive_path: Path, archive_url: str) -> None:
    temporary_path = archive_path.with_name(archive_path.name + ".part")
    copied = 0
    try:
        with urlopen(archive_url, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
                    copied += len(chunk)
                    if copied % (100 * 1024 * 1024) < len(chunk):
                        print(f"unduhan: {copied / (1024 ** 2):.0f} mib")
        if copied == 0:
            raise OSError("arsip yang diunduh kosong")
        with tarfile.open(temporary_path, "r:*") as archive:
            _dataset_roots(archive)
        temporary_path.replace(archive_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def prepare_data(
    data_dir: str | Path | None = None,
    archive_url: str = ARCHIVE_URL,
) -> dict[str, Path]:
    """unduh jika perlu, ekstrak hanya dataset terpilih, lalu verifikasi file."""
    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(data_dir) if data_dir is not None else project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    complete = {
        dataset: _has_complete_dataset(data_dir / dataset, dataset)
        for dataset in DATASET_ALIASES
    }
    incomplete_existing = [
        dataset
        for dataset, is_complete in complete.items()
        if (data_dir / dataset).exists() and not is_complete
    ]
    if incomplete_existing:
        raise FileExistsError(
            "folder dataset ada tetapi split belum lengkap; periksa sebelum "
            f"mengubahnya: {incomplete_existing}"
        )

    missing = [dataset for dataset, is_complete in complete.items() if not is_complete]
    archive_path = data_dir / "data.tar"
    if missing and not archive_path.is_file():
        print(f"mengunduh arsip dataset ke {archive_path}")
        _download_archive(archive_path, archive_url)

    if missing:
        with tarfile.open(archive_path, "r:*") as archive:
            roots = _dataset_roots(archive)
            selected_roots = {roots[dataset] for dataset in missing}
            with tempfile.TemporaryDirectory(
                prefix=".tabm-extract-", dir=data_dir
            ) as temporary_directory:
                staging = Path(temporary_directory)
                members = _safe_members(archive, selected_roots, staging)
                archive.extractall(staging, members=members, filter="data")
                for dataset in missing:
                    source = staging / roots[dataset]
                    if not _has_complete_dataset(source, dataset):
                        raise FileNotFoundError(
                            f"split dataset {dataset} tidak lengkap di dalam arsip"
                        )
                for dataset in missing:
                    shutil.move(
                        str(staging / roots[dataset]), str(data_dir / dataset)
                    )

    for dataset in DATASET_ALIASES:
        folder = data_dir / dataset
        if not _has_complete_dataset(folder, dataset):
            raise FileNotFoundError(f"split dataset {dataset} belum lengkap: {folder}")
        print(f"siap: {dataset} -> {folder}")
    return {dataset: data_dir / dataset for dataset in DATASET_ALIASES}


if __name__ == "__main__":
    prepare_data()
