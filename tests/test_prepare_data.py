"""Tujuan: Pengujian unit untuk modul pengunduhan dan ekstraksi dataset (`src/prepare_data.py`).

Fungsi utama:
- Menguji ekstraksi 4 dataset dari arsip `.tar` serta sifat idempoten bila data sudah lengkap.
- Memastikan arsip berbahaya dengan path traversal (`../`) ditolak sebelum diekstrak.
"""

import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from src.prepare_data import FEATURE_PREFIXES, prepare_data


def _write_archive(path: Path, malicious=False):
    with tarfile.open(path, "w") as archive:
        for dataset, feature_groups in FEATURE_PREFIXES.items():
            prefixes = [group[0] for group in feature_groups]
            for split in ("train", "val", "test"):
                names = [f"Y_{split}.npy"]
                names.extend(f"{prefix}_{split}.npy" for prefix in prefixes)
                for name in names:
                    member = tarfile.TarInfo(f"{dataset}/{name}")
                    member.size = 0
                    archive.addfile(member, io.BytesIO())
        if malicious:
            member = tarfile.TarInfo("adult/../../outside.txt")
            member.size = 0
            archive.addfile(member, io.BytesIO())


class PrepareDataTests(unittest.TestCase):
    def test_extracts_selected_data_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            data_dir.mkdir()
            archive_source = root / "source.tar"
            _write_archive(archive_source)

            prepared = prepare_data(data_dir, archive_source.as_uri())
            self.assertEqual(set(prepared), set(FEATURE_PREFIXES))
            self.assertTrue(all(path.is_dir() for path in prepared.values()))
            self.assertTrue((data_dir / "data.tar").is_file())

            again = prepare_data(data_dir)
            self.assertEqual(prepared, again)

    def test_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "data"
            data_dir.mkdir()
            _write_archive(data_dir / "data.tar", malicious=True)

            with self.assertRaisesRegex(ValueError, "jalur arsip tidak aman"):
                prepare_data(data_dir)
            self.assertFalse((data_dir / "adult").exists())


if __name__ == "__main__":
    unittest.main()
