"""Download the Stanford aclImdb movie-review dataset.

Source: Maas et al. (2011), "Learning Word Vectors for Sentiment Analysis",
ACL 2011. Dataset page: https://ai.stanford.edu/~amaas/data/sentiment/
Direct archive: https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz

The archive (~80 MB) is downloaded to data/raw/ and extracted there.
data/raw/ is git-ignored: the reviews are not redistributed in this repo.
See the README for licence / attribution notes.

Usage:
    python src/download_data.py
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
ARCHIVE = RAW_DIR / "aclImdb_v1.tar.gz"
EXTRACTED = RAW_DIR / "aclImdb"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if EXTRACTED.is_dir() and (EXTRACTED / "train" / "pos").is_dir():
        print(f"Already extracted: {EXTRACTED}")
        if ARCHIVE.exists():
            print(f"Archive SHA-256: {sha256(ARCHIVE)}")
        return

    if not ARCHIVE.exists():
        print(f"Downloading {URL} -> {ARCHIVE}")
        # urllib follows redirects; a plain GET of the public archive.
        urllib.request.urlretrieve(URL, ARCHIVE)  # noqa: S310 (fixed https URL)
    else:
        print(f"Archive already present: {ARCHIVE}")

    print(f"Archive size: {ARCHIVE.stat().st_size / 1e6:.1f} MB")
    print(f"Archive SHA-256: {sha256(ARCHIVE)}")

    print(f"Extracting to {RAW_DIR} ...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(RAW_DIR, filter="data")

    for split in ("train", "test"):
        for label in ("pos", "neg"):
            folder = EXTRACTED / split / label
            print(f"  {split}/{label}: {len(list(folder.glob('*.txt')))} reviews")
    print("Done.")


if __name__ == "__main__":
    main()
