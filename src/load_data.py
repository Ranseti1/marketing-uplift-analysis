"""Phase 1: download, verify, extract and persist the Hillstrom email marketing dataset.

Source: scikit-uplift official dataset release
  https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1
Original challenge: Kevin Hillstrom, MineThatData E-Mail Analytics And Data Mining Challenge
  https://blog.minethatdata.com/2008/03/
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import sqlite3
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_GZ = RAW_DIR / "hillstrom_no_indices.csv.gz"
RAW_CSV = RAW_DIR / "hillstrom.csv"
DB_PATH = PROC_DIR / "hillstrom.db"

DATA_URL = (
    "https://github.com/maks-sh/scikit-uplift-data/releases/download/"
    "hillstrom-v1/hillstorm_no_indices.csv.gz"
)
EXPECTED_MD5 = "a68a81291f53a14f4e29002629803ba3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS hillstrom (
    recency         INTEGER,
    history_segment TEXT,
    history         REAL,
    mens            INTEGER,
    womens          INTEGER,
    zip_code        TEXT,
    newbie          INTEGER,
    channel         TEXT,
    segment         TEXT,
    visit           INTEGER,
    conversion      INTEGER,
    spend           REAL
);
CREATE INDEX IF NOT EXISTS idx_hillstrom_segment ON hillstrom(segment);
CREATE INDEX IF NOT EXISTS idx_hillstrom_conversion ON hillstrom(conversion);
"""


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_GZ.exists() and md5_of(RAW_GZ) == EXPECTED_MD5:
        return RAW_GZ
    print(f"Downloading {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, RAW_GZ)
    actual = md5_of(RAW_GZ)
    if actual != EXPECTED_MD5:
        raise ValueError(f"MD5 mismatch: expected {EXPECTED_MD5}, got {actual}")
    return RAW_GZ


def extract_csv() -> Path:
    if not RAW_GZ.exists():
        raise FileNotFoundError(RAW_GZ)
    if md5_of(RAW_GZ) != EXPECTED_MD5:
        raise ValueError("Compressed source file failed MD5 verification")
    with gzip.open(RAW_GZ, "rb") as f, RAW_CSV.open("wb") as out:
        shutil.copyfileobj(f, out)
    return RAW_CSV


def load_csv() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def load_sqlite(df: pd.DataFrame) -> Path:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA)
        df.to_sql("hillstrom", conn, if_exists="append", index=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS dataset_meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        meta = {
            "source_url": DATA_URL,
            "source_md5": EXPECTED_MD5,
            "rows": str(len(df)),
            "columns": str(df.shape[1]),
            "raw_csv": str(RAW_CSV),
        }
        conn.executemany(
            "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES (?, ?)",
            list(meta.items()),
        )
        conn.commit()
    return DB_PATH


def main() -> None:
    download_if_missing()
    extract_csv()
    df = load_csv()
    db = load_sqlite(df)
    print(f"CSV: {RAW_CSV} ({len(df)} rows x {df.shape[1]} cols)")
    print(f"SQLite: {db}")


if __name__ == "__main__":
    main()
