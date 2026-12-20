"""Load and validate the daily sales contract (no silent missing-day imputation)."""
from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

COLUMNS = ["tanggal", "produk", "jumlah_terjual", "harga_satuan", "stok_akhir"]
MIN_DAYS = 90
MAX_PRODUCTS = 20
MAX_ROWS = 100_000


def validate_sales(raw: pd.DataFrame) -> pd.DataFrame:
    """Return validated, sorted data; raise ValueError for invalid input."""
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError("Kolom wajib belum ada: " + ", ".join(sorted(missing)))
    if raw.empty:
        raise ValueError("Dataset kosong.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"Maksimal {MAX_ROWS:,} baris untuk demo ini.")
    df = raw[COLUMNS].copy()
    try:
        df["tanggal"] = pd.to_datetime(df["tanggal"], format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Tanggal harus valid dengan format YYYY-MM-DD.") from exc
    if df["tanggal"].isna().any():
        raise ValueError("Tanggal tidak boleh kosong.")
    if df["tanggal"].dt.tz is not None or not df["tanggal"].eq(df["tanggal"].dt.normalize()).all():
        raise ValueError("Tanggal harus harian, tanpa jam atau zona waktu.")
    df["produk"] = df["produk"].astype("string").str.strip()
    if df["produk"].isna().any() or df["produk"].eq("").any():
        raise ValueError("Nama produk tidak boleh kosong.")
    if df["produk"].nunique() > MAX_PRODUCTS:
        raise ValueError(f"Maksimal {MAX_PRODUCTS} produk untuk demo ini.")
    for col in ("jumlah_terjual", "harga_satuan", "stok_akhir"):
        values = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all() or (values < 0).any():
            raise ValueError(f"{col} harus berupa angka tidak negatif, tanpa nilai kosong.")
        if col != "harga_satuan":
            if (values % 1 != 0).any() or (values > 1_000_000_000).any():
                raise ValueError(f"{col} harus bilangan bulat antara 0 dan 1 miliar.")
            values = values.astype("int64")
        elif (values > 1_000_000_000_000).any():
            raise ValueError("harga_satuan maksimal 1 triliun rupiah.")
        df[col] = values
    if df.duplicated(["tanggal", "produk"]).any():
        raise ValueError("Setiap kombinasi tanggal dan produk harus unik. Agregasikan transaksi dahulu.")
    df = df.sort_values(["produk", "tanggal"]).reset_index(drop=True)
    start, end = df["tanggal"].min(), df["tanggal"].max()
    expected = (end - start).days + 1
    if expected < MIN_DAYS:
        raise ValueError(f"Minimal {MIN_DAYS} hari penjualan berturut-turut per produk.")
    for product, group in df.groupby("produk"):
        if len(group) != expected or group["tanggal"].min() != start or group["tanggal"].max() != end:
            raise ValueError(
                f"Produk '{product}' tidak memiliki rangkaian tanggal harian lengkap "
                f"({start:%Y-%m-%d} s.d. {end:%Y-%m-%d}). Isi hari tanpa penjualan dengan 0 "
                "dan gunakan stok akhir yang benar. Semua produk harus punya tanggal awal/akhir sama."
            )
    df["pendapatan"] = df["jumlah_terjual"] * df["harga_satuan"].astype(float)
    return df


def load_sales(source: str | Path | IO[bytes]) -> pd.DataFrame:
    try:
        raw = pd.read_csv(source, dtype={"produk": "string"})
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"CSV tidak dapat dibaca: {exc}") from exc
    return validate_sales(raw)
