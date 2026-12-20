"""Reproducible, fictional daily sales of five snack/beverage products."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-07-01", "2025-12-31", freq="D")
    products = [
        ("Kopi Susu", 25, 18000, 220, 1.2),
        ("Roti Cokelat", 19, 12000, 170, 1.6),
        ("Teh Lemon", 22, 10000, 200, 1.4),
        ("Keripik Singkong", 14, 15000, 150, 1.1),
        ("Cookies", 12, 22000, 130, 1.5),
    ]
    rows = []
    for name, base, price, capacity, weekend_factor in products:
        stock = capacity
        for i, day in enumerate(days):
            trend = 1 + 0.0004 * i
            weekend = weekend_factor if day.dayofweek >= 5 else 1
            seasonal = 1 + 0.12 * np.sin(2*np.pi*(day.dayofyear/365.25) + base)
            # Synthetic year-end demand lift, not a claim about actual market behavior.
            year_end = 1.12 if day.month == 12 else 1
            demand = int(rng.poisson(base * trend * weekend * seasonal * year_end))
            # Frequent restocks; demo does not intentionally censor sales on stock-outs.
            if stock < demand + 5:
                stock = max(capacity, demand + 5)
            sold = demand
            stock -= sold
            rows.append((day.strftime("%Y-%m-%d"), name, sold, price, stock))
    return pd.DataFrame(rows, columns=["tanggal","produk","jumlah_terjual","harga_satuan","stok_akhir"])


if __name__ == "__main__":
    path = ROOT / "data" / "sample_sales.csv"
    path.parent.mkdir(exist_ok=True)
    data = generate()
    data.to_csv(path, index=False)
    print(f"Generated {len(data):,} rows -> {path}")
