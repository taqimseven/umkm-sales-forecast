"""Simple, explicit order-up-to inventory recommendation (not an ERP)."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


def recommend_stock(
    data: pd.DataFrame,
    forecast: pd.DataFrame,
    lead_time: int,
    review_period: int,
    buffer_days: int,
    stock_overrides: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    if lead_time < 1 or review_period < 1 or buffer_days < 0:
        raise ValueError("Lead time dan periode tinjau minimal 1; buffer minimal 0.")
    coverage = lead_time + review_period
    latest = data.sort_values("tanggal").groupby("produk").tail(1).set_index("produk")
    overrides = stock_overrides or {}
    rows = []
    for product, group in forecast.groupby("produk", sort=True):
        group = group.sort_values("tanggal")
        if len(group) < coverage:
            raise ValueError("Forecast lebih pendek dari lead time + periode tinjau.")
        if (group["prediksi_unit"] < 0).any() or not np.isfinite(group["prediksi_unit"]).all():
            raise ValueError("Prediksi harus berupa angka terbatas dan non-negatif.")
        stock = overrides.get(product, int(latest.loc[product, "stok_akhir"]))
        if not np.isfinite(stock) or stock < 0 or stock % 1:
            raise ValueError("Stok harus bilangan bulat non-negatif.")
        stock = int(stock)
        lead_demand = float(group.head(lead_time)["prediksi_unit"].sum())
        cycle_demand = float(group.head(coverage)["prediksi_unit"].sum())
        buffer = math.ceil(cycle_demand / coverage * buffer_days)
        target = math.ceil(cycle_demand) + buffer
        order = max(0, target - stock)
        if lead_demand > 0 and stock < lead_demand:
            status = "Risiko habis"
        elif order > 0:
            status = "Perlu restok"
        else:
            status = "Stok cukup"
        rows.append({
            "produk": product, "stok_saat_ini": stock,
            "prediksi_lead_time": lead_demand,
            "prediksi_periode": cycle_demand, "stok_pengaman": buffer,
            "target_stok": target, "jumlah_restock": order, "status": status,
        })
    return pd.DataFrame(rows)
