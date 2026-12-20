"""Reproduce the demo evaluation table and actual forecast illustration.

From the project root:
    python -m pip install -r requirements-dev.txt
    python -m scripts.run_experiment
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from src.data import load_sales
from src.forecast import forecast_all

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def main() -> None:
    data = load_sales(ROOT / "data/sample_sales.csv")
    result = forecast_all(data)
    DOCS.mkdir(exist_ok=True)
    result.evaluation.to_csv(DOCS / "evaluation-demo.csv", index=False, float_format="%.4f")
    product = "Kopi Susu"
    last = data["tanggal"].max()
    actual = data[data["produk"].eq(product) & data["tanggal"].gt(last - pd.Timedelta(days=60))]
    future = result.forecast[result.forecast["produk"].eq(product)].head(14)
    selected = result.evaluation[result.evaluation["dipilih"]]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.3), gridspec_kw={"height_ratios": [1.5, 1]})
    fig.patch.set_facecolor("#f5f7fa")
    fig.suptitle("UMKM Insight  |  Hasil forecasting demo", color="#17334a",
                 fontsize=17, fontweight="bold", x=.08, ha="left", y=.98)
    ax = axes[0]
    ax.set_title("Kopi Susu — riwayat 60 hari dan proyeksi 14 hari", loc="left", fontsize=12, pad=10)
    ax.plot(actual["tanggal"], actual["jumlah_terjual"], color="#16877D", linewidth=2, label="Aktual")
    ax.plot([last, *future["tanggal"]], [actual.iloc[-1]["jumlah_terjual"], *future["prediksi_unit"]],
            linestyle="--", color="#5275C7", linewidth=2, label=f'Prediksi {future["model"].iloc[0]}')
    ax.axvspan(future["tanggal"].iloc[0], future["tanggal"].iloc[-1], color="#5275C7", alpha=.09)
    ax.set_ylabel("Unit per hari")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax = axes[1]
    ordered = selected.sort_values("wape", ascending=True)
    colors = ["#16877D" if model == "Random Forest" else "#5275C7" for model in ordered["model"]]
    bars = ax.barh(ordered["produk"], ordered["wape"], color=colors, height=.55)
    ax.bar_label(bars, labels=[f"{v:.1f}%  ·  {m}" for v, m in zip(ordered["wape"], ordered["model"])], padding=5, fontsize=10)
    ax.set_title("WAPE pada 14 hari pengujian independen · model terpilih", loc="left", fontsize=12, pad=10)
    ax.set_xlim(0, max(ordered["wape"])*1.64)
    ax.set_xlabel("WAPE (%) — lebih kecil lebih baik")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#d0dae0")
        ax.tick_params(colors="#52697a", length=0, labelsize=9)
        ax.grid(axis="y" if ax is axes[0] else "x", color="#e5eaee", linewidth=.7)
        ax.set_axisbelow(True)
        ax.title.set_color("#17334a")
        ax.xaxis.label.set_color("#52697a")
        ax.yaxis.label.set_color("#52697a")
    fig.text(.08, .015, "Data sintetis · 5 produk · peramalan setelah 31 Desember 2025", color="#64788b", fontsize=9)
    fig.tight_layout(rect=[.04,.045,.98,.94], h_pad=2.2)
    fig.savefig(DOCS / "forecast-demo.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Evaluation CSV and forecast-demo.png generated.")


if __name__ == "__main__":
    main()
