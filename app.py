"""Streamlit dashboard entry point: python -m streamlit run app.py."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import load_sales
from src.forecast import BASELINE, MAX_HORIZON, RF, forecast_all
from src.inventory import recommend_stock

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample_sales.csv"
COLORS = ["#16877D", "#5275C7", "#E2A449", "#9967B7", "#D17369"]
NAVY = "#17334A"
MUTED = "#64788B"
TEAL = COLORS[0]

st.set_page_config(page_title="UMKM Insight | Prediksi Penjualan", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False, max_entries=5)
def read_csv(content: bytes) -> pd.DataFrame:
    return load_sales(BytesIO(content))


@st.cache_data(show_spinner=False, max_entries=5)
def train_and_predict(data: pd.DataFrame):
    return forecast_all(data, MAX_HORIZON)


def rupiah(amount: float) -> str:
    return f"Rp {amount:,.0f}".replace(",", ".")


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def csv_bytes(frame: pd.DataFrame) -> bytes:
    # Neutralize spreadsheet formula prefixes in free-text product names.
    result = frame.copy()
    if "produk" in result:
        result["produk"] = result["produk"].astype(str).map(
            lambda x: "'" + x if x.startswith(("=", "+", "-", "@", "\t", "\r")) else x
        )
    return result.to_csv(index=False, float_format="%.3f").encode("utf-8-sig")


def chart_style(fig: go.Figure, y_title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=64, r=18, t=40, b=48),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=NAVY, size=12),
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified" if any(t.type == "scatter" for t in fig.data) else "closest",
        xaxis_title="", yaxis_title=y_title,
    )
    fig.update_xaxes(showgrid=False, color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor="#E6EBEF", color=MUTED, rangemode="tozero", automargin=True)
    return fig


def show_chart(fig: go.Figure, key: str):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False}, key=key)


st.markdown("""
<style>
.stApp {background: #f5f7fa;}
[data-testid="stAppViewBlockContainer"] {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #eef3f5;}
[data-testid="stMetric"] {background: #fff; border-color: #dfe8ec; border-radius: 12px;}
[data-testid="stMetricLabel"] {color: #52697a;}
[data-testid="stMetricValue"] {color: #17334a; font-size: clamp(1.05rem, 2.2vw, 1.65rem);}
.hero {padding: 24px 28px; border-radius: 16px; background: #17334a; color: #fff; margin-bottom: 0.8rem;}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #d4e5ec; margin: 0; font-size: 0.98rem;}
</style>
<div class="hero">
  <h1>UMKM Insight</h1>
  <p>Dashboard penjualan · Prediksi permintaan · Perencanaan persediaan</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("📊 UMKM Insight")
    st.caption("Pengaturan analisis")
    source = st.radio("Sumber data", ["Dataset demo", "Upload CSV"], key="source")
    if source == "Upload CSV":
        uploaded = st.file_uploader("Data penjualan harian", type=["csv"])
        st.download_button("Unduh contoh format CSV", SAMPLE.read_bytes(), "sample_sales.csv", "text/csv")
        if uploaded is None:
            st.info("Upload CSV untuk mulai analisis.")
            st.stop()
        content = uploaded.getvalue()
    else:
        content = SAMPLE.read_bytes()

try:
    data = read_csv(content)
except ValueError as exc:
    st.error(f"Data tidak valid: {exc}")
    st.stop()

products = sorted(data["produk"].unique().tolist())
start = data["tanggal"].min()
end = data["tanggal"].max()
with st.sidebar:
    st.divider()
    chosen_products = st.multiselect("Produk", products, default=products, key="products")
    period = st.date_input(
        "Periode riwayat (Overview)", value=(start.date(), end.date()),
        min_value=start.date(), max_value=end.date(), format="DD/MM/YYYY",
    )
    horizon = st.slider("Horizon prediksi (hari)", min_value=7, max_value=MAX_HORIZON, value=14)
    st.caption(f"Prediksi dimulai setelah {end:%d/%m/%Y}. Filter tanggal hanya berlaku pada Overview.")
    st.divider()
    st.markdown("**Tentang data**")
    st.caption(f"{len(data):,} baris • {len(products)} produk • {(end-start).days+1} hari")
    st.caption("Versi demo · Dibangun dengan Python, Scikit-learn & Streamlit.")
if not chosen_products:
    st.warning("Pilih minimal satu produk di sidebar.")
    st.stop()
if not isinstance(period, (tuple, list)) or len(period) != 2:
    st.info("Pilih tanggal awal dan akhir untuk riwayat.")
    st.stop()
view_start, view_end = map(pd.Timestamp, period)
selected = data[data["produk"].isin(chosen_products)]
historical = selected[selected["tanggal"].between(view_start, view_end)]
label = "Data sintetis" if source == "Dataset demo" else "Data unggahan"
st.caption(f"{label}  |  Riwayat: {start:%d %b %Y} – {end:%d %b %Y}  |  Produk dipilih: {len(chosen_products)}")
if source == "Dataset demo":
    st.info("Data contoh bersifat fiktif dan dibuat untuk demonstrasi; bukan transaksi UMKM nyata.", icon="ℹ️")

with st.spinner("Melatih dan menguji model untuk setiap produk..."):
    result = train_and_predict(data)
all_forecasts = result.forecast[result.forecast["produk"].isin(chosen_products)].copy()
future = all_forecasts[all_forecasts["tanggal"] <= end + pd.Timedelta(days=horizon)].copy()
evaluation = result.evaluation[result.evaluation["produk"].isin(chosen_products)].copy()
test_predictions = result.predictions[result.predictions["produk"].isin(chosen_products)].copy()

overview_tab, forecast_tab, inventory_tab, evaluation_tab, data_tab = st.tabs(
    ["Overview", "Prediksi", "Rekomendasi Stok", "Evaluasi Model", "Dataset"]
)

with overview_tab:
    st.subheader("Ringkasan penjualan")
    st.caption(f"{view_start:%d %b %Y} – {view_end:%d %b %Y} · Sesuai filter periode dan produk")
    units = historical["jumlah_terjual"].sum()
    revenue = historical["pendapatan"].sum()
    daily = historical.groupby("tanggal", as_index=False).agg(
        unit=("jumlah_terjual", "sum"), pendapatan=("pendapatan", "sum")
    )
    best = historical.groupby("produk")["jumlah_terjual"].sum().idxmax()
    cols = st.columns(4)
    cols[0].metric("Total pendapatan", rupiah(revenue), border=True)
    cols[1].metric("Unit terjual", number(units), border=True)
    cols[2].metric("Rata-rata unit/hari", number(daily["unit"].mean()), border=True)
    cols[3].metric("Produk terlaris", best, border=True)
    left, right = st.columns([1.7, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Tren penjualan**")
            aggregation = st.radio("Agregasi", ["Mingguan", "Harian"], horizontal=True, key="trend_period")
            data_chart = daily
            if aggregation == "Mingguan":
                data_chart = daily.set_index("tanggal").resample("W-MON", label="left", closed="left").sum().reset_index()
            fig = px.line(data_chart, x="tanggal", y="pendapatan", color_discrete_sequence=[TEAL])
            fig.update_traces(line_width=2.5, fill="tozeroy", fillcolor="rgba(22,135,125,0.10)",
                              hovertemplate="%{x|%d %b %Y}<br>Rp %{y:,.0f}<extra></extra>")
            show_chart(chart_style(fig, "Pendapatan (Rp)"), "sales_trend")
    with right:
        with st.container(border=True):
            st.markdown("**Unit terjual per produk**")
            ranking = historical.groupby("produk", as_index=False)["jumlah_terjual"].sum().sort_values("jumlah_terjual")
            fig = px.bar(ranking, x="jumlah_terjual", y="produk", orientation="h",
                         color_discrete_sequence=[TEAL], text_auto=".3s")
            fig.update_traces(hovertemplate="%{y}<br>%{x:,.0f} unit<extra></extra>")
            fig = chart_style(fig)
            fig.update_xaxes(title="Unit", showgrid=True, gridcolor="#E6EBEF")
            fig.update_yaxes(showgrid=False)
            fig.update_layout(margin=dict(l=132, r=18, t=25, b=50))
            show_chart(fig, "product_rank")
    st.markdown("**Ringkasan per produk**")
    summaries = historical.groupby("produk", as_index=False).agg(
        unit_terjual=("jumlah_terjual", "sum"), pendapatan=("pendapatan", "sum")
    ).sort_values("pendapatan", ascending=False)
    st.dataframe(summaries, hide_index=True, width="stretch", column_config={
        "produk": "Produk", "unit_terjual": st.column_config.NumberColumn("Unit terjual", format="%d"),
        "pendapatan": st.column_config.NumberColumn("Pendapatan (Rp)", format="localized"),
    })

with forecast_tab:
    st.subheader(f"Prediksi penjualan {horizon} hari ke depan")
    st.caption(f"{end + pd.Timedelta(days=1):%d %b %Y} – {end + pd.Timedelta(days=horizon):%d %b %Y} · Nilai prediksi adalah estimasi unit, bukan kepastian.")
    latest_prices = selected.sort_values("tanggal").groupby("produk")["harga_satuan"].last()
    future["estimasi_pendapatan"] = future["prediksi_unit"] * future["produk"].map(latest_prices).astype(float)
    total_estimate = future["prediksi_unit"].sum()
    previous = selected[selected["tanggal"] > end - pd.Timedelta(days=horizon)]["jumlah_terjual"].sum()
    comparison = f"{(total_estimate / previous - 1)*100:+.1f}% vs {horizon} hari terakhir" if previous > 0 else None
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimasi unit", number(total_estimate), delta=comparison, border=True)
    c2.metric("Estimasi omzet", rupiah(future["estimasi_pendapatan"].sum()), border=True)
    c3.metric("Rata-rata unit/hari", number(total_estimate / horizon), border=True)
    st.caption("Estimasi omzet menggunakan harga satuan terakhir masing-masing produk; tidak memprediksi perubahan harga.")
    focus = st.selectbox("Tampilan grafik", ["Semua produk (total)", *chosen_products], key="forecast_focus")
    actual = selected if focus == "Semua produk (total)" else selected[selected["produk"] == focus]
    estimate = future if focus == "Semua produk (total)" else future[future["produk"] == focus]
    actual_daily = actual[actual["tanggal"] > end - pd.Timedelta(days=60)].groupby("tanggal")["jumlah_terjual"].sum()
    estimate_daily = estimate.groupby("tanggal")["prediksi_unit"].sum()
    with st.container(border=True):
        st.markdown("**Riwayat 60 hari terakhir dan proyeksi**")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual_daily.index, y=actual_daily, mode="lines", name="Aktual", line=dict(color=TEAL, width=2)))
        fig.add_trace(go.Scatter(x=[actual_daily.index[-1], *estimate_daily.index], y=[actual_daily.iloc[-1], *estimate_daily],
                                 mode="lines", name="Prediksi", line=dict(color="#5275C7", dash="dash", width=2.5)))
        fig.add_shape(type="rect", x0=estimate_daily.index[0], x1=estimate_daily.index[-1],
                      y0=0, y1=1, yref="paper", line_width=0, fillcolor="rgba(82,117,199,0.08)", layer="below")
        show_chart(chart_style(fig, "Unit/hari", 390), "forecast_line")
    st.markdown("**Prediksi per produk**")
    forecast_summary = future.groupby(["produk", "model"], as_index=False).agg(
        total_prediksi=("prediksi_unit", "sum"), estimasi_pendapatan=("estimasi_pendapatan", "sum")
    ).sort_values("total_prediksi", ascending=False)
    st.dataframe(forecast_summary, hide_index=True, width="stretch", column_config={
        "produk": "Produk", "model": "Model terpilih",
        "total_prediksi": st.column_config.NumberColumn("Total estimasi unit", format="%.1f"),
        "estimasi_pendapatan": st.column_config.NumberColumn("Estimasi omzet (Rp)", format="localized"),
    })
    with st.expander("Lihat prediksi harian"):
        st.dataframe(future.sort_values(["tanggal","produk"]), hide_index=True, width="stretch",
                     column_config={"prediksi_unit": st.column_config.NumberColumn("Prediksi unit", format="%.2f")})
    st.download_button("Unduh prediksi (CSV)", csv_bytes(future), "prediksi_penjualan.csv", "text/csv", key="download_forecast")

with inventory_tab:
    st.subheader("Rencana restok")
    st.caption("Gunakan estimasi permintaan untuk menentukan target persediaan. Perhitungan selalu menggunakan proyeksi hingga 30 hari, terlepas dari horizon grafik.")
    c1, c2, c3 = st.columns(3)
    lead = c1.number_input("Lead time (hari)", min_value=1, max_value=14, value=3,
                           help="Waktu tunggu dari pemesanan hingga barang tiba.")
    review = c2.number_input("Periode tinjau (hari)", min_value=1, max_value=14, value=7,
                             help="Jarak waktu sampai peninjauan/pemesanan berikutnya.")
    buffer = c3.number_input("Buffer (hari)", min_value=0, max_value=7, value=2,
                             help="Stok pengaman berdasarkan rata-rata permintaan harian prediksi.")
    initial_stock = selected.sort_values("tanggal").groupby("produk").tail(1)[["produk", "stok_akhir"]].rename(columns={"stok_akhir": "stok_saat_ini"}).reset_index(drop=True)
    st.markdown("**Stok tersedia saat ini**")
    st.caption(f"Awalnya diambil dari stok akhir {end:%d/%m/%Y}. Edit bila stok fisik telah berubah (perubahan bersifat sementara).")
    edited = st.data_editor(
        initial_stock, hide_index=True, width="stretch", disabled=["produk"], key="stock_editor",
        column_config={"produk": "Produk", "stok_saat_ini": st.column_config.NumberColumn("Stok saat ini", min_value=0, max_value=1_000_000_000, step=1, required=True, format="%d")},
    )
    try:
        if edited["stok_saat_ini"].isna().any():
            raise ValueError("Isi semua stok saat ini.")
        plan = recommend_stock(selected, all_forecasts, int(lead), int(review), int(buffer), edited.set_index("produk")["stok_saat_ini"].to_dict())
    except ValueError as exc:
        st.error(str(exc))
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Produk perlu restok", int((plan["jumlah_restock"] > 0).sum()), border=True)
        m2.metric("Risiko habis sebelum tiba", int(plan["status"].eq("Risiko habis").sum()), border=True)
        m3.metric("Total rekomendasi restok", number(plan["jumlah_restock"].sum()) + " unit", border=True)
        st.dataframe(
            plan.sort_values(["jumlah_restock", "produk"], ascending=[False, True]),
            hide_index=True, width="stretch", column_config={
                "produk": "Produk", "stok_saat_ini": "Stok tersedia",
                "prediksi_lead_time": st.column_config.NumberColumn("Permintaan saat lead time", format="%.1f"),
                "prediksi_periode": st.column_config.NumberColumn("Permintaan lead + review", format="%.1f"),
                "stok_pengaman": "Stok pengaman", "target_stok": "Target stok",
                "jumlah_restock": "Restok (unit)", "status": "Status",
            },
        )
        st.download_button("Unduh rencana restok (CSV)", csv_bytes(plan), "rekomendasi_stok.csv", "text/csv", key="download_stock")
    with st.expander("Cara menghitung rekomendasi"):
        st.markdown(
            "1. Total kebutuhan = jumlah prediksi selama lead time + periode tinjau.\n"
            "2. Stok pengaman = pembulatan ke atas dari rata-rata kebutuhan harian × hari buffer.\n"
            "3. Target stok = pembulatan ke atas total kebutuhan + stok pengaman.\n"
            "4. Jumlah restok = maksimum(0, target stok − stok tersedia).\n\n"
            "Risiko habis ditandai jika stok lebih rendah daripada prediksi permintaan selama lead time. "
            "Rencana ini mengasumsikan tidak ada pesanan masuk, stok terkomitmen, MOQ, maupun kendala kapasitas."
        )

with evaluation_tab:
    st.subheader("Evaluasi model")
    st.caption(
        "Tiap produk: data awal untuk pelatihan, 14 hari berikutnya untuk validasi pemilihan model, "
        "dan 14 hari paling akhir untuk pengujian independen. Model memprediksi 14 hari secara rekursif tanpa aktual masa depan."
    )
    selected_metrics = evaluation[evaluation["dipilih"]]
    evals = test_predictions
    abs_error = (evals["aktual"] - evals["prediksi_terpilih"]).abs()
    denominator = evals["aktual"].sum()
    overall_wape = f"{100*abs_error.sum()/denominator:.1f}%" if denominator > 0 else "N/A"
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE pengujian", f"{abs_error.mean():.2f} unit", border=True)
    c2.metric("WAPE pengujian", overall_wape, border=True)
    c3.metric("Random Forest dipilih", f'{int(selected_metrics["model"].eq(RF).sum())}/{len(selected_metrics)} produk', border=True)
    st.caption("MAE dirata-ratakan dari seluruh pasangan produk-hari terpilih; WAPE dihitung dari total galat absolut dibagi total unit aktual.")
    product_eval = st.selectbox("Produk yang diuji", chosen_products, key="eval_product")
    p = evals[evals["produk"].eq(product_eval)]
    with st.container(border=True):
        st.markdown("**Aktual vs prediksi pada periode pengujian**")
        fig = go.Figure()
        for col, title, color, dash in [
            ("aktual", "Aktual", TEAL, "solid"), ("random_forest", RF, "#5275C7", "dash"),
            ("seasonal_naive", BASELINE, "#D38E2C", "dot"),
        ]:
            fig.add_trace(go.Scatter(x=p["tanggal"], y=p[col], name=title, mode="lines+markers",
                                     line=dict(color=color, dash=dash, width=2)))
        show_chart(chart_style(fig, "Unit/hari"), "test_comparison")
    st.markdown("**Perbandingan performa semua produk**")
    st.dataframe(evaluation, hide_index=True, width="stretch", column_config={
        "produk": "Produk", "model": "Metode", "dipilih": "Dipilih (validasi)",
        "mae_validasi": st.column_config.NumberColumn("MAE validasi", format="%.2f"),
        "mae": st.column_config.NumberColumn("MAE uji", format="%.2f"),
        "rmse": st.column_config.NumberColumn("RMSE uji", format="%.2f"),
        "wape": st.column_config.NumberColumn("WAPE uji (%)", format="%.1f"),
    })
    st.caption("Makin kecil galat, makin baik. WAPE kosong jika total aktual nol. Model terpilih tidak harus menang pada pengujian karena pemilihannya hanya memakai validasi.")
    with st.expander("Metode dan keterbatasan"):
        st.markdown(
            "- **Random Forest Regressor:** fitur kalender, lag 1/7/14/28 hari, dan rata-rata bergerak 7/28 hari. "
            "Semua fitur penjualan memakai hari sebelumnya.\n"
            "- **Seasonal Naive:** memprediksi penjualan dari hari yang sama pada minggu sebelumnya.\n"
            "- Model dengan MAE validasi lebih rendah dipilih (seri memilih baseline), lalu dilatih ulang dengan seluruh riwayat untuk proyeksi.\n"
            "- Pengujian ini hanya mencakup satu jendela 14 hari, bukan jaminan akurasi pada 30 hari atau musim lain. "
            "Penjualan yang terhambat stok habis, promosi, musim khusus, dan perubahan harga belum dimodelkan."
        )
    st.download_button("Unduh hasil evaluasi (CSV)", csv_bytes(evaluation), "evaluasi_model.csv", "text/csv", key="download_eval")

with data_tab:
    st.subheader("Dataset penjualan")
    st.caption("Riwayat lengkap untuk produk terpilih, tanpa filter periode Overview.")
    st.dataframe(selected.sort_values(["tanggal","produk"], ascending=[False, True]), hide_index=True, width="stretch",
                 column_config={"tanggal": st.column_config.DateColumn("Tanggal", format="YYYY-MM-DD")})
    st.download_button("Unduh dataset terfilter (CSV)", csv_bytes(selected), "dataset_penjualan.csv", "text/csv")
    with st.expander("Format CSV untuk data sendiri"):
        st.markdown(
            "Kolom wajib: `tanggal, produk, jumlah_terjual, harga_satuan, stok_akhir`. "
            "Satu baris per produk per tanggal. Minimal 90 hari berturut-turut dengan rentang tanggal yang sama "
            "untuk semua produk. Catat hari tanpa penjualan sebagai 0 dan stok aktual di akhir hari. "
            "Gunakan tanggal YYYY-MM-DD, koma sebagai pemisah, dan harga tanpa pemisah ribuan."
        )
    st.caption("Jangan unggah data rahasia ke deployment publik; aplikasi tidak memiliki autentikasi.")
