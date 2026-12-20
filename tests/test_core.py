"""Unit and integration tests without any external dataset."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.data import COLUMNS, load_sales, validate_sales
from src.forecast import BASELINE, RF, features, forecast_product, metrics, recursive_forecast
from src.inventory import recommend_stock

ROOT = Path(__file__).resolve().parents[1]


def small_data(days=120):
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.DataFrame({
        "tanggal": dates.strftime("%Y-%m-%d"),
        "produk": "Produk A",
        "jumlah_terjual": np.tile([8, 11, 10, 12, 15, 21, 24], days // 7 + 1)[:days],
        "harga_satuan": 10000,
        "stok_akhir": 40,
    })


class DataTest(unittest.TestCase):
    def test_sample_csv(self):
        df = load_sales(ROOT / "data" / "sample_sales.csv")
        self.assertEqual(len(df), 2745)
        self.assertEqual(df["produk"].nunique(), 5)
        self.assertTrue((df["pendapatan"] == df["jumlah_terjual"] * df["harga_satuan"]).all())

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Kolom wajib"):
            validate_sales(small_data().drop(columns="harga_satuan"))

    def test_duplicate(self):
        df = small_data()
        with self.assertRaisesRegex(ValueError, "unik"):
            validate_sales(pd.concat([df, df.iloc[:1]], ignore_index=True))

    def test_missing_date_and_short_range(self):
        with self.assertRaisesRegex(ValueError, "lengkap"):
            validate_sales(small_data().drop(index=10))
        with self.assertRaisesRegex(ValueError, "Minimal"):
            validate_sales(small_data(89))

    def test_negative_and_fractional_units_and_infinite_price(self):
        for col, value in [("jumlah_terjual", -1), ("jumlah_terjual", 1.2), ("harga_satuan", np.inf)]:
            df = small_data()
            df[col] = df[col].astype(float)
            df.loc[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                validate_sales(df)

    def test_revenue_and_zero_are_valid(self):
        df = small_data()
        df.loc[0, "jumlah_terjual"] = 0
        parsed = validate_sales(df)
        self.assertEqual(parsed.loc[0, "pendapatan"], 0)

    def test_invalid_date(self):
        df = small_data()
        df.loc[0, "tanggal"] = "2025-02-31"
        with self.assertRaisesRegex(ValueError, "Tanggal"):
            validate_sales(df)


class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = validate_sales(small_data())
        cls.series = data.set_index("tanggal")["jumlah_terjual"]
        cls.result = forecast_product(cls.series, "Produk A", 30)

    def test_features_use_previous_values(self):
        history = list(range(1, 29))
        result = features(pd.Timestamp("2025-02-01"), history)
        self.assertEqual(result[5:9], [28, 22, 15, 1])
        self.assertAlmostEqual(result[-1], 14.5)

    def test_baseline_recurses(self):
        prediction = recursive_forecast(self.series, 14)
        np.testing.assert_allclose(prediction.iloc[:7], self.series.iloc[-7:])
        np.testing.assert_allclose(prediction.iloc[:7], prediction.iloc[7:])

    def test_forecast_is_future_and_nonnegative(self):
        result = self.result.forecast
        self.assertEqual(len(result), 30)
        self.assertEqual(result["tanggal"].min(), self.series.index[-1] + pd.Timedelta(days=1))
        self.assertTrue(result["prediksi_unit"].ge(0).all())
        self.assertTrue(np.isfinite(result["prediksi_unit"]).all())
        self.assertEqual(set(self.result.evaluation["model"]), {RF, BASELINE})
        self.assertEqual(self.result.evaluation["dipilih"].sum(), 1)
        self.assertEqual(len(self.result.predictions), 14)

    def test_no_test_leakage(self):
        changed = self.series.copy()
        changed.iloc[-14:] = changed.iloc[-14:] + 500
        altered = forecast_product(changed, "Produk A", 30)
        a, b = self.result.predictions, altered.predictions
        for col in ("random_forest", "seasonal_naive", "prediksi_terpilih"):
            np.testing.assert_allclose(a[col], b[col])
        pd.testing.assert_series_equal(self.result.evaluation["dipilih"], altered.evaluation["dipilih"])
        self.assertNotEqual(self.result.evaluation["mae"].iloc[0], altered.evaluation["mae"].iloc[0])

    def test_zero_actual_wape(self):
        actual = pd.Series([0, 0])
        score = metrics(actual, pd.Series([1, 2]))
        self.assertEqual(score["mae"], 1.5)
        self.assertTrue(np.isnan(score["wape"]))


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.data = validate_sales(small_data())
        self.forecast = pd.DataFrame({
            "tanggal": pd.date_range("2025-05-01", periods=30), "produk": "Produk A",
            "prediksi_unit": 10.0, "model": BASELINE,
        })

    def test_order_up_to(self):
        result = recommend_stock(self.data, self.forecast, 2, 3, 2).iloc[0]
        self.assertEqual(result["stok_pengaman"], 20)
        self.assertEqual(result["target_stok"], 70)
        self.assertEqual(result["jumlah_restock"], 30)
        self.assertEqual(result["status"], "Perlu restok")

    def test_risk_and_enough_stock(self):
        urgent = recommend_stock(self.data, self.forecast, 2, 3, 2, {"Produk A": 10}).iloc[0]
        self.assertEqual(urgent["status"], "Risiko habis")
        enough = recommend_stock(self.data, self.forecast, 2, 3, 2, {"Produk A": 100}).iloc[0]
        self.assertEqual(enough["status"], "Stok cukup")
        self.assertEqual(enough["jumlah_restock"], 0)

    def test_zero_demand(self):
        zero = self.forecast.assign(prediksi_unit=0)
        result = recommend_stock(self.data, zero, 2, 3, 0, {"Produk A": 0}).iloc[0]
        self.assertEqual(result["jumlah_restock"], 0)
        self.assertEqual(result["status"], "Stok cukup")

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            recommend_stock(self.data, self.forecast, 0, 3, 2)
        with self.assertRaisesRegex(ValueError, "lebih pendek"):
            recommend_stock(self.data, self.forecast, 14, 20, 2)


if __name__ == "__main__":
    unittest.main()
