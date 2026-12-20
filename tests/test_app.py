"""Smoke-test the Streamlit rendering and interaction paths."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class DashboardTest(unittest.TestCase):
    def test_demo_and_controls(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual([t.label for t in app.tabs],
                         ["Overview", "Prediksi", "Rekomendasi Stok", "Evaluasi Model", "Dataset"])
        self.assertGreaterEqual(len(app.metric), 10)
        app.slider[0].set_value(30).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertTrue(any("30 hari ke depan" in h.value for h in app.subheader))
        app.multiselect[0].set_value(["Kopi Susu"]).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        app.number_input[0].set_value(10).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Pilih minimal satu produk" in w.value for w in app.warning))
        app.multiselect[0].set_value(["Kopi Susu"]).run()
        app.radio(key="source").set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Upload CSV" in i.value for i in app.info))

    def test_csv_upload_and_validation(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        app.radio(key="source").set_value("Upload CSV").run()
        if not hasattr(app, "file_uploader"):
            self.skipTest("Versi AppTest ini belum mendukung simulasi file uploader")
        content = (ROOT / "data" / "sample_sales.csv").read_bytes()
        app.file_uploader[0].set_value(("sample_sales.csv", content, "text/csv")).run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(len(app.tabs), 5)
        app.file_uploader[0].set_value(("invalid.csv", b"tanggal,produk\n2025-01-01,Produk A", "text/csv")).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Data tidak valid" in e.value for e in app.error))


if __name__ == "__main__":
    unittest.main()
