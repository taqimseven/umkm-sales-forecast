"""Capture genuine screenshots of the local Streamlit dashboard via Playwright.

Run from the repository root after installing requirements-screenshot.txt:
    python -m playwright install chromium
    python -m scripts.capture_screenshots

Optional: --browser-path /path/to/chromium to use an existing headless Chromium.
The app is started on localhost, tested, and stopped automatically.
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "screenshots"


def wait_for_server(server: subprocess.Popen, url: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("Server Streamlit berhenti sebelum siap.")
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("Server Streamlit tidak merespons.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-path", type=str, help="Path opsional ke Chromium headless.")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)

    # Select a free localhost port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.address", "127.0.0.1", "--server.port", str(port), "--global.developmentMode", "false"],
        cwd=ROOT,
    )
    try:
        wait_for_server(server, url)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True, executable_path=args.browser_path,
                args=["--disable-dev-shm-usage", "--disable-gpu", "--disable-webgl"],
            )
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 1450}, device_scale_factor=1)
                page.goto(url, wait_until="domcontentloaded")
                page.get_by_role("heading", name="Ringkasan penjualan", exact=True).wait_for(timeout=90_000)
                page.locator(".js-plotly-plot").first.wait_for(state="visible", timeout=30_000)
                page.evaluate("document.fonts.ready")
                for tab, heading, filename, height in [
                    ("Overview", "Ringkasan penjualan", "01-overview.png", 1450),
                    ("Prediksi", "Prediksi penjualan 14 hari ke depan", "02-forecast.png", 1660),
                    ("Rekomendasi Stok", "Rencana restok", "03-inventory.png", 1380),
                    ("Evaluasi Model", "Evaluasi model", "04-evaluation.png", 1820),
                    ("Dataset", "Dataset penjualan", "05-dataset.png", 1100),
                ]:
                    page.set_viewport_size({"width":1600, "height":height})
                    page.get_by_role("tab", name=tab, exact=True).click()
                    page.get_by_role("heading", name=heading, exact=True).wait_for(state="visible")
                    page.wait_for_timeout(1100)  # Allow chart/data grid resize and paint.
                    if page.get_by_test_id("stException").count():
                        raise RuntimeError(page.get_by_test_id("stException").inner_text())
                    page.screenshot(path=OUTPUT / filename)
                    print(f"Captured {tab}: {filename}", flush=True)

                # Deliberately use the bundled fictional data for the upload evidence.
                page.set_viewport_size({"width":1600, "height":1380})
                page.get_by_text("Upload CSV", exact=True).click()
                uploader = page.locator('input[type="file"]')
                uploader.wait_for(state="attached")
                uploader.set_input_files(ROOT / "data" / "sample_sales.csv")
                page.get_by_role("tab", name="Overview", exact=True).wait_for(timeout=90_000)
                page.get_by_role("tab", name="Overview", exact=True).click()
                page.get_by_role("heading", name="Ringkasan penjualan", exact=True).wait_for()
                page.get_by_text("Data unggahan", exact=False).wait_for()
                page.wait_for_timeout(1100)
                if page.get_by_test_id("stException").count():
                    raise RuntimeError(page.get_by_test_id("stException").inner_text())
                page.screenshot(path=OUTPUT / "06-upload-csv.png")

                page.set_viewport_size({"width":1600, "height":780})
                uploader.set_input_files({"name": "invalid.csv", "mimeType": "text/csv",
                                          "buffer": b"tanggal,produk\n2025-01-01,Produk A"})
                page.get_by_text("Data tidak valid:", exact=False).wait_for(timeout=30_000)
                page.wait_for_timeout(700)
                page.screenshot(path=OUTPUT / "07-invalid-csv.png")
                print("CSV upload and validation passed; 7 screenshots captured.", flush=True)
            finally:
                browser.close()
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main()
