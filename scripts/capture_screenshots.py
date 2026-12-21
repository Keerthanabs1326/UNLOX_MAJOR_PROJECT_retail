"""Capture fully-rendered live Streamlit dashboard screenshots via Chrome DevTools Protocol.

Uses the already-installed `websockets` package + built-in Google Chrome / Microsoft Edge
so no Playwright/Selenium downloads are needed. Waits explicitly until Streamlit finishes
running (no active running status + Plotly charts / KPI hero rendered) before snapping.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
SHOT_DIR = ROOT / "reports" / "screenshots"
SHOT_DIR.mkdir(parents=True, exist_ok=True)

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

PAGES_TO_CAPTURE = [
    ("01_overview_dashboard.png", "/"),
    ("02_growth_analytics_dashboard.png", "/growth"),
    ("03_virality_prediction.png", "/virality"),
    ("04_sentiment_relatability_nlp.png", "/sentiment"),
    ("05_trend_forecasting.png", "/trends"),
]


def find_browser() -> str:
    for path in BROWSER_CANDIDATES:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found.")


def wait_for_http(url: str, timeout: int = 35) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Service did not become ready at {url}")


async def cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"id": msg_id, "method": method}
    if params:
        payload["params"] = params
    await ws.send(json.dumps(payload))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data


async def capture_all(base_url: str, debug_port: int) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list", timeout=10) as r:
        targets = json.loads(r.read().decode("utf-8"))
    page_target = next((t for t in targets if t.get("type") == "page"), targets[0])
    ws_url = page_target["webSocketDebuggerUrl"]

    msg_id = 1
    async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
        await cdp_call(ws, msg_id, "Page.enable")
        msg_id += 1
        await cdp_call(
            ws,
            msg_id,
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False},
        )
        msg_id += 1

        for filename, route in PAGES_TO_CAPTURE:
            url = f"{base_url}{route}"
            await cdp_call(ws, msg_id, "Page.navigate", {"url": url})
            msg_id += 1

            # Poll DOM until Streamlit hero card + main content finish rendering
            ready = False
            for _ in range(25):
                await asyncio.sleep(0.7)
                res = await cdp_call(
                    ws,
                    msg_id,
                    "Runtime.evaluate",
                    {
                        "expression": (
                            "(() => {"
                            " const hero = document.querySelector('.ddsei-hero');"
                            " const plots = document.querySelectorAll('.js-plotly-plot').length;"
                            " const statusTxt = (document.querySelector('[data-testid=\"stStatusWidget\"]')?.innerText || '').trim();"
                            " const running = statusTxt.toLowerCase().includes('running');"
                            " const bodyLen = (document.querySelector('.main, section[data-testid=\"stMain\"]')?.innerText || '').trim().length;"
                            " return JSON.stringify({hasHero: !!hero, plots, running, bodyLen});"
                            "})()"
                        ),
                        "returnByValue": True,
                    },
                )
                msg_id += 1
                val = json.loads(res.get("result", {}).get("result", {}).get("value", "{}"))
                if val.get("hasHero") and not val.get("running") and val.get("bodyLen", 0) > 120:
                    if val.get("plots", 0) >= 1 or route in ("/"):
                        ready = True
                        break

            # Extra settle time for Plotly SVG/WebGL rendering & CSS animations
            await asyncio.sleep(2.2)
            shot = await cdp_call(ws, msg_id, "Page.captureScreenshot", {"format": "png"})
            msg_id += 1
            b64 = shot["result"]["data"]
            out_path = SHOT_DIR / filename
            out_path.write_bytes(base64.b64decode(b64))
            print(f"{'OK' if ready else 'PARTIAL'}: {filename} ({out_path.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    browser = find_browser()
    st_port = 8512
    debug_port = 9223
    base_url = f"http://127.0.0.1:{st_port}"

    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as tmp_dir:
        st_dir = Path(tmp_dir) / ".streamlit"
        st_dir.mkdir(parents=True, exist_ok=True)
        (st_dir / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
        env["USERPROFILE"] = tmp_dir

        st_proc = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "app.py",
                "--server.port", str(st_port),
                "--server.headless", "true",
                "--server.address", "127.0.0.1",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        chrome_proc = subprocess.Popen(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                f"--remote-debugging-port={debug_port}",
                f"--user-data-dir={Path(tmp_dir) / 'chrome_profile'}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_for_http(f"{base_url}/_stcore/health", timeout=35)
            wait_for_http(f"http://127.0.0.1:{debug_port}/json/list", timeout=20)
            asyncio.run(capture_all(base_url, debug_port))
        finally:
            chrome_proc.terminate()
            st_proc.terminate()
            for p in (chrome_proc, st_proc):
                try:
                    p.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
