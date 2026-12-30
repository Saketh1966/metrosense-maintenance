"""Real end-to-end smoke run and Playwright UI verification + screenshot capture for MetroSense."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(proxy_var, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["METROSENSE_DB_PATH"] = str(ROOT / "data" / "metrosense_smoke.db")
    smoke_db = Path(env["METROSENSE_DB_PATH"])
    if smoke_db.exists():
        smoke_db.unlink()

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "source.metrosense.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    client = httpx.Client(trust_env=False, timeout=30.0)
    try:
        ready = False
        last_err = ""
        for _ in range(40):
            try:
                r = client.get(f"{base_url}/api/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("model_bundle_ready"):
                    ready = True
                    break
                last_err = f"status={r.status_code} body={r.text}"
            except Exception as exc:
                last_err = repr(exc)
            time.sleep(0.5)
        if not ready:
            proc.terminate()
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"MetroSense API server failed to become ready. last_err={last_err}\nOutput:\n{out}")

        # Exercise replay -> alert -> review -> work order flow on real MetroPT-3 partitions
        client.post(f"{base_url}/api/replay/reset?model_name=autoencoder").raise_for_status()
        client.post(f"{base_url}/api/replay/seek/F3?hours_before=2&model_name=autoencoder").raise_for_status()
        rep = client.post(
            f"{base_url}/api/replay/run",
            json={"steps": 180, "model_name": "autoencoder", "auto_draft_work_order": True},
        )
        rep.raise_for_status()
        rep_json = rep.json()
        print("Smoke replay state:", rep_json["state"])

        alerts = client.get(f"{base_url}/api/alerts").json()
        if not alerts:
            raise RuntimeError("Expected at least 1 alert during F3 replay smoke run")
        aid = alerts[0]["alert_id"]
        client.post(
            f"{base_url}/api/alerts/{aid}/review",
            json={"status": "confirmed_fault", "reviewer": "smoke-operator", "note": "Verified F3 air leak replay"},
        ).raise_for_status()

        # Browser UI verification and screenshot using installed Chrome if available
        from playwright.sync_api import sync_playwright

        chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        launch_kwargs: dict = {"headless": True, "args": ["--no-proxy-server", "--disable-gpu"]}
        if chrome_exe.exists():
            launch_kwargs["executable_path"] = str(chrome_exe)

        errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_selector("#benchmark-body tr", timeout=15000)
            page.wait_for_timeout(1200)
            title = page.title()
            health_pill = page.inner_text("#health-pill")
            bench_rows = page.locator("#benchmark-body tr").count()
            chart_svgs = page.locator("#health-chart svg").count()
            screenshot_path = ROOT / "reports" / "ui_dashboard.png"
            page.screenshot(path=str(screenshot_path), full_page=True)
            browser.close()

        if errors:
            raise RuntimeError(f"Browser console/page errors observed: {errors}")
        print(f"UI verified: title={title!r}, pill={health_pill!r}, bench_rows={bench_rows}, chart_svgs={chart_svgs}, screenshot={screenshot_path}")
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
