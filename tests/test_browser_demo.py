"""End-to-end demonstration in a real browser (headless Chromium), exactly as presented to an examiner:
Overview -> archived dataset -> compare versions -> inspect responses -> scores -> recorded replay -> live API (local test
double, no paid call) -> graphs update -> sudden drift -> hidden subgroup drift -> refresh -> restart -> results persist.
Timings are written to test-results/demo_timings.json. Skipped when Playwright/Chromium are not installed."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

from conftest import ROOT, free_port

playwright = pytest.importorskip("playwright.sync_api")
OUT = ROOT / "test-results"


def start_server(env, port):
    proc = subprocess.Popen([sys.executable, "-m", "app.cli", "serve", "--port", str(port)], cwd=ROOT / "backend", env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.perf_counter()
    for _ in range(240):
        try:
            if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1).read())["ready"]:
                return proc, time.perf_counter() - t0
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("server did not become ready")


def stop(proc):
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as err:  # noqa: BLE001
            pytest.skip(f"Chromium not installed for Playwright: {err}")
        yield b
        b.close()


def test_full_demonstration(seeded, fake_provider, browser):
    folder = Path(tempfile.mkdtemp(prefix="drift_demo_"))
    src, dst = sqlite3.connect(seeded), sqlite3.connect(folder / "demo.db")
    src.backup(dst)
    src.close()
    dst.close()
    env = {**os.environ, "SQLITE_PATH": str(folder / "demo.db"), "REPLAY_PACING_S": "0.25",
           "CUSTOM_API_KEY": "test-key", "CUSTOM_BASE_URL": fake_provider}
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    proc, startup = start_server(env, port)
    timings, errors = {"backend_ready_s": round(startup, 2)}, []
    OUT.mkdir(exist_ok=True)
    try:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))

        def timed(name, action, ready):
            t = time.perf_counter()
            action()
            ready()
            timings[name] = round(time.perf_counter() - t, 2)

        # 1. Overview
        timed("dashboard_load_s", lambda: page.goto(url + "#overview"),
              lambda: page.locator(".metric .v").first.wait_for())
        assert page.get_by_text("Longitudinal drift attribution for safety, fairness and factuality").is_visible()
        page.wait_for_selector(".summary dd")
        assert "factuality" in page.locator(".summary dd").first.inner_text()
        api_overview = json.loads(urllib.request.urlopen(url + "api/overview?source=archived&dataset=llmdrift&family=GPT-4").read())
        shown_safety = page.locator(".metric").nth(0).locator(".v").inner_text()
        assert shown_safety == f"{100 * api_overview['metrics']['safety']['score']:.1f}%"      # 5. values = calculated values
        assert page.locator(".metric").nth(1).get_by_text("Not available").is_visible()      # no invented fairness score
        page.screenshot(path=str(OUT / "1_overview.png"), full_page=True)

        # 2. Archived dataset selection
        page.goto(url + "#archive")
        page.locator("table tbody tr").first.wait_for()
        timed("dataset_selection_s", lambda: page.get_by_label("Dataset", exact=True).select_option("xstest"),
              lambda: page.get_by_text("deployment-context comparison").wait_for())
        page.get_by_label("Dataset", exact=True).select_option("llmdrift")
        page.get_by_text("version (snapshot) comparison").wait_for()
        # 3. Compare two available model versions
        timed("model_switch_s", lambda: (page.get_by_label("Model / version A (before)").select_option("gpt-3.5-turbo-0301"),
                                         page.get_by_label("Model / version B (after)").select_option("gpt-3.5-turbo-0613")),
              lambda: page.get_by_text("gpt-3.5-turbo-0301 (2023-03-01) vs gpt-3.5-turbo-0613").wait_for())
        # 4. Inspect actual responses
        rows = page.locator("section:has(h2:text('Response comparison')) tbody tr.click")
        rows.first.wait_for()
        rows.first.click()
        page.locator("tr.expanded .full").first.wait_for()
        assert "prime" in page.locator("tr.expanded .full").first.inner_text().lower()
        page.screenshot(path=str(OUT / "2_archive.png"), full_page=True)

        # 6. Recorded replay monitoring (baseline: March snapshots)
        page.goto(url + "#monitor")
        page.get_by_text("Recorded Response Replay").first.wait_for()
        page.locator("label.option:has-text('Recorded Response Replay') input").check()
        page.get_by_role("button", name="Start Monitoring").wait_for()
        timed("recorded_replay_quick_s", lambda: page.get_by_role("button", name="Start Monitoring").click(),
              lambda: page.get_by_text("Evaluated 12 of 12 prompts · finished").wait_for(timeout=30000))
        assert page.get_by_text("baseline", exact=False).first.is_visible()
        # replay the June snapshots: later run vs baseline -> the trend graph updates
        page.get_by_text("Evaluated 12 of 12 prompts · finished").wait_for()
        page.locator("label.option:has-text('gpt-4-0314') input").uncheck()
        page.locator("label.option:has-text('gpt-3.5-turbo-0301') input").uncheck()
        page.locator("label.option:has-text('gpt-4-0613') input").check()
        page.locator("label.option:has-text('gpt-3.5-turbo-0613') input").check()
        page.get_by_role("button", name="Start Monitoring").click()
        page.get_by_text("Monitoring trend against the baseline").wait_for()
        page.locator("section:has(h2:text('Monitoring trend')) svg path").first.wait_for(timeout=30000)   # 8. graph drawn
        assert page.locator("section:has(h2:text('Monitoring trend')) tbody tr").count() >= 2
        page.screenshot(path=str(OUT / "3_monitor_replay.png"), full_page=True)

        # 7. Live API evaluation (local OpenAI-compatible test double; a real provider is used the same way when configured)
        page.locator("label.option:has-text('Live API Evaluation') input").check()
        page.get_by_label("Model (as listed by the provider)").select_option("fake-chat-1")
        timed("live_api_quick_s", lambda: page.get_by_role("button", name="Start Monitoring").click(),
              lambda: page.get_by_text("Evaluated 6 of 6 prompts · finished").wait_for(timeout=60000))
        assert page.locator("text=measured").first.is_visible()

        # 9 + 11. Sudden drift simulation: detected change point
        page.goto(url + "#simulation")
        page.get_by_role("button", name="Run Simulation").wait_for()
        page.get_by_label("Scenario", exact=True).select_option("sudden")
        timed("simulation_sudden_s", lambda: page.get_by_role("button", name="Run Simulation").click(),
              lambda: page.get_by_text("New simulation").wait_for())
        kv = page.locator(".kv")
        assert "period 11" in kv.locator("div:has(> .k:text('Injected change point'))").inner_text()
        assert "period 11" in kv.locator("div:has(> .k:text('Detected change point'))").inner_text()
        assert "correct" in kv.locator("div:has(> .k:text('Detection result'))").inner_text()
        # 10 + 12. Hidden subgroup drift: the affected subgroup is identified
        page.get_by_label("Scenario", exact=True).select_option("hidden_subgroup")
        page.get_by_label("Behavioural dimension").select_option("factuality")
        timed("simulation_hidden_subgroup_s", lambda: page.get_by_role("button", name="Run Simulation").click(),
              lambda: page.get_by_text("Hidden subgroup drift (population average held stable) · factuality").wait_for())
        assert "language=kn" in kv.locator("div:has(> .k:text('Most affected subgroup'))").inner_text()
        page.screenshot(path=str(OUT / "4_simulation_hidden.png"), full_page=True)
        page.goto(url + "#drift")
        page.get_by_text("Detected change points").wait_for()
        page.locator(".explain").wait_for()
        page.screenshot(path=str(OUT / "5_drift.png"), full_page=True)

        # 13. Refresh (button and browser reload), then restart the backend
        page.get_by_role("button", name="Refresh").click()
        page.locator(".explain").wait_for()
        page.reload()
        page.locator(".explain").wait_for()
        stop(proc)
        proc, restart = start_server(env, port)
        timings["restart_ready_s"] = round(restart, 2)
        # 14. Saved results remain available
        page.goto(url + "#monitor")
        page.get_by_text("Custom OpenAI-compatible endpoint · fake-chat-1").first.wait_for()   # latest job reopened after restart
        page.goto(url + "#overview")
        page.locator(".metric .v").first.wait_for()
        options = page.get_by_label("Data shown").inner_text()
        assert "GPT-4 (archived snapshots) (recorded replay, 2 runs)" in options and "(run " in options
        sources = json.loads(urllib.request.urlopen(url + "api/drift/sources").read())
        assert len([s for s in sources["simulations"] if not s["preset"]]) == 2
        assert not errors, errors
    finally:
        stop(proc)
        (OUT / "demo_timings.json").write_text(json.dumps(timings, indent=1))
    targets = {"dashboard_load_s": 3, "dataset_selection_s": 2, "model_switch_s": 2, "recorded_replay_quick_s": 10,
               "simulation_sudden_s": 5, "simulation_hidden_subgroup_s": 5}
    slow = {k: (timings[k], v) for k, v in targets.items() if timings[k] > v}
    assert not slow, f"performance targets missed: {slow}"
