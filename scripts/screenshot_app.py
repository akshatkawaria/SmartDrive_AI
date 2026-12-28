"""Smoke test the deployed UI and capture the README images with Playwright."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

root = Path(__file__).resolve().parents[1]
out = root / "reports/figures/web"
out.mkdir(exist_ok=True)
url = os.getenv("APP_URL", "http://127.0.0.1:8000")

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
    for width in [1366, 768, 390]:
        page = browser.new_page(viewport={"width": width, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        expect(page.locator(".status-pill")).to_contain_text("ready")

        def capture(name):
            page.evaluate("window.scrollTo(0,0)")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (name, width)
            assert not errors, errors
            if width == 1366 or width == 390 and name == "insights":
                page.screenshot(path=out/f"{name}-{width}.png", full_page=True)

        def click(name):
            target = page.get_by_role("button", name=name, exact=True)
            if not target.is_visible() and page.locator(".mobile").is_visible() and name in ("Live Drive", "Dashboard", "Trip Insights", "Analyse Trip", "Model & Project"):
                page.locator(".mobile").click()
            target.click(timeout=5000)

        page.get_by_label("Simulation time").fill("0.36")
        capture("dashboard")
        click("Cruise")
        expect(page.locator(".lesson b")).to_have_text("0.0 m/s²")
        click("Brake")
        page.get_by_label("Simulation time").fill("0.5")
        expect(page.locator(".lesson b")).to_have_text("7.1 m/s²")
        click("Play simulation")
        expect(page.get_by_label("Simulation time")).not_to_have_value("0.5")
        click("Pause simulation")
        click("Live Drive")
        expect(page.get_by_role("button", name="Start Drive")).to_be_visible()
        expect(page.locator(".drive-status")).to_contain_text("Gyroscope")
        capture("live")
        click("Trip Insights")
        expect(page.locator(".empty")).to_contain_text("No trip")
        click("Analyse Trip")
        capture("analyse")
        click("Analyse demo trip")
        expect(page.locator(".verdict")).to_be_visible(timeout=15000)
        capture("insights")
        expect(page.locator(".windowRow")).to_have_count(1)
        page.get_by_label("Replay position").fill("45")
        expect(page.locator(".windowRow")).to_have_count(2)
        page.get_by_text("Sensor Analysis Lab", exact=True).click()
        signal = page.get_by_label("Sensor signal")
        expect(signal.locator("option")).to_have_count(7)
        for index in range(7):
            signal.select_option(index=index)
            expect(page.locator(".recharts-line-curve")).to_have_count(3 if index >= 5 else 1)
        cursor = page.locator(".recharts-reference-line-line")
        before = cursor.get_attribute("x1")
        page.get_by_label("Replay position").fill("55")
        expect(cursor).not_to_have_attribute("x1", before)
        capture("sensors")
        page.get_by_label("Replay position").fill("0")
        page.get_by_role("button", name="Play").click()
        expect(page.locator("input[type=range]")).not_to_have_value("0")
        page.get_by_role("button", name="Pause").click()
        click("Dashboard")
        expect(page.locator(".latest")).to_have_count(1)
        click("Model & Project")
        capture("model")
        page.get_by_text("Technical results").click()
        charts = page.locator("details details").filter(has=page.locator("img"))
        expect(charts).to_have_count(7)
        for chart in charts.all():
            chart.locator("summary").click()
            image = chart.locator("img")
            image.scroll_into_view_if_needed()
            image.evaluate("img => img.decode()")
            assert image.evaluate("img => img.naturalWidth > 0 && img.naturalHeight > 0")
        for tab in ["Datasets", "Methodology", "About & Limitations"]:
            click(tab)
            if tab == "Methodology":
                expect(page.locator(".covering")).to_have_count(2)
                page.get_by_label("Example time in seconds").fill("10")
                expect(page.locator(".covering")).to_have_count(1)
            assert not errors
        if width == 1366:
            click("Analyse Trip")
            click("Single CSV")
            page.locator("input[type=file]").set_input_files(root/"data/demo/wawage_driver-4.csv")
            page.locator("form button").click()
            expect(page.locator(".lead")).to_contain_text("driver-4")
            click("Analyse Trip")
            click("Sensor Record")
            import pandas as pd
            data = pd.read_csv(root/"data/demo/wawage_driver-1.csv")
            for i, name in enumerate(["accelerometer", "gyroscope"]):
                axes = data.iloc[:, 1+i*3:4+i*3].copy()
                axes.columns = ["X", "Y", "Z"]
                axes["Milliseconds"] = data.iloc[:, 0]*1000
                page.locator(f"input[name={name}]").set_input_files({
                    "name": name+".csv", "mimeType": "text/csv",
                    "buffer": axes.to_csv(index=False).encode()
                })
            page.locator("form button").click()
            expect(page.locator(".verdict")).to_be_visible(timeout=15000)
            click("Analyse Trip")
            click("UAH-DriveSet")
            if page.locator("select").count():
                page.locator(".upload-panel button").click()
                expect(page.locator("polyline").first).to_be_visible(timeout=15000)
        page.close()
        print("Passed at", width)
    browser.close()
