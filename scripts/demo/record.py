"""Record frames of the live Kiln app for the walkthrough video.

Drives the running Streamlit app (http://localhost:8501) with Playwright and
the locally installed Chrome, saving JPEG frames per scene into OUT/<scene>/.

    .venv/bin/python scripts/demo/record.py /path/to/out
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://localhost:8501"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OBJECTIVE = ("Find promising, stable, earth-abundant materials for alkaline water electrolysis. "
             "Prioritize low material cost and good stability under alkaline operating conditions.")


class Recorder:
    def __init__(self, page: Page, out: Path) -> None:
        self.page, self.out, self.scene, self.n = page, out, "", 0

    def start(self, scene: str) -> None:
        self.scene, self.n = scene, 0
        (self.out / scene).mkdir(parents=True, exist_ok=True)

    def snap(self, hold: int = 1) -> None:
        """Save a frame; `hold` repeats it so the composer can show it longer."""
        path = self.out / self.scene / f"{self.n:04d}.jpg"
        self.page.screenshot(path=str(path), type="jpeg", quality=90)
        for k in range(1, hold):
            (self.out / self.scene / f"{self.n + k:04d}.jpg").write_bytes(path.read_bytes())
        self.n += hold

    def burst(self, seconds: float, every: float = .35) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.snap()
            time.sleep(every)

    def smooth_scroll(self, dy: int, steps: int = 8) -> None:
        for _ in range(steps):
            self.page.mouse.wheel(0, dy / steps)
            self.page.wait_for_timeout(120)
            self.snap()


def settle(page: Page, extra: int = 800) -> None:
    page.wait_for_load_state("networkidle")
    try:
        page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    except Exception:
        pass
    page.wait_for_timeout(extra)


def seg(page: Page, label: str) -> None:
    """Click a segmented-control option (Streamlit renders these as a button group)."""
    page.locator("[data-testid='stButtonGroup'] button", has_text=label).first.click()


def main(out: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        r = Recorder(page, out)

        # 1 · the client's request
        page.goto(f"{URL}/"); settle(page, 2500)
        r.start("01_request"); r.snap(3)
        box = page.locator("textarea").first
        box.click()
        for k in range(0, len(OBJECTIVE), 7):
            box.press_sequentially(OBJECTIVE[k:k + 7], delay=8)
            r.snap()
        r.snap(4)
        page.get_by_role("button", name="Interpret request").click(); settle(page, 1200)
        r.snap(6)
        r.smooth_scroll(520, 10); r.snap(6)
        r.smooth_scroll(560, 10); r.snap(8)

        # 2 · run the real screening
        r.start("02_run")
        run = page.get_by_role("button", name="Run screening")
        run.scroll_into_view_if_needed(); page.wait_for_timeout(400); r.snap(3)
        run.click()
        t0 = time.time()
        while time.time() - t0 < 240:
            r.snap(); page.wait_for_timeout(450)
            if page.get_by_text("Open full analysis").count():
                break
        settle(page, 1500)
        page.get_by_text("Open full analysis").scroll_into_view_if_needed(); page.wait_for_timeout(600)
        page.mouse.wheel(0, -380); page.wait_for_timeout(500)
        r.snap(10)

        # 3 · ranked, explained results
        page.goto(f"{URL}/analyze"); settle(page, 3000)
        r.start("03_rank"); r.snap(8)
        grid = page.locator("[data-testid='stDataFrame']").first.bounding_box()
        page.mouse.click(grid["x"] + 18, grid["y"] + 52); settle(page, 1500)
        r.snap(4)
        r.smooth_scroll(700, 12); r.snap(10)
        page.mouse.wheel(0, -3000); page.wait_for_timeout(400)
        seg(page, "Trade-offs"); settle(page, 1800)
        r.snap(10)
        seg(page, "Uncertainty"); settle(page, 1800)
        r.snap(10)

        # 4 · inspect a candidate in 3D
        page.goto(f"{URL}/material?uid=mp:mp-19770"); settle(page, 4000)
        r.start("04_material"); r.snap(6)
        r.smooth_scroll(420, 8); page.wait_for_timeout(1500); r.snap(3)
        frame = page.locator("iframe").first.bounding_box()
        if frame:
            cx, cy = frame["x"] + frame["width"] / 2, frame["y"] + frame["height"] / 2
            page.mouse.move(cx - 120, cy); page.mouse.down()
            for k in range(36):
                page.mouse.move(cx - 120 + k * 7, cy + (k % 12 - 6) * 2); page.wait_for_timeout(40); r.snap()
            page.mouse.up()
            page.mouse.click(cx + 4, cy + 4); page.wait_for_timeout(600); r.snap(6)
        seg(page, "Properties"); settle(page, 1500)
        page.mouse.wheel(0, -300); page.wait_for_timeout(400)
        r.snap(10)

        # 5 · the models, honestly calibrated
        page.goto(f"{URL}/intelligence"); settle(page, 3000)
        r.start("05_models"); r.snap(8)
        r.smooth_scroll(520, 10); r.snap(8)

        # 6 · plan the next experiments
        page.mouse.wheel(0, -4000); page.wait_for_timeout(400)
        seg(page, "Next experiments"); settle(page, 1500)
        r.start("06_batch"); r.snap(4)
        page.get_by_role("button", name="Plan batch").click(); settle(page, 2500)
        r.snap(10)

        # 7 · ask the assistant, get the report
        page.goto(f"{URL}/assistant"); settle(page, 3000)
        r.start("07_assistant"); r.snap(4)
        page.get_by_text("Why is", exact=False).first.click(); settle(page, 3000)
        r.snap(4); r.smooth_scroll(500, 10); r.snap(8)
        page.goto(f"{URL}/analyze"); settle(page, 3000)
        seg(page, "Export"); settle(page, 2000)
        r.start("08_report"); r.snap(6); r.smooth_scroll(900, 14); r.snap(8)
        browser.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
