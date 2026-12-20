"""Record the live Kiln app for the walkthrough video, with a tracked cursor.

Drives the running Streamlit app (http://localhost:8501) with Playwright and
the locally installed Chrome.  The pointer really moves and clicks; each saved
frame stores where it was, so the composer can draw a smooth cursor and click
ripples (headless screenshots don't include the system pointer).

    .venv/bin/python scripts/demo/record.py /path/to/out

Writes OUT/<scene>/NNNN.jpg plus OUT/<scene>/track.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://localhost:8501"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OBJECTIVE = ("Find stable, earth-abundant materials for alkaline water electrolysis. "
             "Prioritize low material cost and stability under alkaline conditions.")


class Rec:
    def __init__(self, page: Page, out: Path) -> None:
        self.page, self.out = page, out
        self.x, self.y = 900.0, 520.0
        self.scene, self.track = "", []

    def start(self, scene: str) -> None:
        self.flush()
        self.scene, self.track = scene, []
        (self.out / scene).mkdir(parents=True, exist_ok=True)

    def flush(self) -> None:
        if self.scene:
            (self.out / self.scene / "track.json").write_text(json.dumps(self.track))

    def snap(self, ticks: int = 1, click: bool = False) -> None:
        """One frame shown for `ticks` x 1/12 s, with the cursor where it is now."""
        n = len(self.track)
        path = self.out / self.scene / f"{n:04d}.jpg"
        self.page.screenshot(path=str(path), type="jpeg", quality=90)
        self.track.append({"f": path.name, "x": self.x, "y": self.y, "t": ticks, "click": click})

    def hold(self, seconds: float) -> None:
        self.snap(max(1, round(seconds * 12)))

    def move(self, x: float, y: float, steps: int | None = None) -> None:
        d = math.hypot(x - self.x, y - self.y)
        steps = steps or max(6, min(16, int(d / 45)))
        x0, y0 = self.x, self.y
        for k in range(1, steps + 1):
            t = k / steps; e = t * t * (3 - 2 * t)
            self.x, self.y = x0 + (x - x0) * e, y0 + (y - y0) * e
            self.page.mouse.move(self.x, self.y)
            if k % 2 == 0 or k == steps:
                self.snap()

    def click_at(self, x: float, y: float) -> None:
        self.move(x, y)
        self.page.mouse.click(x, y)
        self.snap(2, click=True)

    def click(self, locator, dx: float = 0, dy: float = 0) -> None:
        locator.scroll_into_view_if_needed()
        self.page.wait_for_timeout(250)
        b = locator.bounding_box()
        self.click_at(b["x"] + b["width"] / 2 + dx, b["y"] + b["height"] / 2 + dy)

    def scroll(self, dy: int, steps: int = 10) -> None:
        for _ in range(steps):
            self.page.mouse.wheel(0, dy / steps)
            self.page.wait_for_timeout(90)
            self.snap()


def settle(page: Page, extra: int = 700) -> None:
    page.wait_for_load_state("networkidle")
    try:
        page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=90000)
    except Exception:
        pass
    page.wait_for_timeout(extra)


def seg(page: Page, label: str):
    return page.locator("[data-testid='stButtonGroup'] button", has_text=label).first


def nav(page: Page, label: str):
    return page.locator("[data-testid='stSidebarNav'] a", has_text=label).first


def main(out: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        r = Rec(page, out)
        page.goto(f"{URL}/"); settle(page, 2500)

        # 1 · describe the problem
        r.start("01_describe"); r.hold(.8)
        box = page.locator("textarea").first
        r.click(box, dx=-420)
        for k in range(0, len(OBJECTIVE), 6):
            box.press_sequentially(OBJECTIVE[k:k + 6], delay=5); r.snap()
        r.hold(.6)
        r.click(page.get_by_role("button", name="Interpret request")); settle(page, 900); r.hold(1.4)
        r.move(1000, 640); r.scroll(560, 12); r.hold(1.2)
        r.scroll(600, 12); r.move(760, 560); r.hold(1.4)

        # 2 · search and test real materials
        r.start("02_search")
        run = page.get_by_role("button", name="Run screening")
        run.scroll_into_view_if_needed(); page.wait_for_timeout(300); r.hold(.4)
        r.click(run)
        t0 = time.time()
        while time.time() - t0 < 240 and not page.get_by_text("Open full analysis").count():
            r.snap(2); page.wait_for_timeout(500)
        settle(page, 1200)
        page.get_by_text("Open full analysis").scroll_into_view_if_needed(); page.mouse.wheel(0, -360); page.wait_for_timeout(500)
        r.move(1050, 420); r.hold(2.0)

        # 3 · ranked and explained
        r.start("03_rank")
        r.click(page.get_by_text("Open full analysis")); settle(page, 2200); r.hold(1.0)
        grid = page.locator("[data-testid='stDataFrame']").first.bounding_box()
        r.click_at(grid["x"] + 18, grid["y"] + 52); settle(page, 1200); r.hold(.6)
        r.move(grid["x"] + 420, grid["y"] + 300); r.scroll(640, 12); r.hold(1.6)
        r.scroll(-640, 6)
        r.click(seg(page, "Trade-offs")); settle(page, 1500); r.move(980, 520); r.hold(1.6)
        r.click(seg(page, "Uncertainty")); settle(page, 1500); r.move(1120, 470); r.hold(1.6)

        # 4 · down to the atom
        r.start("04_atom")
        r.click(seg(page, "Ranking")); settle(page, 1200)
        grid = page.locator("[data-testid='stDataFrame']").first.bounding_box()
        r.click_at(grid["x"] + 18, grid["y"] + 52); settle(page, 1200)
        r.click(page.get_by_role("button", name="Open profile")); settle(page, 3500); r.hold(.8)
        r.move(1395, 260)  # keep the wheel off the 3D viewer
        r.scroll(420, 8); page.wait_for_timeout(1500); r.hold(.4)
        fr = page.locator("iframe").first.bounding_box()
        if fr:
            cx, cy = fr["x"] + fr["width"] / 2, fr["y"] + fr["height"] / 2
            r.move(cx - 140, cy + 10)
            page.mouse.down()
            for k in range(30):
                r.x, r.y = cx - 140 + k * 9, cy + 10 + math.sin(k / 5) * 18
                page.mouse.move(r.x, r.y); page.wait_for_timeout(35); r.snap()
            page.mouse.up(); r.hold(.8)
        r.move(1395, 300)  # leave the viewer before scrolling, or the wheel zooms the crystal
        r.scroll(-500, 6)
        r.click(seg(page, "Properties")); settle(page, 1300); r.move(980, 600); r.hold(1.6)

        # 5 · plan the experiments
        r.start("05_plan")
        r.click(nav(page, "Intelligence")); settle(page, 2500); r.hold(.8)
        r.move(900, 520); r.scroll(500, 10); r.hold(1.0); r.scroll(-500, 6)
        r.click(seg(page, "Next experiments")); settle(page, 1200); r.hold(.4)
        r.click(page.get_by_role("button", name="Plan batch")); settle(page, 2500)
        r.move(1100, 640); r.hold(2.2)

        # 6 · hand over the report
        r.start("06_report")
        r.click(nav(page, "Research assistant")); settle(page, 2500); r.hold(.4)
        r.click(page.get_by_text("Why is", exact=False).first); settle(page, 3000); r.hold(.6)
        r.move(980, 620); r.scroll(520, 10); r.hold(1.0)
        r.click(nav(page, "Analyze")); settle(page, 2500)
        r.click(seg(page, "Export")); settle(page, 1800); r.hold(.6)
        r.move(1000, 640); r.scroll(1000, 16); r.hold(1.8)
        r.flush()
        browser.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
