from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_discover_renders_and_interprets_without_network():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any("Discover" in t.value for t in app.title)
    app.text_area(key="objective").set_value("Cobalt-free sodium-ion cathode with high energy density").run()
    next(b for b in app.button if b.label == "Interpret request").click().run()
    assert not app.exception
    spec = app.session_state["spec"]
    assert spec.application == "battery_cathode"
    assert "Co" in spec.exclude_elements
    assert any("Run screening" in b.label for b in app.button)


def test_pages_render_with_a_run(tmp_path):
    from dataclasses import replace

    from kiln.screening.engine import ScreeningSpec, run_screening
    from tests.conftest import db_material, rocksalt

    pool = [replace(db_material("u1", "MgO", rocksalt(), energy_above_hull=0.0, band_gap=4.5), source="upload"),
            replace(db_material("u2", "NaCl", rocksalt(5.6, "Na", "Cl"), energy_above_hull=0.05, band_gap=5.0), source="upload")]
    run = run_screening(ScreeningSpec(application="general", providers=(), use_ml=False, use_literature=False, mc_samples=50), uploads=pool)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["run"] = run
    app.run()
    for page in ("app_pages/analyze.py", "app_pages/assistant.py", "app_pages/projects.py", "app_pages/intelligence.py"):
        app.switch_page(page).run()
        assert not app.exception, page
    app.session_state["selected_uid"] = run.ranked()[0].uid
    app.switch_page("app_pages/material.py").run()
    assert not app.exception
    assert any("MgO" in t.value for t in app.title)
