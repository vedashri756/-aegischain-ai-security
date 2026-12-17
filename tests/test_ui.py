"""Streamlit AppTest regression suite covering all 5 Observatory modes."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_observatory_ui_renders_all_modes_without_exceptions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "src" / "aegischain" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    assert len(at.exception) == 0

    for nav_key in ("nav_supply", "nav_ast", "nav_manifold", "nav_arena", "nav_replay"):
        btn = next(b for b in at.button if b.key == nav_key)
        btn.click().run()
        assert len(at.exception) == 0, f"UI exception in mode {nav_key}: {at.exception}"
