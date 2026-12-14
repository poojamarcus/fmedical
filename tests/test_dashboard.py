"""Smoke test: the Streamlit dashboard renders all tabs without raising."""
from __future__ import annotations

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_renders() -> None:
    """Load the app once (no simulation is started) and check there are no exceptions."""
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(b.label == "Run simulation" for b in at.button)
