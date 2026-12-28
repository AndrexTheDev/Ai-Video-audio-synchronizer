"""Static offline checks for browser code that needs no JS test runtime."""

from pathlib import Path


def test_wizard_dots_use_declared_step_titles():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")

    # WIZ_STEPS was never defined; using it prevented the first-run wizard
    # from rendering. The five titles are the single source of step count.
    assert "WIZ_STEPS" not in source
    assert 'innerHTML = WIZ_TITLES.map' in source
