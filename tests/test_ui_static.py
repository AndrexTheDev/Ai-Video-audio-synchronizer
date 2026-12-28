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


def test_profile_cards_keep_saving_after_rerender():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    init_source = source.split("async function init()", 1)[1].split(
        "\nfunction updateEmotionHdState", 1
    )[0]

    # Re-rendering must retain the handler that persists every selection.
    assert "paintCreateProfiles();" in init_source
    assert 'renderProfileCards($("#profileCards"), selectedProfile, (x) => { selectedProfile = x; });' not in init_source
