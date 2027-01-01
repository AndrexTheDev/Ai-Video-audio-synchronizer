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


def test_job_start_handlers_wait_for_settings_and_stop_on_save_error():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    start = source.split('$("#startBtn").addEventListener', 1)[1].split(
        '$("#cancelBtn")', 1
    )[0]
    batch = source.split('$("#batchStartBtn").addEventListener', 1)[1].split(
        '$("#batchCancelBtn")', 1
    )[0]

    for block, method in ((start, "start_transcribe"), (batch, "start_batch")):
        save = 'saved = await callApi("save_settings"'
        assert save in block
        assert "if (!saved || !saved.ok)" in block
        assert block.index(save) < block.index(f'callApi("{method}"')


def test_download_starts_check_errors_before_starting_polling():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    models = source.split("function downloadOne(id)", 1)[1].split(
        "/* ================= settings", 1
    )[0]
    assert 'started = await callApi("download_component"' in models
    assert "if (!started || !started.ok)" in models
    assert models.index('started = await callApi("download_component"') < models.index(
        "modelDlTimer = setInterval"
    )
    assert "if (!r || !r.ok) throw new Error" in models
    assert "r.results[id] || r.results._fatal" in models

    wizard = source.split("async function startWizardDownloads(ids)", 1)[1].split(
        "function renderWizard()", 1
    )[0]
    assert 'const r = await callApi("start_downloads"' in wizard
    assert "if (!r || !r.ok)" in wizard
    assert wizard.index('const r = await callApi("start_downloads"') < wizard.index(
        "startWizPoll()"
    )
    assert 'next.textContent = "Retry download →"' in wizard
    wizard_poll = source.split("function startWizPoll()", 1)[1].split(
        "function stopWizPoll()", 1
    )[0]
    assert "catch (error)" in wizard_poll


def test_job_poll_awaits_completion_callback():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    poll = source.split("function startPolling(onDone)", 1)[1].split(
        "function stopPolling()", 1
    )[0]

    assert "await onDone(r.status)" in poll
    assert "catch (error)" in poll


def test_batch_poll_handles_api_errors():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    poll = source.split("async function pollBatch()", 1)[1].split(
        '$("#batchStartBtn")', 1
    )[0]

    assert "if (!r || !r.ok) throw new Error" in poll
    assert "catch (error)" in poll


def test_wizard_persistence_controls_wait_for_success():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "avsync" / "ui" / "app.js"
    ).read_text(encoding="utf-8")
    finish = source.split('$("#wizNext").addEventListener', 1)[1].split(
        "/* ================= boot", 1
    )[0]

    assert 'finished = await callApi("finish_first_run")' in finish
    assert "if (!finished || !finished.ok)" in finish
    assert finish.index("if (!finished || !finished.ok)") < finish.index(
        "closeWizard();"
    )

    reset = source.split('$("#resetWizardBtn").addEventListener', 1)[1].split(
        "function renderRecent()", 1
    )[0]
    assert 'reset = await callApi("reset_first_run")' in reset
    assert "if (!reset || !reset.ok)" in reset
    assert reset.index("if (!reset || !reset.ok)") < reset.index(
        'BOOT = await callApi("get_bootstrap")'
    )
