"""Offline API configuration-patch tests."""

from avsync.api import Api


def test_job_config_honours_whisper_model_patch(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    api = Api(demo_mode=True)
    api.settings.whisper_model = "small"

    patched = api._build_config({
        "video_path": "x.mp4",
        "whisper_model": "tiny",
    })
    assert patched.whisper_model == "tiny"

    # An omitted or empty override retains the saved explicit model choice.
    assert api._build_config({"video_path": "x.mp4"}).whisper_model == "small"
    assert api._build_config({
        "video_path": "x.mp4", "whisper_model": "",
    }).whisper_model == "small"
