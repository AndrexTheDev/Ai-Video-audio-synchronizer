"""Catalog, download plan, downloader and budget tests."""

import hashlib
import sys
import zipfile
from types import SimpleNamespace

import pytest

from avsync import catalog
from avsync.catalog import DownloadContext, DownloadError
from avsync.engines import char_budget, length_warning


def test_component_ids_unique_and_core_locked():
    ctx = DownloadContext(target_lang="de", profile="balanced", whisper_model="small")
    comps = catalog.all_components(ctx)
    ids = [c.id for c in comps]
    assert len(ids) == len(set(ids))
    by_id = {c.id: c for c in comps}
    # Emotion core is mandatory & built-in; ffmpeg is a locked core download.
    assert by_id["emotion-core"].locked and by_id["emotion-core"].spec_kind == "bundled"
    assert by_id["ffmpeg"].locked
    # Emotion HD is recommended-by-default, Kokoro/Demucs/LLM are opt-in.
    assert by_id["sensevoice-hd"].default_selected
    assert not by_id["kokoro-pack"].default_selected
    assert not by_id["demucs-pack"].default_selected
    assert not by_id["llm-model"].default_selected


def test_german_voices_and_argos_pair_present():
    ctx = DownloadContext(target_lang="de", profile="balanced", whisper_model="small")
    ids = {c.id for c in catalog.all_components(ctx)}
    assert "voice-de_DE-thorsten-medium" in ids
    assert "voice-de_DE-kerstin-low" in ids
    assert "argos-en-de" in ids
    de = catalog.voices_for_lang("de")
    assert any(v.gender == "female" for v in de)
    assert any(v.gender == "male" for v in de)
    assert all(v.asset_name.endswith(".tar.bz2") for v in de if v.engine == "piper")


def test_first_run_plan_includes_core_and_llm_dependency():
    ctx = DownloadContext(target_lang="de", profile="balanced", whisper_model="small")
    plan = catalog.build_first_run_plan(
        ctx, {"llm-model", "voice-de_DE-thorsten-medium", "argos-en-de", "sensevoice-hd"}
    )
    assert "ffmpeg" in plan["ids"]
    assert "emotion-core" in plan["ids"]
    assert "llm-runtime" in plan["ids"]  # pulled in as dependency
    assert "kokoro-pack" not in plan["ids"]
    assert plan["total_mb"] > 0


def test_pip_component_install_uses_python(monkeypatch, tmp_path):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    ctx = DownloadContext(target_lang="de", profile="balanced", whisper_model="small")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(catalog.subprocess, "run", fake_run)
    result = catalog.DownloadManager().run_plan(ctx, ["chatterbox-pack"])

    assert result["chatterbox-pack"]["ok"] is True
    assert calls == [(
        [sys.executable, "-m", "pip", "install", "chatterbox-tts"],
        {"capture_output": True, "text": True},
    )]


def test_download_file_and_checksum(tmp_path):
    src = tmp_path / "payload.bin"
    data = b"hello avsync" * 1000
    src.write_bytes(data)
    dest = tmp_path / "out" / "payload.bin"
    digests = []
    catalog.download_file(src.as_uri(), dest, progress=lambda d, t: digests.append((d, t)))
    assert dest.read_bytes() == data
    assert digests and digests[-1][0] == len(data)

    sha = hashlib.sha256(data).hexdigest()
    dest2 = tmp_path / "out2.bin"
    catalog.download_file(src.as_uri(), dest2, sha256=sha)
    with pytest.raises(DownloadError):
        catalog.download_file(src.as_uri(), tmp_path / "out3.bin", sha256="0" * 64)


def test_download_stream_failure_preserves_destination_and_removes_partial_file(
    tmp_path, monkeypatch
):
    dest = tmp_path / "payload.bin"
    dest.write_bytes(b"previous-complete-file")
    partial = dest.with_name(dest.name + ".part")

    class FakeResponse:
        headers = {"Content-Length": "8"}

        def __init__(self):
            self.read_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            del size
            self.read_count += 1
            if self.read_count == 1:
                return b"new-data"
            raise OSError("disk full")

    monkeypatch.setattr(
        catalog.urllib.request, "urlopen", lambda *args, **kwargs: FakeResponse()
    )

    with pytest.raises(OSError, match="disk full"):
        catalog.download_file("https://example.invalid/payload.bin", dest)

    assert dest.read_bytes() == b"previous-complete-file"
    assert not partial.exists()


def test_download_replace_uses_durable_persistence_helpers(tmp_path, monkeypatch):
    src = tmp_path / "source.bin"
    src.write_bytes(b"new-complete-file")
    dest = tmp_path / "payload.bin"
    events = []
    monkeypatch.setattr(
        catalog.config, "_fsync_file", lambda path: events.append("file")
    )

    def replace(source, destination):
        events.append("replace")
        catalog.os.replace(source, destination)

    monkeypatch.setattr(catalog.config, "_replace_file", replace)
    monkeypatch.setattr(
        catalog.config, "_fsync_directory", lambda path: events.append("directory")
    )

    catalog.download_file(src.as_uri(), dest)

    assert events == ["file", "replace", "directory"]
    assert dest.read_bytes() == b"new-complete-file"


def test_download_file_flush_failure_preserves_previous_file(tmp_path, monkeypatch):
    src = tmp_path / "source.bin"
    src.write_bytes(b"new-complete-file")
    dest = tmp_path / "payload.bin"
    dest.write_bytes(b"previous-complete-file")
    real_fsync = catalog.config._fsync_file

    def fail_download_fsync(path):
        if path.name.endswith(".part"):
            raise OSError("file fsync failed")
        return real_fsync(path)

    monkeypatch.setattr(catalog.config, "_fsync_file", fail_download_fsync)

    with pytest.raises(OSError, match="file fsync failed"):
        catalog.download_file(src.as_uri(), dest)

    assert dest.read_bytes() == b"previous-complete-file"
    assert not (tmp_path / "payload.bin.part").exists()


def test_download_directory_flush_failure_restores_previous_file(
    tmp_path, monkeypatch
):
    src = tmp_path / "source.bin"
    src.write_bytes(b"new-complete-file")
    dest = tmp_path / "payload.bin"
    dest.write_bytes(b"previous-complete-file")

    def fail_directory_fsync(path):
        del path
        raise OSError("directory fsync failed")

    monkeypatch.setattr(catalog.config, "_fsync_directory", fail_directory_fsync)

    with pytest.raises(OSError, match="directory fsync failed"):
        catalog.download_file(src.as_uri(), dest)

    assert dest.read_bytes() == b"previous-complete-file"
    assert not (tmp_path / "payload.bin.part").exists()


def test_download_plan_reports_installation_marking_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("AVSYNC_HOME", str(tmp_path))
    ctx = DownloadContext(target_lang="de", profile="balanced")
    manager = catalog.DownloadManager()
    monkeypatch.setattr(manager, "install", lambda comp, context: "installed-path")

    def fail_mark(component_id, path=""):
        del component_id, path
        raise OSError("disk full")

    monkeypatch.setattr(catalog.config, "mark_component_installed", fail_mark)

    result = manager.run_plan(ctx, ["chatterbox-pack"])

    assert result["chatterbox-pack"]["ok"] is False
    assert "disk full" in result["chatterbox-pack"]["error"]


def test_safe_extract_blocks_path_traversal(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(DownloadError):
        catalog.safe_extract(evil, tmp_path / "dest")
    assert not (tmp_path / "evil.txt").exists()

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("folder/hello.txt", "hi")
    catalog.safe_extract(good, tmp_path / "dest2")
    assert (tmp_path / "dest2" / "folder" / "hello.txt").read_text() == "hi"


def test_char_budget_scales_with_slot_and_emotion():
    en = char_budget(4.0, "en", 1.0)
    de = char_budget(4.0, "de", 1.0)
    fast = char_budget(4.0, "en", 1.1)
    assert en == 54
    assert de < en  # German words are longer
    assert fast > en
    assert length_warning("x" * 200, en) is not None
    assert length_warning("short", en) is None


def test_piper_license_review_status_and_audited_alternatives():
    by_id = {voice.id: voice for voice in catalog.PIPER_VOICES}
    assert by_id["en_US-lessac-medium"].license_status == "restricted"
    assert "Lessac" in by_id["en_US-lessac-medium"].license_note
    assert by_id["de_DE-kerstin-low"].license_status == "restricted"
    assert "Ryan" in by_id["de_DE-kerstin-low"].license_note
    assert by_id["it_IT-riccardo-x_low"].license_status == "review_required"

    for voice_id in (
        "en_US-ljspeech-medium", "en_US-kristin-medium",
        "en_US-norman-medium", "es_ES-carlfm-x_low",
    ):
        voice = by_id[voice_id]
        assert voice.license_status == "public_domain"
        component = catalog._voice_component(voice).to_dict()
        assert component["license_status"] == "public_domain"
        assert "MODEL_CARD" in component["license"]
