"""Tests for the maintainer-only Piper MODEL_CARD audit helper."""

import io
import tarfile

import pytest

from scripts.audit_voice_licenses import read_model_card, summarize_model_card


def _archive(tmp_path, members):
    path = tmp_path / "voice.tar.bz2"
    with tarfile.open(path, "w:bz2") as tar:
        for name, content in members.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_read_model_card_from_packaged_archive(tmp_path):
    archive = _archive(tmp_path, {
        "voice/MODEL_CARD": "# Voice\nLicense: CC0\n",
        "voice/model.onnx": "not needed",
    })
    assert read_model_card(archive) == "# Voice\nLicense: CC0\n"


def test_read_model_card_rejects_missing_card(tmp_path):
    archive = _archive(tmp_path, {"voice/model.onnx": "not needed"})
    with pytest.raises(ValueError, match="no MODEL_CARD"):
        read_model_card(archive)


def test_summarize_model_card_extracts_license_and_training_chain():
    card = """# Model card
## Dataset
* URL: https://example.test/dataset
* License: CC0
## Training
Finetuned from U.S. English lessac voice
(medium quality).
"""
    assert summarize_model_card(card) == {
        "license": "CC0",
        "dataset_url": "https://example.test/dataset",
        "training": "Finetuned from U.S. English lessac voice (medium quality).",
    }
