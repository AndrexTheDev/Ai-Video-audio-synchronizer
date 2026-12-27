"""Download the public Piper archives and preserve their MODEL_CARD evidence.

This is an opt-in maintainer/CI utility, not part of application startup.  It
writes a JSON report containing the exact model card shipped in each archive;
the archives themselves are temporary and are never added to the repository.

Usage:
    python scripts/audit_voice_licenses.py --output /tmp/voice-licenses.json
    python scripts/audit_voice_licenses.py --only de_DE-thorsten-medium
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avsync.catalog import PIPER_VOICES, SHERPA_TTS_BASE  # noqa: E402


def read_model_card(archive: Path) -> str:
    """Return the MODEL_CARD from a sherpa-onnx tar.bz2 voice archive."""
    with tarfile.open(archive, mode="r:bz2") as tar:
        members = [
            member for member in tar.getmembers()
            if member.isfile()
            and PurePosixPath(member.name).name in {"MODEL_CARD", "MODEL_CARD.txt"}
        ]
        if not members:
            raise ValueError(f"{archive.name}: no MODEL_CARD in archive")
        if len(members) > 1:
            raise ValueError(f"{archive.name}: multiple MODEL_CARD files")
        extracted = tar.extractfile(members[0])
        if extracted is None:
            raise ValueError(f"{archive.name}: MODEL_CARD could not be read")
        return extracted.read().decode("utf-8")


def summarize_model_card(card: str) -> dict:
    """Extract the small, annotation-friendly licensing evidence from a card."""
    def section(name: str) -> str:
        match = re.search(
            rf"(?ms)^## {re.escape(name)}\s*$\n(.*?)(?=^## |\Z)", card
        )
        return match.group(1) if match else ""

    dataset = section("Dataset")
    license_match = re.search(r"(?m)^\*\s*License:\s*(.+)$", dataset)
    url_match = re.search(r"(?m)^\*\s*URL:\s*(.+)$", dataset)
    training = " ".join(section("Training").split())
    return {
        "license": license_match.group(1).strip() if license_match else "NOT STATED",
        "dataset_url": url_match.group(1).strip() if url_match else "",
        "training": training,
    }


def audit_voice(voice, directory: Path) -> dict:
    url = f"{SHERPA_TTS_BASE}/{voice.asset_name}"
    archive = directory / voice.asset_name
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "AVSync-license-audit/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    try:
        card = read_model_card(archive)
    finally:
        archive.unlink(missing_ok=True)
    return {
        "id": voice.id,
        "asset": voice.asset_name,
        "url": url,
        "sha256": digest.hexdigest(),
        "model_card": card,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("voice-license-audit.json"))
    parser.add_argument(
        "--only", action="append", default=[], metavar="VOICE_ID",
        help="audit only this voice id (repeatable)",
    )
    parser.add_argument(
        "--asset", action="append", default=[], metavar="ARCHIVE_NAME",
        help="audit an arbitrary sherpa-onnx tts-models archive (repeatable)",
    )
    parser.add_argument(
        "--compact", action="store_true",
        help="write only license/dataset/training fields (for CI annotations)",
    )
    args = parser.parse_args(argv)
    if args.asset and args.only:
        parser.error("use either --asset or --only, not both")
    voices = PIPER_VOICES
    if args.asset:
        voices = [SimpleNamespace(id=name, asset_name=name) for name in args.asset]
    elif args.only:
        requested = set(args.only)
        known = {voice.id for voice in voices}
        unknown = requested - known
        if unknown:
            parser.error(f"unknown voice ids: {', '.join(sorted(unknown))}")
        voices = [voice for voice in voices if voice.id in requested]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="avsync-voice-licenses-") as temporary:
        directory = Path(temporary)
        report = []
        for voice in voices:
            print(f"Auditing {voice.id}…", flush=True)
            record = audit_voice(voice, directory)
            if args.compact:
                record = {"id": record["id"], **summarize_model_card(record["model_card"])}
            report.append(record)
    args.output.write_text(
        json.dumps(
            {"voices": report}, ensure_ascii=False,
            indent=None if args.compact else 2,
            separators=(",", ":") if args.compact else None,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(report)} model cards to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
