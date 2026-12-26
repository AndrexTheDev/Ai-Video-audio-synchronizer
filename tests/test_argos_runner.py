"""ArgosTranslator now runs .argosmodel packages directly on CTranslate2
(no argostranslate/stanza/torch). These tests cover the routing logic,
sentence splitting and batch translation offline, using fakes injected
into the instance cache — no network, no real models.
"""

import pytest

from avsync.engines import ArgosTranslator


class _FakeSp:
    """Char-level tokenizer stand-in: encode_as_pieces -> list of chars.

    (Decoding is join + "▁" replacement in the engine, like upstream
    argostranslate, so the fake needs no decode method.)
    """

    def encode_as_pieces(self, s):
        return list(s)


class _FakeResult:
    def __init__(self, toks):
        self.hypotheses = [toks]


class _FakeCt2:
    """Reverses each token list, prefixed per call so joins are visible."""

    def translate_batch(self, tokenized, **kwargs):
        return [_FakeResult(list(reversed(toks))) for toks in tokenized]


@pytest.fixture()
def translator(tmp_path, monkeypatch):
    import avsync.config as config

    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path)
    tr = ArgosTranslator()
    return tr


def _fake_pair(tr, src, dst):
    tr._cache[(src, dst)] = (_FakeSp(), _FakeCt2())


def test_split_sentences():
    split = ArgosTranslator._split_sentences
    assert split("Hello world. How are you? Fine!") == [
        "Hello world.",
        "How are you?",
        "Fine!",
    ]
    assert split("No punctuation here") == ["No punctuation here"]
    assert split("  Spaced out.  Next one. ") == ["Spaced out.", "Next one."]


def test_translate_same_language_and_empty(translator):
    assert translator.translate("Hello.", "en", "en") == "Hello."
    assert translator.translate("  ", "en", "de") == "  "


def test_translate_pair_batches_and_joins(translator):
    _fake_pair(translator, "en", "de")
    out = translator._translate_pair("en", "de", ["ab. cd", "xy"])
    # "ab." -> ".ba", "cd" -> "dc", joined with a space; "xy" -> "yx"
    assert out == [".ba dc", "yx"]


def test_translate_pair_empty_input(translator):
    _fake_pair(translator, "en", "de")
    assert translator._translate_pair("en", "de", []) == []


def test_ensure_packages_direct_install(translator, monkeypatch):
    calls = []
    monkeypatch.setattr(
        translator, "_install_pair", lambda a, b: calls.append((a, b)) or True
    )
    translator.ensure_packages("en", "de")
    assert ("en", "de") in calls


def test_ensure_packages_pivots_via_english(translator, monkeypatch):
    calls = []

    def fake_install(a, b):
        calls.append((a, b))
        return (a, b) in {("fr", "en"), ("en", "de")}

    monkeypatch.setattr(translator, "_install_pair", fake_install)
    translator.ensure_packages("fr", "de")
    assert ("fr", "en") in calls and ("en", "de") in calls


def test_ensure_packages_no_route_raises(translator, monkeypatch):
    monkeypatch.setattr(translator, "_install_pair", lambda a, b: False)
    with pytest.raises(RuntimeError, match="No offline translation route"):
        translator.ensure_packages("en", "de")


def test_installed_pairs_from_disk(translator, tmp_path):
    base = tmp_path / "argos"
    for name in ("en__de", "pt_BR__en"):
        d = base / name
        d.mkdir(parents=True)
        (d / "sentencepiece.model").write_bytes(b"x")
    (base / "junk").mkdir()
    assert translator.installed_pairs() == {("en", "de"), ("pt_BR", "en")}


def test_pair_dir_uses_double_underscore(translator):
    assert translator._pair_dir("en", "pt_BR").name == "en__pt_BR"
    assert translator._pair_dir("pt_BR", "en").name == "pt_BR__en"
