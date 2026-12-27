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
    sp = _FakeSp()
    tr._cache[(src, dst)] = (
        sp.encode_as_pieces,
        lambda toks: "".join(toks).replace("▁", " "),
        _FakeCt2(),
    )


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


# ---------------------------------------------------------------------------
# Legacy BPE packages (bpe.model). Expected values verified byte-identical
# against upstream argostranslate's BPETokenizer (subword-nmt semantics).
# ---------------------------------------------------------------------------

_CODES_V01 = "l o\nlo w\nw .\nlow er\nl ower\n"
_CODES_V02 = "#version: 0.2\nl o\nlo w\nw .\ner </w>\nlow er</w>\n"


def test_bpe_parse_codes_versions():
    from avsync.engines import _bpe_parse_codes

    rank, version = _bpe_parse_codes(_CODES_V01)
    assert version == (0, 1) and rank[("l", "o")] == 0
    rank2, version2 = _bpe_parse_codes(_CODES_V02)
    assert version2 == (0, 2) and rank2[("l", "o")] == 0


def test_bpe_segment_word_matches_upstream():
    from avsync.engines import _bpe_segment_word, _bpe_parse_codes

    rank1, v1 = _bpe_parse_codes(_CODES_V01)
    assert _bpe_segment_word("lower", rank1, v1) == ["low", "e", "r"]
    assert _bpe_segment_word("low", rank1, v1) == ["low"]
    rank2, v2 = _bpe_parse_codes(_CODES_V02)
    assert _bpe_segment_word("lower", rank2, v2) == ["low", "e", "r"]
    assert _bpe_segment_word("low", rank2, v2) == ["lo", "w"]  # v0.2 </w> quirk
    assert _bpe_segment_word("x", rank1, v1) == ["x"]


def test_bpe_tokenizer_roundtrip(tmp_path):
    pytest.importorskip("sacremoses")
    from avsync.engines import _BpeTokenizer

    p = tmp_path / "bpe.model"
    p.write_text(_CODES_V01, encoding="utf-8")
    tok = _BpeTokenizer(p, "en", "de")
    enc = tok.encode("Hello lower world.")
    assert enc == [
        "H@@", "e@@", "l@@", "lo", "low@@", "e@@", "r",
        "w@@", "o@@", "r@@", "l@@", "d", ".",
    ]
    assert tok.decode(enc) == "Hello lower world."


def test_bpe_pair_counts_as_installed(translator, tmp_path):
    d = tmp_path / "argos" / "fr__de"
    (d / "model").mkdir(parents=True)
    (d / "bpe.model").write_bytes(b"x")
    assert translator._pair_installed("fr", "de")
    assert translator.installed_pairs() == {("fr", "de")}


def test_load_pair_prefers_bpe_when_no_sentencepiece(translator, tmp_path, monkeypatch):
    import sys
    import types

    pytest.importorskip("sacremoses")
    d = tmp_path / "argos" / "en__de"
    (d / "model").mkdir(parents=True)
    (d / "bpe.model").write_text(_CODES_V01, encoding="utf-8")
    (d / "metadata.json").write_text(
        '{"from_code": "en", "to_code": "de"}', encoding="utf-8"
    )

    fake_ct2_mod = types.ModuleType("ctranslate2")

    class _Translator:
        def __init__(self, path, device=None):
            self.path = path

    fake_ct2_mod.Translator = _Translator
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2_mod)

    encode, decode, ct2 = translator._load_pair("en", "de")
    assert encode("lower") == ["low@@", "e@@", "r"]
    assert decode(["low@@", "e@@", "r"]) == "lower"
    assert isinstance(ct2, _Translator)
