"""ArgosTranslator.ensure_packages must work with both the legacy
argostranslate API (code_from/code_to + install_from_index) and the
current one (from_code/to_code + install_package_for_language_pair).

A fake argostranslate.package module is injected into sys.modules, so the
tests run offline and deterministically in every environment.
"""

import sys
import types

import pytest

from avsync.engines import ArgosTranslator


class _FakePackage:
    def __init__(self, a, b, style):
        if style == "new":
            self.from_code, self.to_code = a, b
        else:
            self.code_from, self.code_to = a, b
        self.installed_via_index = False

    def install(self):
        self.installed_via_index = True


def _fake_module(style, installed_pairs, installable_pairs):
    mod = types.ModuleType("argostranslate.package")
    calls = {"pair_installs": [], "index_installs": []}
    installed = [_FakePackage(a, b, style) for a, b in installed_pairs]

    mod.update_package_index = lambda: None
    mod.get_installed_packages = lambda: list(installed)
    mod.get_available_packages = lambda: [
        _FakePackage(a, b, style) for a, b in installable_pairs
    ]
    mod.install_from_index = lambda p: calls["index_installs"].append(
        (getattr(p, "from_code", None) or p.code_from, getattr(p, "to_code", None) or p.code_to)
    )
    mod.install_package_for_language_pair = lambda a, b: (
        calls["pair_installs"].append((a, b)) or (a, b) in installable_pairs
    )
    return mod, calls


@pytest.fixture()
def argos_pkg(monkeypatch):
    parent = types.ModuleType("argostranslate")
    monkeypatch.setitem(sys.modules, "argostranslate", parent)
    return parent


def _swap(monkeypatch, argos_pkg, style, installed, installable):
    mod, calls = _fake_module(style, installed, installable)
    monkeypatch.setitem(sys.modules, "argostranslate.package", mod)
    argos_pkg.package = mod
    return calls


def test_new_api_already_installed(argos_pkg, monkeypatch):
    calls = _swap(monkeypatch, argos_pkg, "new", [("en", "de")], [])
    ArgosTranslator().ensure_packages("en", "de")  # must not raise/install
    assert calls["pair_installs"] == []


def test_new_api_installs_pair(argos_pkg, monkeypatch):
    calls = _swap(monkeypatch, argos_pkg, "new", [], [("en", "de")])
    ArgosTranslator().ensure_packages("en", "de")
    assert ("en", "de") in calls["pair_installs"]


def test_new_api_pivots_via_english(argos_pkg, monkeypatch):
    # fr->de not installable directly; fr->en and en->de are.
    calls = _swap(monkeypatch, argos_pkg, "new", [], [("fr", "en"), ("en", "de")])
    ArgosTranslator().ensure_packages("fr", "de")
    assert ("fr", "en") in calls["pair_installs"]
    assert ("en", "de") in calls["pair_installs"]


def test_legacy_api_fields_and_index_install(argos_pkg, monkeypatch):
    # Simulate an old argostranslate without install_package_for_language_pair.
    calls = _swap(monkeypatch, argos_pkg, "legacy", [], [("en", "de")])
    mod = sys.modules["argostranslate.package"]
    del mod.install_package_for_language_pair  # force legacy path (hasattr False)
    ArgosTranslator().ensure_packages("en", "de")
    assert ("en", "de") in calls["index_installs"]


def test_no_route_raises(argos_pkg, monkeypatch):
    _swap(monkeypatch, argos_pkg, "new", [], [])
    with pytest.raises(RuntimeError, match="No offline translation route"):
        ArgosTranslator().ensure_packages("en", "de")
