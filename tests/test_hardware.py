"""Hardware recommendation tests — centred on the 8 GB DDR4 iGPU laptop."""

from avsync.hardware import recommend_for


def test_8gb_4core_gets_balanced_small():
    rec = recommend_for(ram_total_mb=8192, cpu_cores=4)
    assert rec.profile == "balanced"
    assert rec.whisper_model == "small"
    assert 1 <= rec.threads <= 4
    assert rec.warnings == []


def test_16gb_8core_gets_quality():
    rec = recommend_for(ram_total_mb=16384, cpu_cores=8)
    assert rec.profile == "quality"
    assert rec.whisper_model == "medium"
    assert rec.threads == 6  # cores-2 headroom, capped at 8


def test_8gb_dualcore_gets_light_with_warning():
    rec = recommend_for(ram_total_mb=8192, cpu_cores=2)
    assert rec.profile == "light"
    assert rec.whisper_model == "base"
    assert any("Dual-core" in w for w in rec.warnings)


def test_4gb_gets_light_with_ram_warning():
    rec = recommend_for(ram_total_mb=4096, cpu_cores=4)
    assert rec.profile == "light"
    assert any("Under 8 GB" in w for w in rec.warnings)


def test_tiny_ram_gets_tiny_model():
    rec = recommend_for(ram_total_mb=2048, cpu_cores=4)
    assert rec.whisper_model == "tiny"


def test_threads_never_exceed_cores():
    for cores in (1, 2, 3, 4, 6, 8, 16, 32):
        rec = recommend_for(8192, cores)
        assert 1 <= rec.threads <= cores
