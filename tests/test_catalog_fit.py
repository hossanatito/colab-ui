import pytest

from colab_bridge.catalog.catalog import Catalog, default_catalog
from colab_bridge.catalog.fit import FitVerdict, check_fit


@pytest.fixture(scope="module")
def cat() -> Catalog:
    return default_catalog()


def variant(cat, accel, gb=None):
    tier = cat.gpu(accel)
    return next(v for v in tier.variants if gb is None or round(v.vram_gb) >= gb)


def test_every_model_has_registry_facts(cat):
    for m in cat.models:
        assert m.facts is not None, f"{m.tag}: run scripts/refresh_catalog.py"
        assert m.facts.size_bytes > 0 and m.facts.kv_groups, m.tag
        assert m.verified_at


def test_gpu_tiers(cat):
    assert set(cat.gpus) == {"T4", "L4", "A100", "G4", "H100"}
    a100 = cat.gpu("a100")
    assert a100.smallest.vram_mib == 40960
    assert a100.variant_for("NVIDIA A100-SXM4-80GB").vram_mib == 81920
    assert a100.variant_for("NVIDIA A100-SXM4-40GB").vram_mib == 40960
    assert a100.variant_for(None).vram_mib == 40960


def test_review_corrections(cat):
    """The PRD-review findings, as executable checks."""
    a100_40, a100_80, l4, g4 = (variant(cat, "A100"), variant(cat, "A100", 80), variant(cat, "L4"),
                                variant(cat, "G4"))
    for tag in ("llama3.3:70b", "deepseek-r1:70b"):
        assert not cat.model(tag).fit(a100_40).ok, f"{tag} must not be offered on a 40 GB A100"
        assert cat.model(tag).fit(a100_80).ok
    assert cat.model("qwen3.5:122b").fit(g4).verdict == FitVerdict.FITS
    assert cat.model("qwen3.6:27b").fit(l4, 32768).ok  # the default preset works on the default GPU


def test_context_drives_fit(cat):
    qwen32 = cat.model("deepseek-r1:32b").facts  # 64 full-attention layers: KV grows fast
    l4 = variant(cat, "L4")
    assert check_fit(qwen32, l4.vram_mib, 8192).ok
    assert check_fit(qwen32, l4.vram_mib, 65536).verdict == FitVerdict.OFFLOAD
    assert cat.model("deepseek-r1:32b").max_context(l4) in (8192, 16384)


def test_presets_filter(cat):
    l4_tags = {m.tag for m in cat.presets_for(variant(cat, "L4"))}
    assert {"qwen3.6:27b", "qwen3-coder:30b", "gemma4:26b", "devstral:24b"} <= l4_tags
    assert not {"llama3.3:70b", "gpt-oss:120b", "qwen3.6:27b-q8_0"} & l4_tags
    g4_tags = {m.tag for m in cat.presets_for(variant(cat, "G4"))}
    assert {"llama3.3:70b", "gpt-oss:120b", "qwen3.5:122b"} <= g4_tags
    assert "qwen3-embedding:0.6b" not in g4_tags


@pytest.mark.parametrize("tag,accel,lo,hi", [
    ("qwen3:8b", "L4", 25, 55),        # llama.cpp 8B Q4 on L4: ~40-45 tok/s
    ("qwen3.6:27b", "L4", 8, 20),       # bandwidth ceiling ~17 tok/s
    ("qwen3-coder:30b", "L4", 50, 120), # MoE: ~3B active
    ("llama3.3:70b", "H100", 25, 70),
])
def test_speed_estimates_are_sane(cat, tag, accel, lo, hi):
    low, high = cat.model(tag).tok_s(variant(cat, accel), cat.efficiency, cat.overhead_ms)
    assert lo <= low <= high <= hi * 1.25
