"""The GPU and model catalog that drives presets, the Guide tab and fit warnings."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

from .fit import DEFAULT_CONTEXT, FitResult, check_fit, estimate_tok_s, max_context
from .gguf import KVGroup, ModelFacts

GRADE_LABELS = {1: "Basic", 2: "Standard", 3: "Strong", 4: "Very strong", 5: "Maximum"}
GRADE_MAX = 5


def grade_label(grade: int) -> str:
    """Strength in words: 'Standard' for an L4 (gpus.json grades memory and speed together, 1-5)."""
    return GRADE_LABELS.get(grade, "")


@dataclass(frozen=True)
class GpuVariant:
    gpu_name: str
    vram_mib: int
    bandwidth_gbs: float
    grade: int = 0  # strength 1-5; 0 = take the tier's

    @property
    def grade_label(self) -> str:
        return grade_label(self.grade)

    @property
    def vram_gb(self) -> float:
        return self.vram_mib * (1 << 20) / 1e9

    @property
    def vram_label(self) -> str:
        """Memory in decimal GB, the unit used for every size in the app (as Ollama and the fit table do).

        NVIDIA's names count binary gigabytes, so an "A100-40" shows 43 GB here.
        """
        return f"{self.vram_gb:.0f} GB"


@dataclass(frozen=True)
class GpuTier:
    accelerator: str
    display: str
    variants: tuple[GpuVariant, ...]
    units_per_hour: float
    notes: str = ""
    grade: int = 0  # strength 1-5 before Colab says which variant it gave (A100: 40 or 80 GB)

    @property
    def grade_label(self) -> str:
        return grade_label(self.grade)

    @property
    def smallest(self) -> GpuVariant:
        """Conservative choice before we know which variant Colab assigned."""
        return min(self.variants, key=lambda v: v.vram_mib)

    def variant_for(self, gpu_name: str | None) -> GpuVariant:
        """Match an ``nvidia-smi`` name (e.g. 'NVIDIA A100-SXM4-80GB') to a variant."""
        if gpu_name:
            for v in self.variants:
                if v.gpu_name.lower() == gpu_name.lower():
                    return v
            for v in self.variants:  # loose match on the memory size suffix ("80GB")
                tail = v.gpu_name.rsplit("-", 1)[-1].lower()
                if tail.endswith("gb") and tail in gpu_name.lower():
                    return v
        return self.smallest

    def key_for(self, variant: GpuVariant) -> str:
        """Column key: 'L4', or 'A100-40' / 'A100-80' when the tier has several memory sizes."""
        if len(self.variants) < 2:
            return self.accelerator
        return f"{self.accelerator}-{variant.vram_mib // 1024}"

    def hours_for(self, units: float, units_per_hour: float | None = None) -> float:
        rate = units_per_hour or self.units_per_hour
        return units / rate if rate else 0.0


@dataclass(frozen=True)
class CatalogModel:
    tag: str
    name: str
    use_case: str
    why: str
    total_params_b: float
    active_params_b: float
    embedding: bool = False
    capabilities: tuple[str, ...] = ()
    facts: ModelFacts | None = None
    verified_at: str = ""

    @property
    def is_moe(self) -> bool:
        return self.active_params_b < self.total_params_b

    @property
    def size_gb(self) -> float | None:
        return self.facts.size_gb if self.facts else None

    def fit(self, variant: GpuVariant, context: int = DEFAULT_CONTEXT, reserve_mib: int = 600) -> FitResult | None:
        return check_fit(self.facts, variant.vram_mib, context, reserve_mib=reserve_mib) if self.facts else None

    def max_context(self, variant: GpuVariant, reserve_mib: int = 600) -> int | None:
        return max_context(self.facts, variant.vram_mib, reserve_mib=reserve_mib) if self.facts else None

    def tok_s(self, variant: GpuVariant, efficiency: float = 0.75,
              overhead_ms: float = 4.0) -> tuple[float, float] | None:
        if not self.facts:
            return None
        return estimate_tok_s(self.facts, variant.bandwidth_gbs, total_params_b=self.total_params_b,
                              active_params_b=self.active_params_b, efficiency=efficiency,
                              overhead_ms=overhead_ms)


@dataclass
class Catalog:
    gpus: dict[str, GpuTier]
    models: list[CatalogModel]
    efficiency: float = 0.75
    overhead_ms: float = 4.0
    reserve_mib: int = 600
    _by_tag: dict[str, CatalogModel] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_tag = {_tag_key(m.tag): m for m in self.models}

    def model(self, tag: str) -> CatalogModel | None:
        """``Qwen3:8B``, ``qwen3:8b`` and (for a ``:latest`` entry) ``qwen3`` all find the same model."""
        return self._by_tag.get(_tag_key(tag))

    def gpu(self, accelerator: str) -> GpuTier | None:
        return self.gpus.get(accelerator.upper())

    def presets_for(self, variant: GpuVariant, context: int = DEFAULT_CONTEXT,
                    include_embeddings: bool = False) -> list[CatalogModel]:
        """Models that fit ``variant`` at ``context`` (PRD FR-4.1, computed instead of hard-coded)."""
        out = []
        for m in self.models:
            if m.embedding and not include_embeddings:
                continue
            fit = m.fit(variant, context, self.reserve_mib)
            if fit is not None and fit.ok:
                out.append(m)
        return out

    # ------------------------------------------------------------ loading
    @classmethod
    def load(cls, models_path: Path | None = None, gpus_path: Path | None = None) -> Catalog:
        models_raw = _read_json(models_path, "models.json")
        gpus_raw = _read_json(gpus_path, "gpus.json")
        if labels := gpus_raw.get("grade_labels"):
            GRADE_LABELS.update({int(k): v for k, v in labels.items()})
        gpus = {}
        for key, g in gpus_raw["accelerators"].items():
            tier_grade = int(g.get("grade", 0))
            variants = tuple(GpuVariant(**{**v, "grade": int(v.get("grade", tier_grade))}) for v in g["variants"])
            gpus[key] = GpuTier(key, g["display"], variants, float(g["units_per_hour"]), g.get("notes", ""),
                                tier_grade)
        models = [_model_from_json(m) for m in models_raw["models"]]
        return cls(gpus, models, float(gpus_raw.get("bandwidth_efficiency", 0.75)),
                   float(gpus_raw.get("per_token_overhead_ms", 4.0)), int(gpus_raw.get("reserve_mib", 600)))


def _read_json(path: Path | None, name: str) -> dict[str, Any]:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(resources.files(__package__).joinpath(name).read_text(encoding="utf-8"))


def facts_to_json(f: ModelFacts) -> dict[str, Any]:
    return {"size_bytes": f.size_bytes, "architecture": f.architecture, "n_layers": f.n_layers,
            "context_max": f.context_max, "file_type": f.file_type,
            "kv_groups": [[g.n_layers, g.kv_heads, g.head_k, g.head_v, g.window] for g in f.kv_groups],
            "min_ollama": f.min_ollama, "projector_bytes": f.projector_bytes}


def facts_from_json(tag: str, d: dict[str, Any]) -> ModelFacts:
    return ModelFacts(tag=tag, size_bytes=int(d["size_bytes"]), architecture=d.get("architecture", ""),
                      n_layers=int(d.get("n_layers", 0)), context_max=int(d.get("context_max", 0)),
                      file_type=str(d.get("file_type", "")),
                      kv_groups=tuple(KVGroup(*g) for g in d.get("kv_groups", [])),
                      min_ollama=str(d.get("min_ollama", "")),
                      projector_bytes=int(d.get("projector_bytes", 0)))


def _model_from_json(m: dict[str, Any]) -> CatalogModel:
    facts = facts_from_json(m["tag"], m["facts"]) if m.get("facts") else None
    return CatalogModel(tag=m["tag"], name=m.get("name", m["tag"]), use_case=m.get("use_case", ""),
                        why=m.get("why", ""), total_params_b=float(m.get("total_params_b", 0)),
                        active_params_b=float(m.get("active_params_b", m.get("total_params_b", 0))),
                        embedding=bool(m.get("embedding", False)),
                        capabilities=tuple(m.get("capabilities", ())), facts=facts,
                        verified_at=m.get("verified_at", ""))


@cache
def default_catalog() -> Catalog:
    return Catalog.load()


def _tag_key(tag: str) -> str:
    """How Ollama compares names: case-insensitive, and no tag means ``:latest``."""
    tag = (tag or "").strip().lower()
    return tag if ":" in tag.rsplit("/", 1)[-1] else f"{tag}:latest"
