"""Refresh the 'facts' in src/colab_bridge/catalog/models.json from the Ollama registry.

For every curated model: check the tag still exists, then record its exact
download size, attention layout (for KV-cache maths), max context and
capabilities (vision from a projector layer; tools / thinking from the chat
template). Exits non-zero if any tag is missing, so stale tags can't ship.

    uv run python scripts/refresh_catalog.py           # update in place
    uv run python scripts/refresh_catalog.py --check   # verify only, change nothing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colab_bridge.catalog.catalog import facts_to_json  # noqa: E402
from colab_bridge.catalog.gguf import (  # noqa: E402
    PROJECTOR_MEDIA,
    REGISTRY,
    fetch_manifest,
    fetch_model_facts,
    split_tag,
)

MODELS_JSON = ROOT / "src" / "colab_bridge" / "catalog" / "models.json"
TEMPLATE_MEDIA = "application/vnd.ollama.image.template"


async def model_config(client: httpx.AsyncClient, tag: str, manifest: dict) -> dict:
    name, _ = split_tag(tag)
    r = await client.get(f"{REGISTRY}/v2/{name}/blobs/{manifest['config']['digest']}", follow_redirects=True)
    r.raise_for_status()
    return r.json()


async def capabilities(client: httpx.AsyncClient, tag: str, manifest: dict, curated: list[str]) -> list[str]:
    """Vision from a projector layer; tools/thinking from the template when the model has one.

    Newer models use a built-in renderer instead of a template; for those we keep the
    curated capabilities (the app confirms them at runtime with /api/show).
    """
    caps = {"completion", *curated}
    layers = manifest.get("layers", [])
    if any(lyr.get("mediaType") == PROJECTOR_MEDIA for lyr in layers):
        caps.add("vision")
    tmpl = next((lyr for lyr in layers if lyr.get("mediaType") == TEMPLATE_MEDIA), None)
    if tmpl:
        name, _ = split_tag(tag)
        r = await client.get(f"{REGISTRY}/v2/{name}/blobs/{tmpl['digest']}", follow_redirects=True)
        r.raise_for_status()
        text = r.text
        if ".Tools" in text:
            caps.add("tools")
        if ".Thinking" in text or ".IsThinkSet" in text or "<think>" in text:
            caps.add("thinking")
    order = ["completion", "tools", "thinking", "vision", "embedding"]
    return sorted(caps, key=lambda c: order.index(c) if c in order else len(order))


async def main(check_only: bool) -> int:
    data = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    missing: list[str] = []
    async with httpx.AsyncClient(timeout=60) as client:
        sem = asyncio.Semaphore(6)

        async def one(entry: dict) -> None:
            tag = entry["tag"]
            async with sem:
                manifest = await fetch_manifest(client, tag)
                if manifest is None:
                    missing.append(tag)
                    print(f"MISSING  {tag}")
                    return
                facts = await fetch_model_facts(client, tag)
                assert facts is not None
                config = await model_config(client, tag, manifest)
                caps = await capabilities(client, tag, manifest, entry.get("curated_capabilities", []))
            entry["facts"] = facts_to_json(facts)
            entry["facts"]["min_ollama"] = config.get("requires", "")
            if entry.get("embedding"):
                caps = ["embedding"]
            entry["capabilities"] = caps
            entry["verified_at"] = time.strftime("%Y-%m-%d")
            kv32 = facts.kv_cache_bytes(32768) / 1e9
            print(f"ok       {tag:24} {facts.size_gb:6.2f} GB  kv@32k(q8) {kv32:5.2f} GB  {','.join(caps)}")

        await asyncio.gather(*(one(e) for e in data["models"]))

    if missing:
        print(f"\n{len(missing)} tag(s) no longer exist: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not check_only:
        MODELS_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {MODELS_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify tags only; don't rewrite models.json")
    raise SystemExit(asyncio.run(main(parser.parse_args().check)))
