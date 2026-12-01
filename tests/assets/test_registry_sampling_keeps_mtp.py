"""A registry sampling default must never switch a model's MTP speculation off (LFM3 fix round, 2026-12-01).

The MLX provider's native (mlx-vlm) lane applies the registry's `inference_parameters.repeat_penalty`
as a default when the caller sets none (`MLXProvider._prepare_native_sampling`, LFM3 card 1.1), and
mlx-vlm's MTP loop cannot apply a logit processor: any repetition, presence or frequency penalty other
than neutral switches MTP off for every call (or raises with `require_acceleration`). So an entry that
declares `speculation.native_mtp` must not also declare a non-neutral penalty: copying a card's value
into such an entry would silently cost it its speculation on every call. This test refuses that entry.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

REGISTRY = Path(__file__).resolve().parents[2] / "abstractcore" / "assets" / "model_capabilities.json"
# mlx-vlm logit processors (see MLXProvider._prepare_native_sampling: `neutral`)
NEUTRAL = {"repeat_penalty": (1, 1.0), "presence_penalty": (0, 0.0), "frequency_penalty": (0, 0.0)}


def _conflicts(models: Dict[str, Any]) -> List[str]:
    found = []
    for name, entry in models.items():
        if not isinstance(entry, dict) or not (entry.get("speculation") or {}).get("native_mtp"):
            continue
        params = entry.get("inference_parameters") or {}
        for key, neutral in NEUTRAL.items():
            if key in params and params[key] is not None and params[key] not in neutral:
                found.append(f"{name}: inference_parameters.{key}={params[key]} would switch its MTP off")
    return found


def test_no_mtp_model_declares_a_penalty_that_switches_mtp_off():
    models = json.loads(REGISTRY.read_text())["models"]
    assert _conflicts(models) == []


def test_the_check_fires_on_such_an_entry():
    models = json.loads(REGISTRY.read_text())["models"]
    mtp = next(name for name, e in models.items() if (e.get("speculation") or {}).get("native_mtp"))
    mutated = copy.deepcopy(models)
    mutated[mtp].setdefault("inference_parameters", {})["repeat_penalty"] = 1.05
    assert _conflicts(mutated) == [f"{mtp}: inference_parameters.repeat_penalty=1.05 would switch its MTP off"]
