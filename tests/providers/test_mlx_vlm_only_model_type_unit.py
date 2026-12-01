"""A checkpoint whose architecture mlx-lm does not ship but mlx-vlm does loads through mlx-vlm (2026-11-30).

LFM3 (`model_type: lfm3`): no mlx-lm release has `mlx_lm.models.lfm3`; mlx-vlm >= 0.7.11 has
`mlx_vlm.models.lfm3`. The MLX provider used to hand every text checkpoint to mlx-lm, which raised
"Model type lfm3 not supported". The choice is read from the checkpoint's config.json, never from
the name, and goes back to mlx-lm by itself once mlx-lm ships the module. No weights, no GPU: the
real `MLXProvider._load_model` runs over a fake checkpoint with fake loaders (the MTP lane harness).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types

import pytest

from abstractcore.providers import mlx_provider
from tests.providers.test_mlx_mtp_checkpoint_lane_unit import _Loaders, _checkpoint, _provider


def _libraries(monkeypatch, *, mlx_lm_has, mlx_vlm_has, mlx_vlm_version="0.7.12"):
    """Fake `mlx_lm.utils` / `mlx_vlm.utils`, a `find_spec` that answers for the two packages and
    the installed mlx-vlm distribution's version (`importlib.metadata`; None: not installed)."""
    import importlib.metadata

    real_version = importlib.metadata.version

    def version(dist):
        if dist == "mlx-vlm":
            if mlx_vlm_version is None:
                raise importlib.metadata.PackageNotFoundError(dist)
            return mlx_vlm_version
        return real_version(dist)

    monkeypatch.setattr(importlib.metadata, "version", version)
    lm_utils = types.ModuleType("mlx_lm.utils")
    lm_utils.MODEL_REMAPPING = {"mistral": "llama"}
    lm_utils.MODEL_ARCHITECTURE_REMAPPING = {}
    vlm_utils = types.ModuleType("mlx_vlm.utils")
    vlm_utils.get_model_type = lambda config: str(config.get("model_type") or "").lower() or None
    for name, utils in (("mlx_lm", lm_utils), ("mlx_vlm", vlm_utils)):
        package = sys.modules.get(name)
        if package is None or not isinstance(package, types.ModuleType) or getattr(package, "__file__", None):
            package = types.ModuleType(name)  # never the real library: its import would load MLX
            monkeypatch.setitem(sys.modules, name, package)
        monkeypatch.setattr(package, "utils", utils, raising=False)
        monkeypatch.setitem(sys.modules, f"{name}.utils", utils)
    real = importlib.util.find_spec

    def find_spec(name, *a, **k):
        if name.startswith("mlx_lm.models."):
            return object() if name.rsplit(".", 1)[1] in mlx_lm_has else None
        if name.startswith("mlx_vlm.models."):
            return object() if name.rsplit(".", 1)[1] in mlx_vlm_has else None
        return real(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_the_decision_reads_the_config_and_both_libraries(monkeypatch):
    _libraries(monkeypatch, mlx_lm_has={"llama", "lfm2"}, mlx_vlm_has={"lfm3", "lfm2"})
    pick = mlx_provider._mlx_vlm_only_model_type
    assert pick({"model_type": "lfm3"}) == "lfm3"
    assert pick({"model_type": "lfm2"}) is None  # mlx-lm has it: the ordinary lane
    assert pick({"model_type": "mistral"}) is None  # mlx-lm's own remapping (mistral -> llama)
    assert pick({"model_type": "nothing_has_this"}) is None  # mlx-lm raises its own error
    assert pick({"model_type": "lfm3", "model_file": "lfm3.py"}) is None  # repository code: never run
    assert pick(None) is None and pick({}) is None


def test_once_mlx_lm_ships_the_module_it_wins(monkeypatch):
    _libraries(monkeypatch, mlx_lm_has={"lfm3"}, mlx_vlm_has={"lfm3"})
    assert mlx_provider._mlx_vlm_only_model_type({"model_type": "lfm3"}) is None


def test_an_lfm3_checkpoint_loads_through_mlx_vlm(tmp_path, monkeypatch):
    loaders = _Loaders(monkeypatch)
    _libraries(monkeypatch, mlx_lm_has={"qwen3_5"}, mlx_vlm_has={"lfm3", "qwen3_5"})
    provider = _provider(_checkpoint(tmp_path, mtp=False, model_type="lfm3"))
    provider._load_model()
    assert loaders.calls == ["vlm(None)"], loaders.calls


def test_a_checkpoint_mlx_lm_has_still_loads_through_mlx_lm(tmp_path, monkeypatch):
    loaders = _Loaders(monkeypatch)
    _libraries(monkeypatch, mlx_lm_has={"qwen3_5"}, mlx_vlm_has={"lfm3", "qwen3_5"})
    _provider(_checkpoint(tmp_path, mtp=False, model_type="qwen3_5"))._load_model()
    assert loaders.calls == ["mlx_lm"]


def test_the_installed_libraries_agree_with_the_decision():
    """On a machine with the real MLX stack: the decision follows what is installed."""
    pytest.importorskip("mlx_lm")
    pytest.importorskip("mlx_vlm")
    lm = importlib.util.find_spec("mlx_lm.models.lfm3") is not None
    vlm = importlib.util.find_spec("mlx_vlm.models.lfm3") is not None
    expected = "lfm3" if (vlm and not lm) else None
    assert mlx_provider._mlx_vlm_only_model_type(json.loads('{"model_type": "lfm3"}')) == expected


# --- Fix round 2026-12-01: the lane is taken only for a model_type the registry declares ---


def test_an_undeclared_type_mlx_vlm_ships_keeps_mlx_lm_s_own_error(monkeypatch):
    """mlx-vlm 0.7.12 ships ~190 module names mlx-lm lacks (VLMs, image generators, detectors);
    only the declared `lfm3` was run through this lane, so the others still go to mlx-lm."""
    _libraries(monkeypatch, mlx_lm_has={"llama"}, mlx_vlm_has={"lfm3", "deepseek_v4", "llava", "flux2", "lfm3_vl"})
    pick = mlx_provider._mlx_vlm_only_model_type
    assert mlx_provider._declared_mlx_vlm_model_types() == {"lfm3": "0.7.12"}
    for model_type in ("deepseek_v4", "llava", "flux2", "lfm3_vl"):
        assert pick({"model_type": model_type}) is None, model_type
    assert pick({"model_type": "lfm3"}) == "lfm3"


def test_an_mlx_vlm_too_old_for_a_declared_type_says_so_and_what_to_install(monkeypatch):
    """The live environment's mlx-vlm 0.7.2 has no `lfm3` module and no `get_model_type`: the
    message names the installed version (it used to say "no mlx-vlm")."""
    _libraries(monkeypatch, mlx_lm_has={"llama"}, mlx_vlm_has=set(), mlx_vlm_version="0.7.2")
    monkeypatch.delattr(sys.modules["mlx_vlm.utils"], "get_model_type")  # as in the real 0.7.2
    with pytest.raises(mlx_provider.MlxVlmTooOldError) as e:
        mlx_provider._mlx_vlm_only_model_type({"model_type": "lfm3"})
    message = str(e.value)
    assert "mlx-vlm >= 0.7.12" in message and "installed: mlx-vlm 0.7.2" in message
    assert 'pip install -U "abstractcore[apple]"' in message and "mlx-lm release" not in message


def test_an_mlx_vlm_below_the_declared_version_is_refused_even_with_the_module(monkeypatch):
    """mlx-vlm 0.7.11 ships `lfm3` but leaks its reasoning into the answer; the registry declares
    0.7.12, and the declared version is compared, not only printed."""
    _libraries(monkeypatch, mlx_lm_has={"llama"}, mlx_vlm_has={"lfm3"}, mlx_vlm_version="0.7.11")
    with pytest.raises(mlx_provider.MlxVlmTooOldError, match="installed: mlx-vlm 0.7.11"):
        mlx_provider._mlx_vlm_only_model_type({"model_type": "lfm3"})
    _libraries(monkeypatch, mlx_lm_has={"llama"}, mlx_vlm_has={"lfm3"}, mlx_vlm_version="0.7.13")
    assert mlx_provider._mlx_vlm_only_model_type({"model_type": "lfm3"}) == "lfm3"


def test_no_mlx_vlm_at_all_for_a_declared_type_says_so(monkeypatch):
    _libraries(monkeypatch, mlx_lm_has={"llama"}, mlx_vlm_has={"lfm3"}, mlx_vlm_version=None)
    with pytest.raises(mlx_provider.MlxVlmTooOldError, match="installed: no mlx-vlm"):
        mlx_provider._mlx_vlm_only_model_type({"model_type": "lfm3"})


def test_no_installed_model_type_changes_lane_except_the_declared_ones():
    """Against the installed libraries, every module name either library ships: the lane is the
    2.41.0 one (mlx-lm's load, which for a type mlx-lm lacks is its own 'not supported' error)
    for every type the registry does not declare."""
    pytest.importorskip("mlx_lm")
    pytest.importorskip("mlx_vlm")
    import pkgutil

    import mlx_lm.models
    import mlx_vlm.models

    names = {m.name for m in pkgutil.iter_modules(mlx_lm.models.__path__)}
    names |= {m.name for m in pkgutil.iter_modules(mlx_vlm.models.__path__)}
    declared = mlx_provider._declared_mlx_vlm_model_types()
    moved = {t for t in sorted(names) if mlx_provider._mlx_vlm_only_model_type({"model_type": t}) is not None}
    assert moved <= set(declared), sorted(moved - set(declared))
