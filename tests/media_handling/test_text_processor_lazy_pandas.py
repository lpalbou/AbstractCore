"""pandas is imported at the first CSV/TSV, never when the tools import (2026-12-12).

`abstractcore.tools.common_tools` reaches `media.processors.text_processor` through
`media.pdf_routing`; its module-top `import pandas` (with numpy and pyarrow) cost 0.47 s
in every process that only wanted the tool list (AbstractRuntime's default toolsets, the
gateway's first runtime build).
"""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

pytestmark = pytest.mark.basic

HAS_PANDAS = find_spec("pandas") is not None


def test_importing_the_common_tools_does_not_import_pandas() -> None:
    code = r"""
import json, sys
import abstractcore.tools.common_tools  # noqa: F401
import abstractcore.media.processors.text_processor as tp
print(json.dumps({"pandas": "pandas" in sys.modules, "available": tp.PANDAS_AVAILABLE}))
"""
    repo_root = Path(__file__).resolve().parents[2]
    out = subprocess.check_output([sys.executable, "-P", "-c", code], text=True, cwd=str(repo_root)).strip()
    data = json.loads(out.splitlines()[-1])
    assert data["pandas"] is False
    assert data["available"] is HAS_PANDAS, "PANDAS_AVAILABLE says whether it is installed, without importing it"


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas not installed")
def test_a_csv_still_reads_through_pandas_and_pd_still_resolves(tmp_path: Path) -> None:
    import abstractcore.media.processors.text_processor as tp

    csv_file = tmp_path / "t.csv"
    csv_file.write_text("name,value\na,1\nb,\n", encoding="utf-8")
    result = tp.TextProcessor().process_file(csv_file)
    assert result.success
    meta = result.media_content.metadata
    assert meta["row_count"] == 2
    assert meta["data_types"]["value"] == "float64", "pandas typed the column (not the csv fallback)"
    import pandas

    assert tp.pd is pandas
    assert tp.TextProcessor().get_processing_info()["dependencies"]["pandas"] is True


def test_a_csv_falls_back_to_the_csv_module_when_pandas_is_off(tmp_path: Path, monkeypatch) -> None:
    import abstractcore.media.processors.text_processor as tp

    monkeypatch.setattr(tp, "PANDAS_AVAILABLE", False)
    csv_file = tmp_path / "t.csv"
    csv_file.write_text("name,value\na,1\n", encoding="utf-8")
    result = tp.TextProcessor().process_file(csv_file)
    assert result.success
    assert result.media_content.metadata["row_count"] == 1
    assert "data_types" not in result.media_content.metadata


class _BrokenPandasFinder:
    """Makes `import pandas` fail like an installed but broken pandas (a bad wheel, a missing
    native library), counting the attempts."""

    def __init__(self) -> None:
        self.attempts = 0

    def find_spec(self, name, path=None, target=None):
        if name != "pandas":
            return None
        from importlib.machinery import ModuleSpec

        return ModuleSpec("pandas", self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self.attempts += 1
        raise ImportError("libbroken.so: cannot open shared object file")


@pytest.fixture
def broken_pandas(monkeypatch):
    import abstractcore.media.processors.text_processor as tp

    finder = _BrokenPandasFinder()
    monkeypatch.delitem(tp.__dict__, "pd", raising=False)  # never through getattr: that imports
    monkeypatch.setattr(tp, "PANDAS_AVAILABLE", True)
    monkeypatch.setattr(tp, "PANDAS_IMPORT_ERROR", None)
    monkeypatch.delitem(sys.modules, "pandas", raising=False)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    return tp, finder


def test_a_broken_pandas_is_tried_once_logged_once_and_reported(tmp_path: Path, broken_pandas, caplog) -> None:
    import logging

    tp, finder = broken_pandas
    csv_file = tmp_path / "t.csv"
    csv_file.write_text("name,value\na,1\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=tp.__name__):
        results = [tp.TextProcessor().process_file(csv_file) for _ in range(3)]
    assert all(r.success for r in results)
    assert [r.media_content.metadata["parser"] for r in results] == ["csv"] * 3
    assert finder.attempts == 1, "the failing import is not paid again for every CSV"
    warnings = [r for r in caplog.records if r.name == tp.__name__ and r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "libbroken.so" in warnings[0].getMessage()
    info = tp.TextProcessor().get_processing_info()
    assert info["dependencies"]["pandas"] is False
    assert info["capabilities"]["pandas_integration"] is False
    assert "libbroken.so" in info["capabilities"]["pandas_import_error"]


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas not installed")
def test_the_parser_that_read_the_file_is_in_the_metadata(tmp_path: Path) -> None:
    import abstractcore.media.processors.text_processor as tp

    csv_file = tmp_path / "t.csv"
    csv_file.write_text("name,value\na,1\n", encoding="utf-8")
    assert tp.TextProcessor().process_file(csv_file).media_content.metadata["parser"] == "pandas"


def test_the_csv_fallback_keeps_quoted_fields_whole(tmp_path: Path, monkeypatch) -> None:
    import csv
    import io

    import abstractcore.media.processors.text_processor as tp

    monkeypatch.setattr(tp, "PANDAS_AVAILABLE", False)
    csv_file = tmp_path / "t.csv"
    csv_file.write_text('name,city\n"Smith, John",Paris\nplain,"say ""hi"""\n', encoding="utf-8")
    result = tp.TextProcessor().process_file(csv_file)
    assert result.success and result.media_content.metadata["parser"] == "csv"
    data = result.media_content.content.split("## Data:\n", 1)[1]
    assert list(csv.reader(io.StringIO(data))) == [["Smith, John", "Paris"], ["plain", 'say "hi"']]


def test_an_unknown_module_attribute_still_raises_attribute_error() -> None:
    import abstractcore.media.processors.text_processor as tp

    with pytest.raises(AttributeError, match="no_such_name"):
        tp.no_such_name  # noqa: B018
    assert not hasattr(tp, "no_such_name")


def test_a_stand_in_pandas_module_counts_as_available() -> None:
    """As on HEAD (which imported it): a module put in sys.modules under "pandas", without a spec."""
    code = r"""
import sys, types
sys.modules["pandas"] = types.ModuleType("pandas")
import abstractcore.media.processors.text_processor as tp
print(tp.PANDAS_AVAILABLE)
"""
    repo_root = Path(__file__).resolve().parents[2]
    out = subprocess.check_output([sys.executable, "-P", "-c", code], text=True, cwd=str(repo_root)).strip()
    assert out.splitlines()[-1] == "True"
