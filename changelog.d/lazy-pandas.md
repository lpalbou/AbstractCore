### Changed

- **Importing the tools no longer imports pandas** (`media/processors/text_processor.py`). The text processor
  imported pandas (and with it numpy and pyarrow) when the module loaded, and `abstractcore.tools.common_tools`
  loads it through `media/pdf_routing.py` -> `media.processors`: every process that only wanted the tool list
  (AbstractRuntime's default toolsets, AbstractAgent, a gateway's first runtime build) paid for it. pandas is now
  imported when the first CSV or TSV file is read. `PANDAS_AVAILABLE` says whether pandas is installed without
  importing it (`importlib.util.find_spec`); `text_processor.pd` still gives the pandas module (importing it then)
  or None. A pandas that is installed but fails to import is tried once per process: one `#FALLBACK` warning with
  the reason, then `PANDAS_AVAILABLE` is False, `PANDAS_IMPORT_ERROR` holds the reason (also
  `get_processing_info()["capabilities"]["pandas_import_error"]`), and CSV/TSV files are read with the `csv` module.
  Small differences from before: `pd` is not in `dir(text_processor)` nor in a star import until first use;
  `hasattr(text_processor, "pd")` imports pandas; setting `text_processor.pd = None` now reads CSV/TSV with the
  `csv` module (before, the file fell back to plain text with a `processing_error`).
  Measured (macOS, Python 3.11, 8 cores, other work running: load average 4.8-5.8): pandas took 0.49-0.55 s in a
  process that had already imported the gateway; `python -X importtime -c "import abstractcore.tools.common_tools"`
  went from 1.00-1.31 s to 0.47-0.48 s (`abstractcore.media.pdf_routing`: 0.53-0.66 s to 0.03 s); a bare process
  calling AbstractRuntime's `get_default_toolsets()` from 1.26 s to 0.79 s (median of 5); the gateway's first
  runtime build on a seed sized like a real install (9 accounts, 280 workflow files, 26,000 runs) from 2.55 s to
  1.78 s (median of 7 alternating runs each; paired difference 0.32-1.72 s, median 0.57 s). numpy is still
  imported on that path, by AbstractVoice's capability plugin.

### Fixed

- **CSV/TSV metadata says which parser read the file, and the `csv` fallback keeps quoted fields whole**
  (`media/processors/text_processor.py`). Tabular metadata carries `parser: "pandas"` or `parser: "csv"`. Without
  pandas, data rows were joined with the delimiter and no quoting, so `"Smith, John",Paris` came out as
  `Smith, John,Paris` (three fields); they are now written with the `csv` module's quoting, as pandas' `to_csv`
  writes them. Rows without a delimiter, quote or newline in a field read as before.
