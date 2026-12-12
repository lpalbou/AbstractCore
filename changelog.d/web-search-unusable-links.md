### Fixed

- **`web_search` leaves out results nobody can open** (`tools/common_tools.py`). DuckDuckGo
  sometimes answers with an opaque relative redirect (`/go/v1/...`) instead of the page's
  address: `fetch_url` refuses it and the redirect itself answers 410. A result without an
  absolute `http(s)` URL is now dropped, the others are renumbered, and the payload reports
  `dropped_results` with a warning; when every result is unusable the search fails with a
  plain error instead of succeeding with links that lead nowhere. `skim_websearch` inherits
  this through `web_search`.
