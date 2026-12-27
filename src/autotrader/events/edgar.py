"""SEC EDGAR: dates of earnings releases (8-K filings that include Item 2.02), with timestamps.

The SEC requires automated clients to identify themselves with a name and contact email in the
User-Agent header and to stay under 10 requests a second. The contact details come from
AUTOTRADER_SEC_USER_AGENT; this client refuses to run without them and keeps to 5 a second.
"""

from __future__ import annotations

import os
import time

import pandas as pd

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER_URL = "https://data.sec.gov/submissions/{name}"


class MissingUserAgent(RuntimeError):
    pass


def earnings_dates_from_submissions(sub: dict, older: list[dict] | None = None) -> list[pd.Timestamp]:
    out = set()
    blocks = [sub.get("filings", {}).get("recent", {})] + list(older or [])
    for b in blocks:
        forms, items = b.get("form", []), b.get("items", [])
        accepted = b.get("acceptanceDateTime") or b.get("filingDate", [])
        for f, it, ts in zip(forms, items, accepted):
            if f.startswith("8-K") and "2.02" in str(it).split(","):
                t = pd.Timestamp(ts)
                t = t.tz_convert("America/New_York").tz_localize(None) if t.tzinfo else t
                out.add(t.normalize())
    return sorted(out)


class EdgarClient:
    def __init__(self, user_agent: str | None, per_second: float = 5.0):
        if not user_agent:
            raise MissingUserAgent("the SEC requires a name and contact email: set AUTOTRADER_SEC_USER_AGENT, "
                                   "for example 'Your Name you@example.com'")
        import requests

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = 1.0 / per_second
        self._last = 0.0

    @classmethod
    def from_env(cls) -> "EdgarClient":
        return cls(os.environ.get("AUTOTRADER_SEC_USER_AGENT"))

    def _get(self, url: str) -> dict:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.session.get(url, timeout=30)
        self._last = time.monotonic()
        r.raise_for_status()
        return r.json()

    def ticker_ciks(self) -> dict[str, int]:
        data = self._get(TICKERS_URL)
        return {v["ticker"].replace("-", "."): int(v["cik_str"]) for v in data.values()}

    def earnings_dates(self, cik: int) -> list[pd.Timestamp]:
        sub = self._get(SUBMISSIONS_URL.format(cik=cik))
        older = [self._get(OLDER_URL.format(name=f["name"])) for f in sub.get("filings", {}).get("files", [])]
        return earnings_dates_from_submissions(sub, older)
