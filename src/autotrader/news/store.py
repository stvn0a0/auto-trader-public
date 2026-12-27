"""Raw news, saved every evening with its timestamps (history is the scarce thing for news)."""

from __future__ import annotations

import json

import pandas as pd

from autotrader.net import patient

COLUMNS = ["id", "created_at", "headline", "summary", "symbols", "source", "url", "author", "updated_at"]


def news_to_frame(items) -> pd.DataFrame:
    rows = []
    for n in items:
        rows.append({
            "id": str(n.id), "created_at": pd.Timestamp(n.created_at), "headline": n.headline or "",
            "summary": getattr(n, "summary", "") or "", "symbols": json.dumps(list(n.symbols or [])),
            "source": getattr(n, "source", ""), "url": getattr(n, "url", ""), "author": getattr(n, "author", ""),
            "updated_at": pd.Timestamp(n.updated_at) if getattr(n, "updated_at", None) else pd.NaT,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_alpaca_news(key_id: str, secret: str, start, end) -> pd.DataFrame:
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    # No limit: the library fetches every page itself, and reads a limit as the total to stop at.
    res = patient(NewsClient(key_id, secret)).get_news(NewsRequest(
        start=pd.Timestamp(start).to_pydatetime(), end=pd.Timestamp(end).to_pydatetime(), sort="asc"))
    return news_to_frame((getattr(res, "data", None) or {}).get("news", []))
