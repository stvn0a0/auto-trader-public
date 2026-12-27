from types import SimpleNamespace

import pandas as pd
import pytest

from autotrader.news import labeller
from autotrader.news.store import fetch_alpaca_news, news_to_frame


class FakeMessages:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def parse(self, **kw):
        self.calls.append(kw)
        return self.reply


def _client(reply):
    return SimpleNamespace(messages=FakeMessages(reply))


def test_labeller_parses_structured_reply():
    label = labeller.NewsLabel(event_type="earnings", direction="negative", kind="hard_numbers", strength=4)
    client = _client(SimpleNamespace(stop_reason="end_turn", parsed_output=label))
    out = labeller.Labeller(client).label({"id": "n1", "headline": "X misses estimates", "summary": "", "symbols": ["X"]})
    assert out["direction"] == "negative" and out["strength"] == 4
    assert out["model"] == "claude-haiku-5-5" and out["instructions_version"] == labeller.INSTRUCTIONS_VERSION
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5" and call["output_format"] is labeller.NewsLabel
    assert "X misses estimates" in call["messages"][0]["content"]


def test_labeller_records_refusal():
    client = _client(SimpleNamespace(stop_reason="refusal", parsed_output=None))
    out = labeller.Labeller(client).label({"id": "n2", "headline": "h", "summary": "", "symbols": []})
    assert out["error"] == "refused"


def test_labeller_off_by_default(monkeypatch):
    monkeypatch.delenv("AUTOTRADER_NEWS_LABELS", raising=False)
    assert not labeller.enabled()
    monkeypatch.setenv("AUTOTRADER_NEWS_LABELS", "on")
    assert labeller.enabled()


def test_news_to_frame_keeps_timestamps():
    items = [SimpleNamespace(id=1, created_at=pd.Timestamp("2026-12-11T21:05:00Z"), updated_at=None, headline="h",
                             summary="s", symbols=["AAPL", "MSFT"], source="benzinga", url="u", author="a")]
    df = news_to_frame(items)
    assert list(df.columns)[:3] == ["id", "created_at", "headline"]
    assert df["symbols"].iloc[0] == '["AAPL", "MSFT"]'


def test_every_page_of_news_is_saved(monkeypatch):
    """Alpaca's library pages by itself and reads `limit` as the total, so a limit of 50 kept 50 stories a night."""
    from alpaca.common.rest import RESTClient

    stories = [{"id": i, "headline": f"h{i}", "source": "benzinga", "url": None, "summary": "", "author": "a",
                "content": "", "symbols": ["AAPL"], "created_at": f"2026-12-21T{i // 60:02d}:{i % 60:02d}:00Z",
                "updated_at": "2026-12-21T12:00:00Z"} for i in range(120)]

    def get(self, path, data=None, **kw):
        first = int(data["page_token"] or 0)
        size = min(int(data["limit"] or 10), 50)
        more = first + size < len(stories)
        return {"news": stories[first:first + size], "next_page_token": str(first + size) if more else None}

    monkeypatch.setattr(RESTClient, "get", get)
    df = fetch_alpaca_news("PKTEST", "secret", "2026-12-21", "2026-12-22")
    assert list(df["id"]) == [str(i) for i in range(120)]
