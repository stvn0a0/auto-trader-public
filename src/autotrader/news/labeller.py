"""Label each news item with a small, pinned language model. It only labels; it never trades.

Off unless AUTOTRADER_NEWS_LABELS=on, because it costs a few dollars a month. Credentials: on a
machine with a browser, `ant auth login`; on the scheduled PC job, an ANTHROPIC_API_KEY.
Every label is stored with the model id and the instructions version, so a change of
either starts a new series.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel

MODEL = "claude-haiku-5-5"
INSTRUCTIONS_VERSION = "v1-2026-12-13"

SYSTEM = """You label one financial news item for a research log. Read only the text given; do not use \
anything you may know about what happened afterwards.

Return:
- event_type: the main kind of event.
- direction: whether the news is good, bad or neutral for the named companies' shareholders, as written.
- kind: "hard_numbers" when the news reports measured facts (results, guidance figures, deal prices, \
rulings); "soft_story" when it is opinion, rumour, commentary or a narrative without new figures.
- strength: 1 (minor or routine) to 5 (major and surprising), judged from the text alone."""


class NewsLabel(BaseModel):
    event_type: Literal["earnings", "guidance", "merger_acquisition", "analyst_rating", "legal_regulatory",
                        "product", "management_change", "capital_return", "macro", "other"]
    direction: Literal["positive", "negative", "neutral"]
    kind: Literal["hard_numbers", "soft_story"]
    strength: Literal[1, 2, 3, 4, 5]


def enabled() -> bool:
    return os.environ.get("AUTOTRADER_NEWS_LABELS", "").lower() == "on"


class Labeller:
    def __init__(self, client=None, model: str = MODEL):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model

    def label(self, item: dict) -> dict:
        text = (f"Headline: {item.get('headline', '')}\nSummary: {item.get('summary', '')}\n"
                f"Companies: {', '.join(item.get('symbols') or []) or 'not given'}")
        base = {"news_id": item.get("id"), "model": self.model, "instructions_version": INSTRUCTIONS_VERSION}
        resp = self.client.messages.parse(
            model=self.model, max_tokens=1024, system=SYSTEM,
            messages=[{"role": "user", "content": text}],
            output_format=NewsLabel, output_config={"effort": "low"},
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return {**base, "error": "refused" if resp.stop_reason == "refusal" else f"no label ({resp.stop_reason})"}
        return {**base, **resp.parsed_output.model_dump()}
