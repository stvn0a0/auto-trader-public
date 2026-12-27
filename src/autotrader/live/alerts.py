"""Alerts that live off the PC: each job pings a hosted heartbeat monitor (for example a free
healthchecks.io check). If a ping is late, the monitor sends a phone alert, so a PC that is
asleep, rebooting or offline is still noticed. The URL comes from AUTOTRADER_HEARTBEAT_URL."""

from __future__ import annotations

import os
import sys


class Heartbeat:
    def __init__(self, url: str | None):
        self.url = url.rstrip("/") if url else None

    @classmethod
    def from_env(cls, job: str | None = None) -> "Heartbeat":
        """AUTOTRADER_HEARTBEAT_URL_<JOB> if set (one monitor per scheduled job), else AUTOTRADER_HEARTBEAT_URL."""
        specific = os.environ.get(f"AUTOTRADER_HEARTBEAT_URL_{job.upper()}") if job else None
        return cls(specific or os.environ.get("AUTOTRADER_HEARTBEAT_URL"))

    def _get(self, url: str, body: str = "") -> None:
        try:
            import requests

            requests.post(url, data=body.encode()[:10_000], timeout=10)
        except Exception as e:  # an alert failure must never crash the trading job
            print(f"heartbeat failed: {type(e).__name__}", file=sys.stderr)  # the message would show the address

    def ok(self, job: str, message: str = "") -> None:
        if self.url:
            self._get(self.url, f"{job}: {message}")

    def fail(self, job: str, message: str) -> None:
        print(f"ALERT {job}: {message}", file=sys.stderr)
        if self.url:
            self._get(self.url + "/fail", f"{job}: {message}")
