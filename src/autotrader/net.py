"""Patience for web services: never wait for ever, and ask again when a question goes unanswered.

Only questions (GET) and cancellations (DELETE) are repeated. Anything else, an order above all, is sent
once: it may have arrived even though the answer was lost.
"""

from __future__ import annotations

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT = (10, 30)  # seconds to connect, and to wait for the next piece of an answer


class Patient(HTTPAdapter):
    def __init__(self):
        super().__init__(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=(500, 502, 503, 504),
                                           allowed_methods=("GET", "DELETE"), raise_on_status=False))
        self._once = HTTPAdapter(max_retries=0)

    def send(self, request, **kw):
        kw["timeout"] = kw.get("timeout") or TIMEOUT
        if request.method in ("GET", "DELETE"):
            return super().send(request, **kw)
        return self._once.send(request, **kw)

    def close(self):
        super().close()
        self._once.close()


def patient(client):
    """Give an alpaca-py client these manners. The library itself sets no time limit at all."""
    client._session.mount("https://", Patient())
    return client
