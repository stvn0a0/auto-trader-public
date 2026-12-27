"""Broker keys: kept in the OS keychain (macOS Keychain, Windows Credential Manager) under the
service name "autotrader", loaded only at run time, never printed or logged.

They are stored once per practice account:
    autotrader live store-keys --account paper-run
"""

from __future__ import annotations

import getpass
from dataclasses import dataclass

import keyring

SERVICE = "autotrader"


class MissingKeys(RuntimeError):
    pass


class NotPracticeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Keys:
    key_id: str
    secret: str

    def __repr__(self) -> str:
        return f"Keys(key_id='{self.key_id[:2]}…', secret=hidden)"

    __str__ = __repr__


def _without_spaces(key: str | None) -> str:
    """Nor line breaks. A key saved by hand can hold some; the web library then refuses it with an error that shows
    the whole key, and errors end up in the log."""
    return "".join((key or "").split())


def load_keys(label: str) -> Keys:
    key_id = _without_spaces(keyring.get_password(SERVICE, f"{label}:key_id"))
    secret = _without_spaces(keyring.get_password(SERVICE, f"{label}:secret"))
    if not key_id or not secret:
        raise MissingKeys(
            f"no keys stored for account '{label}'. Store them yourself with:\n"
            f"  autotrader live store-keys --account {label}")
    return Keys(key_id, secret)


def store_keys(label: str, connect, ask=getpass.getpass, write=None):
    """Ask for a practice key pair without showing it, try it with connect(keys), and only then save it.
    Returns what connect returned. A real-money key is refused before anything is sent."""
    write = write or keyring.set_password
    key_id = ask("Paste the key ID (starts with PK; nothing will show), then Return: ").strip()
    if not key_id:
        raise MissingKeys("no key ID was entered; nothing was saved")
    if not key_id.startswith("PK"):
        raise NotPracticeError("that isn't a practice-account key (those start with PK); nothing was saved")
    secret = ask("Paste the secret (nothing will show), then Return: ").strip()
    if not secret:
        raise MissingKeys("no secret was entered; nothing was saved")
    result = connect(Keys(key_id, secret))
    write(SERVICE, f"{label}:key_id", key_id)
    write(SERVICE, f"{label}:secret", secret)
    return result


def assert_practice(base_url: str, key_id: str, paper_url: str) -> None:
    """Start-up tripwire. The real protection is that no real-money account or keys exist;
    this refuses to run if the address or the key does not look like a practice account."""
    if base_url.rstrip("/") != paper_url.rstrip("/"):
        raise NotPracticeError(f"refusing to run against {base_url}: only the practice address is allowed")
    if not key_id.startswith("PK"):
        raise NotPracticeError("refusing to run: the key does not look like a practice-account key")
