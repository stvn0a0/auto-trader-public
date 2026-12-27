from types import SimpleNamespace

import pandas as pd
import pytest

from autotrader.live import secrets
from autotrader.live.alpaca_broker import order_from_alpaca
from autotrader.live.broker import DuplicateClientOrderId, OrderRequest
from autotrader.live.fake_broker import FakeBroker

PAPER = "https://paper-api.alpaca.markets"


def test_tripwire_refuses_live_url():
    with pytest.raises(secrets.NotPracticeError):
        secrets.assert_practice("https://api.alpaca.markets", "PKABC", PAPER)


def test_tripwire_refuses_non_pk_key():
    with pytest.raises(secrets.NotPracticeError):
        secrets.assert_practice(PAPER, "AKABC", PAPER)
    secrets.assert_practice(PAPER, "PKABC", PAPER)


def test_keys_never_in_repr():
    k = secrets.Keys("PKABCDEFGH", "very-secret-value")
    text = repr(k) + str(k)
    assert "very-secret-value" not in text and "PKABCDEFGH" not in text and "PK" in text


def test_load_keys_reads_keychain_by_label(monkeypatch):
    seen = []

    def fake_get(service, username):
        seen.append((service, username))
        return {"paper-run:key_id": "PKX", "paper-run:secret": "s"}.get(username)

    monkeypatch.setattr(secrets.keyring, "get_password", fake_get)
    k = secrets.load_keys("paper-run")
    assert (k.key_id, k.secret) == ("PKX", "s")
    assert seen == [("autotrader", "paper-run:key_id"), ("autotrader", "paper-run:secret")]
    monkeypatch.setattr(secrets.keyring, "get_password", lambda s, u: None)
    with pytest.raises(secrets.MissingKeys, match="autotrader live store-keys --account paper-run") as missing:
        secrets.load_keys("paper-run")
    assert "keyring set" not in str(missing.value)  # that way saves whatever is pasted, unchecked


def test_load_keys_drops_spaces_and_line_breaks(monkeypatch):
    """With one of those in a key, the web library puts the whole key in its error, and the error ends up in the log."""
    have = {"dev:key_id": " PKABC\r\n", "dev:secret": "s3c\nret\t"}
    monkeypatch.setattr(secrets.keyring, "get_password", lambda service, name: have[name])
    keys = secrets.load_keys("dev")
    assert (keys.key_id, keys.secret) == ("PKABC", "s3cret")
    have["dev:secret"] = " \n"
    with pytest.raises(secrets.MissingKeys):
        secrets.load_keys("dev")


def _store(answers, connect=None):
    saved, asked = {}, []
    it = iter(answers)

    def ask(prompt):
        asked.append(prompt)
        return next(it)

    keys = secrets.store_keys("dev", connect or (lambda k: "connected"), ask=ask,
                              write=lambda service, name, value: saved.__setitem__((service, name), value))
    return keys, saved, asked


def test_store_keys_saves_only_after_the_account_answers():
    result, saved, asked = _store([" PKABC ", " s3cret\n"])  # pasted with stray spaces
    assert result == "connected" and len(asked) == 2
    assert saved == {("autotrader", "dev:key_id"): "PKABC", ("autotrader", "dev:secret"): "s3cret"}


@pytest.mark.parametrize("answers", [["AKREALMONEY"], [""], ["PKABC", ""]])
def test_store_keys_refuses_real_money_or_empty_keys(answers):
    saved = {}
    with pytest.raises((secrets.NotPracticeError, secrets.MissingKeys)):
        secrets.store_keys("dev", lambda k: pytest.fail("must not connect"), ask=lambda p, it=iter(answers): next(it),
                           write=lambda *a: saved.update({a: 1}))
    assert saved == {}


def test_store_keys_saves_nothing_when_alpaca_rejects_them():
    def reject(keys):
        raise RuntimeError("401")

    saved = {}
    answers = iter(["PKABC", "wrong"])
    with pytest.raises(RuntimeError):
        secrets.store_keys("dev", reject, ask=lambda p: next(answers), write=lambda *a: saved.update({a: 1}))
    assert saved == {}


def test_store_keys_command_needs_a_person_at_a_terminal(monkeypatch, capsys):
    from autotrader import cli

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr(secrets, "store_keys", lambda *a, **k: pytest.fail("must not ask"))
    assert cli.main(["live", "store-keys", "--account", "dev"]) == 2
    assert "yourself" in capsys.readouterr().err


def test_keys_stored_answers_without_showing_anything(monkeypatch, capsys):
    from autotrader import cli

    have = {"paper-run:key_id": "PKHIDDEN", "paper-run:secret": "hidden-secret"}
    monkeypatch.setattr(secrets.keyring, "get_password", lambda service, name: have.get(name))
    assert cli.main(["live", "keys-stored", "--account", "paper-run"]) == 0
    assert cli.main(["live", "keys-stored", "--account", "dev"]) == 1
    out = capsys.readouterr()
    assert "HIDDEN" not in out.out + out.err and "hidden-secret" not in out.out + out.err


def test_missing_keys_are_a_message_not_a_traceback(monkeypatch, capsys):
    from autotrader import cli

    monkeypatch.setattr(secrets.keyring, "get_password", lambda service, name: None)
    assert cli.main(["live", "send"]) == 1
    assert "no keys stored for account 'paper-run'" in capsys.readouterr().err


def test_emergency_stop_works_and_explains_itself_without_keys(monkeypatch, tmp_path, capsys):
    from autotrader import cli

    monkeypatch.setenv("AUTOTRADER_KILL_SWITCH", str(tmp_path / "STOP"))
    monkeypatch.setattr(secrets.keyring, "get_password", lambda service, name: None)
    cli.main(["live", "stop", "--reason", "test"])
    out = capsys.readouterr()
    assert (tmp_path / "STOP").exists() and "Alpaca's website" in out.out + out.err


def test_windows_empty_input_is_not_a_person(monkeypatch):
    """On Windows `< NUL` claims to be a terminal, so the console itself has to confirm it."""
    from autotrader import cli

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(cli.os, "name", "nt")
    monkeypatch.setattr(cli, "_windows_console", lambda: False)
    assert not cli.at_a_terminal()
    monkeypatch.setattr(cli, "_windows_console", lambda: True)
    assert cli.at_a_terminal()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert not cli.at_a_terminal()


def _broker(**kw):
    return FakeBroker(prices={"A": 10.0, "B": 20.0}, cash=1000.0, **kw)


def test_fake_broker_fills_and_refuses_duplicates():
    b = _broker()
    o = b.submit(OrderRequest("A", "buy", "id-1", notional=100.0))
    assert o.status == "filled" and o.filled_qty == pytest.approx(10.0)
    assert b.account().cash == pytest.approx(900.0)
    with pytest.raises(DuplicateClientOrderId):
        b.submit(OrderRequest("A", "buy", "id-1", notional=100.0))
    assert b.order_by_client_id("id-1").id == o.id
    assert b.order_by_client_id("nope") is None


def test_fake_broker_partial_fill():
    b = _broker(partial_fill_symbols={"A"})
    o = b.submit(OrderRequest("A", "buy", "id-2", notional=100.0))
    assert o.status == "partially_filled" and o.filled_qty == pytest.approx(5.0)
    b.end_of_day()
    assert b.order_by_client_id("id-2").status == "canceled"


def test_fake_broker_refuses_short_and_overspend():
    b = _broker()
    assert b.submit(OrderRequest("B", "sell", "id-3", qty=1.0)).status == "rejected"
    assert b.submit(OrderRequest("B", "buy", "id-4", notional=5000.0)).status == "rejected"


def test_order_from_alpaca_converts():
    raw = SimpleNamespace(id="x1", client_order_id="c1", symbol="AAPL", side=SimpleNamespace(value="buy"),
                          qty=None, notional="200", status=SimpleNamespace(value="filled"), filled_qty="1.5",
                          filled_avg_price="133.3")
    o = order_from_alpaca(raw)
    assert (o.symbol, o.side, o.status, o.notional, o.filled_qty) == ("AAPL", "buy", "filled", 200.0, 1.5)


def test_alpaca_broker_constructs_offline_with_practice_keys():
    from autotrader.live.alpaca_broker import AlpacaBroker

    AlpacaBroker(secrets.Keys("PKTESTONLY", "not-a-real-secret"), PAPER)  # must not raise


def test_a_real_money_key_is_refused_before_there_is_a_connection(monkeypatch):
    from alpaca.trading import client

    from autotrader.live.alpaca_broker import AlpacaBroker

    def connect(*a, **kw):
        raise AssertionError("it went as far as making a connection")
    monkeypatch.setattr(client, "TradingClient", connect)
    with pytest.raises(secrets.NotPracticeError):
        AlpacaBroker(secrets.Keys("AKREALMONEY", "not-a-real-secret"), PAPER)


def test_a_connection_to_the_real_money_address_is_refused(monkeypatch):
    """Whatever the library makes of `paper=True`: the address it would really use is what counts."""
    from alpaca.trading import client

    from autotrader.live.alpaca_broker import AlpacaBroker

    library = client.TradingClient
    monkeypatch.setattr(client, "TradingClient", lambda key, secret, paper: library(key, secret, paper=False))
    with pytest.raises(secrets.NotPracticeError):
        AlpacaBroker(secrets.Keys("PKTESTONLY", "not-a-real-secret"), PAPER)
