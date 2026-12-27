"""The practice account valued at each close from our own log of fills."""

import pandas as pd
import pytest

from autotrader.live.book import closing_values, holdings

DAYS = pd.DatetimeIndex(["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"])


def _fills(*rows):
    return pd.DataFrame(rows, columns=["date", "symbol", "side", "qty", "price", "part"]).assign(
        date=lambda f: pd.to_datetime(f["date"]))


def _frames(prices, splits=None):
    close = pd.DataFrame(prices, index=DAYS, dtype=float)
    split = pd.DataFrame(1.0, index=DAYS, columns=close.columns)
    for (day, symbol), ratio in (splits or {}).items():
        split.loc[pd.Timestamp(day), symbol] = ratio
    return close, split


def test_nothing_to_show_until_something_was_bought():
    assert closing_values(_fills(), 5000.0, *_frames({"A": [10] * 5})).empty


def test_the_record_starts_at_the_last_close_before_the_first_buy():
    v = closing_values(_fills(("2026-12-28", "A", "buy", 20.0, 10.5, 1.0)), 5000.0,
                       *_frames({"A": [10, 10, 11, 12, 9]}))
    assert v.to_dict() == {DAYS[1]: 5000.0, DAYS[2]: pytest.approx(5000 - 210 + 220),
                           DAYS[3]: pytest.approx(5000 - 210 + 240), DAYS[4]: pytest.approx(5000 - 210 + 180)}


def test_a_sale_turns_the_part_that_was_sold_into_cash():
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-28", "A", "sell", 5.0, 11.0, 0.25),
                   ("2026-12-29", "A", "sell", 15.0, 12.0, 1.0))
    v = closing_values(fills, 5000.0, *_frames({"A": [10, 10, 11, 12, 99]}))
    assert v[DAYS[2]] == pytest.approx(4800 + 5 * 11 + 15 * 11)
    assert v[DAYS[4]] == pytest.approx(4800 + 5 * 11 + 15 * 12)


def test_a_split_changes_nothing_even_when_the_account_ignores_it():
    """Alpaca keeps 20 shares at a quarter of the price and sells 20; the owner really has 80."""
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-29", "A", "sell", 20.0, 2.5, 1.0))
    v = closing_values(fills, 5000.0, *_frames({"A": [10, 10, 2.5, 2.5, 2.5]}, {("2026-12-28", "A"): 4.0}))
    assert list(v) == pytest.approx([5000.0] * 5)


def test_a_company_that_stopped_trading_keeps_its_last_price():
    v = closing_values(_fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0)), 5000.0,
                       *_frames({"A": [10, 10, 11, None, None], "B": [1] * 5}))
    assert v[DAYS[4]] == pytest.approx(4800 + 220)


def test_a_holding_without_any_price_counts_at_what_was_paid():
    v = closing_values(_fills(("2026-12-24", "ZZ", "buy", 20.0, 10.0, 1.0)), 5000.0, *_frames({"A": [1] * 5}))
    assert list(v) == pytest.approx([5000.0] * 5)


# ---------------------------------------------------------------- what is held at the last close

def _held(fills, prices, splits=None):
    """The table and the cash. Together they must always be the last closing value."""
    frames = _frames(prices, splits)
    stocks, cash = holdings(fills, 5000.0, *frames)
    assert stocks["worth"].sum() + cash == pytest.approx(closing_values(fills, 5000.0, *frames).iloc[-1])
    return stocks, cash


def test_nothing_is_held_until_something_was_bought():
    stocks, cash = holdings(_fills(), 5000.0, *_frames({"A": [10] * 5}))
    assert stocks.empty and cash == 5000.0


def test_two_buys_are_compared_with_the_average_price_paid():
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-28", "A", "buy", 20.0, 14.0, 1.0),
                   ("2026-12-28", "B", "buy", 10.0, 20.0, 1.0))
    stocks, cash = _held(fills, {"A": [10, 10, 14, 14, 15], "B": [20, 20, 20, 20, 19]})
    assert list(stocks.index) == ["A", "B"] and cash == pytest.approx(5000 - 480 - 200)
    assert stocks.loc["A", "worth"] == pytest.approx(600) and stocks.loc["A", "change"] == pytest.approx(15 / 12 - 1)
    assert stocks.loc["B", "change"] == pytest.approx(-0.05)


def test_a_part_sale_leaves_the_average_price_alone():
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-28", "A", "sell", 5.0, 11.0, 0.25))
    stocks, cash = _held(fills, {"A": [10, 10, 11, 12, 12]})
    assert stocks.loc["A", "worth"] == pytest.approx(15 * 12) and stocks.loc["A", "change"] == pytest.approx(0.2)
    assert cash == pytest.approx(4800 + 55)


def test_a_split_after_buying_is_not_a_loss():
    """20 shares at 10 become 80 at 2.50; 40 more at 2.50 make the average price paid 2.50 for all of them."""
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-29", "A", "buy", 40.0, 2.5, 1.0))
    stocks, _ = _held(fills, {"A": [10, 10, 2.5, 2.5, 3.0]}, {("2026-12-28", "A"): 4.0})
    assert stocks.loc["A", "worth"] == pytest.approx(360) and stocks.loc["A", "change"] == pytest.approx(0.2)


def test_a_split_on_a_day_without_a_price_changes_nothing():
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0))
    stocks, _ = _held(fills, {"A": [10, 10, None, None, None], "B": [1] * 5}, {("2026-12-28", "A"): 4.0})
    assert stocks.loc["A", "worth"] == pytest.approx(200) and stocks.loc["A", "change"] == pytest.approx(0)


def test_a_dead_company_keeps_its_last_price_and_tells_the_day():
    fills = _fills(("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-24", "ZZ", "buy", 5.0, 8.0, 1.0))
    stocks, _ = _held(fills, {"A": [10, 10, 11, None, None], "B": [1] * 5})
    assert stocks.loc["A", "worth"] == pytest.approx(220) and stocks.loc["A", "change"] == pytest.approx(0.1)
    assert stocks.loc["A", "priced"] == DAYS[2]
    assert stocks.loc["ZZ", "change"] == 0.0 and pd.isna(stocks.loc["ZZ", "priced"])  # never had a price


def test_what_was_sold_is_gone_and_buying_it_again_starts_afresh():
    sold = [("2026-12-24", "A", "buy", 20.0, 10.0, 1.0), ("2026-12-28", "A", "sell", 20.0, 11.0, 1.0)]
    prices = {"A": [10, 10, 11, 12, 15]}
    stocks, cash = _held(_fills(*sold), prices)
    assert stocks.empty and cash == pytest.approx(5020)
    stocks, _ = _held(_fills(*sold, ("2026-12-29", "A", "buy", 10.0, 12.0, 1.0)), prices)
    assert stocks.loc["A", "worth"] == pytest.approx(150) and stocks.loc["A", "change"] == pytest.approx(0.25)


def test_a_sale_without_a_purchase_in_the_records_leaves_nothing_behind():
    """Stocks accepted by hand have no purchase here, only a sale. A later purchase must count at its own price."""
    fills = _fills(("2026-12-24", "A", "buy", 1.0, 10.0, 1.0), ("2026-12-24", "ZZ", "sell", 5.0, 8.0, 1.0),
                   ("2026-12-28", "ZZ", "buy", 5.0, 20.0, 1.0))
    stocks, cash = _held(fills, {"A": [10] * 5})
    assert cash == pytest.approx(5000 - 10 - 100) and stocks.loc["ZZ", "worth"] == pytest.approx(100)
