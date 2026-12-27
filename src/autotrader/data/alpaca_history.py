"""Prepare a new 2016–2024 Alpaca SIP snapshot. Run only locally with existing keys."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
import time
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday

from autotrader.data import alpaca_actions, membership, renames
from autotrader.data.store import SnapshotStore

HOST = "data.alpaca.markets"
BARS = "/v2/stocks/bars"
ACTIONS = "/v1/corporate-actions"
START, END, EVAL = map(pd.Timestamp, ("2016-01-01", "2024-12-31", "2017-01-01"))
# Keep v1 bar checkpoint paths/format intact. V1 action checkpoints lack stable IDs.
BAR_CHECKPOINT_SCHEMA = "alpaca-sip-preholdout-v1"
ACTION_CHECKPOINT_SCHEMA = "alpaca-actions-with-event-identity-v2"
SCHEMA = "alpaca-sip-preholdout-v2"
DATASETS = ("bars", "actions", "membership", "calendar", "review_actions")
PRICES = ("open", "high", "low", "close")
BAR_COLS = ["date", "symbol", *PRICES, "volume"]
ACT_COLS = ["date", "symbol", "kind", "value"]
REVIEW_COLS = ["date", "symbol", "type", "date_basis"]
# Unsupported in the existing simulator: kept as a dated flag, not applied to prices.
MIN_COVERAGE = 0.90
SYMBOL = re.compile(r"^[A-Z0-9][A-Z0-9.\-/]{0,15}$")


class DataError(RuntimeError):
    pass


def demand(ok, message):
    if not ok:
        raise DataError(message)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def day(value) -> pd.Timestamp:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:T.*)?", value):
        raise DataError("Market-data response missing a valid date")
    try:
        return pd.Timestamp(date.fromisoformat(value[:10]))
    except ValueError:
        raise DataError("Market-data response missing a valid date") from None


def expected_sessions() -> pd.DatetimeIndex:
    """Independently check US exchange trading days for this fixed window, including 2018-12-05."""
    def observed(m, d, year, saturday=True):
        x = pd.Timestamp(year=year, month=m, day=d)
        if x.weekday() == 6:
            return x + pd.Timedelta(days=1)
        if saturday and x.weekday() == 5:
            return x - pd.Timedelta(days=1)
        return x

    def weekday(year, month, k, w):
        x = pd.Timestamp(year=year, month=month, day=1)
        return x + pd.Timedelta(days=(w - x.weekday()) % 7 + (k - 1) * 7)

    closed = set(GoodFriday.dates(START, END)) | {pd.Timestamp("2018-12-05")}
    for y in range(START.year, END.year + 1):
        closed.update({
            observed(1, 1, y, saturday=False), weekday(y, 1, 3, 0), weekday(y, 2, 3, 0),
            pd.Timestamp(year=y, month=5, day=31) - pd.Timedelta(days=pd.Timestamp(y, 5, 31).weekday()),
            observed(7, 4, y), weekday(y, 9, 1, 0), weekday(y, 11, 4, 3), observed(12, 25, y),
        })
        if y >= 2022:
            closed.add(observed(6, 19, y))
    return pd.bdate_range(START, END).difference(pd.DatetimeIndex(sorted(closed)))


def open_market_data(key, secret):
    """A bounded, one-at-a-time TLS client. No headers or bodies in errors, no redirects."""
    previous = 0.0
    tls = ssl.create_default_context()

    def get(route, params):
        nonlocal previous
        demand(route in {BARS, ACTIONS}, "Refused non-market-data route")
        demand(START <= day(params["start"]) <= day(params["end"]) <= END, "Refused non-study dates")
        if route == BARS:
            demand(params["feed"] == "sip" and params["adjustment"] == "raw" and
                   START <= day(params["asof"]) <= END, "Refused non-SIP/raw or out-of-window request")
        time.sleep(max(0.0, 0.42 - (time.monotonic() - previous)))  # < 143 requests/minute serially
        previous = time.monotonic()
        conn = http.client.HTTPSConnection(HOST, 443, timeout=30, context=tls)
        try:
            conn.request("GET", route + "?" + urlencode(params), headers={
                "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Accept": "application/json",
            })
            resp = conn.getresponse()
            if resp.status == 429:
                raise DataError("Alpaca rate limited this download (429). Wait for the provider's limit to reset, then resume.")
            if resp.status == 401:
                raise DataError("Market-data authentication failed (401). Check the local environment.")
            if resp.status == 403:
                raise DataError("Market-data access denied (403). No automatic IEX fallback.")
            if resp.status != 200:
                raise DataError(f"Market-data HTTP {resp.status}; stopped without following redirects or retrying.")
            raw = resp.read(5_000_001)
            demand(len(raw) <= 5_000_000, "Provider response exceeded the page size limit")
            obj = json.loads(raw)
            demand(isinstance(obj, dict), "Provider returned an invalid response")
            return obj
        except (OSError, http.client.HTTPException, ValueError, UnicodeError, RecursionError):
            raise DataError("Market-data connection or response failed; completed requests remain checkpointed.") from None
        finally:
            conn.close()

    return get


def pages(get, route, params, field):
    """Request every page; do not return partial downloads or retain page tokens."""
    seen = set()
    grouped = defaultdict(list)
    for _ in range(20):
        payload = get(route, params)
        groups = payload.get(field)
        demand(isinstance(groups, dict), f"Provider response missing {field}")
        for group, rows in groups.items():
            demand(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), "Invalid market-data rows")
            grouped[group].extend(rows)
        token = payload.get("next_page_token")
        if token is None:
            return dict(grouped)
        demand(isinstance(token, str) and 0 < len(token) <= 4096 and token not in seen, "Invalid/repeated page token")
        seen.add(token)
        params = {**params, "page_token": token}
    raise DataError("Market-data page cap exceeded; no partial snapshot was accepted")


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def checkpoint_path(root, route, params):
    version = BAR_CHECKPOINT_SCHEMA if route == BARS else ACTION_CHECKPOINT_SCHEMA
    key = hashlib.sha256(json.dumps([version, route, params], sort_keys=True).encode()).hexdigest()
    return root / (key + ".json")


def checkpoint(root, route, params, transform, get):
    # Bars use the same v1 key and schema. Actions must be refreshed, not inferred.
    version = BAR_CHECKPOINT_SCHEMA if route == BARS else ACTION_CHECKPOINT_SCHEMA
    path = checkpoint_path(root, route, params)
    if path.is_file():
        obj = json.loads(path.read_text(encoding="utf-8"))
        demand(obj["params"] == params and obj["route"] == route, "Checkpoint provenance mismatch")
        if route == ACTIONS:
            demand(obj.get("version") == version, "Corporate-action checkpoint lacks event identity")
    else:
        obj = {"route": route, "params": params, "utc": pd.Timestamp.now(tz="UTC").isoformat(),
               "normalized": transform(pages(get, route, params, "bars" if route == BARS else "corporate_actions"))}
        if route == ACTIONS:
            obj["version"] = version
        write_json(path, obj)
    return obj


def as_number(value, name, *, positive=False):
    demand(type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0),
           f"Invalid {name} in provider data")
    return value


def normalize_bars(groups, symbols):
    records = []
    demand(set(groups).issubset(symbols), "Alpaca returned a bar under an unexpected symbol")
    seen = set()
    for symbol, rows in groups.items():
        for row in rows:
            d = day(row.get("t"))
            demand(START <= d <= END, "Alpaca returned a bar outside the study dates")
            k = (symbol, d)
            demand(k not in seen, f"Duplicate {symbol} market-data day")
            seen.add(k)
            o, h, low, c = [as_number(row.get(p), "price", positive=True) for p in ("o", "h", "l", "c")]
            demand(low <= min(o, c) <= max(o, c) <= h, f"{symbol} OHLC outside its daily range")
            records.append([d.date().isoformat(), symbol, o, h, low, c, as_number(row.get("v"), "volume")])
    return records


def normalize_actions(groups, start, end):
    """Archive the retained provider terms without booking or guessing any payments."""
    events, counts = [], defaultdict(int)
    for kind, rows in groups.items():
        for row in rows:
            p = day(row.get("process_date"))
            demand(start <= p <= end, "Action process date outside its request")
            value = row.get("ex_date") or row.get("effective_date")
            if value:
                d = day(value)
                if not START <= d <= END:
                    counts["ex_date_outside_study"] += 1
                    continue
                basis = "ex_or_effective_date"
                terms = alpaca_actions.safe_terms(row)
            else:
                d = p
                basis = "process_date_only"
                counts[f"process_date_only:{kind}"] += 1
                # Timing is unknown, possibly outside the study. Retain identity only.
                terms = {k: v for k, v in alpaca_actions.safe_terms(row).items()
                         if k == "id" or k == "process_date" or k == "symbol" or k.endswith("_symbol")}
            events.append({"type": kind, "date": str(d.date()), "date_basis": basis, "terms": terms})
    return {"events": events, "counts": dict(counts)}


def read_universe(path, rename_path):
    iv = membership.parse_intervals(path.read_text(encoding="utf-8"))
    demand(iv.start.notna().all() and (iv.end.isna() | iv.end.ge(iv.start)).all(), "Invalid membership interval")
    demand(iv.symbol.astype(str).map(lambda x: bool(SYMBOL.fullmatch(x))).all(), "Invalid membership symbols")
    iv = iv.loc[iv.start.le(END) & iv.end.fillna(END).ge(START)].copy()
    demand(not iv.empty and not iv.duplicated().any(), "Empty or duplicated historical membership")
    mapping = renames.load_renames(rename_path)
    demand(not mapping.empty and not mapping.old_symbol.duplicated().any(), "Rename map is empty or ambiguous")
    demand(all(SYMBOL.fullmatch(s) for col in ("old_symbol", "price_symbol") for s in mapping[col]),
           "Invalid rename symbols")
    last = iv.assign(end=iv.end.fillna(END).clip(upper=END)).groupby("symbol").end.max().to_dict()
    # Active aliases stay under their pre-holdout identity. Avoid relying on a 2025+ ticker.
    pairs = {o: p for o, p in zip(mapping.old_symbol, mapping.price_symbol) if o in last and last[o] < END}
    demand(not (set(pairs) & set(pairs.values())), "Rename pairs must point directly at a final alias")
    unused = sorted(set(mapping.old_symbol) - set(pairs))
    iv = renames.trim_overlaps(iv, mapping.loc[mapping.old_symbol.isin(pairs)])
    iv["start"] = iv.start.clip(lower=START)
    iv["end"] = iv.end.fillna(END).clip(upper=END)
    iv = iv.loc[iv.start.le(iv.end)].reset_index(drop=True)
    last = iv.groupby("symbol").end.max().to_dict()
    for p in set(pairs.values()) | {"SPY", "SPMO"}:
        last.setdefault(p, END)
    for _, g in iv.groupby("symbol"):
        starts, ends = g.sort_values("start").loc[:, ["start", "end"]].to_numpy().T
        demand(not (starts[1:] <= ends[:-1]).any(), f"Overlapping membership episodes for {g.symbol.iloc[0]}")
    return iv, last, pairs, unused


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def action_requests(by_symbol):
    """One plan for the network importer and for read-only checkpoint verification."""
    for year in range(START.year, END.year + 1):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
        for xs in batches(sorted(by_symbol), 40):
            p = {"symbols": ",".join(xs), "region": "us", "data_quality": "all", "limit": 500,
                 "start": start.date().isoformat(), "end": end.date().isoformat()}
            yield start, end, p


def get_inputs(get, root, by_symbol):
    grouped = defaultdict(list)
    for symbol, asof in sorted(by_symbol.items()):
        grouped[asof.date().isoformat()].append(symbol)
    bars, events, counts, receipt = [], [], defaultdict(int), []
    for asof, symbols in grouped.items():
        for xs in batches(symbols, 10):
            p = {"symbols": ",".join(xs), "timeframe": "1Day", "feed": "sip", "adjustment": "raw",
                 "start": "2016-01-01T00:00:00Z", "end": "2024-12-31T23:59:59Z", "asof": asof, "limit": 3000}
            c = checkpoint(root, BARS, p, lambda x: normalize_bars(x, set(xs)), get)
            receipt.append({k: c[k] for k in ("route", "params", "utc")})
            bars.extend(c["normalized"])
    for start, end, p in action_requests(by_symbol):
        c = checkpoint(root, ACTIONS, p, lambda x: normalize_actions(x, start, end), get)
        receipt.append({k: c[k] for k in ("route", "params", "utc")})
        data = c["normalized"]
        events.extend(data["events"])
        for k, v in data["counts"].items():
            counts[k] += v
    return to_frame(bars, BAR_COLS), events, dict(counts), receipt


def to_frame(records, columns):
    frame = pd.DataFrame(records, columns=columns)
    frame["date"] = pd.to_datetime(frame.date)
    return frame


def reconcile_aliases(bars, iv, pairs):
    """Only use a canonical series after the two provider identities share exact pre-rename bars."""
    audited = []
    for old, canonical in sorted(pairs.items()):
        cut = iv.loc[iv.symbol.eq(old), "end"].max()
        left = bars[bars.symbol.eq(old)].set_index("date")
        right = bars[bars.symbol.eq(canonical)].set_index("date")
        days = left.index.intersection(right.index)
        days = days[(days <= cut) & (days >= cut - pd.Timedelta(days=35))]
        all_cols = [*PRICES, "volume"]
        demand(len(days) >= 3, f"Unverified {old}->{canonical}: too few independently matched pre-rename days")
        demand(len(left.index.difference(right.index)) == 0, f"{old}->{canonical} would drop provider bar dates")
        demand(np.array_equal(left[all_cols].to_numpy(), right.reindex(left.index)[all_cols].to_numpy()),
               f"Unverified {old}->{canonical}: raw SIP bars disagree on the overlap")
        bars = pd.concat([bars[bars.symbol.ne(old)], right.reset_index().assign(symbol=old)], ignore_index=True)
        audited.append({"old": old, "canonical": canonical, "matched_sessions": len(days),
                        "last_old_member_day": str(cut.date())})
    return bars, audited


def validate(bars, actions, iv, counts):
    sessions = expected_sessions()
    demand(not bars.duplicated(["symbol", "date"]).any(), "Duplicate bar dates")
    demand(bars.date.isin(sessions).all(), "Off-calendar price bars; check against the fixed exchange calendar")
    spy = bars.loc[bars.symbol.eq("SPY") & bars.volume.gt(0), "date"]
    demand(pd.DatetimeIndex(spy).sort_values().equals(sessions), "SPY SIP is missing market sessions")
    demand(not actions.duplicated(["symbol", "date", "kind"]).any(), "Internal reconciliation produced duplicate modeled actions")
    demand(actions.date.isin(sessions).all(), "Off-calendar action ex-dates require inspection; won't move them")
    spy_cash = actions[actions.symbol.eq("SPY") & actions.kind.eq("dividend")]
    quarters = pd.PeriodIndex(spy_cash.date, freq="Q").unique()
    demand(len(quarters) == 36, "SPY does not have a cash distribution in all 36 study quarters")
    for symbol, d, ratio in (("AAPL", "2020-08-31", 4.0), ("NVDA", "2021-07-20", 4.0), ("NVDA", "2024-06-10", 10.0)):
        demand(((actions.symbol == symbol) & (actions.date == d) & (actions.kind == "split") &
                (actions.value == ratio)).any(), f"Expected {symbol} split missing on {d}")

    all_symbols = sorted(set(iv.symbol))
    mask = membership.membership_mask(iv, sessions, all_symbols)
    trading = bars[~bars.volume.eq(0)]
    have = trading.pivot(index="date", columns="symbol", values="close").reindex(index=sessions, columns=all_symbols)
    have = have.notna()
    total = mask.sum(axis=1)
    demand(total.between(480, 520).all(), "Point-in-time membership count outside the project range")
    coverage = pd.DataFrame({"priced": (have & mask).sum(axis=1), "total": total}).groupby(sessions.year).sum()
    ratios = coverage.priced / coverage.total
    coverage_by_year = {int(y): float(v) for y, v in ratios.items()}
    missing_by_symbol = {s: int(v) for s, v in (mask & ~have).sum().items() if v}
    checks = {"coverage_by_year": coverage_by_year, "missing_member_days_by_symbol": missing_by_symbol,
              "zero_volume_bars_excluded_by_symbol": bars.loc[bars.volume.eq(0)].groupby("symbol").size().to_dict(),
              "market_sessions": len(sessions), "spy_distribution_quarters": len(quarters),
              "unmodelled_action_date_counts": counts,
              "spmo_traded_sessions": int(trading.symbol.eq("SPMO").sum())}
    demand(ratios.ge(MIN_COVERAGE).all(), f"Yearly member-day coverage fell below {MIN_COVERAGE:.0%}: {coverage_by_year}")
    # Zero-volume records cannot serve as executable prints. Report all exclusions by symbol.
    return trading, sessions, checks


def build(get, out, membership_path, rename_path):
    demand(not out.exists(), "Output already exists; choose a new directory")
    work = out.with_name(out.name + ".partial")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The download cache contains pre-2025 market data and nothing about the account or keys.
    cache = work / "requests"
    cache.mkdir(mode=0o700, exist_ok=True)
    iv, asof, pairs, unused_aliases = read_universe(membership_path, rename_path)
    demand(membership.member_counts(iv, expected_sessions()).between(480, 520).all(),
           "Point-in-time membership count outside the project range; no download was attempted")
    identity = {"schema": BAR_CHECKPOINT_SCHEMA, "membership_sha256": digest(membership_path),
                "renames_sha256": digest(rename_path)}
    plan = work / "plan.json"
    if plan.exists():
        demand(json.loads(plan.read_text(encoding="utf-8")) == identity, "Inputs changed; use a new output directory")
    else:
        write_json(plan, identity)
    bars, events, counts, receipt = get_inputs(get, cache, asof)
    diagnostic = {"raw_provider_bar_rows": len(bars), "raw_provider_action_rows": len(events),
                  "action_checkpoint_version": ACTION_CHECKPOINT_SCHEMA,
                  "raw_tickers_without_bars": sorted(set(asof) - set(bars.symbol)),
                  "action_exclusions": counts, "asof_by_symbol": {s: str(d.date()) for s, d in asof.items()},
                  "rename_rows_not_in_use_preholdout": unused_aliases,
                  "symbols_with_multiple_membership_episodes": sorted(iv.symbol[iv.symbol.duplicated()].unique()),
                  "requests": receipt}
    try:
        bars, verified = reconcile_aliases(bars, iv, pairs)
        cash_split, flags, audit = alpaca_actions.settle(events, set(asof), pairs)
        diagnostic["action_reconciliation"] = audit
        demand(not audit["unresolved_events"],
               f'{len(audit["unresolved_events"])} corporate-action group(s) need review; see validation.json')
        actions, review = to_frame(cash_split, ACT_COLS), to_frame(flags, REVIEW_COLS)
        bars, sessions, checks = validate(bars, actions, iv, counts)
    except DataError as e:
        write_json(work / "validation.json", {"status": "blocked", "reason": str(e), **diagnostic})
        raise
    return write_snapshot(out, identity, (bars, actions, iv, sessions, review), verified, checks, diagnostic)


def write_snapshot(out, identity, data, verified, checks, diagnostic):
    bars, actions, iv, sessions, review = data
    stamp = "alpaca-2016-2024"
    # Final results only become usable after all files are closed and the manifest is committed.
    out.mkdir(mode=0o700, parents=True)
    store = SnapshotStore(out)
    frames = [bars, actions, iv, pd.DataFrame({"session": sessions}), review]
    paths = {name: store.write(name, frame, stamp) for name, frame in zip(DATASETS, frames)}
    write_json(out / "manifest.json", {**identity, "schema": SCHEMA, "status": "ready", "stamp": stamp, "provider": HOST, "feed": "sip",
               "adjustment": "raw", "warmup_start": str(START.date()), "evaluation_start": str(EVAL.date()),
               "end": str(END.date()), "verified_renames": verified, "quality": checks, **diagnostic,
               "snapshot_sha256": {name: digest(p) for name, p in paths.items()}})
    return out / "manifest.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--membership", required=True, type=Path, help="pinned project ticker/start_date/end_date CSV")
    p.add_argument("--renames", required=True, type=Path, help="reviewed project renames.csv")
    p.add_argument("--out", required=True, type=Path, help="new output directory; uses sibling .partial for resume")
    a = p.parse_args(argv)
    key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        p.exit(2, "No requests sent: use a local shell with the existing Alpaca environment; never share credentials.\n")
    try:
        result = build(open_market_data(key, secret), a.out, a.membership, a.renames)
    except DataError as e:
        p.exit(2, f"Import stopped: {e}\n")
    except (OSError, ValueError, KeyError, TypeError):
        p.exit(2, "Import stopped on invalid local input, storage, or response structure. No ready snapshot was claimed.\n")
    print(f"Validated local snapshot: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
