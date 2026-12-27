"""Exact SPY checks for the fixed 2016–24 study. Never fetch or change a distribution."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

from autotrader.data.alpaca_history import DataError, END, START, demand, expected_sessions

SOURCE = "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx"
CUSIP, ISIN = "78462F103", "US78462F1030"
# See walkthrough 10. The issuer revises the file as other funds pay distributions.
# Bind the actual study projection, not row numbers or a moving workbook hash.
TERMS_SHA256 = "e254993fd7341de0132ba897df402b1bc4182cfee89833106ea1e8b5e1941f1e"
CASH_SHA256 = "c8529c1e54ae3e7544f8414ea63f5e66fd43bc23c6e135b6c8b300aac51d7703"
HEADER = ("FUND NAME", "TICKER", "CUSIP", "EX-DATE", "RECORD DATE", "PAYABLE DATE", "DIVIDEND ($)",
          "SHORT TERM CAPITAL GAIN ($)", "LONG TERM CAPITAL GAIN ($)", "FREQUENCY")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def cash_text(value):
    """No rounding, cents conversion, FX, approximate matches or inferred withholding."""
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise DataError("Invalid SPY dividend") from None
    demand(amount.is_finite() and 0 < amount < 1000, "Invalid SPY dividend")
    text = format(amount, ".6f")
    demand(amount == Decimal(text), "SPY dividend needs more than six decimal places")
    return text


@dataclass(frozen=True)
class Distribution:
    ex: str
    record: str
    payable: str
    cash: str
    row: int


def _date(text):
    return datetime.strptime(text, "%m/%d/%Y").date()


def _xml(book, name):
    meta = book.getinfo(name)
    demand(meta.file_size <= 32_000_000, "Oversized worksheet data")
    raw = book.read(meta)
    demand(b"\x00" not in raw and b"<!DOCTYPE" not in raw.upper() and b"<!ENTITY" not in raw.upper(),
           "Unsupported XML in issuer workbook")
    return raw


def _read_rows(book):
    """Read only the known US workbook layout. No macros, formulas, links or Excel execution."""
    demand(len(book.namelist()) == len(set(book.namelist())) <= 128, "Ambiguous workbook archive")
    wb = ET.fromstring(_xml(book, "xl/workbook.xml"))
    sheets = wb.findall(f"{NS}sheets/{NS}sheet")
    demand(len(sheets) == 1 and sheets[0].get("name") == "dividend", "Expected only the dividend worksheet")
    shared = ET.fromstring(_xml(book, "xl/sharedStrings.xml"))
    strings = ["".join(s.itertext()) for s in shared.findall(NS + "si")]
    sheet = io.BytesIO(_xml(book, "xl/worksheets/sheet1.xml"))
    last = 0
    for _, row in ET.iterparse(sheet):
        if row.tag != NS + "row":
            continue
        num = int(row.attrib["r"])
        demand(num > last and (last or num == 1), "Invalid worksheet row order")
        last = num
        cells = {}
        for c in row.findall(NS + "c"):
            ref = c.attrib["r"]
            demand(re.fullmatch(r"[A-J]" + str(num), ref) and ref[0] not in cells,
                   "Unexpected or repeated cell in issuer worksheet")
            cells[ref[0]] = c

        def value(col):
            cell = cells.get(col)
            if cell is None:
                return ""
            demand(cell.find(NS + "f") is None, "Formula not supported in distribution evidence")
            raw = cell.findtext(NS + "v")
            if raw is None:
                return ""
            if cell.get("t") == "s":
                demand(raw.isdigit() and int(raw) < len(strings), "Invalid workbook string reference")
                return strings[int(raw)]
            demand(cell.get("t", "n") == "n", "Unknown cell format in issuer workbook")
            return raw

        if num == 1:
            demand(tuple(map(value, "ABCDEFGHIJ")) == HEADER, "Unexpected US distribution headings")
        elif value("B").strip().upper() == "SPY" or value("C").strip().upper() == CUSIP:
            ex = _date(value("D"))
            # No later distribution amounts, dates of entitlement or market prices enter this projection.
            if START.date() <= ex <= END.date():
                demand(value("B") == "SPY" and value("C") == CUSIP and value("J") == "Quarterly",
                       "Unexpected SPY identity or frequency")
                demand(all(value(k) in ("", "0", "0.000000") for k in "HI"), "Unexpected SPY capital gains")
                record, pay = _date(value("E")), _date(value("F"))
                demand(ex <= record <= pay, "Inconsistent SPY record/payable dates")
                amount = value("G")
                demand(re.fullmatch(r"[0-9]{1,3}\.[0-9]{6}", amount), "Expected six-decimal USD distribution")
                yield Distribution(ex.isoformat(), record.isoformat(), pay.isoformat(), cash_text(amount), num)
        row.clear()


def read_issuer(path):
    """Return a pinned projection and its provenance, or fail before reporting any matches."""
    demand(path.is_file() and path.stat().st_size <= 16_000_000, "Missing or oversized issuer workbook")
    raw = path.read_bytes()
    try:
        with ZipFile(io.BytesIO(raw)) as book:
            items = sorted(_read_rows(book), key=lambda x: x.ex)
    except DataError:
        raise
    except (BadZipFile, ET.ParseError, ValueError, TypeError, IndexError, KeyError, RuntimeError):
        raise DataError("Cannot read the expected State Street US distribution workbook") from None
    days = set(expected_sessions().date)
    ex_dates = [date.fromisoformat(x.ex) for x in items]
    demand(len(items) == 36 and all(d in days for d in ex_dates) and
           len({(d.year, (d.month - 1) // 3) for d in ex_dates}) == 36,
           "Expected one SPY cash payment on a market session in each of 36 study quarters")
    demand(fingerprint([[x.ex, x.record, x.payable, x.cash] for x in items]) == TERMS_SHA256 and
           fingerprint([[x.ex, x.cash] for x in items]) == CASH_SHA256,
           "State Street study projection changed; inspect the original before updating any pin")
    return items, {"source": SOURCE, "workbook_sha256": hashlib.sha256(raw).hexdigest(),
                   "terms_sha256": TERMS_SHA256, "cash_sha256": CASH_SHA256, "sheet": "dividend",
                   "symbol": "SPY", "cusip": CUSIP, "currency": "USD", "verified_quarters": len(items)}


def check_snapshot(actions):
    """A complete count alone misses a shifted date, incorrect rate, or extra distribution."""
    rows = actions.loc[actions.symbol.eq("SPY")]
    demand(len(rows) == 36 and rows.kind.isin(["dividend"]).all() and rows.date.is_unique and
           rows.date.isin(expected_sessions()).all(), "Unexpected SPY action type, count, or session")
    pairs = sorted([[r.date.date().isoformat(), cash_text(r.value)] for r in rows.itertuples(index=False)])
    demand(fingerprint(pairs) == CASH_SHA256, "SPY ex-dates or cash amounts differ from State Street")
    return {"source": SOURCE, "cash_sha256": CASH_SHA256, "verified_ex_dates_and_amounts": len(pairs)}
