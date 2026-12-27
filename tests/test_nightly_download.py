"""The nightly download has to be trustworthy: whole days only, no silent gaps, the right index members and
prices on one scale. When it can't be, nothing is saved and the last good snapshot stays."""

import json

import pandas as pd
import pytest
import requests

from autotrader import cli
from autotrader.data import membership, quality, renames, update
from autotrader.data.store import SnapshotStore
from autotrader.declarations import load_declarations

TABLES = ("membership", "bars", "actions", "calendar")
ACTION_COLS = ["date", "symbol", "kind", "value"]
NO_ACTIONS = pd.DataFrame(columns=ACTION_COLS)
DAYS = pd.bdate_range("2026-12-14", "2026-12-21")
EVENING = pd.Timestamp("2026-12-21 18:30", tz="America/New_York")


def _bars(symbols, dates=DAYS, close=10.0):
    rows = [(pd.Timestamp(d), s, close, close, close, close, 1e6) for s in symbols for d in dates]
    return pd.DataFrame(rows, columns=["date", "symbol", "open", "high", "low", "close", "volume"])


def _actions(*rows):
    return pd.DataFrame([(pd.Timestamp(d), s, k, v) for d, s, k, v in rows], columns=ACTION_COLS)


def _changes(*rows):
    return pd.DataFrame([(pd.Timestamp(d), s, a, "") for d, s, a in rows], columns=membership.CHANGE_COLUMNS)


NO_CHANGES = _changes()


def _known(*rows):
    return pd.DataFrame([(s, pd.Timestamp(d), c, "") for s, d, c in rows], columns=quality.KNOWN_COLUMNS)


class Source:
    """A stand-in for Yahoo. Gives its answers in turn, then repeats the last one, and notes what it was asked."""

    def __init__(self, *answers):
        self.answers = [a if isinstance(a, tuple) else (a, NO_ACTIONS) for a in answers]
        self.asked, self.end = [], None

    def __call__(self, symbols, start, end):
        self.asked.append(list(symbols))
        self.end = end
        return self.answers[min(len(self.asked), len(self.answers)) - 1]


def _member_csv(names, left=()):
    return ("ticker,company,start_date,end_date\n" + "".join(f"{n},Some Co,2010-01-01,\n" for n in names)
            + "".join(f"{n},Some Co,2010-01-01,2026-10-01\n" for n in left))


def _run(tmp_path, source, members=("A",), stamp="20261221T183000", now=EVENING, left=(), **kw):
    """One download into tmp_path, without the repo's own lists unless the test brings some."""
    store = SnapshotStore(tmp_path / "data")
    kw = {"fetch_membership": lambda: _member_csv(members, left), "changes": NO_CHANGES, "known_closes": _known(),
          "renames": pd.DataFrame(columns=renames.COLUMNS), **kw}
    out = update.update(store, load_declarations(), stamp, tmp_path / "results", fetch_prices=source, now=now, **kw)
    return store, out


def _report(tmp_path):
    return json.loads((tmp_path / "results" / "data" / "quality.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1. New York time

def test_half_a_day_never_enters_a_snapshot(tmp_path):
    """The morning job downloads at 10:00 to make up for a missed evening, when today has only just begun."""
    days = DAYS.append(pd.DatetimeIndex(["2026-12-22"]))
    today = [("2026-12-22", "A", "split", 2.0), ("2026-12-22", "SPY", "dividend", 1.9)]
    source = Source((_bars(["SPY", "SPMO"], days), _actions(*today)), (_bars(["A"], days), _actions(*today)))
    store, out = _run(tmp_path, source, now=pd.Timestamp("2026-12-22 10:00", tz="America/New_York"))
    assert source.asked[1:] == [["A"]]
    assert store.read_latest("bars").groupby("symbol")["date"].max().eq("2026-12-21").to_dict() == {
        "A": True, "SPMO": True, "SPY": True}
    assert store.read_latest("calendar")["session"].max() == out.last_date == pd.Timestamp("2026-12-21")
    assert len(store.read_latest("actions")) == 2  # today's split and dividend are known already, and kept


def test_the_day_counts_from_half_past_four(tmp_path):
    for i, (clock, last) in enumerate([("16:29", "2026-12-18"), ("16:30", "2026-12-21")]):
        now = pd.Timestamp(f"2026-12-21 {clock}", tz="America/New_York")
        store, _ = _run(tmp_path, Source(_bars(["A", "SPY", "SPMO"])), stamp=f"20261221T00000{i}", now=now)
        assert store.read_latest("bars")["date"].max() == pd.Timestamp(last)


def test_the_download_ends_after_new_yorks_day_not_the_computers(tmp_path):
    source = Source(_bars(["A", "SPY", "SPMO"]))
    store, _ = _run(tmp_path, source, now=pd.Timestamp("2026-12-22 04:30", tz="UTC"))  # 23:30 on the 21st in New York
    assert source.end == pd.Timestamp("2026-12-22")
    assert store.read_latest("bars")["date"].max() == pd.Timestamp("2026-12-21")


# ---------------------------------------------------------------- 2. asking again

def test_a_group_that_came_back_empty_is_asked_for_again(tmp_path):
    members = [f"M{i:03d}" for i in range(60)]
    everything = _bars([*members, "SPY", "SPMO"])
    lost = members[10:55]
    source = Source(everything[~everything["symbol"].isin(lost)], everything)
    store, _ = _run(tmp_path, source, members)
    assert [len(names) for names in source.asked[1:]] == [20, 20, 5] and sum(source.asked[1:], []) == lost
    bars = store.read_latest("bars")
    assert set(bars["symbol"]) == {*members, "SPY", "SPMO"} and not bars.duplicated(["date", "symbol"]).any()


def test_a_second_answer_replaces_the_first_but_only_for_what_was_asked(tmp_path):
    first = pd.concat([_bars(["A", "SPY", "SPMO"]), _bars(["B"], DAYS[:-1])], ignore_index=True)  # B stops a day early
    source = Source((first, _actions(("2026-12-15", "A", "dividend", 0.1), ("2026-12-15", "B", "dividend", 0.1))),
                    (_bars(["A", "B", "SPY", "SPMO"], close=20.0),
                     _actions(("2026-12-16", "A", "dividend", 0.2), ("2026-12-16", "B", "dividend", 0.2))))
    store, _ = _run(tmp_path, source, ["A", "B"])
    assert source.asked[1:] == [["B"]]
    bars, actions = store.read_latest("bars"), store.read_latest("actions")
    assert bars.loc[bars["symbol"] == "A", "close"].tolist() == [10.0] * 6
    assert bars.loc[bars["symbol"] == "B", "close"].tolist() == [20.0] * 6
    assert actions.set_index("symbol")["value"].to_dict() == {"A": 0.1, "B": 0.2} and len(actions) == 2


def test_after_two_more_rounds_it_keeps_what_there_was(tmp_path):
    first = pd.concat([_bars(["A", "SPY", "SPMO"]), _bars(["HELD"], DAYS[:-1])], ignore_index=True)
    source = Source(first, first.iloc[0:0])
    store, _ = _run(tmp_path, source, keep=["HELD"])
    assert source.asked[1:] == [["HELD"], ["HELD"]]
    assert (store.read_latest("bars")["symbol"] == "HELD").sum() == 5


def test_it_asks_again_for_what_matters_under_the_name_that_has_the_prices(tmp_path):
    """Members of that day, what the account wants or owns, and the benchmarks; not companies that left long ago."""
    renamed = pd.DataFrame([("OLD", "NEW", "Old Co became New Co")], columns=renames.COLUMNS)
    source = Source(_bars(["A", "SPY"]))
    _run(tmp_path, source, ["A", "OLD"], left=["GONE"], keep=["HELD"], renames=renamed)
    assert "GONE" in source.asked[0]
    assert source.asked[1:] == [["HELD", "NEW", "SPMO"]] * 2


# ---------------------------------------------------------------- 3. is it complete?

MANY = [f"M{i:03d}" for i in range(100)]


def _market(names, short=()):
    """Everyone has prices up to the newest day, except `short`: theirs stop a day earlier."""
    bars = _bars([*names, "SPY", "SPMO"])
    return bars[~(bars["symbol"].isin(short) & (bars["date"] == DAYS[-1]))]


def test_a_download_with_too_many_gaps_is_not_saved(tmp_path):
    store, good = _run(tmp_path, Source(_market(MANY, MANY[:2])), MANY, stamp="20261221T183000")
    assert good.saved and _report(tmp_path)["saved"] is True  # 98 of 100
    assert not good.quality_ok  # any other error, here a list of 100 members, is only reported
    store, bad = _run(tmp_path, Source(_market(MANY, MANY[:3])), MANY, stamp="20261221T190000")
    assert not bad.saved and not bad.quality_ok
    assert {t: store.stamps(t) for t in TABLES} == {t: ["20261221T183000"] for t in TABLES}
    report = _report(tmp_path)
    assert report["saved"] is False and report["ok"] is False and report["errors"] == bad.errors
    assert len(bad.errors) == 1 and "97 of 100" in bad.errors[0] and "M000, M001, M002" in bad.errors[0]
    text = (tmp_path / "results" / "data" / "quality.md").read_text(encoding="utf-8")
    assert bad.errors[0] in text and "not saved" in text


def test_a_small_group_that_vanished_since_the_last_download_is_noticed(tmp_path):
    """The last group of 100 holds a handful of names, too few to show in the share of members with prices."""
    names = [f"M{i:03d}" for i in range(400)]
    _run(tmp_path, Source(_market(names)), names, stamp="1")
    _, out = _run(tmp_path, Source(_market(names, names[-3:])), names, stamp="2")
    assert out.saved  # three can be takeovers
    _, out = _run(tmp_path, Source(_market(names, names[-7:])), names, stamp="3")
    assert not out.saved and len(out.errors) == 1
    assert "M393, M394, M395, M396" in out.errors[0] and "M397" not in out.errors[0]  # M397 had none before either


MONTHS = pd.bdate_range("2026-09-01", "2026-12-21")
FIVE = ["M1", "M2", "M3", "M4", "M5"]


def _tonight(tmp_path, *answers, before=MONTHS[:-1]):
    """An evening after a complete one: what tonight's answers led to."""
    _run(tmp_path, Source(_bars([*FIVE, "SPY", "SPMO"], before)), FIVE, stamp="20261218T183000")
    source = Source(*answers)
    return source, *_run(tmp_path, source, FIVE)


def _without_history(symbols, keep=1):
    whole = _bars([*FIVE, "SPY", "SPMO"], MONTHS)
    return whole[~whole["symbol"].isin(symbols) | whole["date"].isin(MONTHS[-keep:])]


def test_a_stock_that_lost_its_history_is_asked_for_again(tmp_path):
    source, store, out = _tonight(tmp_path, _without_history(["M2"]), _bars([*FIVE, "SPY", "SPMO"], MONTHS))
    assert source.asked[1:] == [["M2"]] and out.saved
    assert (store.read_latest("bars")["symbol"] == "M2").sum() == len(MONTHS)


@pytest.mark.parametrize("keep", [1, 40])
def test_a_download_that_lost_the_history_of_many_stocks_is_not_saved(tmp_path, keep):
    """Every stock has a price tonight, so nothing seems to be missing. But none could be ranked any more, and the
    plan would sell whatever it holds."""
    _, store, out = _tonight(tmp_path, _without_history(FIVE[:4], keep))
    assert not out.saved and store.read_latest("bars")["date"].max() == MONTHS[-2]
    assert out.errors == ["4 index members came back without days that the last download had: M1, M2, M3, M4"]


def test_lost_and_vanished_stocks_count_together(tmp_path):
    answer = _without_history(FIVE[:2])
    answer = answer[~answer["symbol"].isin(FIVE[2:4])]
    _, _, out = _tonight(tmp_path, answer)
    assert not out.saved and [e.split(":")[1] for e in out.errors[-2:]] == [" M3, M4", " M1, M2"]


def test_a_few_stocks_may_lose_their_history(tmp_path):
    """Yahoo keeps only the last day of a company that is taken over."""
    _, store, out = _tonight(tmp_path, _without_history(FIVE[:3]))
    assert out.saved and store.read_latest("bars")["date"].max() == MONTHS[-1]


def test_a_few_days_may_be_missing_from_a_stock_but_none_from_the_market(tmp_path):
    whole = _bars([*FIVE, "SPY", "SPMO"], MONTHS)
    some = whole["date"].isin(MONTHS[5:10])
    source, _, out = _tonight(tmp_path / "a", whole[~(whole["symbol"].isin(FIVE) & some)])
    assert out.saved and len(source.asked) == 1
    source, _, out = _tonight(tmp_path / "b", whole[~((whole["symbol"] == "SPY") & (whole["date"] == MONTHS[5]))])
    assert source.asked[1:] == [["SPY"], ["SPY"]]
    assert not out.saved and out.errors == ["the market series SPY came back without days that the last download had"]


def test_a_long_list_of_names_is_cut(tmp_path):
    _, out = _run(tmp_path, Source(_market(MANY, MANY[:40])), MANY)
    assert "M013, M014 and 25 more" in out.errors[0] and "M015" not in out.errors[0]


def test_without_the_market_series_nothing_is_saved(tmp_path):
    whole = _market(["A"])
    for stamp, bars in (("1", _market(["A"], ["SPY"])), ("2", whole[whole["symbol"] != "SPY"])):
        store, out = _run(tmp_path, Source(bars), stamp=stamp)
        assert not out.saved and out.errors == ["the market series SPY has no price on 2026-12-21"]
        assert store.stamps("bars") == []


def test_an_empty_download_is_not_saved(tmp_path):
    store, out = _run(tmp_path, Source(_bars([])))
    assert not out.saved and out.errors == ["the download is empty"] and store.stamps("bars") == []
    assert _report(tmp_path)["errors"] == out.errors


def test_the_command_says_what_is_wrong_and_fails(tmp_path, monkeypatch, capsys):
    """Exit code 1: the job tries again, and its log says why."""
    for name in ("DATA", "RESULTS", "STATE"):
        monkeypatch.setenv(f"AUTOTRADER_{name}", str(tmp_path / name))
    real = update.update
    for bars, said in ((_market(MANY, MANY[:3]), "only 97 of 100 index members"), (_bars([]), "the download is empty")):
        fakes = dict(fetch_membership=lambda: _member_csv(MANY), fetch_prices=Source(bars), now=EVENING,
                     changes=NO_CHANGES)
        monkeypatch.setattr(update, "update", lambda *a, **kw: real(*a, **kw, **fakes))
        assert cli.main(["data", "update"]) == 1
        printed = capsys.readouterr().out
        assert said in printed and "nothing was saved" in printed and "NaT" not in printed
    assert cli.store().stamps("bars") == []


# ---------------------------------------------------------------- 4. corrections to the member list

LEAVES = _changes(("2026-12-21", "LEAVES", "remove"))
SWAP = _changes(("2026-12-21", "LEAVES", "remove"), ("2026-12-21", "JOINS", "add"))


def _list(**days):
    """STAYS and LEAVES are members since 2010. days: when the source says that JOINS joined and LEAVES left."""
    joined = f"JOINS,,{days['joined']},\n" if "joined" in days else ""
    return membership.parse_intervals("ticker,company,start_date,end_date\nSTAYS,,2010-01-01,\n"
                                      f"LEAVES,,2010-01-01,{days.get('left', '')}\n{joined}")


def test_a_correction_fills_in_what_the_source_does_not_have_yet():
    before = _list()
    after = membership.apply_changes(before, SWAP)
    assert membership.members_on(after, "2026-12-18") == {"STAYS", "LEAVES"}
    assert membership.members_on(after, "2026-12-22") == {"STAYS", "JOINS"}
    assert before.equals(_list())  # the list handed in is left as it was
    assert membership.apply_changes(after, SWAP).equals(after)  # a saved list that already holds the correction


@pytest.mark.parametrize("day", ["2026-12-07", "2026-12-18", "2026-12-21", "2026-12-22", "2027-01-04"])
def test_a_correction_does_nothing_once_the_source_has_the_change(day):
    caught_up = _list(joined=day, left=day)
    assert membership.apply_changes(caught_up, SWAP).equals(caught_up)


def test_a_change_far_from_the_date_is_another_change():
    far = membership.apply_changes(_list(joined="2027-01-05", left="2027-01-05"), SWAP)
    assert membership.members_on(far, "2026-12-22") == {"STAYS", "JOINS"}
    rejoins = membership.apply_changes(_list(left="2020-06-22"), _changes(("2026-12-21", "LEAVES", "add")))
    assert membership.members_on(rejoins, "2026-12-22") == {"STAYS", "LEAVES"}
    assert "LEAVES" not in membership.members_on(rejoins, "2025-01-02")
    gone = _list(left="2020-06-22")
    assert membership.apply_changes(gone, LEAVES).equals(gone)
    came_back = membership.parse_intervals("ticker,start_date,end_date\nLEAVES,2010-01-01,2026-12-21\n"
                                           "LEAVES,2028-06-19,\n")
    assert membership.apply_changes(came_back, LEAVES).equals(came_back)


def test_load_changes_reads_the_file_with_comments(tmp_path):
    p = tmp_path / "membership_changes.csv"
    p.write_text("# why this file exists\ndate,symbol,action,note\n2026-12-21, LNG ,add,Cheniere\n", encoding="utf-8")
    assert membership.load_changes(p).to_dict("records") == [
        {"date": pd.Timestamp("2026-12-21"), "symbol": "LNG", "action": "add", "note": "Cheniere"}]
    assert membership.load_changes(tmp_path / "missing.csv").empty


def test_the_repos_list_of_changes_is_usable():
    m = membership.load_changes()
    assert set(m["action"]) <= {"add", "remove"} and (m["note"].str.len() > 0).all() and m["date"].notna().all()
    december = m[m["date"] == "2026-12-21"]
    assert dict(zip(december["symbol"], december["action"])) == {"LNG": "add", "ROIV": "add",
                                                                 "ARE": "remove", "MOS": "remove"}


def test_corrections_reach_a_fresh_list_and_a_reused_one(tmp_path):
    source = Source(_bars(["STAYS", "LEAVES", "JOINS", "SPY", "SPMO"]))
    _run(tmp_path, source, ["STAYS", "LEAVES"], stamp="20261218T183000")
    assert "JOINS" not in source.asked[-1]

    def gone():
        raise OSError("404 Not Found")

    _run(tmp_path, source, stamp="20261221T183000", fetch_membership=gone, changes=SWAP)
    assert "JOINS" in source.asked[-1]
    store, _ = _run(tmp_path, source, ["STAYS", "LEAVES"], stamp="20261222T183000", changes=SWAP)
    assert "JOINS" in source.asked[-1]
    assert membership.members_on(store.read_latest("membership"), "2026-12-22") == {"STAYS", "JOINS"}


# ---------------------------------------------------------------- 5. a list that stopped being updated

def _changed(day, column="start"):
    """A list whose newest change was on this day."""
    return pd.DataFrame({"symbol": ["A"], "start": [pd.Timestamp("2010-01-01")], "end": [pd.NaT]}).assign(
        **{column: pd.Timestamp(day)})


@pytest.mark.parametrize("monday", ["2026-03-23", "2026-06-22", "2026-09-21", "2026-12-21", "2027-03-22"])
def test_the_index_changes_on_the_monday_after_the_third_friday(monday):
    monday = pd.Timestamp(monday)
    assert membership.overdue_rebalance(_changed("2025-12-22"), monday + pd.Timedelta(days=30)) == monday


@pytest.mark.parametrize("today, overdue", [("2027-04-04", False), ("2027-04-05", True), ("2027-05-06", True),
                                            ("2027-05-07", False)])
def test_a_missing_index_change_is_overdue_from_two_weeks_on(today, overdue):
    """The source can date a change that far from the Monday, so before that nothing is certain. After 45 days it is
    old news."""
    found = membership.overdue_rebalance(_changed("2026-12-21"), today)
    assert found == (pd.Timestamp("2027-03-22") if overdue else None)


@pytest.mark.parametrize("day, overdue", [("2027-03-07", True), ("2027-03-08", False), ("2027-03-22", False),
                                          ("2027-04-05", False), ("2027-04-06", True)])
@pytest.mark.parametrize("column", ["start", "end"])
def test_any_change_within_two_weeks_shows_the_list_is_alive(day, column, overdue):
    assert (membership.overdue_rebalance(_changed(day, column), "2027-04-20") is not None) == overdue


# ---------------------------------------------------------------- 6. what a person should hear about

def test_a_reused_member_list_is_worth_an_alarm_only_after_three_days(tmp_path):
    """The index changes a few names a month, so a list from this morning or from Friday is as good as new. After
    that the evening job raises an alarm for a sentence it has not said before, so nothing in it may change."""
    source = Source(_bars(["A", "SPY", "SPMO"]))
    _run(tmp_path, source, stamp="20261218T183000")
    assert _report(tmp_path)["notices"] == []
    said = "the S&P 500 member list could not be used; using the member list saved on 2026-12-18"
    for day, why, notices in (("20261221", "no answer from <Connection at 0x10f>", []),
                              ("20261222", "62 names differ", [said]), ("20261223", "404 Not Found", [said])):
        def gone():
            raise OSError(why)

        _run(tmp_path, source, stamp=f"{day}T183000", fetch_membership=gone)
        report = _report(tmp_path)
        assert report["notices"] == notices
        assert report["warnings"].count(said) == 1  # the quality report says it from the first day
        assert any(why in w for w in report["warnings"])  # the reason is there for whoever looks into it


class Website:
    """Stands in for requests.get: each call gives the next answer, an exception or a status code."""

    def __init__(self, monkeypatch, *answers):
        self.answers, self.calls, self.waits = list(answers), 0, []
        monkeypatch.setattr("requests.get", self.get)
        monkeypatch.setattr("time.sleep", self.waits.append)

    def get(self, url, timeout):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        r = requests.Response()
        r.status_code, r._content, r.url = answer, b"the list", url
        return r


def test_the_member_list_is_asked_for_again_when_the_website_is_busy(monkeypatch):
    site = Website(monkeypatch, 503, requests.ConnectionError("reset"), 200)
    assert membership.download() == "the list"
    assert site.calls == 3 and site.waits == [10, 60]


def test_a_member_list_that_arrives_at_once_costs_no_waiting(monkeypatch):
    site = Website(monkeypatch, 200)
    assert membership.download() == "the list" and site.calls == 1 and site.waits == []


def test_after_three_tries_the_member_list_counts_as_gone(monkeypatch):
    site = Website(monkeypatch, 503, 503, 503)
    with pytest.raises(requests.HTTPError, match="503"):
        membership.download()
    assert site.calls == 3 and site.waits == [10, 60]


def test_an_overdue_index_change_gives_the_same_sentence_every_evening(tmp_path):
    overdue = ["the S&P 500 member list shows no change around the index change of 2027-03-22, "
               "so it may be out of date"]
    for day, notices in (("2027-04-02", []), ("2027-04-05", overdue), ("2027-04-06", overdue)):
        now = pd.Timestamp(f"{day} 18:30", tz="America/New_York")
        _run(tmp_path, Source(_bars(["A", "SPY", "SPMO"], pd.bdate_range("2027-03-30", day))), now=now,
             stamp=now.strftime("%Y%m%dT%H%M%S"), changes=SWAP)
        assert _report(tmp_path)["notices"] == notices
    assert overdue[0] in (tmp_path / "results" / "data" / "quality.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- 7. old prices on another scale

AUTUMN = pd.bdate_range("2026-11-02", "2026-12-21")  # 36 days
SPLIT_DAY = "2026-12-17"                             # 33 days before it


def _xyz(days=AUTUMN, before=SPLIT_DAY, old=1.0, new=1.0):
    """XYZ and the market. XYZ's true prices, times `old` before the split day and times `new` from then on."""
    xyz = _bars(["XYZ"], days)
    scale = pd.Series(new, index=xyz.index).mask(xyz["date"] < before, old)
    for column in ("open", "high", "low", "close"):
        xyz[column] = (30 + xyz["date"].dt.day / 10) * scale
    xyz["volume"] = xyz["volume"] / scale
    return pd.concat([_bars(["SPMO", "SPY"], days), xyz])  # with repeated row labels, as frames put together have


def _until(day, bars):
    return bars[bars["date"] <= day]


def _after(tmp_path, before, now, actions=NO_ACTIONS, **kw):
    """The snapshot saved from the download `now` when the one before it was `before` (None: it is the first)."""
    if before is not None:
        _run(tmp_path, Source(before), ["XYZ"], stamp="20261220T183000")
    store, _ = _run(tmp_path, Source((now, actions)), ["XYZ"], stamp="20261221T183000", **kw)
    return store.read_latest("bars"), store.read_latest("actions"), _report(tmp_path)


def _same(bars, expected, **kw):
    pd.testing.assert_frame_equal(bars, expected.sort_values(["symbol", "date"], ignore_index=True), **kw)
    return True


def _moves(bars, actions):
    """XYZ's daily returns the way the strategy sees them, with the splits."""
    p = update.build_panel(bars, actions, sorted(bars["date"].unique()))
    return (p.close["XYZ"] * p.split["XYZ"] / p.close["XYZ"].shift(1) - 1).dropna()


def test_a_past_on_another_scale_is_put_back(tmp_path):
    """Yahoo listed a spin-off as a 1.118-for-1 split and left the older prices as they were, so that undoing the
    split made ours 11.8% too high. A raw price never changes afterwards, so the last snapshot shows it."""
    spin_off = _actions((SPLIT_DAY, "XYZ", "split", 1.118), ("2026-11-10", "XYZ", "dividend", 0.46))
    bars, actions, report = _after(tmp_path, _until("2026-12-16", _xyz()), _xyz(old=1.118), spin_off)
    assert _same(bars, _xyz())
    pd.testing.assert_frame_equal(actions, spin_off)  # the split makes the return over that day right
    assert [w for w in report["warnings"] if "XYZ (up to 2026-12-16, divided by 1.118)" in w]
    assert report["notices"] == []  # nobody has to do anything


def test_one_close_checked_by_hand_is_enough_on_a_first_download(tmp_path):
    bars, _, _ = _after(tmp_path, None, _xyz(old=1.118), known_closes=_known(("XYZ", "2026-12-16", 31.6)))
    assert _same(bars, _xyz())


def test_a_close_checked_by_hand_has_the_last_word(tmp_path):
    """The last snapshot can be the wrong one: the source may correct itself, or have been wrong from the start."""
    by_hand = _known(("XYZ", "2026-12-16", 31.6))
    for i, now in enumerate((_xyz(), _xyz(old=1.118))):
        bars, actions, _ = _after(tmp_path / str(i), _xyz(old=1.118), now, known_closes=by_hand)
        assert _same(bars, _xyz())
        assert actions.empty  # and no split was made up on the way


def _day_times(bars, day, factor):
    """The same bars, with XYZ's prices of one day times this."""
    hit = (bars["symbol"] == "XYZ") & (bars["date"] == day)
    return bars.assign(**{c: bars[c].where(~hit, bars[c] * factor) for c in ("open", "high", "low", "close")})


@pytest.mark.parametrize("now, outcome", [
    (_xyz(old=1.118), "put back"),
    (_xyz(old=1.006), "put back"),
    (_xyz(old=1 / 1.006), "put back"),
    (_xyz(old=1.004), "nothing"),                                       # rounding and late corrections
    (_xyz(old=1.118, before=AUTUMN[20]), "put back"),                   # 20 days
    (_xyz(old=1.118, before=AUTUMN[19]), "left"),
    (_xyz(new=1.118, before=AUTUMN[12]), "left"),                       # the newest days instead of the oldest
    (_day_times(_xyz(old=1.118), AUTUMN[5], 1.0015), "put back"),       # nearly one number for all days
    (_day_times(_xyz(old=1.118), AUTUMN[5], 1.0025), "left"),
    (_day_times(_xyz(), AUTUMN[5], 1.2), "left"),
])
def test_only_a_past_that_is_off_by_one_number_is_put_back(tmp_path, now, outcome):
    """Any other difference is left alone and only listed."""
    bars, _, report = _after(tmp_path, _xyz(), now)
    said = [w for w in report["warnings"] if "XYZ" in w]
    if outcome == "put back":
        assert _same(bars, _xyz(), rtol=0.002)
        assert len(said) == 1 and "were put back: XYZ" in said[0]
    else:
        assert _same(bars, now)
        assert said == [] if outcome == "nothing" else len(said) == 1 and "left as downloaded: XYZ" in said[0]
    assert report["notices"] == []


def test_only_the_last_300_sessions_are_compared(tmp_path):
    days = pd.bdate_range(end="2026-12-21", periods=301)
    for i, listed in enumerate((False, True)):
        _, _, report = _after(tmp_path / str(i), _xyz(days), _day_times(_xyz(days), days[i], 1.2))
        assert any("XYZ" in w for w in report["warnings"]) == listed


def test_the_repair_stops_where_the_prices_agree_again(tmp_path):
    split = _actions((SPLIT_DAY, "XYZ", "split", 4.0))  # a real one, which the prices show as they should
    true = _xyz(new=0.25)
    now = pd.concat([_xyz(old=4.0).query("date < '2026-12-07'"), true.query("date >= '2026-12-07'")])
    bars, actions, _ = _after(tmp_path, _until("2026-12-16", true), now, split)
    assert _same(bars, true) and len(actions) == 1


def test_days_nobody_saw_before_the_split_are_put_back_too(tmp_path):
    """After missed evenings the last snapshot ends days before the split. Stopping there would leave a false jump."""
    split = _actions((SPLIT_DAY, "XYZ", "split", 4.0))
    bars, _, _ = _after(tmp_path, _until("2026-12-11", _xyz(new=0.25)), _xyz(old=4.0, new=0.25), split)
    assert _same(bars, _xyz(new=0.25))


@pytest.mark.parametrize("listed", [NO_ACTIONS, _actions((SPLIT_DAY, "XYZ", "split", 4.0))])
def test_putting_prices_back_never_makes_a_false_crash(tmp_path, listed):
    """The source has divided the older prices by 4. If it does not list the split, the split is added."""
    true = _xyz(new=0.25)
    bars, actions, report = _after(tmp_path, _until("2026-12-16", true), _xyz(old=0.25, new=0.25), listed)
    assert _same(bars, true)
    assert actions.to_dict("records") == [
        {"date": pd.Timestamp(SPLIT_DAY), "symbol": "XYZ", "kind": "split", "value": pytest.approx(4.0)}]
    assert _moves(bars, actions).abs().max() < 0.1
    assert any("split" in w and "added" in w for w in report["warnings"]) == listed.empty


def test_the_known_closes_follow_the_source_symbols_not_the_renamed_ones(tmp_path):
    """OLD became XYZ, and today OLD is another company. Its prices are no error, and never enter a snapshot."""
    renamed = pd.DataFrame([("OLD", "XYZ", "Old Co renamed itself")], columns=renames.COLUMNS)
    other = _bars(["OLD"], AUTUMN, close=99.0)
    source = Source(_until("2026-12-16", pd.concat([_xyz(), other], ignore_index=True)),
                    (pd.concat([_xyz(old=1.118), other], ignore_index=True),
                     _actions((SPLIT_DAY, "XYZ", "split", 1.118))))
    for stamp in ("20261216T183000", "20261221T183000"):
        store, _ = _run(tmp_path, source, ["XYZ"], stamp=stamp, renames=renamed)
    bars = store.read_latest("bars")
    for symbol in ("OLD", "XYZ"):
        assert bars.loc[bars["symbol"] == symbol, "close"].tolist() == pytest.approx(
            _xyz().loc[lambda d: d["symbol"] == "XYZ", "close"].tolist())
    assert not [w for w in _report(tmp_path)["warnings"] if "left as downloaded" in w]


def test_load_known_closes_reads_the_file_with_comments(tmp_path):
    p = tmp_path / "known_closes.csv"
    p.write_text("# why this file exists\nsymbol,date,close,note\n IP ,2026-12-04,32.73,spin-off\n", encoding="utf-8")
    assert quality.load_known_closes(p).to_dict("records") == [
        {"symbol": "IP", "date": pd.Timestamp("2026-12-04"), "close": 32.73, "note": "spin-off"}]
    assert quality.load_known_closes(tmp_path / "missing.csv").empty


def test_the_repos_known_closes_are_usable():
    k = quality.load_known_closes()
    assert k["date"].notna().all() and (k["close"] > 0).all() and (k["note"].str.len() > 0).all()
    assert k.loc[(k["symbol"] == "IP") & (k["date"] == "2026-12-04"), "close"].tolist() == [32.73]
