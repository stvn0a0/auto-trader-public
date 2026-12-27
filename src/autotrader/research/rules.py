"""The rule sheet. Its thresholds are in declarations.toml.

Three verdicts: pass, fail, cannot tell yet. Rule 1 has three outcomes; rules 2 to 5 are met,
not met, or not run. `combine` maps them to the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from autotrader.bench import metrics
from autotrader.declarations import RulesDecl


@dataclass
class RuleResult:
    rule: str
    outcome: str
    numbers: dict
    text: str


@dataclass
class Verdict:
    outcome: str          # pass | fail | cannot_tell
    provisional: bool
    reasons: list[str] = field(default_factory=list)


def ic_stats(ic: pd.Series, power_z: float = 2.80) -> dict:
    x = ic.dropna()
    n = len(x)
    mean = float(x.mean()) if n else float("nan")
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "se": se,
            "t": mean / se if se and se > 0 else float("nan"),
            "ci_lo": mean - 1.96 * se, "ci_hi": mean + 1.96 * se,
            "smallest_detectable": power_z * sd / np.sqrt(n) if n > 1 else float("nan")}


def rule1(ic: pd.Series, r: RulesDecl) -> RuleResult:
    s = ic_stats(ic, r.power_z)
    if s["n"] > 1 and s["mean"] > 0 and s["t"] >= r.pass_t:
        outcome = "pass"
    elif s["n"] > 1 and s["ci_hi"] < r.fail_ci_hi:
        outcome = "fail"
    else:
        outcome = "cannot_tell"
    text = (f"Average ranking score {s['mean']:+.4f} over {s['n']} non-overlapping periods, "
            f"t = {s['t']:.2f} (pass needs {r.pass_t}); 95% range {s['ci_lo']:+.4f} to {s['ci_hi']:+.4f} "
            f"(fail if the top is below {r.fail_ci_hi}); the smallest average this much data could detect is "
            f"{s['smallest_detectable']:.4f}.")
    return RuleResult("1", outcome, s, text)


def _thirds(index: pd.DatetimeIndex, k: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    edges = pd.date_range(index[0], index[-1], periods=k + 1)
    return [(edges[i], edges[i + 1]) for i in range(k)]


def rule2(sim: pd.Series, eq: pd.Series, random_returns: pd.Series | None, r: RulesDecl) -> RuleResult:
    overall = metrics.cagr(sim) - metrics.cagr(eq.reindex(sim.index).ffill())
    parts = []
    for a, b in _thirds(sim.index, r.subperiods):
        s, e = sim.loc[a:b], eq.reindex(sim.index).ffill().loc[a:b]
        parts.append(metrics.cagr(s) - metrics.cagr(e))
    wins = int(sum(p > 0 for p in parts))
    numbers = {"excess_vs_equal_holding": overall, "subperiod_excess": parts, "subperiods_won": wins}
    if random_returns is None or len(random_returns) == 0:
        return RuleResult("2", "not_run", numbers, "Random portfolios were not run.")
    pct = float((random_returns < metrics.cagr(sim)).mean())
    numbers["random_percentile"] = pct
    met = overall > 0 and wins >= 2 and pct >= 1 - r.random_top_fraction
    text = (f"{overall:+.2%} a year against holding every eligible stock equally; ahead in {wins} of "
            f"{r.subperiods} equal sub-periods; beats {pct:.0%} of random 25-stock portfolios "
            f"(needs ahead overall, in 2 of 3 sub-periods, and in the top {r.random_top_fraction:.0%}).")
    return RuleResult("2", "met" if met else "not_met", numbers, text)


def rule3(sim_2x: pd.Series, eq_2x: pd.Series) -> RuleResult:
    gap = metrics.cagr(sim_2x) - metrics.cagr(eq_2x.reindex(sim_2x.index).ffill())
    return RuleResult("3", "met" if gap > 0 else "not_met", {"excess_at_double_cost": gap},
                      f"At double costs: {gap:+.2%} a year against equal-holding (needs above zero).")


def rule4(monthly_turnover: pd.Series, r: RulesDecl) -> RuleResult:
    mean = float(monthly_turnover.mean())
    return RuleResult("4", "met" if mean <= r.max_monthly_turnover else "not_met", {"mean_monthly_turnover": mean},
                      f"Replaces {mean:.0%} of the portfolio a month on average (limit {r.max_monthly_turnover:.0%}).")


def rule5_error_rates(n: int, sd_ic: float, years: float, r: RulesDecl, good_ic: float = 0.03,
                      tracking_error: float = 0.06) -> tuple[float, float]:
    """Approximate chance that a check this short passes a useless strategy (true IC 0, no excess return)
    and fails a good one (true IC `good_ic`, no excess return), assuming normal errors and a 25-stock
    portfolio's typical 6% a year tracking error against equal-holding."""
    from scipy.stats import norm

    if n < 2 or not sd_ic or years <= 0:
        return float("nan"), float("nan")
    se_ic = sd_ic / np.sqrt(n)
    p_return_ok = norm.cdf((r.lock_max_shortfall_pp / 100) / (tracking_error / np.sqrt(years)))
    false_pass = 0.5 * p_return_ok
    false_fail = 1 - norm.cdf(good_ic / se_ic) * p_return_ok
    return float(false_pass), float(false_fail)


def rule5(locked_ic: pd.Series | None, locked_sim: pd.Series | None, locked_eq: pd.Series | None,
          lock_open: bool, r: RulesDecl) -> RuleResult:
    if not lock_open or locked_ic is None or locked_sim is None or locked_eq is None:
        return RuleResult("5", "not_run", {}, "The locked years (2025 and 2026) have not been opened.")
    x = locked_ic.dropna()
    mean_ic = float(x.mean())
    shortfall = (metrics.cagr(locked_sim) - metrics.cagr(locked_eq.reindex(locked_sim.index).ffill())) * 100
    met = mean_ic > 0 and shortfall >= -r.lock_max_shortfall_pp
    fp, ff = rule5_error_rates(len(x), float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
                               metrics.years(locked_sim), r)
    return RuleResult("5", "met" if met else "not_met",
                      {"locked_mean_ic": mean_ic, "excess_pp": shortfall, "periods": len(x),
                       "false_pass_rate": fp, "false_fail_rate": ff},
                      f"Locked years: average ranking score {mean_ic:+.4f} over {len(x)} periods, {shortfall:+.1f} "
                      f"points a year against equal-holding (needs above zero and no worse than "
                      f"-{r.lock_max_shortfall_pp:.0f}). A check this short would pass a useless strategy about "
                      f"{fp:.0%} of the time and fail a good one (true score 0.03) about {ff:.0%} of the time: "
                      f"a sanity check, not proof.")


def ladder(ic_new: pd.Series, ic_old: pd.Series, sim_new: pd.Series, sim_old: pd.Series, r: RulesDecl) -> RuleResult:
    both = pd.concat([ic_new, ic_old], axis=1, keys=["new", "old"]).dropna()
    s = ic_stats(both["new"] - both["old"])
    ret_gap = metrics.cagr(sim_new) - metrics.cagr(sim_old.reindex(sim_new.index).ffill())
    better = s["n"] > 1 and s["mean"] > 0 and s["t"] >= r.ladder_t and ret_gap >= 0
    text = (f"Ranking score difference {s['mean']:+.4f} per period, t = {s['t']:.2f} (needs {r.ladder_t}); "
            f"return after costs {ret_gap:+.2%} a year (needs not lower).")
    return RuleResult("ladder", "replaces" if better else "no_detectable_improvement",
                      {**s, "return_gap": ret_gap}, text)


def combine(results: dict[str, RuleResult], lock_open: bool) -> Verdict:
    o = {k: v.outcome for k, v in results.items()}
    reasons = []
    if o["1"] == "fail":
        reasons.append("rule 1: the data rules out a useful signal")
    if o["3"] == "not_met":
        reasons.append("rule 3: it does not beat equal-holding at double costs")
    if o["4"] == "not_met":
        reasons.append("rule 4: it trades too often")
    if lock_open and o.get("5") == "not_met":
        reasons.append("rule 5: the locked years disagree")
    if reasons:
        return Verdict("fail", not lock_open, reasons)
    needed = ["1", "2", "3", "4"] + (["5"] if lock_open else [])
    if o["1"] == "pass" and all(o[k] == "met" for k in needed[1:]):
        return Verdict("pass", not lock_open, ["all rules met"])
    missing = [k for k in needed if o[k] not in ("pass", "met")]
    return Verdict("cannot_tell", not lock_open, [f"rule {k}: {o[k].replace('_', ' ')}" for k in missing])
