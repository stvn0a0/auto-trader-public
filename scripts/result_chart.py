"""Draw the README's chart: $5,000 in the 25-stock strategy and in SPY, January 2017 to December 2024.

    python scripts/result_chart.py --snapshot data/alpaca-study

It needs the finished snapshot of docs/walkthroughs/11-finishing-the-import.md, which is not in the repository
because the prices are Alpaca's. The numbers are the ones of `python -m autotrader.research.alpaca_slots`."""

import argparse
from pathlib import Path

from autotrader.bench import metrics
from autotrader.research import alpaca_slots as study
from autotrader.research.slot_comparison import paired_runs

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 860, 400, 52, 150, 66, 34
LOW, HIGH, STEPS = 3500, 16000, (5000, 10000, 15000)
THEMES = {   # surface, text, quiet text, grid, strategy, SPY
    "light": ("#ffffff", "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"),
    "dark": ("#191919", "#efefef", "#9c9c9c", "#383838", "#338ced", "#e76624"),
}


def curves(root: Path):
    frames, sessions, _ = study.load_snapshot(root)
    ctx, decl, _, delistings = study.study_context(frames, sessions)
    runs, _ = paired_runs(ctx, decl, delistings=delistings, execution_data=study.opening_data(ctx.raw))
    ours = runs[25].equity
    return ours, study.spy_benchmark(ctx, ours.index, decl.live.paper_equity, decl.costs.one_way_bps)


def draw(ours, spy, theme: str) -> str:
    surface, text, quiet, grid, blue, orange = THEMES[theme]
    start, days = ours.index[0], (ours.index[-1] - ours.index[0]).days

    def x(day):
        return LEFT + (WIDTH - LEFT - RIGHT) * (day - start).days / days

    def y(dollars):
        return TOP + (HEIGHT - TOP - BOTTOM) * (HIGH - dollars) / (HIGH - LOW)

    def label(px, py, words, size=13, fill=quiet, anchor="start", weight=400):
        return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                f'font-weight="{weight}">{words}</text>')

    body = [label(LEFT, 24, "SPY did better than the strategy", 17, text, weight=600),
            label(LEFT, 45, "Growth of $5,000 after costs, dividends included, January 2017 to December 2024")]
    for dollars in STEPS:
        body += [f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(dollars):.1f}" y2="{y(dollars):.1f}" stroke="{grid}"/>',
                 label(LEFT - 8, y(dollars) + 4, f"${dollars // 1000}K", anchor="end")]
    for year in range(2018, 2025):
        body.append(label(x(ours.index[ours.index.year == year][0]), HEIGHT - 10, year, anchor="middle"))
    for name, curve, color in (("SPY", spy, orange), ("Strategy, 25 stocks", ours, blue)):
        weekly = curve[(curve.index.day_of_week == 4) | (curve.index == curve.index[-1]) | (curve.index == start)]
        points = " ".join(f"{x(day):.1f},{y(v):.1f}" for day, v in weekly.items())
        end_x, end_y = x(curve.index[-1]), y(curve.iloc[-1])
        body += [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                 'stroke-linecap="round"/>',
                 f'<circle cx="{end_x:.1f}" cy="{end_y:.1f}" r="5" fill="{color}" stroke="{surface}" stroke-width="2"/>',
                 label(end_x + 12, end_y - 3, name, fill=text, weight=600),
                 label(end_x + 12, end_y + 14, f"${curve.iloc[-1]:,.0f} · {metrics.cagr(curve):.1%} a year", 12)]
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        'role="img" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f"<title>$5,000 became ${spy.iloc[-1]:,.0f} in SPY and ${ours.iloc[-1]:,.0f} in the strategy</title>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{surface}"/>', *body, "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", required=True, type=Path)
    both = curves(p.parse_args().snapshot)
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"result-{theme}.svg").write_text(draw(*both, theme), encoding="utf-8", newline="\n")
