"""Compare what the broker holds with what our records expect. The broker is the record of
truth: differences explained by recorded fills, splits or a new name are accepted; anything else
above a small tolerance stops the run."""

from __future__ import annotations

from dataclasses import dataclass, field

SAME = 1e-9  # share counts are kept to nine decimals


@dataclass
class ReconcileResult:
    ok: bool
    explained: list[str] = field(default_factory=list)
    unexplained: list[str] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)   # old ticker -> new ticker


def _new_names(gone: dict[str, float], new: dict[str, float]) -> dict[str, str]:
    """A holding that vanished while another appeared with exactly the same share count is the same company
    under a new name. Whole numbers of shares can agree by chance, so those are left to a person."""
    out = {}
    for old, q in gone.items():
        same = [s for s, held in new.items() if abs(held - q) <= SAME]
        twins = [s for s, other in gone.items() if abs(other - q) <= SAME]
        if len(same) == 1 and len(twins) == 1 and abs(q - round(q)) > 1e-6:
            out[old] = same[0]
    return out


def reconcile(broker_qty: dict[str, float], snapshot_qty: dict[str, float], fills: list[tuple[str, str, float]],
              splits: dict[str, float], prices: dict[str, float], tolerance: float) -> ReconcileResult:
    """prices: a missing or zero price (a company that stopped trading) means the value of a difference is
    unknown, so no difference is small enough to ignore."""
    res = ReconcileResult(True)
    traded: dict[str, float] = {}
    for s, side, q in fills:
        traded[s] = traded.get(s, 0.0) + (q if side == "buy" else -q)
        res.explained.append(f"{s}: recorded {side} fill of {q:g}")
    gone, new = {}, {}
    for s in sorted(set(snapshot_qty) | set(traded) | set(broker_qty)):
        held, before, ratio = broker_qty.get(s, 0.0), snapshot_qty.get(s, 0.0), splits.get(s, 1.0)
        expected = before * ratio + traded.get(s, 0.0)
        if before and ratio != 1.0:
            unsplit = before + traded.get(s, 0.0)
            if abs(held - unsplit) < abs(held - expected):
                expected = unsplit
                res.explained.append(f"{s}: split {ratio:g} for 1, which the practice account did not apply")
            else:
                res.explained.append(f"{s}: split {ratio:g} for 1 changed the share count")
        diff, price = held - expected, prices.get(s) or 0.0
        if abs(diff) <= SAME or (price and abs(diff) * price <= tolerance):
            continue
        if held <= SAME:
            gone[s] = expected
        elif expected <= SAME:
            new[s] = held
        res.unexplained.append(f"{s}: broker holds {held:g}, records expect {expected:g} "
                               f"(about ${abs(diff) * price:,.2f})")
    res.renamed = _new_names(gone, new)
    for old, name in res.renamed.items():
        res.explained.append(f"{old} is now called {name}")
        res.unexplained = [u for u in res.unexplained if not u.startswith((f"{old}: ", f"{name}: "))]
    res.ok = not res.unexplained
    return res
