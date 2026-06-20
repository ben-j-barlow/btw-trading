from dataclasses import replace

from config import GridConfig
from core.sizing import kelly_tranche, tranche_sizes, uniform_tranche


def test_uniform_sums_to_total():
    cfg = GridConfig(total_cash=10_000.0, n_levels=10, use_kelly_sizing=False)
    sizes = tranche_sizes(cfg, remaining_cash=10_000.0)
    # one side has n levels; both sides together == total_cash
    assert sum(sizes) * 2 == cfg.total_cash
    assert all(s == uniform_tranche(cfg.total_cash, cfg.n_levels) for s in sizes)


def test_kelly_decays_with_depth():
    cfg = GridConfig(use_kelly_sizing=True, kelly_decay=0.85, kelly_fraction=0.15)
    sizes = tranche_sizes(cfg, remaining_cash=10_000.0)
    assert all(sizes[i] > sizes[i + 1] for i in range(len(sizes) - 1))
    assert sizes[0] == kelly_tranche(10_000.0, 0, 0.15, 0.85)


def test_kelly_toggle_changes_output():
    base = GridConfig()
    uni = tranche_sizes(base, 10_000.0)
    kel = tranche_sizes(replace(base, use_kelly_sizing=True), 10_000.0)
    assert uni != kel
