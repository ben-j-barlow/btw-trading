import pytest

from core.grid import build_levels, recentre


def test_geometric_spacing():
    levels = build_levels(centre=100.0, delta=0.01, n=3)
    assert levels.buy_levels == pytest.approx([99.0, 98.01, 97.0299])
    assert levels.sell_levels == pytest.approx([101.0, 102.01, 103.0301])


def test_levels_straddle_centre():
    levels = build_levels(centre=60_000.0, delta=0.015, n=10)
    assert all(b < levels.centre for b in levels.buy_levels)
    assert all(s > levels.centre for s in levels.sell_levels)
    # Monotonic away from the centre.
    assert list(levels.buy_levels) == sorted(levels.buy_levels, reverse=True)
    assert list(levels.sell_levels) == sorted(levels.sell_levels)


def test_recentre_matches_build():
    a = build_levels(50_000.0, 0.02, 5)
    b = recentre(50_000.0, 0.02, 5)
    assert a == b


@pytest.mark.parametrize("bad", [{"centre": -1}, {"delta": 0}, {"delta": 1}, {"n": 0}])
def test_invalid_args(bad):
    args = {"centre": 100.0, "delta": 0.01, "n": 3, **bad}
    with pytest.raises(ValueError):
        build_levels(**args)
