from core.avellaneda import half_spread, optimal_spread, reservation_price


def test_long_inventory_skews_reservation_below_mid():
    r = reservation_price(mid=60_000.0, inventory_btc=1.0, gamma=0.1, sigma=0.6, t_remaining=1.0)
    assert r < 60_000.0


def test_short_inventory_skews_reservation_above_mid():
    r = reservation_price(mid=60_000.0, inventory_btc=-1.0, gamma=0.1, sigma=0.6, t_remaining=1.0)
    assert r > 60_000.0


def test_flat_inventory_is_mid():
    assert reservation_price(60_000.0, 0.0, 0.1, 0.6, 1.0) == 60_000.0


def test_spread_positive_and_half():
    s = optimal_spread(gamma=0.1, sigma=0.6, t_remaining=1.0, kappa=1.5)
    assert s > 0
    assert half_spread(0.1, 0.6, 1.0, 1.5) == s / 2
