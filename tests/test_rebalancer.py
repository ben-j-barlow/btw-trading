from engine.rebalancer import should_rebalance


def test_within_threshold_no_rebalance():
    assert not should_rebalance(mid=101.0, grid_centre=100.0, threshold=0.02)


def test_beyond_threshold_triggers():
    assert should_rebalance(mid=103.0, grid_centre=100.0, threshold=0.02)


def test_symmetric_downside():
    assert should_rebalance(mid=97.0, grid_centre=100.0, threshold=0.02)


def test_uninitialised_centre_triggers():
    assert should_rebalance(mid=100.0, grid_centre=0.0, threshold=0.02)
