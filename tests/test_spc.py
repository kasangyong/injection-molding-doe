import numpy as np
import pytest

from doe import config, spc


def test_provisional_limits_below_25_points():
    lim = spc.imr_limits(np.full(10, 5.7))
    assert lim.provisional
    assert lim.center == config.TARGET_WEIGHT
    assert lim.ucl == pytest.approx(config.TARGET_WEIGHT + 3 * 0.033)
    assert lim.mr_ucl == pytest.approx(spc.D4 * spc.D2 * 0.033)


def test_limits_from_data_at_25_points():
    x = np.tile([5.60, 5.70], 13)[:25]  # moving range is always 0.10
    lim = spc.imr_limits(x)
    assert not lim.provisional
    assert lim.center == pytest.approx(x.mean())
    assert lim.mr_bar == pytest.approx(0.10)
    assert lim.sigma == pytest.approx(0.10 / 1.128)


def test_limits_frozen_on_first_25_points():
    base = np.tile([5.60, 5.70], 13)[:25]
    lim = spc.imr_limits(np.r_[base, np.full(10, 6.5)])
    assert lim.center == pytest.approx(base.mean())
    assert lim.mr_bar == pytest.approx(0.10)


def test_capability_zero_sigma_is_nan():
    cap = spc.capability(np.array([5.645, 5.645]), sigma_within=0.0)
    assert np.isnan(cap["cpk"])


def test_run_tests_flags():
    lim = spc.IMRLimits(center=0.0, sigma=1.0, ucl=3.0, lcl=-3.0, mr_bar=1.128, mr_ucl=3.685, provisional=False)
    x = np.array([0.1] * 9 + [4.0] + [-1, -0.5, 0, 0.5, 1, 1.5])
    flags = spc.run_tests(x, lim)
    assert flags["test2"].tolist().index(True) == 8  # ninth point above the center
    assert flags["test1"].tolist() == [i == 9 for i in range(len(x))]
    assert bool(flags["mr_out"].iloc[9]) and bool(flags["mr_out"].iloc[10])
    assert bool(flags["test3"].iloc[-1]) and not bool(flags["test3"].iloc[-2])


def test_capability():
    x = np.array([5.645, 5.655, 5.635, 5.645])
    cap = spc.capability(x, sigma_within=0.01)
    assert cap["cpk"] == pytest.approx(0.05 / 0.03)
    assert cap["share_out"] == 0.0


def test_startup_adjustment_example_from_control_plan():
    adj = spc.startup_adjustment([5.715, 5.715, 5.715], ph_current=10.0)  # d = +0.07 g
    assert adj.adjust
    assert adj.ph_new == pytest.approx(10.0 - 0.07 / 0.022)
    assert adj.noise_sd == pytest.approx(0.033 / np.sqrt(3))


def test_startup_adjustment_small_offset_and_clipping():
    assert not spc.startup_adjustment([5.67], ph_current=10.0).adjust
    low = spc.startup_adjustment([5.80, 5.80, 5.80], ph_current=6.0)
    assert low.clipped and low.ph_new == config.RANGES["Ph"][0]
    with pytest.raises(ValueError):
        spc.startup_adjustment([], ph_current=10.0)
