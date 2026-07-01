import math

import pytest

from wcp.backtest.metrics import (
    brier_1x2,
    calibration_bins,
    log_loss,
    rps,
)


def test_log_loss_perfect_zero():
    assert log_loss([1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-12)


def test_log_loss_uniform_1x2_known():
    # 3 matches, each predicted (1/3, 1/3, 1/3), so p_true = 1/3 each
    assert log_loss([1 / 3] * 3) == pytest.approx(math.log(3), abs=1e-9)


def test_brier_uniform_1x2():
    # uniform prediction, home always wins => Brier = (2/3)^2 + (1/3)^2 + (1/3)^2
    preds = [(1 / 3, 1 / 3, 1 / 3)]
    outs = ["H"]
    expected = ((2 / 3) ** 2 + (1 / 3) ** 2 + (1 / 3) ** 2)
    assert brier_1x2(preds, outs) == pytest.approx(expected, abs=1e-9)


def test_rps_uniform_home_win():
    # predicted (1/3, 1/3, 1/3), outcome H
    # cumulative preds: [1/3, 2/3, 1]; cumulative truth: [1, 1, 1]
    # RPS = 0.5 * ((1/3 - 1)^2 + (2/3 - 1)^2) = 0.5 * (4/9 + 1/9) = 5/18
    preds = [(1 / 3, 1 / 3, 1 / 3)]
    outs = ["H"]
    assert rps(preds, outs) == pytest.approx(5 / 18, abs=1e-9)


def test_rps_perfect_prediction_zero():
    preds = [(1.0, 0.0, 0.0)]
    outs = ["H"]
    assert rps(preds, outs) == pytest.approx(0.0, abs=1e-12)


def test_calibration_bins_structure():
    probs = [0.1, 0.15, 0.3, 0.32, 0.9, 0.95]
    outcomes = [False, False, False, True, True, True]
    bins = calibration_bins(probs, outcomes, n_bins=5)
    assert len(bins) == 5
    for mean_p, freq, count in bins:
        assert count >= 0
        if count > 0:
            assert 0.0 <= mean_p <= 1.0
            assert 0.0 <= freq <= 1.0
