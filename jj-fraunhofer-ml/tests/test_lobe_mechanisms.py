"""M15–M17：独立刻度、遮挡、不泄漏、干涉极限与偏压读出。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ghatak_contrast import field_axis, read_bands
from analyze_ghatak_lobes import candidates, fit_fold, interference, reversal_bound, split_block
from ghatak_readout import crossing_bounds, incremental_voltage, rsj_feasible, separation
from fit_ghatak_readout import Profile, fit, linear_fit, select_indices, transfer


def test_ticks_not_right_frame():
    image = np.full((285, 394, 3), 180)
    for x in range(44, 375, 47):
        image[:6 if x % 94 == 44 else 13, x - 1:x + 2] = 0
    field = field_axis(image)
    np.testing.assert_allclose(field[[91, 185, 279, 373]], [4, 8, 12, 16])
    assert field[-1] > 16.8
    image[:15, 184:187] = 180
    with pytest.raises(ValueError, match="刻度"):
        field_axis(image)


def test_red_overlay_is_not_low_resistance_and_missing_is_not_zero():
    image = np.full((200, 8, 3), [160, 160, 208])
    image[-15:, :4] = [80, 80, 168]
    image[-15:, 0] = [230, 10, 10]
    image[-15:, 4:] = [230, 10, 10]
    contrast, raw = read_bands(image, np.arange(8) * 0.05, np.array([0.1, 0.3]))
    assert contrast[0] == pytest.approx(0.5)
    assert raw[0] == pytest.approx(1 - 80 / 255)
    assert np.isnan(contrast[1])


def test_channel_limits_and_selective_cancellation():
    u = np.array([0.0, 3.5, 4.5, 5.5])
    np.testing.assert_allclose(interference(u, 0.25, 0), abs(np.sinc(u)))
    w = 1 / (1 + 3.5 * np.pi / np.sqrt(2))
    pair = interference(u, 0.25, w)
    assert pair[0] == 1 and pair[1] < 1e-14
    assert pair[2] > 0.13 and pair[3] > 0.12
    assert interference(u, 0.25, w, single=True)[1] > 0.07


def test_common_order_bound_allows_different_monotone_readouts():
    assert reversal_bound([[.1, .9], [.2, .3], [.4, .4]]) == 0
    assert reversal_bound([[.1, .9], [.7, .3], [.6, .5]]) == pytest.approx(.2)


def test_block_is_unseen_by_geometry_weights_and_monotone_readout():
    B = np.arange(15, 126, 2) / 10
    train, test = split_block(B, 4.2, 8.4)
    assert test.sum() == 21
    assert not train[(B >= 4.1) & (B <= 8.5)].any()
    u = B / 1.5
    y = np.array([interference(u, .25, w) for w in (0, .12)]) ** 2
    grid = candidates(u, np.array([1.0]), np.array([.1, .25]), np.array([0, .12]))
    result = fit_fold(grid, y, train)
    y[:, ~train] = 1000
    repeated = fit_fold(grid, y, train)
    for name in result:
        np.testing.assert_allclose(result[name]["prediction"], repeated[name]["prediction"])
    assert result["pair"]["position"] == [.25, .25]
    assert result["pair"]["weight"] == [0., .12]
    np.testing.assert_allclose(result["pair"]["prediction"][:, train], y[:, train], atol=1e-12)


def test_voltage_bounds_include_occlusion_and_unseen_zero_bias():
    # 200 Ω × 5 nA = 1 μV。缺失的首段 2 nA 和遮挡的 1 nA 都不能当作已知。
    green = np.full((8, 1), 255)
    valid = np.ones_like(green, bool)
    valid[1] = False
    low, high = crossing_bounds(green, valid, np.array([1., 1.5, 3.]), 200., 1., 2.)
    np.testing.assert_allclose(low[0], [5., 7.5, 10.])
    np.testing.assert_allclose(high[0, :1], [8.])
    assert np.isinf(high[0, 1:]).all()


def test_earliest_crossing_on_plateau_and_reversed_window_bounds():
    green = np.array([[255], [0], [0], [255]])
    lo, hi = crossing_bounds(green, green >= 0, np.array([1.]), 1000., 1., 0.)
    np.testing.assert_allclose([lo.item(), hi.item()], [1., 1.])
    window = np.array([[[8.], [10.]], [[12.], [13.]], [[9.], [14.]]])
    np.testing.assert_allclose(separation(window), [[2.], [5.]])
    np.testing.assert_allclose(separation(window[[1, 0, 2]]), [[-5.], [-2.]])


def test_rsj_requires_one_nonnegative_intercept_and_slope_for_all_criteria():
    volts = np.array([1., 2., 3.])
    current = np.sqrt([[25., 28., 33.], [3., 15., 35.], [1., 6., 25.]])
    # 第 2 列需负截距；第 3 列虽单调却弯曲。放宽其末点上界也无法解释过高的下界。
    high = current.copy()
    high[2, 2] = np.inf
    np.testing.assert_array_equal(rsj_feasible(volts, current, high), [True, False, False])
    assert rsj_feasible(volts, current[2:], high[2:], pad_nA=2.).item()


def test_incremental_voltage_weights_partial_pixels_without_using_blind_region():
    # 2–5、5–8、8–11 nA 分别为 100 Ω、遮挡、200 Ω，只取 4–10 nA。
    g = np.array([[100], [0], [200]])
    np.testing.assert_allclose(incremental_voltage(g, g > 0, 255., 3., 2., 4., 10.),
                               [.5, 1.265])
    with pytest.raises(ValueError, match="盲区"):
        incremental_voltage(g, g > 0, 255., 3., 2., 1., 10.)


def test_series_floor_cannot_supply_negative_or_unbounded_resistance():
    x = np.array([[[.1, .3, 1.2, 1.]]])
    y = .3 + .4 * x[0, 0]
    cost, floor, gain = linear_fit(x, y, 1.)
    np.testing.assert_allclose([cost.item(), floor.item(), gain.item()], [0, .3, .4], atol=1e-12)
    cost, floor, gain = linear_fit(x, y, .1)
    assert cost.item() > .01
    assert (floor / (floor + gain)).item() == pytest.approx(.1)
    _, floor, gain = linear_fit(x, 2 * y, 1.)
    assert (floor + gain).item() == pytest.approx(1.)


def test_order_constraint_is_shared_not_chosen_separately_by_gate():
    a = np.array([[[4., 1., 0.]], [[0., 1., 4.]], [[0., 2., 3.]]])
    costs = np.stack([a, a, a[[1, 0, 2]]])
    _, free = select_indices(costs, ordered=False, local=False)
    _, common = select_indices(costs, ordered=True, local=False)
    assert (free[:, :2] == [[2, 0], [2, 0], [0, 2]]).all()
    assert (common[:, 0] >= common[:, 1]).all()
    assert np.array_equal(common[-1], [1, 1, 0])


def test_bias_prediction_does_not_use_hidden_low_currents():
    I = np.arange(5., 100.)
    j = np.array([0., 30., 45.])
    bank = np.array([[np.ones_like(I), np.tanh(I / 30), np.tanh(I / 45)]])
    values = .6 * bank[0, [2, 1, 2]]
    panel = Profile(I, 100., 200., values)
    args = [panel], [bank], np.array([2.]), j, "low"
    first = fit(*args, cap=1., ordered=False, local=False)
    values[:, I <= 22] = .99
    second = fit(*args, cap=1., ordered=False, local=False)
    np.testing.assert_allclose(first["prediction"], second["prediction"])
    assert first["mae"] < 1e-10 and second["mae"] > .4


def test_fixed_shape_transfer_distinguishes_background_from_reweighting():
    # 共同比例、不同耗散背景：在 A、B 的低偏压排序反转时仍应能外推。
    from jjml.data.phase_diffusion import lockin_response

    edges = np.arange(3.5, 70., 1.)
    current = (edges[:-1] + edges[1:]) / 2
    critical = np.arange(61.)
    bank = lockin_response(edges, critical, 8., 1., "gaussian")[None, ...]
    template = np.array([[40., 30., 50.], [32., 24., 40.]])
    floor = np.array([.55, .02, .1])[:, None]
    signal = floor + .4 * bank[0, [32, 24, 40]]
    panel = Profile(current, 200., 1., signal)
    result = transfer(panel, bank, np.array([8.]), critical, template, "low")
    assert result["mae"] < 1e-9
    assert result["low_B_minus_A_ohm"] < 0
    signal[1] = .02 + .4 * bank[0, 40]
    assert transfer(panel, bank, np.array([8.]), critical, template, "peak")["mae"] > .015
