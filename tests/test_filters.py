"""Tests for the smoothing and limiting stages.

The properties that matter operationally: a still hand produces a still
command, a fast hand is not dragged behind by the filter, and nothing gets past
the rate limiter faster than the configured ceiling.
"""

from __future__ import annotations

import random

import pytest

from vision_teleop.filters import (
    Hysteresis,
    LandmarkSmoother,
    OneEuroFilter,
    OneEuroPoint,
    RateLimiter,
    deadband_point,
)

# --- LandmarkSmoother ------------------------------------------------------


def test_smoother_passes_the_first_frame_through():
    smoother = LandmarkSmoother(0.5)
    frame = [(0.1, 0.2, 0.0), (0.3, 0.4, 0.0)]
    assert smoother.update(frame) == frame


def test_smoother_lags_towards_new_frames():
    smoother = LandmarkSmoother(0.5)
    smoother.update([(0.0, 0.0, 0.0)])
    out = smoother.update([(1.0, 1.0, 1.0)])
    assert out[0] == pytest.approx((0.5, 0.5, 0.5))


def test_smoother_reset_forgets_the_old_hand():
    smoother = LandmarkSmoother(0.2)
    smoother.update([(0.0, 0.0, 0.0)])
    smoother.reset()
    # A reacquired hand must not be dragged out of the old position.
    assert smoother.update([(1.0, 1.0, 1.0)])[0] == pytest.approx((1.0, 1.0, 1.0))


def test_smoother_reduces_jitter_on_a_stationary_hand():
    rng = random.Random(7)
    smoother = LandmarkSmoother(0.3)
    raw_error = 0.0
    filtered_error = 0.0
    for i in range(300):
        noisy = 0.5 + rng.gauss(0, 0.01)
        out = smoother.update([(noisy, 0.5, 0.0)])
        if i > 20:   # let the filter settle first
            raw_error += abs(noisy - 0.5)
            filtered_error += abs(out[0][0] - 0.5)
    assert filtered_error < raw_error * 0.6


def test_smoother_rejects_bad_alpha_and_empty_input():
    with pytest.raises(ValueError):
        LandmarkSmoother(0.0)
    with pytest.raises(ValueError):
        LandmarkSmoother(1.5)
    with pytest.raises(ValueError):
        LandmarkSmoother(0.5).update([])


def test_smoother_relatches_when_the_landmark_count_changes():
    smoother = LandmarkSmoother(0.5)
    smoother.update([(0.0, 0.0, 0.0)])
    out = smoother.update([(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)])
    assert out == [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)]


# --- OneEuroFilter ---------------------------------------------------------


def test_one_euro_returns_the_first_sample_verbatim():
    assert OneEuroFilter().update(0.42, 0.0) == 0.42


def test_one_euro_suppresses_jitter_at_rest():
    rng = random.Random(3)
    f = OneEuroFilter(min_cutoff=0.5, beta=0.01)
    error = 0.0
    t = 0.0
    for i in range(300):
        t += 1 / 60
        out = f.update(1.0 + rng.gauss(0, 0.01), t)
        if i > 30:
            error += abs(out - 1.0)
    assert error / 270 < 0.004


def test_one_euro_beta_reduces_lag_on_fast_motion():
    """The point of the filter: more speed coefficient, less lag."""
    slow = OneEuroFilter(min_cutoff=0.5, beta=0.0)
    fast = OneEuroFilter(min_cutoff=0.5, beta=2.0)
    t = 0.0
    slow_out = fast_out = 0.0
    for step in range(60):
        t += 1 / 60
        value = step * 0.05      # a steady, quick ramp
        slow_out = slow.update(value, t)
        fast_out = fast.update(value, t)
    assert abs(fast_out - value) < abs(slow_out - value)


def test_one_euro_survives_a_repeated_timestamp():
    f = OneEuroFilter()
    f.update(0.0, 1.0)
    assert f.update(1.0, 1.0) == pytest.approx(f._x_prev)   # no ZeroDivisionError


def test_one_euro_reset_clears_state():
    f = OneEuroFilter()
    f.update(5.0, 0.0)
    f.reset()
    assert f.update(9.0, 0.0) == 9.0


def test_one_euro_rejects_bad_parameters():
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(beta=-1.0)


def test_one_euro_point_filters_both_axes():
    p = OneEuroPoint(min_cutoff=1.0, beta=0.0)
    assert p.update((1.0, 2.0), 0.0) == (1.0, 2.0)
    out = p.update((2.0, 3.0), 1 / 60)
    assert 1.0 < out[0] < 2.0
    assert 2.0 < out[1] < 3.0


# --- RateLimiter -----------------------------------------------------------


def test_rate_limiter_latches_the_first_value():
    limiter = RateLimiter(1.0)
    assert limiter.update(100.0, 0.1) == 100.0


def test_rate_limiter_enforces_the_ceiling():
    limiter = RateLimiter(2.0)      # rad/s
    limiter.update(0.0, 0.1)
    assert limiter.update(10.0, 0.1) == pytest.approx(0.2)


def test_rate_limiter_never_exceeds_max_speed_over_a_run():
    limiter = RateLimiter(2.0)
    dt = 1 / 30
    previous = limiter.update(0.0, dt)
    for target in (5.0, -5.0, 5.0, 0.0):
        for _ in range(10):
            current = limiter.update(target, dt)
            assert abs(current - previous) <= 2.0 * dt + 1e-9
            previous = current


def test_rate_limiter_holds_on_a_zero_timestep():
    limiter = RateLimiter(2.0)
    limiter.update(1.0, 0.1)
    assert limiter.update(9.0, 0.0) == 1.0


def test_rate_limiter_rejects_a_non_positive_rate():
    with pytest.raises(ValueError):
        RateLimiter(0.0)


# --- Hysteresis ------------------------------------------------------------


def test_hysteresis_needs_the_far_threshold_to_flip():
    h = Hysteresis(low=0.35, high=0.55, initial=True)
    assert h.update(0.5) is True     # inside the dead band: no change
    assert h.update(0.3) is False    # below low: flips closed
    assert h.update(0.45) is False   # back in the band: stays closed
    assert h.update(0.6) is True     # above high: flips open


def test_hysteresis_ignores_chatter_inside_the_dead_band():
    h = Hysteresis(0.35, 0.55, initial=True)
    for value in (0.44, 0.46, 0.44, 0.46, 0.45):
        assert h.update(value) is True


def test_hysteresis_rejects_crossed_thresholds():
    with pytest.raises(ValueError):
        Hysteresis(0.6, 0.4)


# --- dead band -------------------------------------------------------------


def test_deadband_point_uses_distance_not_per_axis():
    # 0.0015 on each axis is 0.0021 of travel, which must pass a 0.002 band.
    assert deadband_point((0, 0), (0.0015, 0.0015), 0.002) == (0.0015, 0.0015)
    assert deadband_point((0, 0), (0.001, 0.001), 0.002) == (0, 0)

