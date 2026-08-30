"""Tests for the dependency-free maths helpers."""

from __future__ import annotations

import math

import pytest

from vision_teleop.geometry import (
    centroid,
    clamp,
    distance,
    exponential_smooth,
    inverse_lerp,
    lerp,
    rate_limit,
    remap,
)


def test_clamp_bounds():
    assert clamp(5, 0, 1) == 1
    assert clamp(-5, 0, 1) == 0
    assert clamp(0.5, 0, 1) == 0.5


def test_lerp_endpoints_and_midpoint():
    assert lerp(0, 10, 0) == 0
    assert lerp(0, 10, 1) == 10
    assert lerp(0, 10, 0.5) == 5


def test_inverse_lerp_is_the_inverse_of_lerp():
    assert inverse_lerp(2, 6, 4) == pytest.approx(0.5)
    # Degenerate range returns 0 rather than dividing by zero.
    assert inverse_lerp(3, 3, 5) == 0.0


def test_remap_clamps_to_the_output_range():
    assert remap(0.5, 0, 1, 10, 20) == pytest.approx(15)
    assert remap(-1, 0, 1, 10, 20) == 10
    assert remap(2, 0, 1, 10, 20) == 20
    # A degenerate input range must not divide by zero.
    assert remap(5, 3, 3, 10, 20) == 10


def test_remap_handles_a_reversed_output_range():
    # Used for the image-v to workspace-z flip.
    assert remap(0.0, 0, 1, 20, 10) == pytest.approx(20)
    assert remap(1.0, 0, 1, 20, 10) == pytest.approx(10)


def test_distance_and_centroid():
    assert distance((0, 0), (3, 4)) == 5
    assert centroid([(0, 0), (2, 0), (1, 3)]) == pytest.approx((1.0, 1.0))
    with pytest.raises(ValueError):
        centroid([])


def test_exponential_smooth_moves_towards_the_target():
    assert exponential_smooth(0.0, 10.0, 0.5) == pytest.approx(5.0)
    assert exponential_smooth(0.0, 10.0, 1.0) == pytest.approx(10.0)
    assert exponential_smooth(4.0, 10.0, 0.0) == pytest.approx(4.0)


def test_exponential_smooth_converges():
    value = 0.0
    for _ in range(200):
        value = exponential_smooth(value, 1.0, 0.2)
    assert value == pytest.approx(1.0, abs=1e-6)


def test_rate_limit_caps_the_step():
    assert rate_limit(0.0, 10.0, 1.0) == 1.0
    assert rate_limit(0.0, -10.0, 1.0) == -1.0
    assert rate_limit(0.0, 0.5, 1.0) == 0.5
    with pytest.raises(ValueError):
        rate_limit(0.0, 1.0, -1.0)


def test_rate_limit_reaches_the_target_eventually():
    value = 0.0
    for _ in range(20):
        value = rate_limit(value, math.pi, 0.5)
    assert value == pytest.approx(math.pi)
