"""Pure geometric helpers.

Deliberately free of any third-party dependency (no OpenCV, no MediaPipe, no
NumPy) so the maths can be unit-tested on its own and reused anywhere.
"""

from __future__ import annotations

import math

Point = tuple[float, float]


def clamp(value: float, low: float, high: float) -> float:
    """Constrain ``value`` to the inclusive range ``[low, high]``."""
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between ``a`` and ``b`` by factor ``t``."""
    return a + (b - a) * t


def inverse_lerp(a: float, b: float, value: float) -> float:
    """Where ``value`` sits between ``a`` and ``b``, as a fraction.

    Returns 0.0 when the endpoints coincide rather than dividing by zero.
    """
    if a == b:
        return 0.0
    return (value - a) / (b - a)


def remap(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Map ``value`` from one range to another, clamped to the output range."""
    t = clamp(inverse_lerp(in_min, in_max, value), 0.0, 1.0)
    return lerp(out_min, out_max, t)


def distance(a: Point, b: Point) -> float:
    """Euclidean distance between two points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def centroid(points: list[Point] | tuple[Point, ...]) -> Point:
    """Arithmetic mean of a non-empty sequence of points."""
    if not points:
        raise ValueError("centroid of an empty sequence")
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    n = len(points)
    return (sx / n, sy / n)


def exponential_smooth(previous: float, target: float, alpha: float) -> float:
    """One step of exponential smoothing.

    ``alpha`` in ``[0, 1]``; lower values produce more lag and more smoothing.
    """
    return previous * (1.0 - alpha) + target * alpha


def rate_limit(previous: float, target: float, max_delta: float) -> float:
    """Move from ``previous`` towards ``target`` by at most ``max_delta``."""
    if max_delta < 0:
        raise ValueError("max_delta must be non-negative")
    delta = clamp(target - previous, -max_delta, max_delta)
    return previous + delta


# ---------------------------------------------------------------------------
# 3-D vectors, for measuring a body in space. Tuples rather than a class: they
# are read far more often than they are built.
# ---------------------------------------------------------------------------
Vec3 = tuple[float, float, float]


def subtract(a: Vec3, b: Vec3) -> Vec3:
    """The vector from ``b`` to ``a``."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def normalise_vector(v: Vec3) -> Vec3 | None:
    """Unit vector along ``v``, or ``None`` when it has no direction."""
    scale = math.sqrt(dot(v, v))
    if scale < 1e-9:
        return None
    return (v[0] / scale, v[1] / scale, v[2] / scale)


def angle_between(a: Vec3, b: Vec3) -> float | None:
    """Unsigned angle between two vectors in radians, or ``None`` if degenerate."""
    ua, ub = normalise_vector(a), normalise_vector(b)
    if ua is None or ub is None:
        return None
    # Clamped because float drift puts a parallel pair just outside acos's domain.
    return math.acos(clamp(dot(ua, ub), -1.0, 1.0))
