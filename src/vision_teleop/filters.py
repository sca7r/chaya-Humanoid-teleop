"""Noise filtering for the perception-to-command path.

Hand landmarks jitter by a few pixels even when a hand is perfectly still, and
that jitter turns into audible, mechanically damaging chatter once it reaches a
servo. Three stages tame it:

* :class:`LandmarkSmoother` - exponential smoothing on the raw 21 landmarks, so
  every downstream measurement (palm centre, pinch distance, curl) is already
  quiet.
* :class:`OneEuroFilter` - an adaptive low-pass on the mapped workspace target.
  It filters hard when the hand is slow (where jitter is visible) and barely at
  all when the hand is fast (where lag is visible), which a fixed low-pass
  cannot do.
* :class:`RateLimiter` - a hard ceiling on commanded joint speed, the last line
  of defence between a tracking glitch and the hardware.

References: Casiez, Roussel & Vogel, "1 Euro Filter" (CHI 2012).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .geometry import exponential_smooth, rate_limit

Point3 = tuple[float, float, float]


class LandmarkSmoother:
    """Exponential smoothing over a fixed-size list of 3-D landmarks.

    The first frame is taken verbatim; later frames are blended towards the
    stored state. Call :meth:`reset` whenever tracking is lost so a reacquired
    hand does not drag a stale position behind it.
    """

    __slots__ = ("_alpha", "_state")

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._state: list[Point3] | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, landmarks: Sequence[Point3]) -> list[Point3]:
        """Smooth one frame of landmarks and return the filtered list."""
        if not landmarks:
            raise ValueError("landmarks must not be empty")

        incoming = [(float(x), float(y), float(z)) for x, y, z in landmarks]
        if self._state is None or len(self._state) != len(incoming):
            self._state = incoming
            return list(self._state)

        a = self._alpha
        self._state = [
            (
                exponential_smooth(px, tx, a),
                exponential_smooth(py, ty, a),
                exponential_smooth(pz, tz, a),
            )
            for (px, py, pz), (tx, ty, tz) in zip(self._state, incoming, strict=True)
        ]
        return list(self._state)


class OneEuroFilter:
    """Adaptive low-pass filter for a single scalar signal.

    ``min_cutoff`` sets how hard a stationary signal is filtered (lower = more
    smoothing), and ``beta`` how quickly the filter opens up as the signal
    speeds up (higher = less lag when moving fast).
    """

    __slots__ = ("_min_cutoff", "_beta", "_d_cutoff", "_x_prev", "_dx_prev", "_t_prev")

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        if beta < 0:
            raise ValueError("beta must be non-negative")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        # Standard exponential-smoothing alpha for a given cutoff frequency.
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = 0.0

    def update(self, value: float, timestamp: float) -> float:
        """Filter ``value`` observed at ``timestamp`` (seconds)."""
        if self._x_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            self._dx_prev = 0.0
            return value

        dt = timestamp - self._t_prev
        if dt <= 0.0:
            # Duplicate or out-of-order timestamp: assume a nominal 60 Hz step
            # rather than dividing by zero.
            dt = 1.0 / 60.0
        self._t_prev = timestamp

        dx = (value - self._x_prev) / dt
        dx_hat = exponential_smooth(self._dx_prev, dx, self._alpha(self._d_cutoff, dt))
        self._dx_prev = dx_hat

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        x_hat = exponential_smooth(self._x_prev, value, self._alpha(cutoff, dt))
        self._x_prev = x_hat
        return x_hat


class OneEuroPoint:
    """A :class:`OneEuroFilter` per axis of a 2-D point."""

    __slots__ = ("_fx", "_fy")

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def update(self, point: tuple[float, float], timestamp: float) -> tuple[float, float]:
        return (
            self._fx.update(point[0], timestamp),
            self._fy.update(point[1], timestamp),
        )


class RateLimiter:
    """Caps how far a value may move per unit of time.

    Used on joint angles, where ``max_rate`` is radians per second. The first
    update latches the incoming value so the arm does not slew from an
    arbitrary zero on the first commanded frame.
    """

    __slots__ = ("_max_rate", "_value")

    def __init__(self, max_rate: float) -> None:
        if max_rate <= 0:
            raise ValueError("max_rate must be positive")
        self._max_rate = max_rate
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self, value: float | None = None) -> None:
        self._value = value

    def update(self, target: float, dt: float) -> float:
        if self._value is None:
            self._value = target
            return target
        if dt <= 0.0:
            return self._value
        self._value = rate_limit(self._value, target, self._max_rate * dt)
        return self._value


class Hysteresis:
    """Schmitt trigger over a normalised [0, 1] signal.

    A single threshold on a noisy gripper signal makes the jaws flutter when
    the hand hovers near it. Two thresholds with a dead band between them stop
    that: the state only flips once the signal clears the far threshold.
    """

    __slots__ = ("_low", "_high", "_state")

    def __init__(self, low: float, high: float, initial: bool = True) -> None:
        if low >= high:
            raise ValueError("low must be < high")
        self._low = low
        self._high = high
        self._state = initial

    @property
    def state(self) -> bool:
        return self._state

    def reset(self, state: bool = True) -> None:
        self._state = state

    def update(self, value: float) -> bool:
        """Return the latched state after observing ``value``."""
        if self._state and value < self._low:
            self._state = False
        elif not self._state and value > self._high:
            self._state = True
        return self._state


def deadband_point(
    previous: tuple[float, float],
    target: tuple[float, float],
    threshold: float,
) -> tuple[float, float]:
    """Ignore movements shorter than ``threshold``.

    Keeps a hand that is merely trembling from producing a stream of tiny,
    pointless servo writes.
    """
    if threshold <= 0.0:
        return target
    dx = target[0] - previous[0]
    dy = target[1] - previous[1]
    return previous if math.hypot(dx, dy) < threshold else target

