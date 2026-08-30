"""Forward and inverse kinematics for a 2-link planar arm.

The arm lives in one vertical plane. ``joint1`` is measured from the +x axis
(reach direction) and rotates link 1; ``joint2`` is the elbow angle of link 2
*relative to* link 1, which is the convention servos and URDF joints use, so no
extra bookkeeping is needed when the angles reach the hardware.

Both solutions of the two-link IK are available. "Elbow up" puts the elbow
above the straight line from base to tool, which is the natural posture for a
bench-top arm picking things off a table; "elbow down" is its mirror.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ArmConfig
from .geometry import clamp

# Keeps the IK away from the two singular radii, where a fully stretched or
# fully folded arm has an ill-conditioned Jacobian and the joints snap.
REACH_MARGIN = 1e-3


@dataclass(slots=True, frozen=True)
class JointAngles:
    """A pose of the 2-DOF arm, in radians."""

    joint1: float
    joint2: float

    def as_degrees(self) -> tuple[float, float]:
        return (math.degrees(self.joint1), math.degrees(self.joint2))


class TwoLinkArm:
    """Kinematics and workspace limits for a 2-link planar manipulator."""

    def __init__(self, config: ArmConfig) -> None:
        self.config = config
        self.l1 = config.link1
        self.l2 = config.link2

    # -- reachability -----------------------------------------------------

    @property
    def max_reach(self) -> float:
        """Radius of the outer workspace boundary."""
        return self.l1 + self.l2

    @property
    def min_reach(self) -> float:
        """Radius of the inner hole in the workspace (0 for equal links)."""
        return abs(self.l1 - self.l2)

    def is_reachable(self, x: float, z: float) -> bool:
        """Whether ``(x, z)`` lies inside the reachable annulus."""
        r = math.hypot(x, z)
        return self.min_reach - 1e-9 <= r <= self.max_reach + 1e-9

    def clamp_to_workspace(self, x: float, z: float) -> tuple[float, float]:
        """Pull an unreachable target onto the nearest reachable point.

        Clamping the radius while keeping the direction means a target the
        operator pushes past the edge of the workspace tracks along that edge,
        instead of the arm freezing or lunging to an unrelated pose.
        """
        r = math.hypot(x, z)
        lo = self.min_reach + REACH_MARGIN
        hi = self.max_reach - REACH_MARGIN

        if r < 1e-9:
            # Dead centre: no direction to preserve, so pick straight out.
            return (lo, 0.0)

        target_r = clamp(r, lo, hi)
        if target_r == r:
            return (x, z)
        scale = target_r / r
        return (x * scale, z * scale)

    # -- kinematics -------------------------------------------------------

    def forward(self, angles: JointAngles) -> tuple[float, float]:
        """Tool position for a given pose."""
        x = self.l1 * math.cos(angles.joint1) + self.l2 * math.cos(angles.joint1 + angles.joint2)
        z = self.l1 * math.sin(angles.joint1) + self.l2 * math.sin(angles.joint1 + angles.joint2)
        return (x, z)

    def elbow_position(self, angles: JointAngles) -> tuple[float, float]:
        """Position of the elbow joint, for drawing the arm in the overlay."""
        return (self.l1 * math.cos(angles.joint1), self.l1 * math.sin(angles.joint1))

    def inverse(self, x: float, z: float, elbow: str | None = None) -> JointAngles:
        """Solve for the pose that puts the tool at ``(x, z)``.

        The target is clamped into the workspace first, so this never raises on
        an out-of-reach point. ``elbow`` overrides the configured branch.
        """
        branch = elbow or self.config.elbow
        if branch not in ("up", "down"):
            raise ValueError("elbow must be 'up' or 'down'")

        x, z = self.clamp_to_workspace(x, z)
        r_sq = x * x + z * z

        cos_q2 = (r_sq - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        cos_q2 = clamp(cos_q2, -1.0, 1.0)   # guard against float drift at the boundary
        q2 = math.acos(cos_q2)
        if branch == "up":
            q2 = -q2

        # Angle to the target, minus the offset the second link contributes.
        q1 = math.atan2(z, x) - math.atan2(self.l2 * math.sin(q2), self.l1 + self.l2 * math.cos(q2))
        return JointAngles(q1, q2)

    def clamp_joints(self, angles: JointAngles) -> JointAngles:
        """Clamp a pose to the configured joint limits."""
        c = self.config
        return JointAngles(
            clamp(angles.joint1, c.joint1_min, c.joint1_max),
            clamp(angles.joint2, c.joint2_min, c.joint2_max),
        )

    def solve(self, x: float, z: float) -> tuple[JointAngles, bool]:
        """Full IK path: clamp target, solve, clamp joints.

        Returns the pose and whether it was reached without any clamping. A
        ``False`` here is what the overlay turns amber: the operator's hand has
        left the part of the workspace the arm can actually serve.
        """
        exact = self.is_reachable(x, z)
        raw = self.inverse(x, z)
        limited = self.clamp_joints(raw)
        if limited != raw:
            exact = False
        return limited, exact
