"""The command struct that every backend consumes.

This is the whole contract between perception and hardware. The mapping layer
produces :class:`ArmCommand` objects and knows nothing about robots; a backend
consumes them and knows nothing about hands. Anything that can accept one of
these - the mock arm, a LeRobot follower, a simulator, a ROS 2 bridge - can be
driven by the tracker without a line of the perception code changing.

Units are fixed and unit-free code is a bug: joints are radians, the gripper is
a normalised 0-1 opening. Backends convert on the way out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .kinematics import JointAngles


@dataclass(slots=True, frozen=True)
class ArmCommand:
    """One control-loop output: a pose, a gripper opening, and provenance."""

    joints: JointAngles
    gripper: float                     # 0.0 fully closed .. 1.0 fully open
    gripper_closed: bool               # latched discrete state (see Hysteresis)
    target: tuple[float, float]        # the (x, z) the IK was asked for, metres
    reachable: bool                    # False when the target had to be clamped
    engaged: bool                      # False when the operator has clutched out
    timestamp: float                   # seconds, monotonic clock
    # A third shoulder angle, when the tracker can measure one. The hand path
    # solves two joints in a plane and leaves this None; the body path also
    # measures the sideways swing, which no amount of planar IK can produce.
    joint3: float | None = None
    meta: dict[str, float] = field(default_factory=dict)

    def joint_degrees(self) -> tuple[float, float]:
        return self.joints.as_degrees()

    def as_row(self) -> tuple[float, ...]:
        """Flat tuple for CSV recording."""
        return (
            self.timestamp,
            self.joints.joint1,
            self.joints.joint2,
            math.degrees(self.joints.joint1),
            math.degrees(self.joints.joint2),
            self.gripper,
            float(self.gripper_closed),
            self.target[0],
            self.target[1],
            float(self.reachable),
            float(self.engaged),
            self.joint3 if self.joint3 is not None else 0.0,
        )

    @staticmethod
    def csv_header() -> tuple[str, ...]:
        return (
            "t",
            "joint1_rad",
            "joint2_rad",
            "joint1_deg",
            "joint2_deg",
            "gripper",
            "gripper_closed",
            "target_x",
            "target_z",
            "reachable",
            "engaged",
            "joint3_rad",
        )
