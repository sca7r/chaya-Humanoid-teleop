"""Camera-based hand teleoperation of a 2-DOF robot arm.

Public surface:

* :class:`~vision_teleop.config.Config` - all tunable behaviour
* :class:`~vision_teleop.command.ArmCommand` - the perception/hardware contract
* :class:`~vision_teleop.mapping.HandMapper` - hand pose to arm command
* :class:`~vision_teleop.kinematics.TwoLinkArm` - planar FK and IK
* :mod:`vision_teleop.backends` - mock and LeRobot arm backends

None of these pull OpenCV or MediaPipe; those live behind
:mod:`vision_teleop.overlay` and :mod:`vision_teleop.tracker`, which the
display path imports and nothing else does.
"""

from __future__ import annotations

from .command import ArmCommand
from .config import Config
from .hand import HandState
from .kinematics import TwoLinkArm
from .mapping import HandMapper

__version__ = "0.1.0"

__all__ = [
    "ArmCommand",
    "Config",
    "HandMapper",
    "HandState",
    "TwoLinkArm",
    "__version__",
]
