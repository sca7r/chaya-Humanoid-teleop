"""Arm backends and the factory that picks one."""

from __future__ import annotations

from typing import Any

from ..config import ArmBinding, Config
from .base import ArmBackend, BackendError
from .lerobot_arm import JointTranslator, LeRobotArm
from .mock import MockArm
from .ros2_arm import Ros2Arm

__all__ = [
    "ArmBackend",
    "BackendError",
    "JointTranslator",
    "LeRobotArm",
    "MockArm",
    "Ros2Arm",
    "make_backend",
]


def make_backend(
    config: Config,
    binding: ArmBinding | None = None,
    node: Any | None = None,
) -> ArmBackend:
    """Build the backend named by ``config.backend``.

    ``binding`` and ``node`` are only meaningful to the ROS 2 backend, which
    drives one arm each and shares a node between them; the others take one
    arm's worth of joints straight from the config.
    """
    if config.backend == "mock":
        return MockArm()
    if config.backend == "lerobot":
        return LeRobotArm(config)
    if config.backend == "ros2":
        return Ros2Arm(config, binding=binding, node=node)
    raise BackendError(f"Unknown backend '{config.backend}'")
