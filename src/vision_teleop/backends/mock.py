"""A backend that goes through every motion except moving a motor.

Two jobs. First, it is the safe rehearsal target: run the whole pipeline, watch
the overlay, confirm the mapping and the limits feel right, and only then plug
in hardware. Second, it is what the test suite drives, which is how the control
path gets covered without a robot on the bench.
"""

from __future__ import annotations

import logging

from ..command import ArmCommand
from .base import ArmBackend

logger = logging.getLogger(__name__)


class MockArm(ArmBackend):
    """Records commands and logs them; never touches hardware."""

    name = "mock"

    def __init__(self, log_every: int = 30) -> None:
        self._connected = False
        self._log_every = max(int(log_every), 0)
        self._count = 0
        self.history: list[ArmCommand] = []
        self.last: dict[str, float] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True
        logger.info("Mock arm connected (no hardware will move)")

    def disconnect(self) -> None:
        self._connected = False
        logger.info("Mock arm disconnected after %d commands", self._count)

    def send(self, command: ArmCommand) -> dict[str, float]:
        if not self._connected:
            raise RuntimeError("MockArm.send called before connect()")

        j1, j2 = command.joint_degrees()
        payload = {
            "joint1_deg": j1,
            "joint2_deg": j2,
            "gripper": command.gripper,
            "target_x": command.target[0],
            "target_z": command.target[1],
        }
        self.last = payload
        self._count += 1
        self.history.append(command)

        if self._log_every and self._count % self._log_every == 0:
            logger.info(
                "cmd %5d  j1=%7.2f deg  j2=%7.2f deg  grip=%.2f  target=(%.3f, %.3f)%s",
                self._count,
                j1,
                j2,
                command.gripper,
                command.target[0],
                command.target[1],
                "" if command.reachable else "  [clamped]",
            )
        return payload

    def observe(self) -> dict[str, float]:
        return dict(self.last)

    @property
    def command_count(self) -> int:
        return self._count
