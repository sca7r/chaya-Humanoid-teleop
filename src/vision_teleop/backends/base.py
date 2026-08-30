"""The arm-backend interface.

A backend is anything that can accept an :class:`~vision_teleop.command.ArmCommand`.
Keeping the surface this small is what lets the same tracking front end drive a
printed line in a terminal, a LeRobot follower on a USB bus, or a simulator,
without the perception code knowing which is attached.

The interface mirrors LeRobot's own ``Robot`` ABC - ``connect`` / ``send`` /
``observe`` / ``disconnect``, plus context-manager sugar - so the adapter in
:mod:`vision_teleop.backends.lerobot_arm` is a thin translation rather than a
reimplementation.
"""

from __future__ import annotations

import abc
from types import TracebackType

from ..command import ArmCommand


class ArmBackend(abc.ABC):
    """Base class for anything that can be driven by the teleop loop."""

    name: str = "backend"

    # -- lifecycle --------------------------------------------------------

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """Whether the backend is ready to accept commands."""

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the connection; must be idempotent-safe to call once."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close the connection and release hardware."""

    # -- traffic ----------------------------------------------------------

    @abc.abstractmethod
    def send(self, command: ArmCommand) -> dict[str, float]:
        """Send one command; returns what was actually written, for logging."""

    def observe(self) -> dict[str, float]:
        """Read back the current state. Optional; empty when unsupported."""
        return {}

    # -- context manager --------------------------------------------------

    def __enter__(self) -> ArmBackend:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.disconnect()


class BackendError(RuntimeError):
    """Raised when a backend cannot be created or reached."""
