"""LeRobot-compatible arm backend.

LeRobot follower arms all implement the same ``Robot`` interface: ``connect``,
``get_observation``, ``send_action`` and ``disconnect``, where an action is a
flat dict keyed ``"<motor>.pos"``. This backend translates our two planar joint
angles and normalised gripper opening into that dict and hands it over.

Two joints, six motors
----------------------
An SO-1xx follower has six. The two the IK solves for drive a chosen pair -
``shoulder_lift`` and ``elbow_flex`` by default, which form a 2-link arm in the
vertical plane, matching the model. The gripper takes the normalised opening.
Every remaining motor is held at a fixed angle for the whole session, because
LeRobot writes exactly the keys it is given and an unlisted motor would simply
hold its last commanded position - fine in principle, but stating the parked
pose explicitly is what makes a run repeatable.

Testability
-----------
``robot`` can be injected. Anything exposing the four LeRobot methods works, so
the translation is covered by tests with no ``lerobot`` install and no bus.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ..command import ArmCommand
from ..config import Config
from ..geometry import clamp, lerp
from .base import ArmBackend, BackendError

logger = logging.getLogger(__name__)


class JointTranslator:
    """Pure conversion from an :class:`ArmCommand` to a LeRobot action dict.

    Separated from the backend so the unit conversion - the part most likely to
    be wrong, and the part that breaks hardware when it is - can be tested on
    its own.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def joint_to_degrees(self, radians: float, offset_deg: float, invert: bool) -> float:
        """Model angle (radians) to follower angle (degrees)."""
        degrees = math.degrees(radians)
        if invert:
            degrees = -degrees
        return degrees + offset_deg

    def gripper_to_units(self, opening: float) -> float:
        """Normalised 0-1 opening to the follower's own gripper units.

        LeRobot normalises the SO-1xx gripper onto 0-100. The configured
        min/max narrow that to the part of the travel that is useful on a real
        set of jaws, so a fully open command does not drive them into their
        end stop every cycle.
        """
        t = clamp(opening, 0.0, 1.0)
        return lerp(self.config.gripper_min, self.config.gripper_max, t)

    def to_action(self, command: ArmCommand) -> dict[str, float]:
        """Build the full ``{motor}.pos`` action dict for one command."""
        cfg = self.config
        action: dict[str, float] = {
            f"{cfg.joint1_motor}.pos": self.joint_to_degrees(
                command.joints.joint1, cfg.joint1_offset_deg, cfg.invert_joint1
            ),
            f"{cfg.joint2_motor}.pos": self.joint_to_degrees(
                command.joints.joint2, cfg.joint2_offset_deg, cfg.invert_joint2
            ),
            f"{cfg.gripper_motor}.pos": self.gripper_to_units(command.gripper),
        }
        for motor, value in cfg.fixed_motors.items():
            key = f"{motor}.pos"
            # A motor listed both as driven and as fixed is a config mistake;
            # the driven value wins rather than silently pinning the joint.
            action.setdefault(key, float(value))
        return action


class LeRobotArm(ArmBackend):
    """Drives a LeRobot follower from teleoperation commands."""

    name = "lerobot"

    def __init__(self, config: Config, robot: Any | None = None) -> None:
        self.config = config
        self.translator = JointTranslator(config)
        self._robot = robot
        self._connected = False
        self._sent = 0
        self.last_action: dict[str, float] = {}

    # -- construction -----------------------------------------------------

    def _build_robot(self) -> Any:
        """Instantiate the follower from ``lerobot``.

        The import is done here, and defensively, for two reasons: ``lerobot``
        is an optional dependency, and it has moved its follower classes
        between releases (``so101_follower`` in 0.3.x, the shared
        ``so_follower`` module in 0.4.x). Both layouts are tried before giving
        up with an actionable message.
        """
        cfg = self.config
        if not cfg.port:
            raise BackendError(
                "The LeRobot backend needs the follower's serial port. "
                "Pass --port (e.g. --port /dev/ttyACM0, or COM5 on Windows)."
            )

        try:
            config_cls, robot_cls = _import_follower(cfg.robot_type)
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise BackendError(
                "Could not import lerobot. Install it with "
                "'pip install \"vision-teleop[lerobot]\"', or run with "
                "--backend mock to test the pipeline without hardware."
            ) from exc

        robot_config = config_cls(
            port=cfg.port,
            id=cfg.robot_id,
            use_degrees=True,
            max_relative_target=cfg.max_relative_target,
        )
        logger.info("Creating %s on %s (id=%s)", cfg.robot_type, cfg.port, cfg.robot_id)
        return robot_cls(robot_config)

    # -- lifecycle --------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._robot is None:
            self._robot = self._build_robot()

        try:
            self._robot.connect(self.config.calibrate)
        except TypeError:
            # Injected doubles and older releases take no calibrate argument.
            self._robot.connect()
        self._connected = True
        self._check_motors()
        logger.info("Connected to LeRobot follower")

    def _check_motors(self) -> None:
        """Fail loudly on a motor name the follower does not have.

        Without this, a typo in ``--joint1-motor`` produces an action key
        LeRobot quietly ignores, and the arm sits still while the overlay
        insists it is being driven.
        """
        features = getattr(self._robot, "action_features", None)
        if not features:
            return

        cfg = self.config
        wanted = {cfg.joint1_motor, cfg.joint2_motor, cfg.gripper_motor, *cfg.fixed_motors}
        available = {key.removesuffix(".pos") for key in features}
        missing = sorted(wanted - available)
        if missing:
            raise BackendError(
                f"Follower has no motor(s) named {', '.join(missing)}. "
                f"Available: {', '.join(sorted(available))}."
            )

    def disconnect(self) -> None:
        if self._robot is not None and self._connected:
            try:
                self._robot.disconnect()
            finally:
                self._connected = False
                logger.info("Disconnected after %d actions", self._sent)

    # -- traffic ----------------------------------------------------------

    def send(self, command: ArmCommand) -> dict[str, float]:
        if not self._connected or self._robot is None:
            raise RuntimeError("LeRobotArm.send called before connect()")

        action = self.translator.to_action(command)
        sent = self._robot.send_action(action)
        self._sent += 1
        self.last_action = dict(sent) if isinstance(sent, dict) else action
        return self.last_action

    def observe(self) -> dict[str, float]:
        if not self._connected or self._robot is None:
            return {}
        observation = self._robot.get_observation()
        # Cameras in the observation come back as arrays; keep the scalars.
        return {
            key: float(value)
            for key, value in observation.items()
            if isinstance(value, (int, float))
        }


def _import_follower(robot_type: str) -> tuple[Any, Any]:
    """Resolve the config and robot classes for ``robot_type``.

    Returns ``(config_cls, robot_cls)``. Raises :class:`BackendError` for a
    robot type this backend has no mapping for, and lets ``ImportError``
    escape when ``lerobot`` itself is missing.
    """
    known = {
        "so101_follower": ("SO101Follower", "SO101FollowerConfig"),
        "so100_follower": ("SO100Follower", "SO100FollowerConfig"),
        "koch_follower": ("KochFollower", "KochFollowerConfig"),
    }
    if robot_type not in known:
        raise BackendError(
            f"Unsupported robot type '{robot_type}'. "
            f"Supported: {', '.join(sorted(known))}."
        )
    robot_name, config_name = known[robot_type]

    # 0.4.x groups the SO followers into one module; 0.3.x gives each its own.
    module_names = [
        f"lerobot.robots.{robot_type}",
        "lerobot.robots.so_follower",
        "lerobot.robots",
    ]
    last_error: Exception | None = None
    for module_name in module_names:
        try:
            module = __import__(module_name, fromlist=[robot_name])
        except ImportError as exc:
            last_error = exc
            continue
        robot_cls = getattr(module, robot_name, None)
        config_cls = getattr(module, config_name, None)
        if robot_cls is not None and config_cls is not None:
            return config_cls, robot_cls

    if last_error is not None and not _lerobot_installed():
        raise last_error
    raise BackendError(
        f"lerobot is installed but exposes no {robot_name}/{config_name}. "
        "This backend targets lerobot 0.3 and 0.4; check your version."
    )


def _lerobot_installed() -> bool:
    try:
        __import__("lerobot")
    except ImportError:
        return False
    return True
