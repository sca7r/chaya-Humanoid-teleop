"""A backend that publishes commands as ``sensor_msgs/JointState``.

This is the cheapest possible robot to teleoperate: no motors, no serial bus,
no simulator stepping physics. ``robot_state_publisher`` turns the joint
positions into TF, and RViz draws the URDF at those angles. What you see is
exactly what the mapping layer commanded - which makes it the right place to
calibrate joint offsets before any of it reaches hardware.

ROS 2 is imported lazily inside :meth:`connect`, for the same reason the
LeRobot backend does it: the perception and control layers must stay
installable and testable on a machine with no ROS on it.

One instance drives one arm, named by its :class:`~vision_teleop.config.
ArmBinding`. A bimanual robot gets two instances sharing a single node, each
publishing only its own joints - ``robot_state_publisher`` keeps the last
position it heard for every joint, so two publishers of disjoint joint sets
compose without either clobbering the other.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ..command import ArmCommand
from ..config import ArmBinding, Config
from ..geometry import clamp, lerp
from .base import ArmBackend, BackendError

logger = logging.getLogger(__name__)


class Ros2Arm(ArmBackend):
    """Drives one arm of an RViz robot model over ``/joint_states``."""

    name = "ros2"

    def __init__(
        self,
        config: Config,
        binding: ArmBinding | None = None,
        node: Any | None = None,
    ) -> None:
        self.config = config
        self.binding = binding or config.arms[0]
        self._node = node
        self._owns_node = node is None
        self._publisher: Any = None
        self._message_cls: Any = None
        self._rclpy: Any = None
        self._connected = False
        self._sent = 0
        self.last_action: dict[str, float] = {}

    # -- lifecycle --------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def node(self) -> Any:
        """The ROS node, so a second arm can share it rather than make its own."""
        return self._node

    def connect(self) -> None:
        try:
            import rclpy
            from sensor_msgs.msg import JointState
        except ImportError as exc:
            raise BackendError(
                "Could not import rclpy. Source your ROS 2 environment first "
                "(e.g. 'source /opt/ros/jazzy/setup.bash'), or run with "
                "--backend mock to drive the pipeline without ROS."
            ) from exc

        self._rclpy = rclpy
        self._message_cls = JointState
        if not rclpy.ok():
            rclpy.init()
        if self._node is None:
            self._node = rclpy.create_node("vision_teleop")
        self._publisher = self._node.create_publisher(JointState, "/joint_states", 10)
        self._connected = True
        # Draw the robot immediately, rather than leaving RViz with an
        # untransformed model until the operator's hand first appears.
        self._publish(self._resting_positions())
        logger.info("Publishing %s joints on /joint_states", self.binding.hand)

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._connected = False
        # Only the arm that created the node may tear it down; the other one is
        # a guest on it.
        if self._owns_node and self._node is not None:
            self._node.destroy_node()
            self._node = None
            if self._rclpy is not None and self._rclpy.ok():
                self._rclpy.shutdown()
        logger.info("%s arm disconnected after %d joint states", self.binding.hand, self._sent)

    # -- translation ------------------------------------------------------

    def joint_positions(self, command: ArmCommand) -> dict[str, float]:
        """Map a command onto ``{joint name: position}``, in URDF units.

        Kept pure and separate from the publishing so the conversion - offsets,
        inversion, gripper travel - can be unit-tested without a ROS graph.
        Revolute joints are radians; a prismatic gripper's travel is metres, so
        ``gripper_min``/``gripper_max`` are read in whatever unit its joint uses.
        """
        cfg = self.config
        bind = self.binding

        def to_urdf(radians: float, offset_deg: float, invert: bool) -> float:
            return (-radians if invert else radians) + math.radians(offset_deg)

        jaw = lerp(cfg.gripper_min, cfg.gripper_max, clamp(command.gripper, 0.0, 1.0))
        positions = self._resting_positions()
        # Two inversions compose: one for the whole robot's convention, one for
        # this arm being the mirrored half of a pair.
        positions |= {
            bind.joint1: to_urdf(
                command.joints.joint1,
                cfg.joint1_offset_deg,
                cfg.invert_joint1 != bind.invert1,
            ),
            bind.joint2: to_urdf(
                command.joints.joint2,
                cfg.joint2_offset_deg,
                cfg.invert_joint2 != bind.invert2,
            ),
            bind.gripper: jaw,
        }
        if bind.joint3 is not None and command.joint3 is not None:
            positions[bind.joint3] = to_urdf(command.joint3, 0.0, bind.invert3)
        if bind.gripper_mirror:
            # Both jaws take the same number: on a symmetric gripper the two
            # finger joints are defined about opposing axes, so equal values
            # already open them in opposite directions. A URDF that gives both
            # jaws the same axis would want this negated instead.
            positions[bind.gripper_mirror] = jaw
        return positions

    def _resting_positions(self) -> dict[str, float]:
        """Joints this arm does not drive, at the angle they are held at.

        RViz will not draw a link it has no transform for, so the joints the IK
        never touches still have to be published - once at connect time, and
        then alongside every command.
        """
        return {name: math.radians(deg) for name, deg in self.config.fixed_motors.items()}

    # -- traffic ----------------------------------------------------------

    def send(self, command: ArmCommand) -> dict[str, float]:
        if not self._connected or self._publisher is None:
            raise RuntimeError("Ros2Arm.send called before connect()")
        positions = self.joint_positions(command)
        self._publish(positions)
        self._sent += 1
        self.last_action = positions
        return positions

    def _publish(self, positions: dict[str, float]) -> None:
        message = self._message_cls()
        message.header.stamp = self._node.get_clock().now().to_msg()
        message.name = list(positions)
        message.position = list(positions.values())
        self._publisher.publish(message)
