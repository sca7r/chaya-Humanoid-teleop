"""Hand pose in, arm command out.

This is the heart of the teleoperation loop, and it is deliberately the only
place where the two coordinate systems meet. The chain per frame is:

1. **Region crop.** Only a sub-rectangle of the camera frame is live, so the
   operator can reach the whole workspace without their hand leaving the frame
   or their arm leaving its comfortable range.
2. **Map to workspace.** The cropped, normalised hand position becomes an
   ``(x, z)`` point in the arm's plane. Image ``v`` grows downward and height
   grows upward, so that axis is inverted here - raising your hand raises the
   tool.
3. **One Euro filter.** Adaptive smoothing on the target, not on the joints:
   filtering in task space keeps the tool path smooth, whereas filtering joint
   angles independently bends a straight line.
4. **Dead band.** Sub-millimetre target changes are discarded outright.
5. **Inverse kinematics.** Clamped to the reachable annulus and to joint limits.
6. **Rate limit.** A per-joint ceiling on radians per second - the last guard
   between a tracking glitch and the servos.

Clutching (a closed fist) freezes the target where it is, so the operator can
recentre their hand the way you lift and reposition a mouse.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .command import ArmCommand
from .config import Config
from .filters import (
    Hysteresis,
    LandmarkSmoother,
    OneEuroFilter,
    OneEuroPoint,
    RateLimiter,
    deadband_point,
)
from .geometry import clamp, exponential_smooth, remap
from .hand import HandState, build_hand_state
from .kinematics import JointAngles, TwoLinkArm
from .pose import ArmPose, arm_pose

Point3 = tuple[float, float, float]


@dataclass(slots=True)
class MapperStats:
    """Diagnostics for the overlay and the logs."""

    raw_target: tuple[float, float] = (0.0, 0.0)
    filtered_target: tuple[float, float] = (0.0, 0.0)
    clutched: bool = False
    reachable: bool = True
    in_region: bool = True


class HandMapper:
    """Converts a :class:`~vision_teleop.hand.HandState` into an ``ArmCommand``."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.arm = TwoLinkArm(config.arm)
        self.stats = MapperStats()
        self.smoother = LandmarkSmoother(config.landmark_smoothing)

        self._euro = OneEuroPoint(
            min_cutoff=config.euro_min_cutoff,
            beta=config.euro_beta,
            d_cutoff=config.euro_d_cutoff,
        )
        self._grip_latch = Hysteresis(
            low=config.grip_close_below,
            high=config.grip_open_above,
            initial=True,
        )
        self._limit1 = RateLimiter(config.max_joint_speed)
        self._limit2 = RateLimiter(config.max_joint_speed)

        # Held target, so a clutched-out hand leaves the arm exactly where it is.
        self._target: tuple[float, float] | None = None
        self._gripper = 1.0
        self._last_time: float | None = None

        # Set by the session before each prepare(), and read back by the
        # overlay so it can draw the skeleton it actually acted on.
        self.handedness = ""
        self.landmarks: list[Point3] | None = None

    # -- lifecycle --------------------------------------------------------

    def prepare(self, landmarks: Sequence[Point3]) -> HandState | None:
        """Smooth raw landmarks and measure the hand, or ``None`` if unusable.

        The session calls this without knowing what a landmark is; keeping the
        tracker-specific half here is what lets the same engagement handshake,
        watchdog and throttle drive a body tracker too.
        """
        smoothed = self.smoother.update(landmarks)
        self.landmarks = smoothed
        return build_hand_state(
            smoothed,
            pinch_closed=self.config.pinch_closed,
            pinch_open=self.config.pinch_open,
            handedness=self.handedness,
        )

    def reset_input(self) -> None:
        """Forget the tracked hand, without disturbing the commanded pose.

        Called on every frame with no usable hand, so a reacquired hand does
        not drag the last one's position behind it.
        """
        self.smoother.reset()
        self.landmarks = None

    def reset(self) -> None:
        """Drop all filter state, for use when tracking is lost or regained."""
        self.smoother.reset()
        self.landmarks = None
        self._euro.reset()
        self._limit1.reset()
        self._limit2.reset()
        self._target = None
        self._last_time = None
        self._grip_latch.reset(True)
        self._gripper = 1.0

    # -- mapping ----------------------------------------------------------

    def hand_to_workspace(self, palm: tuple[float, float]) -> tuple[float, float]:
        """Map a normalised palm position onto an ``(x, z)`` workspace point."""
        u_min, v_min, u_max, v_max = self.config.input_region
        ws = self.config.workspace

        u, v = palm
        if self.config.invert_x:
            u = 1.0 - u

        x = remap(u, u_min, u_max, ws.x_min, ws.x_max)
        # Image v grows downward; workspace z grows upward.
        z = remap(v, v_min, v_max, ws.z_max, ws.z_min)
        return (x, z)

    def in_input_region(self, palm: tuple[float, float]) -> bool:
        """Whether the palm is inside the live sub-rectangle of the frame."""
        u_min, v_min, u_max, v_max = self.config.input_region
        u = 1.0 - palm[0] if self.config.invert_x else palm[0]
        return u_min <= u <= u_max and v_min <= palm[1] <= v_max

    def update(self, hand: HandState, timestamp: float, engaged: bool = True) -> ArmCommand:
        """Produce the command for one frame of tracked hand."""
        cfg = self.config
        dt = 0.0 if self._last_time is None else max(timestamp - self._last_time, 0.0)
        self._last_time = timestamp

        clutched = cfg.fist_clutch and hand.fist >= cfg.fist_threshold
        self.stats.clutched = clutched
        self.stats.in_region = self.in_input_region(hand.palm)

        if clutched or not engaged:
            # Hold position. The One Euro filter still sees the moving hand, so
            # it is warm and lag-free the instant the operator clutches back in.
            raw = self.hand_to_workspace(hand.palm)
            self._euro.update(raw, timestamp)
            self.stats.raw_target = raw
            if self._target is None:
                self._target = raw
            target = self._target
        else:
            raw = self.hand_to_workspace(hand.palm)
            self.stats.raw_target = raw
            filtered = self._euro.update(raw, timestamp)
            previous = self._target if self._target is not None else filtered
            target = deadband_point(previous, filtered, cfg.target_deadband)
            self._target = target

        self.stats.filtered_target = target

        joints, reachable = self.arm.solve(*target)
        self.stats.reachable = reachable

        # Rate limiting happens after the IK, so the ceiling applies to what the
        # motors will actually be asked to do.
        if dt > 0.0:
            joints = JointAngles(
                self._limit1.update(joints.joint1, dt),
                self._limit2.update(joints.joint2, dt),
            )
        else:
            self._limit1.reset(joints.joint1)
            self._limit2.reset(joints.joint2)

        gripper = self._update_gripper(hand, clutched)

        return ArmCommand(
            joints=joints,
            gripper=gripper,
            gripper_closed=not self._grip_latch.state,
            target=target,
            reachable=reachable,
            engaged=engaged and not clutched,
            timestamp=timestamp,
            meta={
                "fist": hand.fist,
                "pinch": hand.pinch,
                "openness": hand.openness,
                "palm_width": hand.palm_width,
            },
        )

    def _update_gripper(self, hand: HandState, clutched: bool) -> float:
        """Smooth the gripper opening and latch its discrete state.

        A clutched hand is a balled fist, which reads as fully closed - not what
        the operator meant - so the gripper is frozen for the duration of the
        clutch rather than following the fingers.
        """
        if clutched:
            return self._gripper

        self._gripper = clamp(
            exponential_smooth(self._gripper, hand.openness, self.config.gripper_smoothing),
            0.0,
            1.0,
        )
        self._grip_latch.update(self._gripper)
        return self._gripper

    def hold_command(self, timestamp: float, engaged: bool = False) -> ArmCommand | None:
        """Repeat the last pose, for frames where no hand was seen.

        Returns ``None`` before the first successful frame, when there is
        nothing to hold.
        """
        if self._target is None:
            return None
        joints, reachable = self.arm.solve(*self._target)
        return ArmCommand(
            joints=joints,
            gripper=self._gripper,
            gripper_closed=not self._grip_latch.state,
            target=self._target,
            reachable=reachable,
            engaged=engaged,
            timestamp=timestamp,
            meta={},
        )

    def home_command(self, timestamp: float) -> ArmCommand:
        """The safe pose sent when the operator's hand has gone for good."""
        j1, j2 = self.config.arm.home
        joints = self.arm.clamp_joints(JointAngles(j1, j2))
        target = self.arm.forward(joints)
        self._target = target
        self._limit1.reset(joints.joint1)
        self._limit2.reset(joints.joint2)
        return ArmCommand(
            joints=joints,
            gripper=self._gripper,
            gripper_closed=not self._grip_latch.state,
            target=target,
            reachable=True,
            engaged=False,
            timestamp=timestamp,
            meta={"home": 1.0},
        )



class PoseMapper:
    """Copies an operator's own arm angles onto the robot.

    The hand path solves for a pose: palm position becomes a workspace target,
    and inverse kinematics works out the joints that reach it. This path does
    not solve anything. The operator's shoulder elevation *is* the robot's
    shoulder angle and their elbow flexion *is* its elbow, so the mapping is a
    scale and an offset, and :class:`~vision_teleop.kinematics.TwoLinkArm` is
    never consulted.

    What is kept from the hand path is everything that protects the hardware:
    the same One Euro filter, the same per-joint rate limiter, the same joint
    clamps. Those guard against tracking noise, and body tracking is noisier
    than hand tracking, not less.
    """

    def __init__(self, config: Config, side: str = "Left") -> None:
        self.config = config
        self.side = side
        # The preview is mirrored for the operator's benefit, which turns the
        # measured body's lateral axis around. See pose.body_frame.
        self.mirrored = config.mirror
        self.arm = TwoLinkArm(config.arm)   # only for the overlay's drawing
        self.stats = MapperStats()

        # One filter per angle. The hand path filters in task space because
        # joint-space filtering bends a straight tool path; here the angles are
        # the signal, so there is no task space to filter in.
        self._euro = OneEuroPoint(
            min_cutoff=config.euro_min_cutoff,
            beta=config.euro_beta,
            d_cutoff=config.euro_d_cutoff,
        )
        self._limit1 = RateLimiter(config.max_joint_speed)
        self._limit2 = RateLimiter(config.max_joint_speed)
        self._limit3 = RateLimiter(config.max_joint_speed)
        self._euro_roll = OneEuroFilter(
            min_cutoff=config.euro_min_cutoff,
            beta=config.euro_beta,
            d_cutoff=config.euro_d_cutoff,
        )

        self._angles: tuple[float, float, float] | None = None
        self._last_pitch: float | None = None
        self._last_time: float | None = None
        self.handedness = ""
        self.landmarks: list[Point3] | None = None

    def prepare(self, world: Sequence[object]) -> ArmPose | None:
        """Measure this mapper's own arm off a body skeleton."""
        return arm_pose(world, self.side, mirrored=self.mirrored)

    def reset_input(self) -> None:
        """No smoothing state on this path: the angles are the raw signal."""
        self.landmarks = None

    def _continuous(self, pitch: float) -> float:
        """Keep pitch from jumping a full turn as the arm passes overhead.

        ``atan2`` returns an angle in (-pi, pi], so an arm raised vertically
        flips between +178 and -178 degrees on a couple of degrees of real
        movement - a 356 degree step that the robot then tries to follow.
        Unwrapping against the previous frame turns that back into the small
        movement it actually was. The joint limits still bound the result.
        """
        if self._last_pitch is not None:
            turns = round((pitch - self._last_pitch) / (2.0 * math.pi))
            pitch -= turns * 2.0 * math.pi
        self._last_pitch = pitch
        return pitch

    def reset(self) -> None:
        self._euro.reset()
        self._euro_roll.reset()
        self._limit1.reset()
        self._limit2.reset()
        self._limit3.reset()
        self._angles = None
        self._last_pitch = None
        self._last_time = None
        self.landmarks = None

    def update(self, pose: ArmPose, timestamp: float, engaged: bool = True) -> ArmCommand:
        """Produce the command for one frame of tracked body."""
        dt = 0.0 if self._last_time is None else max(timestamp - self._last_time, 0.0)
        self._last_time = timestamp

        raw = (self._continuous(pose.pitch), pose.flexion)
        filtered = self._euro.update(raw, timestamp)
        roll = self._euro_roll.update(pose.roll, timestamp)

        self.stats.raw_target = raw
        self.stats.filtered_target = filtered
        self.stats.reachable = True
        self.stats.in_region = True
        self.stats.clutched = False

        # A joint switched off in the profile is commanded to zero rather than
        # left out: the operator asked for it not to move, not for it to keep
        # whatever angle it happened to be at when they switched it off.
        cfg = self.config
        joints = self.arm.clamp_joints(
            JointAngles(
                filtered[0] if cfg.joint1_enabled else 0.0,
                filtered[1] if cfg.joint2_enabled else 0.0,
            )
        )
        roll = clamp(roll, cfg.arm.joint3_min, cfg.arm.joint3_max)
        if not cfg.joint3_enabled:
            roll = 0.0
        # Held after the switches, so a frame with no body holds the pose that
        # was actually commanded rather than the one a disabled joint wanted.
        self._angles = (joints.joint1, joints.joint2, roll)

        if dt > 0.0:
            joints = JointAngles(
                self._limit1.update(joints.joint1, dt),
                self._limit2.update(joints.joint2, dt),
            )
            roll = self._limit3.update(roll, dt)
        else:
            self._limit1.reset(joints.joint1)
            self._limit2.reset(joints.joint2)
            self._limit3.reset(roll)

        return ArmCommand(
            joints=joints,
            gripper=1.0,            # no gripper on this path yet; jaws stay open
            gripper_closed=False,
            target=self.arm.forward(joints),
            reachable=True,
            engaged=engaged,
            timestamp=timestamp,
            joint3=roll,
            meta={"elevation": pose.elevation, "pitch": pose.pitch,
                  "roll": pose.roll, "flexion": pose.flexion,
                  "visibility": pose.visibility},
        )

    def hold_command(self, timestamp: float, engaged: bool = False) -> ArmCommand | None:
        """Repeat the last pose, for frames where the body was not measurable."""
        if self._angles is None:
            return None
        joints = self.arm.clamp_joints(JointAngles(self._angles[0], self._angles[1]))
        return ArmCommand(
            joints=joints,
            gripper=1.0,
            gripper_closed=False,
            target=self.arm.forward(joints),
            reachable=True,
            engaged=engaged,
            timestamp=timestamp,
            joint3=self._angles[2],
            meta={},
        )

    def home_command(self, timestamp: float) -> ArmCommand:
        """The safe pose sent when the operator has gone for good.

        Zero on both angles, which is an arm hanging at rest - the pose the
        operator's own body sits in, and the robot's own zero.
        """
        joints = self.arm.clamp_joints(JointAngles(0.0, 0.0))
        self._angles = (joints.joint1, joints.joint2, 0.0)
        self._limit1.reset(joints.joint1)
        self._limit2.reset(joints.joint2)
        self._limit3.reset(0.0)
        self._euro_roll.reset()
        return ArmCommand(
            joints=joints,
            gripper=1.0,
            gripper_closed=False,
            target=self.arm.forward(joints),
            reachable=True,
            engaged=False,
            timestamp=timestamp,
            joint3=0.0,
            meta={"home": 1.0},
        )
