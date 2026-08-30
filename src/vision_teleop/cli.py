"""Command-line entry point.

Every value in :class:`~vision_teleop.config.Config` that an operator plausibly
wants to change between runs is exposed here, so tuning a session never means
editing source. Defaults are chosen for a bench-top SO-101 with 120 mm links.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import tomllib
from pathlib import Path

from .config import ArmBinding, ArmConfig, Config, WorkspaceConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-teleop",
        description=(
            "Teleoperate a 2-DOF robot arm with your hand. Move your hand to move "
            "the tool, pinch to close the gripper, make a fist to clutch out."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="TOML profile of settings; explicit flags still win over it",
    )

    capture = parser.add_argument_group("capture")
    capture.add_argument("--camera", type=int, default=0, help="webcam index")
    capture.add_argument(
        "--depth",
        choices=("mediapipe", "lengths"),
        default="mediapipe",
        dest="depth_model",
        help=(
            "where the depth axis comes from: MediaPipe's estimate, or "
            "trigonometry on limb lengths you measured (see --upper-arm)"
        ),
    )
    capture.add_argument("--width", type=int, default=1280, help="capture width")
    capture.add_argument("--height", type=int, default=720, help="capture height")
    capture.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not horizontally flip the frame (mirroring makes control intuitive)",
    )

    detection = parser.add_argument_group("detection")
    detection.add_argument("--detection-confidence", type=float, default=0.5)
    detection.add_argument("--presence-confidence", type=float, default=0.5)
    detection.add_argument("--tracking-confidence", type=float, default=0.5)
    detection.add_argument(
        "--hand",
        choices=("any", "Left", "Right"),
        default="any",
        help="only accept this hand, so a bystander cannot take over",
    )
    detection.add_argument("--model", default=None, help="path to hand_landmarker.task")
    detection.add_argument(
        "--tracker",
        choices=("hand", "pose"),
        default="hand",
        help=(
            "'hand' maps palm position through inverse kinematics; 'pose' copies "
            "your own shoulder and elbow angles onto the robot"
        ),
    )

    body = parser.add_argument_group("operator's measurements (--depth lengths)")
    body.add_argument("--upper-arm", type=float, default=0.30, dest="upper_arm_m",
                      help="your shoulder-to-elbow length, metres")
    body.add_argument("--forearm", type=float, default=0.26, dest="forearm_m",
                      help="your elbow-to-wrist length, metres")
    body.add_argument("--shoulder-width", type=float, default=0.38, dest="shoulder_width_m",
                      help="shoulder joint to shoulder joint, metres")
    body.add_argument("--torso", type=float, default=0.40, dest="torso_m",
                      help="hip to shoulder up the spine, metres; checks the width above")
    body.add_argument("--standoff", type=float, default=1.5, dest="standoff_m",
                      help="how far you stand from the lens, metres; ignored once calibrated")
    body.add_argument("--calibration", default=None, dest="calibration_path",
                      help="camera intrinsics from tools/calibrate_camera.py; without "
                           "them the lens is inferred and torso_m has to absorb it")

    switches = parser.add_argument_group("which joints are live")
    for number, what in (
        (1, "the shoulder's forward/back swing"),
        (2, "the elbow"),
        (3, "the shoulder's sideways swing"),
    ):
        switches.add_argument(
            f"--joint{number}",
            dest=f"joint{number}_enabled",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=f"let {what} follow you; --no-joint{number} parks it at zero",
        )

    filtering = parser.add_argument_group("filtering")
    filtering.add_argument(
        "--landmark-smoothing",
        type=float,
        default=0.4,
        help="landmark EMA factor; lower is smoother and laggier",
    )
    filtering.add_argument(
        "--euro-min-cutoff",
        type=float,
        default=1.0,
        help="One Euro cutoff at rest; lower kills more jitter",
    )
    filtering.add_argument(
        "--euro-beta",
        type=float,
        default=0.02,
        help="One Euro speed coefficient; higher cuts lag when moving fast",
    )
    filtering.add_argument("--deadband", type=float, default=0.002, help="target dead band, metres")
    filtering.add_argument(
        "--max-joint-speed",
        type=float,
        default=2.5,
        help="ceiling on commanded joint speed, rad/s",
    )

    arm = parser.add_argument_group("arm geometry")
    arm.add_argument("--link1", type=float, default=0.12, help="length of link 1, metres")
    arm.add_argument("--link2", type=float, default=0.12, help="length of link 2, metres")
    arm.add_argument("--elbow", choices=("up", "down"), default="up", help="IK branch")
    arm.add_argument(
        "--joint1-limits",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(-110.0, 110.0),
        help="joint 1 travel in degrees; set these to the real robot's own limits",
    )
    arm.add_argument(
        "--joint3-limits",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(-90.0, 90.0),
        help="sideways shoulder travel in degrees, used by the body tracker",
    )
    arm.add_argument(
        "--joint2-limits",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(-150.0, 150.0),
        help="joint 2 travel in degrees; set these to the real robot's own limits",
    )
    arm.add_argument(
        "--workspace",
        type=float,
        nargs=4,
        metavar=("X_MIN", "X_MAX", "Z_MIN", "Z_MAX"),
        default=(0.12, 0.22, -0.05, 0.09),
        help="workspace rectangle in metres",
    )
    arm.add_argument(
        "--home",
        type=float,
        nargs=2,
        metavar=("J1", "J2"),
        default=(1.4, -2.4),
        help="parked pose in radians",
    )

    mapping = parser.add_argument_group("mapping")
    mapping.add_argument(
        "--input-region",
        type=float,
        nargs=4,
        metavar=("U_MIN", "V_MIN", "U_MAX", "V_MAX"),
        default=(0.2, 0.15, 0.8, 0.85),
        help="live sub-rectangle of the frame, normalised",
    )
    mapping.add_argument("--invert-x", action="store_true", help="flip the reach axis")
    mapping.add_argument(
        "--pinch-closed",
        type=float,
        default=0.35,
        help="pinch distance in palm widths that reads as fully closed",
    )
    mapping.add_argument("--pinch-open", type=float, default=1.05)
    mapping.add_argument(
        "--no-clutch",
        action="store_true",
        help="disable fist-to-clutch (the arm then follows even a closed hand)",
    )
    mapping.add_argument("--fist-threshold", type=float, default=0.55)
    mapping.add_argument(
        "--engage-frames",
        type=int,
        default=5,
        help="frames of solid tracking before commands start flowing",
    )
    mapping.add_argument(
        "--hand-loss-timeout",
        type=float,
        default=0.7,
        help="seconds without a hand before the arm parks itself",
    )
    mapping.add_argument("--command-rate", type=float, default=30.0, help="writes per second")
    mapping.add_argument(
        "--start-disengaged",
        action="store_true",
        help="begin with commands held; press space to engage",
    )

    robot = parser.add_argument_group("robot")
    robot.add_argument(
        "--backend",
        choices=("mock", "lerobot", "ros2"),
        default="mock",
        help="mock prints commands; lerobot drives a follower arm",
    )
    robot.add_argument(
        "--robot-type",
        default="so101_follower",
        help="LeRobot robot type (so101_follower, so100_follower, koch_follower)",
    )
    robot.add_argument("--port", default=None, help="follower serial port, e.g. /dev/ttyACM0")
    robot.add_argument("--robot-id", default="vision_teleop", help="LeRobot calibration id")
    robot.add_argument(
        "--no-calibrate",
        action="store_true",
        help="skip LeRobot's calibration prompt on connect",
    )
    robot.add_argument(
        "--max-relative-target",
        type=float,
        default=12.0,
        help="LeRobot per-step safety cap in degrees; 0 disables it",
    )
    robot.add_argument("--joint1-motor", default="shoulder_lift")
    robot.add_argument("--joint2-motor", default="elbow_flex")
    robot.add_argument("--gripper-motor", default="gripper")
    robot.add_argument(
        "--fixed-motor",
        action="append",
        default=None,
        metavar="NAME=DEG",
        help="hold a joint at a fixed angle for the session; repeatable",
    )
    robot.add_argument(
        "--arm",
        action="append",
        default=None,
        metavar="HAND:J1,J2,GRIP[,MIRROR]",
        help=(
            "bind one tracked hand to a set of robot joints, e.g. "
            "'Left:openarm_left_joint1,openarm_left_joint4,"
            "openarm_left_finger_joint1,openarm_left_finger_joint2'. "
            "Repeat for a bimanual robot; omit for a single arm."
        ),
    )
    robot.add_argument(
        "--gripper-mirror-motor",
        default=None,
        help="second jaw of a symmetric gripper, driven to the negated opening (ROS 2)",
    )
    robot.add_argument("--gripper-min", type=float, default=2.0, help="closed, follower units")
    robot.add_argument("--gripper-max", type=float, default=45.0, help="open, follower units")
    robot.add_argument("--joint1-offset", type=float, default=0.0, help="degrees added to joint 1")
    robot.add_argument("--joint2-offset", type=float, default=0.0, help="degrees added to joint 2")
    robot.add_argument("--invert-joint1", action="store_true")
    robot.add_argument("--invert-joint2", action="store_true")

    output = parser.add_argument_group("output")
    output.add_argument("--no-overlay", action="store_true", help="skip the operator overlay")
    output.add_argument(
        "--headless",
        action="store_true",
        help="run without a window (no keyboard controls)",
    )
    output.add_argument("--record", default=None, help="write every command to this CSV")
    output.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )

    return parser


def apply_config_file(parser: argparse.ArgumentParser, path: Path) -> None:
    """Load a TOML profile into ``parser`` as new defaults.

    Keys are the long flag names with dashes as underscores, so ``--link1``
    is ``link1`` and ``--no-mirror`` is ``no_mirror = true``. Feeding them in
    as defaults rather than merging afterwards is what makes precedence fall
    out for free: argparse already prefers an explicit flag to a default, so
    a profile sets the session and a flag overrides it for one run.
    """
    with path.open("rb") as handle:
        values = tomllib.load(handle)

    # A typo in a profile must not silently leave the default in place - that
    # is a wrong workspace or joint limit reaching an arm without a warning.
    known = {action.dest for action in parser._actions}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"{path}: unknown setting(s): {', '.join(unknown)}")
    # ponytail: TOML lists arrive as lists, argparse nargs produces lists too.
    parser.set_defaults(**values)


def _parse_fixed_motors(specs: list[str] | None) -> dict[str, float] | None:
    """Parse ``--fixed-motor NAME=DEGREES`` values, or ``None`` if unset.

    ``None`` and an empty dict mean different things: unset keeps the config
    default, while an explicit empty set drives nothing extra.
    """
    if specs is None:
        return None
    fixed: dict[str, float] = {}
    for spec in specs:
        name, separator, value = spec.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"--fixed-motor wants NAME=DEGREES, got '{spec}'")
        fixed[name.strip()] = float(value)
    return fixed


def _parse_arm(spec: str) -> ArmBinding:
    """Parse one ``--arm HAND:J1,J2,GRIP[,MIRROR]`` value.

    A joint name may be prefixed with ``-`` to say it turns against the
    model's sense, which is how a mirrored left arm is described:
    ``Left:-openarm_left_joint1,openarm_left_joint4,...``

    The first field may name two joints joined by ``+``: the shoulder's
    forward/back swing and its sideways one, e.g. ``-joint1+joint2``. The
    sideways joint is driven only by the body tracker, which is the only one
    that can measure it.
    """
    hand, separator, joints = spec.partition(":")
    if not separator:
        raise ValueError(f"--arm wants HAND:J1,J2,GRIP[,MIRROR], got '{spec}'")
    names = [name.strip() for name in joints.split(",") if name.strip()]
    if len(names) not in (3, 4):
        raise ValueError(
            f"--arm '{spec}' needs three or four joint names "
            "(joint 1, joint 2, gripper, and optionally the opposing jaw)"
        )

    def sign(name: str) -> tuple[str, bool]:
        return (name[1:].strip(), True) if name.startswith("-") else (name, False)

    shoulder = names[0].split("+")
    if len(shoulder) > 2:
        raise ValueError(f"--arm '{spec}' names more than two shoulder joints")
    joint1, invert1 = sign(shoulder[0])
    joint3, invert3 = sign(shoulder[1]) if len(shoulder) == 2 else (None, False)
    joint2, invert2 = sign(names[1])
    if not joint1 or not joint2 or (len(shoulder) == 2 and not joint3):
        raise ValueError(f"--arm '{spec}' has an empty joint name")
    return ArmBinding(
        hand.strip(), joint1, joint2, *names[2:],
        invert1=invert1, invert2=invert2,
        joint3=joint3, invert3=invert3,
    )


def config_from_args(args: argparse.Namespace) -> Config:
    """Translate parsed arguments into a validated :class:`Config`."""
    x_min, x_max, z_min, z_max = args.workspace
    arms = tuple(_parse_arm(item) for item in (args.arm or ()))
    fixed = _parse_fixed_motors(args.fixed_motor)

    return Config(
        camera_index=args.camera,
        depth_model=args.depth_model,
        upper_arm_m=args.upper_arm_m,
        forearm_m=args.forearm_m,
        shoulder_width_m=args.shoulder_width_m,
        torso_m=args.torso_m,
        standoff_m=args.standoff_m,
        calibration_path=args.calibration_path,
        joint1_enabled=args.joint1_enabled,
        joint2_enabled=args.joint2_enabled,
        joint3_enabled=args.joint3_enabled,
        frame_width=args.width,
        frame_height=args.height,
        mirror=not args.no_mirror,
        min_detection_confidence=args.detection_confidence,
        min_presence_confidence=args.presence_confidence,
        min_tracking_confidence=args.tracking_confidence,
        handedness=args.hand,
        model_path=args.model,
        tracker=args.tracker,
        landmark_smoothing=args.landmark_smoothing,
        euro_min_cutoff=args.euro_min_cutoff,
        euro_beta=args.euro_beta,
        target_deadband=args.deadband,
        max_joint_speed=args.max_joint_speed,
        input_region=tuple(args.input_region),
        invert_x=args.invert_x,
        pinch_closed=args.pinch_closed,
        pinch_open=args.pinch_open,
        fist_clutch=not args.no_clutch,
        fist_threshold=args.fist_threshold,
        engage_frames=args.engage_frames,
        hand_loss_timeout=args.hand_loss_timeout,
        command_rate=args.command_rate,
        start_engaged=not args.start_disengaged,
        backend=args.backend,
        robot_type=args.robot_type,
        port=args.port,
        robot_id=args.robot_id,
        calibrate=not args.no_calibrate,
        max_relative_target=args.max_relative_target if args.max_relative_target > 0 else None,
        joint1_motor=args.joint1_motor,
        joint2_motor=args.joint2_motor,
        gripper_motor=args.gripper_motor,
        gripper_mirror_motor=args.gripper_mirror_motor,
        arms=arms,
        **({"fixed_motors": fixed} if fixed is not None else {}),
        gripper_min=args.gripper_min,
        gripper_max=args.gripper_max,
        joint1_offset_deg=args.joint1_offset,
        joint2_offset_deg=args.joint2_offset,
        invert_joint1=args.invert_joint1,
        invert_joint2=args.invert_joint2,
        show_overlay=not args.no_overlay,
        headless=args.headless,
        record_path=args.record,
        log_level=args.log_level,
        arm=ArmConfig(
            joint1_min=math.radians(args.joint1_limits[0]),
            joint1_max=math.radians(args.joint1_limits[1]),
            joint3_min=math.radians(args.joint3_limits[0]),
            joint3_max=math.radians(args.joint3_limits[1]),
            joint2_min=math.radians(args.joint2_limits[0]),
            joint2_max=math.radians(args.joint2_limits[1]),
            link1=args.link1,
            link2=args.link2,
            elbow=args.elbow,
            home=(args.home[0], args.home[1]),
        ),
        workspace=WorkspaceConfig(x_min=x_min, x_max=x_max, z_min=z_min, z_max=z_max),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is not None:
        try:
            apply_config_file(parser, args.config)
        except (OSError, ValueError) as exc:
            print(f"vision-teleop: {exc}", file=sys.stderr)
            return 2
        args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        config = config_from_args(args)
    except ValueError as exc:
        print(f"vision-teleop: {exc}", file=sys.stderr)
        return 2

    if config.backend == "lerobot" and not config.port:
        print(
            "vision-teleop: --backend lerobot needs --port (e.g. --port /dev/ttyACM0).\n"
            "               Run with --backend mock to try the pipeline without hardware.",
            file=sys.stderr,
        )
        return 2

    from .app import run

    return run(config)
