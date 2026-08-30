"""Camera capture, the render loop, and orderly shutdown.

Thin by design: the interesting behaviour is in :mod:`vision_teleop.session`
and :mod:`vision_teleop.mapping`. What lives here is the webcam, the MediaPipe
call, the window, and the guarantee that the arm is parked and the backend
closed however the loop ends - a raised exception, a lost camera, or Ctrl-C.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace

from .backends import make_backend
from .backends.base import ArmBackend, BackendError
from .config import ROBOT_NAME, ArmBinding, Config
from .lengths import Intrinsics, LengthDepth
from .hand import extract_landmarks
from .mapping import HandMapper, PoseMapper
from .pose import extract_image_landmarks, extract_pose, opposite_side
from .session import TeleopSession, TeleopState
from .tracker import HandTracker, PoseTracker

logger = logging.getLogger(__name__)

QUIT_KEYS = (ord("q"), 27)      # q, Esc
ENGAGE_KEY = ord(" ")
FPS_SMOOTHING = 0.9


def run(config: Config) -> int:
    """Run a teleoperation session. Returns a process exit code."""
    import cv2

    try:
        arms = _connect_arms(config)
    except BackendError as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - surfaced to the operator as a message
        logger.error("Could not connect to the arm: %s", exc)
        return 2

    capture = cv2.VideoCapture(config.camera_index)
    if not capture.isOpened():
        logger.error(
            "Could not open camera index %d. Another application may be using it; "
            "try --camera 1.",
            config.camera_index,
        )
        for arm in arms:
            arm.backend.disconnect()
        return 2

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    tracker_cls = PoseTracker if config.tracker == "pose" else HandTracker
    try:
        with tracker_cls(config) as tracker:
            _loop(config, capture, tracker, arms)
    except KeyboardInterrupt:
        logger.info("Interrupted")
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        _shutdown(config, capture, arms)

    return 0


def window_title(config: Config) -> str:
    """What the camera window calls itself.

    Named after what is actually running: a window headed "hand tracking"
    while the body tracker drives the arms is the sort of thing that costs an
    hour of debugging the wrong half of the pipeline.
    """
    if config.window_title:
        return config.window_title
    tracker = "body tracking" if config.tracker == "pose" else "hand tracking"
    return f"{ROBOT_NAME}: {tracker}"


@dataclass(slots=True)
class _Arm:
    """One tracked hand, the session it drives, and where that session sends."""

    binding: ArmBinding
    session: TeleopSession
    backend: ArmBackend


def _connect_arms(config: Config) -> list[_Arm]:
    """Build and connect one session and backend per arm binding.

    The ROS 2 backends share a single node: a bimanual robot is two publishers
    of disjoint joint sets, not two ROS graphs.
    """
    arms: list[_Arm] = []
    shared_node = None
    for binding in config.arms:
        backend = make_backend(config, binding=binding, node=shared_node)
        backend.connect()
        shared_node = getattr(backend, "node", None) or shared_node
        # Each session filters for its own hand, so a hand of the wrong
        # handedness reads to it exactly like no hand at all.
        session_config = replace(
            config,
            handedness=binding.hand,
            arms=(binding,),
            # One CSV per arm: both sessions opening the same path truncated
            # each other's recording, and a bimanual session recorded nothing.
            record_path=(
                _per_arm_path(config.record_path, binding.hand) if config.record_path else None
            ),
        )
        if config.tracker == "pose":
            # The body tracker reports one skeleton with both arms on it, so
            # the mapper picks its own side rather than the session filtering
            # by handedness.
            mapper = PoseMapper(session_config, side=_tracked_side(config, binding.hand))
        else:
            mapper = HandMapper(session_config)
        arms.append(
            _Arm(binding, TeleopSession(session_config, backend, mapper=mapper), backend)
        )
    return arms


def _per_arm_path(path: str, hand: str) -> str:
    """``run.csv`` and hand ``Left`` becomes ``run.Left.csv``."""
    from pathlib import Path

    p = Path(path)
    return str(p.with_name(f"{p.stem}.{hand}{p.suffix}"))


def _tracked_side(config: Config, side: str) -> str:
    """Which anatomical side to read for an arm bound to ``side``.

    The frame is flipped before detection so the operator sees themselves as
    in a mirror, which makes the control intuitive - but it also hands
    MediaPipe a mirrored body, and it labels the arms accordingly. Undoing
    that here is what keeps the operator's right arm driving the robot's right
    arm. Confirmed against a recorded session: mirrored "Left" tracks the same
    angles as unmirrored "Right", frame for frame.
    """
    return opposite_side(side) if config.mirror else side


def _hand_for(
    hands: list[tuple[list[tuple[float, float, float]], str]],
    wanted: str,
) -> tuple[list[tuple[float, float, float]] | None, str]:
    """Pick the tracked hand a binding wants, or ``(None, "")`` if absent.

    A single-arm session asks for "any" and takes whichever hand came first.
    """
    for landmarks, handedness in hands:
        if wanted == "any" or handedness == wanted:
            return landmarks, handedness
    return None, ""


def _loop(
    config: Config,
    capture,
    tracker: HandTracker,
    arms: list[_Arm],
) -> None:
    """The per-frame loop: capture, detect, command, draw."""
    import cv2

    from . import overlay as ui

    # Rebuilding depth from measured limb lengths needs the frame's aspect to
    # put normalised y back into x's units, and it remembers the previous
    # frame to settle the near/far ambiguity.
    lengths = (
        LengthDepth(
            config,
            aspect=config.frame_width / max(config.frame_height, 1),
            intrinsics=_intrinsics(config),
        )
        if config.depth_model == "lengths"
        else None
    )

    start = time.monotonic()
    fps = 0.0
    previous = start
    consecutive_read_failures = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            consecutive_read_failures += 1
            # One dropped frame is normal; a run of them means the camera is
            # gone, and holding the arm's last pose forever is not acceptable.
            if consecutive_read_failures >= 30:
                raise RuntimeError("Camera stopped delivering frames")
            continue
        consecutive_read_failures = 0

        if config.mirror:
            frame = cv2.flip(frame, 1)

        now = time.monotonic()
        dt = now - previous
        previous = now
        if dt > 0:
            fps = FPS_SMOOTHING * fps + (1.0 - FPS_SMOOTHING) * (1.0 / dt) if fps else 1.0 / dt

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detection = tracker.detect(rgb, int((now - start) * 1000))

        results = []
        image_landmarks = None
        if config.tracker == "pose":
            # One skeleton feeds every arm; each mapper takes its own side off it.
            image_landmarks = extract_image_landmarks(detection)
            world = extract_pose(detection)
            if lengths is not None:
                # Trigonometry on lengths the operator measured, in place of
                # MediaPipe's guess. Falls back to the guess on a frame it
                # cannot solve.
                world = lengths.world(image_landmarks) or world
            for arm in arms:
                results.append(arm.session.process(world, now))
        else:
            hands = extract_landmarks(detection)
            if config.mirror:
                hands = [(points, opposite_side(label)) for points, label in hands]
            for arm in arms:
                landmarks, handedness = _hand_for(hands, arm.binding.hand)
                results.append(arm.session.process(landmarks, now, handedness))

        if config.show_overlay and not config.headless:
            _draw(ui, frame, config, arms, results, fps, image_landmarks)
            cv2.imshow(window_title(config), frame)

            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break
            if key == ENGAGE_KEY:
                for arm in arms:
                    arm.session.toggle_engaged()
        elif config.headless:
            # Nothing to poll for input, so yield instead of spinning.
            time.sleep(0.001)


def _intrinsics(config: Config) -> Intrinsics | None:
    """Load the camera calibration named by the config, if there is one.

    A bad or missing file is fatal rather than a warning: the operator asked
    for measured optics, and quietly falling back to the inferred lens would
    reconstruct a body at a scale they did not choose and had no way to see.
    """
    if not config.calibration_path:
        logger.info(
            "No camera calibration - the lens will be inferred, so torso_m is "
            "carrying the focal length as well as your trunk. "
            "tools/calibrate_camera.py separates them."
        )
        return None

    intrinsics = Intrinsics.load(config.calibration_path)
    if (intrinsics.width, intrinsics.height) != (config.frame_width, config.frame_height):
        # cx and cy are pixel positions, so they do not survive a resolution
        # change. Scaling them is only valid if the sensor crop is unchanged
        # too, which is not knowable from here.
        logger.warning(
            "Calibration was measured at %dx%d but capture is %dx%d. The principal "
            "point is in the wrong place; re-run tools/calibrate_camera.py at the "
            "resolution you teleoperate at.",
            intrinsics.width,
            intrinsics.height,
            config.frame_width,
            config.frame_height,
        )
    logger.info(
        "Camera calibrated: fx %.1f, fy %.1f px. The trunk now measures your "
        "distance instead of the lens, so standoff_m is unused.",
        intrinsics.fx,
        intrinsics.fy,
    )
    return intrinsics


def _draw(
    ui,
    frame,
    config: Config,
    arms: list[_Arm],
    results,
    fps: float,
    body=None,
) -> None:
    """Compose the operator overlay for one frame, one panel per arm.

    The two trackers get different overlays because they measure different
    things. Drawing the hand path's furniture over a body session - an input
    region nothing reads, a gripper bar for jaws that never move, a scale
    drawing of a two-link arm that no inverse kinematics produced - is an
    overlay that lies about which half of the pipeline is running.
    """
    pose = config.tracker == "pose"
    any_tracked = any(result.hand is not None for result in results)

    if body is not None:
        # Drawn from the image landmarks rather than the session's, because on
        # the body path the sessions carry angles, not points.
        ui.draw_pose(frame, body)

    if not pose:
        ui.draw_input_region(
            frame,
            config,
            inside=any(
                arm.session.mapper.stats.in_region
                for arm, result in zip(arms, results, strict=True)
                if result.hand is not None
            )
            or not any_tracked,
        )

    for slot, (arm, result) in enumerate(zip(arms, results, strict=True)):
        if result.command is None:
            continue
        if pose:
            ui.draw_joint_panel(
                frame, result.command, config, slot=slot, label=f"{arm.binding.hand} arm"
            )
            continue
        if result.landmarks is not None:
            ui.draw_landmarks(frame, result.landmarks)
        palm = getattr(result.hand, "palm", None)
        if palm is not None:
            ui.draw_palm_marker(frame, palm, result.state is TeleopState.ENGAGED)
        ui.draw_arm_panel(frame, arm.session.mapper.arm, result.command, config, slot=slot)

    # The gripper bar and the readout follow the first arm that has a command,
    # so a bimanual rig does not stack two identical-looking columns.
    primary = next((r for r in results if r.command is not None), results[0])
    if primary.command is not None and not pose:
        ui.draw_gripper_bar(frame, primary.command.gripper, primary.command.gripper_closed)

    ui.draw_status(
        frame,
        primary.command,
        fps=fps,
        backend=arms[0].backend.name,
        tracked=any_tracked,
        clutched=any(result.clutched for result in results),
        engaged=any(
            arm.session.user_engaged and result.state is TeleopState.ENGAGED
            for arm, result in zip(arms, results, strict=True)
        ),
        body=pose,
    )


def _shutdown(config: Config, capture, arms: list[_Arm]) -> None:
    """Park the arm, then release the camera, window and backend.

    Ordering matters: the arm is parked while the backend is still up, and each
    step is guarded so a failure in one does not strand the others.
    """
    import cv2

    for arm in arms:
        try:
            if arm.backend.is_connected:
                arm.backend.send(arm.session.mapper.home_command(time.monotonic()))
                logger.info("%s arm parked at home pose", arm.binding.hand)
        except Exception as exc:  # noqa: BLE001 - best-effort park on the way out
            logger.warning("Could not park the %s arm: %s", arm.binding.hand, exc)
        arm.session.close()

    # Disconnect after every arm is parked: the ROS backends share a node, and
    # the first disconnect tears it down.
    for arm in arms:
        try:
            arm.backend.disconnect()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Backend did not disconnect cleanly: %s", exc)

    capture.release()
    if not config.headless:
        cv2.destroyAllWindows()

    total = sum(arm.session.commands_sent for arm in arms)
    logger.info("Session ended after %d commands", total)
