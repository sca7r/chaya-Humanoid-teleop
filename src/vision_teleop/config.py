"""Runtime configuration for the teleoperation pipeline.

Every tunable number in the project lives here, so no other module carries a
magic constant. :class:`Config` is assembled from CLI arguments in
:mod:`vision_teleop.cli` and validated on construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The robot this drives. It stands behind a person and does what their arms do,
# a step behind and never leading, which is what its name means in Hindi.
ROBOT_NAME = "Chhaya"

# ---------------------------------------------------------------------------
# MediaPipe hand-landmark topology (21-point model)
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

FINGER_CHAINS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),       # thumb
    (0, 5, 6, 7, 8),       # index
    (0, 9, 10, 11, 12),    # middle
    (0, 13, 14, 15, 16),   # ring
    (0, 17, 18, 19, 20),   # pinky
)
PALM_LANDMARKS = (WRIST, 1, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
# Fingertip / MCP pairs used for the curl-based fist score (thumb excluded: it
# folds across the palm rather than curling towards its own knuckle).
CURL_PAIRS = (
    (INDEX_TIP, INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_MCP),
    (RING_TIP, RING_MCP),
    (PINKY_TIP, PINKY_MCP),
)

# Body-landmark topology (33-point model), as the few bones worth drawing:
# the arms the robot copies, plus the torso the angles are measured against.
POSE_EDGES: tuple[tuple[int, int], ...] = (
    (11, 13), (13, 15),      # left upper arm, left forearm
    (12, 14), (14, 16),      # right upper arm, right forearm
    (11, 12),                # shoulders
    (11, 23), (12, 24),      # trunk sides
    (23, 24),                # hips
)
POSE_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24)

# ---------------------------------------------------------------------------
# Colour palette (BGR, because OpenCV uses BGR ordering)
# ---------------------------------------------------------------------------
WHITE = (255, 255, 255)
GREY = (140, 140, 140)
DIM = (70, 70, 70)
CYAN = (255, 220, 80)
AMBER = (40, 170, 255)
GREEN = (110, 220, 120)
RED = (60, 60, 255)

# Default download location for the MediaPipe hand-landmarker model.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
# Body tracking. The "lite" model is the one to use: measured against a photo
# of a person with provably straight arms, "full" and "heavy" report the elbow
# just as wrongly (29 and 28 degrees of flexion against a true 0), and "heavy"
# costs 212 ms a frame to do it. See vision_teleop.pose for the numbers.
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
# The float16 model is ~6 MB; anything far smaller indicates a bad download.
MODEL_MIN_BYTES = 1_000_000


@dataclass(slots=True)
class ArmConfig:
    """Geometry and joint limits of the 2-DOF planar arm being driven.

    The arm is modelled as two links rotating in a single vertical plane:
    ``joint1`` lifts link 1 away from the +x axis, ``joint2`` is the relative
    elbow angle between link 1 and link 2. Lengths are in metres and angles in
    radians throughout the control path; conversion to whatever units a backend
    wants happens in the backend.
    """

    link1: float = 0.12
    link2: float = 0.12

    # Joint limits (radians), applied after inverse kinematics.
    joint1_min: float = -1.92    # ~-110 deg
    joint1_max: float = 1.92     # ~+110 deg
    joint2_min: float = -2.62    # ~-150 deg
    joint2_max: float = 2.62     # ~+150 deg

    # Sideways swing of the shoulder, driven only by the body tracker. Left
    # generous: it is clamped again by the robot's own URDF limits.
    joint3_min: float = -1.57
    joint3_max: float = 1.57

    # Elbow branch of the IK solution: "up" or "down".
    elbow: str = "up"

    # Pose the arm is commanded to when teleop disengages, as (joint1, joint2).
    # Tucked in and on the same elbow-up branch as the working poses, so parking
    # does not swing the elbow through the other solution to get there.
    home: tuple[float, float] = (1.4, -2.4)

    def __post_init__(self) -> None:
        if self.link1 <= 0 or self.link2 <= 0:
            raise ValueError("link lengths must be positive")
        if self.joint1_min >= self.joint1_max:
            raise ValueError("joint1_min must be < joint1_max")
        if self.joint2_min >= self.joint2_max:
            raise ValueError("joint2_min must be < joint2_max")
        if self.elbow not in ("up", "down"):
            raise ValueError("elbow must be 'up' or 'down'")


@dataclass(slots=True)
class WorkspaceConfig:
    """The rectangle of arm-plane coordinates the camera view maps onto.

    ``x`` is reach away from the base, ``z`` is height above it, both in metres.
    The rectangle is intersected with the arm's reachable annulus at runtime, so
    a generous rectangle is safe: unreachable targets are pulled to the nearest
    reachable point rather than rejected.

    The defaults were chosen by sweeping a grid over the box for the default
    120 mm links: every point in it is reachable without clamping, with joint 1
    between about 7 and 88 degrees and joint 2 between -120 and -16, all well
    inside the default limits. Move the box closer to the base and the elbow
    has to fold past its limit; push it further out and the arm straightens
    into its singularity.
    """

    x_min: float = 0.12
    x_max: float = 0.22
    z_min: float = -0.05
    z_max: float = 0.09

    def __post_init__(self) -> None:
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be < x_max")
        if self.z_min >= self.z_max:
            raise ValueError("z_min must be < z_max")


@dataclass(slots=True, frozen=True)
class ArmBinding:
    """Which robot joints one tracked hand drives.

    Bimanual teleoperation is two independent 2-DOF arms that happen to share a
    camera: the left hand drives one set of joints, the right hand another. A
    binding is that pairing, and the number of bindings is also the number of
    hands the tracker is asked to find.
    """

    hand: str                          # "Left", "Right", or "any" for one arm
    joint1: str                        # driven by IK joint 1
    joint2: str                        # driven by IK joint 2
    gripper: str                       # driven by the pinch
    gripper_mirror: str | None = None  # opposing jaw, if the gripper has two
    # A mirrored pair of arms is the normal case, not an exception: the left
    # and right shoulders of a humanoid turn about opposite axes, so the same
    # commanded angle swings one forwards and the other backwards. These say
    # which joints of THIS arm run against the model's sense.
    invert1: bool = False
    invert2: bool = False
    # The sideways swing of the shoulder, driven only by the body tracker.
    joint3: str | None = None
    invert3: bool = False

    def __post_init__(self) -> None:
        if self.hand not in ("any", "Left", "Right"):
            raise ValueError("binding hand must be 'any', 'Left' or 'Right'")


@dataclass(slots=True)
class Config:
    """Top-level configuration for the teleoperation session."""

    # --- Capture ---------------------------------------------------------
    camera_index: int = 0
    # Where the third dimension comes from: MediaPipe's estimate, or
    # trigonometry on limb lengths measured with a tape.
    depth_model: str = "mediapipe"   # "mediapipe" | "lengths"
    frame_width: int = 1280
    frame_height: int = 720
    mirror: bool = True
    # Left empty, the window names itself after the robot and the tracker that
    # is actually running, so the title cannot claim hand tracking while the
    # body tracker is on.
    window_title: str = ""

    # --- Detection -------------------------------------------------------
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    handedness: str = "any"          # "any" | "Left" | "Right"

    # --- Model -----------------------------------------------------------
    tracker: str = "hand"            # "hand" | "pose"
    model_url: str = MODEL_URL
    pose_model_url: str = POSE_MODEL_URL
    model_path: str | None = None    # resolved lazily when left as None
    download_timeout: float = 60.0
    download_retries: int = 3

    # --- The operator's own measurements, in metres ----------------------
    # Only read by depth_model = "lengths". Measure them once with a tape:
    # shoulder joint to elbow, elbow to wrist, and shoulder joint to shoulder
    # joint across the back. ``standoff`` is how far you stand from the lens.
    upper_arm_m: float = 0.30
    forearm_m: float = 0.26
    shoulder_width_m: float = 0.38
    # Hip to shoulder, straight up the spine. This is the RULER: it sets the
    # scale that turns image measurements into metres, because a vertical
    # segment keeps its length when the operator turns, and the shoulders do
    # not. shoulder_width_m is then only a cross-check on it.
    torso_m: float = 0.40
    # Only read when the lens has NOT been calibrated. With a calibration file
    # the trunk solves the distance every frame instead, and this is ignored.
    standoff_m: float = 1.5
    # A camera calibration from tools/calibrate_camera.py. Without one the lens
    # is inferred, which makes torso_m carry the focal length as well as the
    # trunk; with one, each number means only itself.
    calibration_path: str | None = None

    # --- Which joints are live -------------------------------------------
    # Switching a joint off parks it at zero rather than dropping it from the
    # message, so the robot holds a definite pose instead of a stale one.
    # joint1 is the shoulder's forward/back swing, joint2 the elbow, joint3
    # the shoulder's sideways swing.
    joint1_enabled: bool = True
    joint2_enabled: bool = True
    joint3_enabled: bool = True

    # --- Filtering -------------------------------------------------------
    # Exponential smoothing applied to raw landmarks (lower = more lag).
    landmark_smoothing: float = 0.4
    # One Euro filter on the mapped workspace target.
    euro_min_cutoff: float = 1.0
    euro_beta: float = 0.02
    euro_d_cutoff: float = 1.0
    # Targets moving less than this (metres) are treated as stationary.
    target_deadband: float = 0.002
    # Maximum commanded joint speed (rad/s), enforced per joint per frame.
    max_joint_speed: float = 2.5

    # --- Hand to workspace mapping ---------------------------------------
    # Sub-rectangle of the frame that maps onto the full workspace, given as
    # (u_min, v_min, u_max, v_max) in normalised image coordinates. Shrinking
    # it means less hand travel per unit of arm travel.
    input_region: tuple[float, float, float, float] = (0.2, 0.15, 0.8, 0.85)
    invert_x: bool = False

    # --- Gripper ---------------------------------------------------------
    # Pinch distance (thumb tip to index tip, in palm widths) at which the
    # gripper reads fully closed / fully open.
    pinch_closed: float = 0.35
    pinch_open: float = 1.05
    # Schmitt-trigger thresholds on the normalised [0, 1] opening, used for the
    # discrete open/close state shown in the HUD and logged with each command.
    grip_close_below: float = 0.35
    grip_open_above: float = 0.55
    gripper_smoothing: float = 0.35

    # --- Engagement / safety ---------------------------------------------
    # Consecutive frames of a tracked hand needed before commands are sent.
    engage_frames: int = 5
    # A closed fist means "clutch out": the arm holds its last pose so you can
    # reposition your hand, the way lifting a mouse re-centres the cursor.
    fist_clutch: bool = True
    fist_threshold: float = 0.55
    # Seconds a hand may be missing before the arm is sent home.
    hand_loss_timeout: float = 0.7
    # Commands per second sent to the backend (frames are still processed at
    # full rate; this only throttles the writes).
    command_rate: float = 30.0
    start_engaged: bool = True

    # --- Backend ---------------------------------------------------------
    backend: str = "mock"            # "mock" | "lerobot" | "ros2"
    # LeRobot follower settings.
    robot_type: str = "so101_follower"
    port: str | None = None
    robot_id: str = "vision_teleop"
    calibrate: bool = True
    max_relative_target: float | None = 12.0
    # Which follower motors the two planar joints drive, and the gripper motor.
    joint1_motor: str = "shoulder_lift"
    joint2_motor: str = "elbow_flex"
    gripper_motor: str = "gripper"
    # Second jaw of a symmetric gripper, driven to the negated opening. Only
    # the ROS 2 backend uses it; LeRobot's grippers are a single motor.
    gripper_mirror_motor: str | None = None
    # Motors held at a fixed angle (degrees) for the duration of the session.
    fixed_motors: dict[str, float] = field(
        default_factory=lambda: {"shoulder_pan": 0.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
    )
    # Gripper travel in the follower's own units (LeRobot normalises the SO-1xx
    # gripper to 0-100, where 0 is closed).
    gripper_min: float = 2.0
    gripper_max: float = 45.0
    # Degrees added to each planar joint before it is sent, to line the model's
    # zero up with the follower's zero.
    joint1_offset_deg: float = 0.0
    joint2_offset_deg: float = 0.0
    invert_joint1: bool = False
    invert_joint2: bool = False

    # --- Presentation ----------------------------------------------------
    show_overlay: bool = True
    headless: bool = False
    log_level: str = "INFO"
    record_path: str | None = None   # CSV of every command sent

    # One binding per arm. Left empty, a single binding is built from the
    # joint1_motor / joint2_motor / gripper_motor fields above, so the
    # single-arm CLI keeps working untouched.
    arms: tuple[ArmBinding, ...] = ()

    arm: ArmConfig = field(default_factory=ArmConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)

    def __post_init__(self) -> None:
        if not self.arms:
            self.arms = (
                ArmBinding(
                    hand=self.handedness,
                    joint1=self.joint1_motor,
                    joint2=self.joint2_motor,
                    gripper=self.gripper_motor,
                    gripper_mirror=self.gripper_mirror_motor,
                ),
            )
        hands = [binding.hand for binding in self.arms]
        if len(hands) != len(set(hands)):
            raise ValueError("each arm binding needs a distinct hand")
        if len(self.arms) > 1 and "any" in hands:
            raise ValueError("bimanual bindings must name 'Left' and 'Right', not 'any'")

        for name in (
            "min_detection_confidence",
            "min_presence_confidence",
            "min_tracking_confidence",
            "landmark_smoothing",
            "gripper_smoothing",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

        if self.handedness not in ("any", "Left", "Right"):
            raise ValueError("handedness must be 'any', 'Left' or 'Right'")
        if self.depth_model not in ("mediapipe", "lengths"):
            raise ValueError("depth_model must be 'mediapipe' or 'lengths'")
        for name in ("upper_arm_m", "forearm_m", "shoulder_width_m", "torso_m", "standoff_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.tracker not in ("hand", "pose"):
            raise ValueError("tracker must be 'hand' or 'pose'")
        if self.tracker == "pose" and "any" in hands:
            # A body skeleton carries both arms at once, so each binding has to
            # say which of them it takes; "any" has no meaning here.
            raise ValueError(
                "tracker 'pose' needs each --arm to name 'Left' or 'Right', not 'any'"
            )
        if self.backend not in ("mock", "lerobot", "ros2"):
            raise ValueError("backend must be 'mock', 'lerobot' or 'ros2'")
        if self.pinch_closed >= self.pinch_open:
            raise ValueError("pinch_closed must be < pinch_open")
        if self.grip_close_below >= self.grip_open_above:
            raise ValueError("grip_close_below must be < grip_open_above")
        if self.max_joint_speed <= 0:
            raise ValueError("max_joint_speed must be positive")
        if self.command_rate <= 0:
            raise ValueError("command_rate must be positive")
        if self.engage_frames < 1:
            raise ValueError("engage_frames must be >= 1")
        if self.gripper_min == self.gripper_max:
            raise ValueError("gripper_min and gripper_max must differ")

        u_min, v_min, u_max, v_max = self.input_region
        if not (0.0 <= u_min < u_max <= 1.0 and 0.0 <= v_min < v_max <= 1.0):
            raise ValueError("input_region must be an ordered box inside [0, 1]")
