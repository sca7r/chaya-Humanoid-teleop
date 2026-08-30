"""A hand that exists only in the test suite.

The control path is worth testing without a camera, a model download or a
robot, so this builds MediaPipe-shaped landmark lists arithmetically: 21 points
in normalised image coordinates, laid out like a real hand, with the palm
centre, the pinch gap and the finger curl all controllable. Feed the output to
:class:`~vision_teleop.session.TeleopSession` and the whole pipeline runs.
"""

from __future__ import annotations

from dataclasses import dataclass

Point3 = tuple[float, float, float]

# Knuckle offsets from the palm centre, in palm widths, with the hand upright.
_MCP_OFFSETS = {
    5: (-0.5, -0.35),    # index
    9: (-0.15, -0.42),   # middle
    13: (0.2, -0.38),    # ring
    17: (0.5, -0.28),    # pinky
}
# Finger lengths from knuckle to tip, in palm widths, fully extended.
_FINGER_LENGTH = {5: 1.55, 9: 1.7, 13: 1.55, 17: 1.25}


@dataclass(slots=True)
class SyntheticHand:
    """Parameters of a fake hand.

    ``palm`` is the palm centre in normalised image coordinates, ``width`` the
    index-to-pinky knuckle span in the same units, ``curl`` how folded the
    fingers are (0 extended, 1 fisted) and ``pinch`` the thumb-to-index gap in
    palm widths.
    """

    palm: tuple[float, float] = (0.5, 0.5)
    width: float = 0.12
    curl: float = 0.0
    pinch: float = 1.0

    def landmarks(self) -> list[Point3]:
        """Build the 21-point list."""
        cx, cy = self.palm
        w = self.width
        pts: dict[int, tuple[float, float]] = {}

        # Wrist sits below the palm centre.
        pts[0] = (cx, cy + 0.55 * w)

        for mcp, (ox, oy) in _MCP_OFFSETS.items():
            pts[mcp] = (cx + ox * w, cy + oy * w)

            # A curled finger keeps its knuckle and pulls its tip back towards
            # it, which is what the fist score measures.
            extension = _FINGER_LENGTH[mcp] * (1.0 - 0.75 * self.curl)
            tip = (pts[mcp][0], pts[mcp][1] - extension * w)
            pip = _between(pts[mcp], tip, 1 / 3)
            dip = _between(pts[mcp], tip, 2 / 3)
            pts[mcp + 1] = pip
            pts[mcp + 2] = dip
            pts[mcp + 3] = tip

        # Thumb: CMC/MCP/IP along the left edge, tip placed to realise `pinch`.
        index_tip = pts[8]
        pts[1] = (cx - 0.6 * w, cy + 0.35 * w)
        pts[2] = (cx - 0.85 * w, cy + 0.05 * w)
        pts[3] = (cx - 0.95 * w, cy - 0.25 * w)
        pts[4] = (index_tip[0] - self.pinch * w, index_tip[1])

        return [(pts[i][0], pts[i][1], 0.0) for i in range(21)]


def _between(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


class FakeLandmark:
    """Duck-typed stand-in for a MediaPipe NormalizedLandmark."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


class FakeCategory:
    __slots__ = ("category_name",)

    def __init__(self, name: str) -> None:
        self.category_name = name


class FakeResult:
    """Duck-typed stand-in for a MediaPipe HandLandmarkerResult."""

    __slots__ = ("hand_landmarks", "handedness")

    def __init__(self, points: list[Point3] | None, handedness: str = "Right") -> None:
        if points is None:
            self.hand_landmarks = []
            self.handedness = []
        else:
            self.hand_landmarks = [[FakeLandmark(*p) for p in points]]
            self.handedness = [[FakeCategory(handedness)]]

    @classmethod
    def with_hands(cls, hands: list[tuple[list[Point3], str]]) -> "FakeResult":
        """A result carrying several hands, the way num_hands=2 reports them."""
        result = cls(None)
        result.hand_landmarks = [[FakeLandmark(*p) for p in points] for points, _ in hands]
        result.handedness = [[FakeCategory(label)] for _, label in hands]
        return result


class FakeLeRobot:
    """Duck-typed stand-in for a LeRobot follower.

    Implements exactly the four methods and the one property that
    :class:`~vision_teleop.backends.lerobot_arm.LeRobotArm` touches.
    """

    def __init__(self, motors: tuple[str, ...] | None = None) -> None:
        motors = motors or (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        )
        self.action_features = {f"{m}.pos": float for m in motors}
        self.actions: list[dict[str, float]] = []
        self.connected = False
        self.calibrated_on_connect: bool | None = None

    def connect(self, calibrate: bool = True) -> None:
        self.connected = True
        self.calibrated_on_connect = calibrate

    def disconnect(self) -> None:
        self.connected = False

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if not self.connected:
            raise RuntimeError("send_action before connect")
        self.actions.append(dict(action))
        return dict(action)

    def get_observation(self) -> dict[str, object]:
        last = self.actions[-1] if self.actions else {}
        return {**last, "front": object()}   # a camera value, to be filtered out


class FakePoseLandmark:
    """Duck-typed stand-in for one MediaPipe pose world landmark."""

    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 1.0) -> None:
        self.x, self.y, self.z, self.visibility = x, y, z, visibility


def synthetic_body(
    *,
    elevation_deg: float = 0.0,
    flexion_deg: float = 0.0,
    side: str = "Left",
    lean_deg: float = 0.0,
    visibility: float = 1.0,
    swing_deg: float = 0.0,
    elbow_depth_noise: float = 0.0,
) -> list[FakePoseLandmark]:
    """Build a 33-point skeleton whose arm sits at a known pair of angles.

    Mirrors MediaPipe's world-landmark convention: metres, origin between the
    hips, +y downward. The arm is placed by construction, so a test can assert
    that the measurement recovers the angle that was built in.

    ``swing_deg`` turns the plane the arm moves in: 0 sweeps it sideways across
    the camera, 90 swings it forwards, straight towards the lens. ``elbow_depth_noise``
    displaces the elbow along the depth axis only, which is what MediaPipe
    actually gets wrong.
    """
    import math

    points = [FakePoseLandmark(0.0, 0.0, 0.0, visibility) for _ in range(33)]

    def place(index, x, y, z=0.0):
        # A leaning torso rotates the whole body about the hip origin; the
        # measured angles must not care.
        a = math.radians(lean_deg)
        points[index] = FakePoseLandmark(
            x * math.cos(a) - y * math.sin(a),
            x * math.sin(a) + y * math.cos(a),
            z,
            visibility,
        )

    place(23, 0.1, 0.0)      # left hip
    place(24, -0.1, 0.0)     # right hip
    place(11, 0.18, -0.5)    # left shoulder  (+y is down, so up is negative)
    place(12, -0.18, -0.5)   # right shoulder

    def place_arm(arm_side: str, elev_deg: float, flex_deg: float) -> None:
        shoulder_x = 0.18 if arm_side == "Left" else -0.18
        outward = 1.0 if arm_side == "Left" else -1.0
        upper, fore = 0.30, 0.26

        # Elevation swings the upper arm outwards from hanging straight down.
        e = math.radians(elev_deg)
        sw = math.radians(swing_deg)
        ex = shoulder_x + outward * upper * math.sin(e) * math.cos(sw)
        ey = -0.5 + upper * math.cos(e)
        # -z is out of the chest: MediaPipe's z grows away from the camera.
        ez = -upper * math.sin(e) * math.sin(sw)

        # Flexion closes the forearm back towards the upper arm.
        f = math.radians(elev_deg - flex_deg)
        wx = ex + outward * fore * math.sin(f) * math.cos(sw)
        wy = ey + fore * math.cos(f)
        wz = ez - fore * math.sin(f) * math.sin(sw)

        elbow_idx, wrist_idx = (13, 15) if arm_side == "Left" else (14, 16)
        place(elbow_idx, ex, ey, ez + elbow_depth_noise)
        place(wrist_idx, wx, wy, wz)

    # Both arms are always built, so the arm a test is not driving reads as a
    # real arm hanging at rest rather than as a collapsed limb at the origin.
    for arm_side in ("Left", "Right"):
        if arm_side == side:
            place_arm(arm_side, elevation_deg, flexion_deg)
        else:
            place_arm(arm_side, 0.0, 0.0)

    return points


def mirror_body(points: list["FakePoseLandmark"]) -> list["FakePoseLandmark"]:
    """What MediaPipe reports when the frame was flipped before detection.

    Two things happen at once, and only handling one of them is the classic
    way to get sideways motion backwards: the image is reflected (x negates),
    AND the landmarks are relabelled, because MediaPipe names the arms of the
    mirrored body it can see rather than the real one behind it.
    """
    flipped = [FakePoseLandmark(-p.x, p.y, p.z, p.visibility) for p in points]
    swapped = list(flipped)
    for a, b in ((11, 12), (13, 14), (15, 16), (23, 24)):
        swapped[a], swapped[b] = flipped[b], flipped[a]
    return swapped
