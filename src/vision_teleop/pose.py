"""Turning body landmarks into the arm angles a robot arm can copy.

Hand tracking answers "where is your palm"; body tracking answers "where is
your arm", and for a robot shaped like an arm that is the more direct
question. This module measures two angles per arm straight off the operator's
skeleton:

* **elevation** - how far the upper arm is lifted away from hanging straight
  down, 0 at rest and pi straight overhead;
* **flexion** - how far the elbow is bent, 0 straight and positive folded.

Both are copied onto the robot's shoulder and elbow directly. That is the
whole reason this path exists: there is no inverse kinematics here, no
workspace rectangle and no link lengths, because nothing is being solved. The
operator's own joint angles *are* the answer.

Everything is computed in a frame built from the body itself - up along the
spine, right across the shoulders - so the measurements do not change when the
operator turns, leans, or stands closer to the camera. MediaPipe's world
landmarks are metres with the origin between the hips and ``y`` pointing down;
deriving the frame from landmarks rather than hard-coding those axes is what
keeps this correct if that ever changes.

Using the depth MediaPipe reports
---------------------------------
Every angle here is taken in full 3-D, from ``pose_world_landmarks``. That was
not obvious: on a photograph of a person with provably straight arms the depth
channel reports up to 26 degrees of elbow bend, which looks damning.

Measured over a recorded session it is nevertheless the best signal available.
A limb cannot change length, so how constant a limb measures is a test of
depth that needs no ground truth - and adding depth makes it MORE constant,
not less (right forearm 9.9% variation in 3-D against 8.5% in the image plane
alone; left forearm 9.9% against 16.3%). Fabricated depth would do the
opposite.

Three ways of getting the elbow angle, compared on that session:

======================  ==============  =========================
method                  elbow range     frame-to-frame jitter
======================  ==============  =========================
plane, depth dropped    0.0 .. 109.7    1.47 median, 8.1 at p95
built-in depth          5.6 .. 87.0     1.37 median, 7.3 at p95
rebuilt from limb size  0.4 .. 134.4    2.19 median, 40.6 at p95
======================  ==============  =========================

Rebuilding depth from a learnt limb length - solving sqrt(L^2 - p^2) for how
far a foreshortened limb must reach into the screen - is exact in theory and
was the worst in practice: it needs the length and the sign of the depth to
both be right, and an over-estimated length or a flipped sign turns into tens
of degrees. It was tried and removed.

What remains true is that depth is the noisy axis, which is why the One Euro
filter and the joint rate limiter matter more on this path than on the hand
one, not less.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .geometry import angle_between, clamp, cross, dot, normalise_vector, subtract

Vec3 = tuple[float, float, float]

# ---------------------------------------------------------------------------
# MediaPipe pose-landmark topology (33-point model). Left and right are the
# operator's own, not the camera's.
# ---------------------------------------------------------------------------
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

ARM_LANDMARKS = {
    "Left": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    "Right": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
}

# A limb MediaPipe is this unsure about is guesswork, and guesswork must not
# reach a motor.
MIN_VISIBILITY = 0.5
# Below this the upper arm or forearm is too short to give a stable direction.
MIN_SEGMENT_METRES = 0.05


@dataclass(slots=True, frozen=True)
class ArmPose:
    """One arm's measured angles, in radians.

    ``pitch`` and ``roll`` are the two halves of what biomechanics calls the
    plane of elevation and the elevation within it (the ISB shoulder
    convention, Wu et al. 2005, whose Y-X-Y sequence this is a two-angle
    reduction of). Together they say where the upper arm points; ``elevation``
    is kept because how far the arm is raised, regardless of direction, is the
    number a person actually reads off a screen.
    """

    pitch: float        # 0 hanging down, +forward, -backward
    roll: float         # 0 hanging down, + towards the operator's right
    elevation: float    # 0 hanging down .. pi straight up, whichever way
    flexion: float      # 0 straight .. positive bent
    visibility: float   # least confident of the three landmarks


@dataclass(slots=True, frozen=True)
class BodyFrame:
    """An orthonormal frame carried by the torso, in the robot's own sense.

    Laid out like a robot base frame - forward, left, up - so that a direction
    measured in it needs no further reshuffling before it becomes a joint
    angle.
    """

    up: Vec3        # hips towards shoulders, along the spine
    forward: Vec3   # out of the operator's chest
    left: Vec3      # towards the operator's left


def body_frame(world: Sequence[object], mirrored: bool = False) -> BodyFrame | None:
    """Build the torso frame, or ``None`` if the trunk is not measurable.

    ``mirrored`` says the frame it was detected in had been flipped, which is
    the normal case: the preview is mirrored so the operator can steer by it.
    MediaPipe labels whatever body it sees, so on a flipped image it puts its
    "left" landmark on the operator's right, and the lateral axis comes out
    backwards while up and forward do not. Measured on a recording: landmark
    11 sits at +x whether or not the frame was flipped, so the axis has to be
    turned round here rather than trusted.
    """
    # The frame is only as good as the four points defining it. Measured on a
    # recorded session, the hips fall below this threshold on 11% of frames -
    # MediaPipe puts them at 0.01 confidence when they leave the shot - and
    # nothing here used to notice. Every angle is measured IN this frame, so a
    # hip the tracker invented does not degrade one arm, it tilts both. Better
    # to report no frame and let the session hold the last good pose.
    if any(
        visibility_of(world, index) < MIN_VISIBILITY
        for index in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
    ):
        return None

    shoulder_mid = midpoint(point(world, LEFT_SHOULDER), point(world, RIGHT_SHOULDER))
    hip_mid = midpoint(point(world, LEFT_HIP), point(world, RIGHT_HIP))

    up = normalise_vector(subtract(shoulder_mid, hip_mid))
    across = normalise_vector(
        subtract(point(world, RIGHT_SHOULDER), point(world, LEFT_SHOULDER))
    )
    if up is None or across is None:
        return None

    # Re-square the shoulder axis against the spine: the two are not exactly
    # perpendicular on a real body, and a skewed frame tilts every angle read
    # from it.
    #
    # MediaPipe's z grows away from the camera, so a chest facing the lens
    # points along -z. Measured on a recording of someone reaching forwards,
    # the wrist sits 0.04 m nearer the camera than the shoulder on average
    # (0.26 m at full reach), which is what fixes this sign.
    forward = normalise_vector(cross(up, across))
    if forward is None:
        return None
    left = cross(up, forward)
    if mirrored:
        left = (-left[0], -left[1], -left[2])
    return BodyFrame(up=up, forward=forward, left=left)


def arm_pose(world: Sequence[object], side: str, mirrored: bool = False) -> ArmPose | None:
    """Measure one arm, or ``None`` when it cannot be trusted.

    ``world`` is MediaPipe's ``pose_world_landmarks`` for one person - anything
    with ``.x``, ``.y``, ``.z`` and ``.visibility`` per point, so this stays
    testable without MediaPipe installed.
    """
    try:
        shoulder_idx, elbow_idx, wrist_idx = ARM_LANDMARKS[side]
    except KeyError:
        raise ValueError(f"side must be 'Left' or 'Right', not {side!r}") from None

    frame = body_frame(world, mirrored=mirrored)
    if frame is None:
        return None

    visibility = min(
        visibility_of(world, index) for index in (shoulder_idx, elbow_idx, wrist_idx)
    )
    if visibility < MIN_VISIBILITY:
        return None

    shoulder = point(world, shoulder_idx)
    elbow = point(world, elbow_idx)
    wrist = point(world, wrist_idx)

    upper_arm = subtract(elbow, shoulder)
    forearm = subtract(wrist, elbow)
    if length(upper_arm) < MIN_SEGMENT_METRES or length(forearm) < MIN_SEGMENT_METRES:
        return None

    # Where the upper arm points, in the torso's own frame. Two angles are
    # enough to aim a direction, and they are the two the robot's shoulder has:
    # a forward/back swing and a sideways one.
    direction = normalise_vector(upper_arm)
    if direction is None:
        return None
    ahead = dot(direction, frame.forward)
    aside = dot(direction, frame.left)
    rise = dot(direction, frame.up)

    # Hanging straight down is zero on both. Pitch swings in the sagittal
    # plane, positive forwards; roll swings sideways, positive towards the
    # operator's right, which is the direction this robot's abduction joint
    # turns for both arms.
    roll = math.asin(clamp(-aside, -1.0, 1.0))
    # An arm held straight out sideways lies along the roll axis, where the
    # forward/back swing is undefined - the textbook gimbal lock. Reporting
    # zero there is right: it is not swung forwards or backwards at all.
    pitch = math.atan2(ahead, -rise) if math.hypot(ahead, rise) > 1e-6 else 0.0

    # Elevation is measured from "hanging down", so an arm at rest reads zero.
    # Taken in full 3-D so that reaching towards the camera reads as raising
    # the arm rather than lowering it; see the module docstring.
    down = (-frame.up[0], -frame.up[1], -frame.up[2])
    elevation = angle_between(upper_arm, down)
    if elevation is None:
        return None

    # The angle at the elbow runs pi when straight; flexion is how far it has
    # closed from there, which is what a robot elbow joint actually takes.
    # Taken in the camera plane only: both of these vectors meet at the elbow,
    # so its depth error enters twice and swamps the angle.
    # Measured in full 3-D, using the depth MediaPipe reports. Compared on a
    # recorded session against dropping depth and against rebuilding it from a
    # learnt limb length, this is the steadiest of the three - see the module
    # docstring for the numbers.
    interior = angle_between(subtract(shoulder, elbow), subtract(wrist, elbow))
    if interior is None:
        return None
    flexion = math.pi - interior

    return ArmPose(
        pitch=pitch,
        roll=roll,
        elevation=elevation,
        flexion=flexion,
        visibility=visibility,
    )


# -- small landmark helpers -------------------------------------------------


def point(world: Sequence[object], index: int) -> Vec3:
    """One landmark in full 3-D, as MediaPipe reported it."""
    landmark = world[index]
    return (float(landmark.x), float(landmark.y), float(landmark.z))


def opposite_side(side: str) -> str:
    """The other arm."""
    return "Right" if side == "Left" else "Left"


def visibility_of(world: Sequence[object], index: int) -> float:
    return float(getattr(world[index], "visibility", 1.0))


def midpoint(a: Vec3, b: Vec3) -> Vec3:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0)


def length(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def extract_pose(result: object) -> list[object] | None:
    """Pull the first person's world landmarks out of a MediaPipe result."""
    poses = getattr(result, "pose_world_landmarks", None)
    if not poses:
        return None
    return list(poses[0])


def extract_image_landmarks(result: object) -> list[object] | None:
    """The same person's landmarks in image space, normalised to the frame.

    These carry where a landmark IS on screen, which is what the overlay draws
    and what the limb-length reconstruction measures. ``extract_pose`` carries
    MediaPipe's guess at the same body in metres.
    """
    poses = getattr(result, "pose_landmarks", None)
    if not poses:
        return None
    return list(poses[0])
