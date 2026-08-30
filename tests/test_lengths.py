"""Tests for rebuilding depth from limb lengths the operator measured.

The claim under test: a body photographed by a camera that cannot see depth
measures the same angles as the same body handed over in three dimensions,
given only the lengths of its limbs. Everything here is arithmetic on a
synthetic photograph, so it runs with no camera and no MediaPipe.
"""

from __future__ import annotations

import math

import pytest

from tests.synthetic import FakePoseLandmark, synthetic_body
from vision_teleop.lengths import Intrinsics, LengthDepth
from vision_teleop.pose import arm_pose

# A synthetic pinhole camera: focal length in pixels, centre of the frame, and
# how far away the operator stands.
WIDTH, HEIGHT = 256, 192
FOCAL, CX, CY = 210.0, WIDTH / 2, HEIGHT / 2
STANDOFF = 2.5





class Body:
    """The operator's own tape-measure numbers, matching synthetic_body()."""

    upper_arm_m = 0.30
    forearm_m = 0.26
    shoulder_width_m = 0.36
    # The trunk is the ruler, so it is worth stating exactly: synthetic_body
    # puts the hip 0.08 m inboard of the shoulder and 0.5 m below it. Rounding
    # this to 0.50 is a 1.3% error in the scale and costs 6 degrees of flexion,
    # which is the sensitivity this method is bought at.
    torso_m = 0.50636
    standoff_m = STANDOFF


def photograph(points, *, standoff: float = STANDOFF, focal: float = 210.0, z_error: float = 0.0):
    """Project a body to image landmarks: pixels, plus MediaPipe's own guess at z.

    ``z_error`` scales that guess, which is what MediaPipe gets wrong. The
    reconstruction may use its sign and nothing else, so a badly wrong
    magnitude must not move the answer.
    """
    landmarks = []
    for p in points:
        z = p.z + standoff
        u = focal * p.x / z + CX
        v = focal * p.y / z + CY
        guess = p.z * (1.0 + z_error)
        landmarks.append(FakePoseLandmark(u / WIDTH, v / HEIGHT, guess, p.visibility))
    return landmarks


def solver():
    # The test camera's normalised focal length, and WIDTH/HEIGHT as aspect.
    return LengthDepth(Body(), aspect=WIDTH / HEIGHT)


# The camera photograph() actually projects through, as a calibration file
# would describe it. Square pixels, principal point at the centre, no
# distortion - which is the lens the uncalibrated path merely ASSUMES, so
# handing it over explicitly isolates what calibration changes from what it
# does not.
TEST_CAMERA = Intrinsics(
    fx=FOCAL, fy=FOCAL, cx=CX, cy=CY, dist=(), width=WIDTH, height=HEIGHT
)


def calibrated(config=None):
    return LengthDepth(config or Body(), aspect=WIDTH / HEIGHT, intrinsics=TEST_CAMERA)


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize(
    "elevation,flexion",
    [(30.0, 20.0), (60.0, 45.0), (90.0, 90.0), (120.0, 30.0)],
)
def test_limb_lengths_and_a_standoff_recover_the_angles(side, elevation, flexion):
    # No depth channel anywhere in this test: the third dimension comes only
    # from how short the limbs look against how long they are known to be.
    truth = synthetic_body(elevation_deg=elevation, flexion_deg=flexion, side=side)
    measured = solver().world(photograph(truth))
    assert measured is not None

    expected = arm_pose(truth, side)
    got = arm_pose(measured, side)
    assert math.degrees(got.elevation) == pytest.approx(math.degrees(expected.elevation), abs=0.5)
    assert math.degrees(got.flexion) == pytest.approx(math.degrees(expected.flexion), abs=0.5)


def test_a_forward_reach_is_seen_although_the_camera_cannot_see_depth():
    # The case a single camera gets wrong on its own: an arm swung towards the
    # lens foreshortens, and only the known length says how far it came.
    truth = synthetic_body(elevation_deg=70.0, swing_deg=90.0)
    got = arm_pose(solver().world(photograph(truth)), "Left")
    assert math.degrees(got.elevation) == pytest.approx(70.0, abs=0.5)
    assert math.degrees(got.pitch) == pytest.approx(70.0, abs=0.5)


def test_the_shoulders_calibrate_the_focal_length():
    # Nothing about the lens is configured: a known shoulder span at a known
    # distance is what turns pixels into metres.
    truth = synthetic_body()
    landmarks = photograph(truth, focal=210.0)
    got = solver().world(landmarks)
    span = math.dist(
        (got[11].x, got[11].y, got[11].z), (got[12].x, got[12].y, got[12].z)
    )
    assert span == pytest.approx(Body.shoulder_width_m, rel=0.02)


@pytest.mark.parametrize("z_error", [0.0, -0.6, 2.0])
def test_only_the_sign_of_mediapipes_depth_is_used(z_error):
    """The division of labour: MediaPipe says which way, the tape says how far.

    A depth channel three times too large, or wrong by 60 percent, changes
    nothing - it only ever picks between the two roots. This is what separates
    this from the version that was measured and rejected, which trusted the
    same channel for the magnitude.
    """
    truth = synthetic_body(elevation_deg=70.0, flexion_deg=40.0, swing_deg=45.0)
    got = arm_pose(solver().world(photograph(truth, z_error=z_error)), "Left")
    expected = arm_pose(truth, "Left")
    assert math.degrees(got.pitch) == pytest.approx(math.degrees(expected.pitch), abs=0.5)
    assert math.degrees(got.flexion) == pytest.approx(math.degrees(expected.flexion), abs=0.5)


def test_reaching_towards_the_lens_is_told_apart_from_reaching_away():
    # The one thing the geometry cannot decide on its own: both answers put the
    # elbow in exactly the same pixel.
    forward = synthetic_body(elevation_deg=60.0, swing_deg=90.0)
    backward = [type(p)(p.x, p.y, -p.z, p.visibility) for p in forward]
    ahead = solver().world(photograph(forward))[13].z
    behind = solver().world(photograph(backward))[13].z
    assert ahead < STANDOFF < behind


def test_a_body_too_small_to_measure_is_refused():
    flat = [FakePoseLandmark(0.5, 0.5, 0.0) for _ in range(33)]
    assert solver().world(flat) is None
    assert solver().world(None) is None


# --- switching joints off --------------------------------------------------


@pytest.mark.parametrize("switch,index", [("joint1_enabled", 0), ("joint2_enabled", 1)])
def test_a_joint_switched_off_is_parked_at_zero(switch, index):
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper
    from tests.synthetic import synthetic_body as body

    config = Config(mirror=False, **{switch: False})
    mapper = PoseMapper(config, side="Left")
    command = mapper.update(
        mapper.prepare(body(elevation_deg=70.0, flexion_deg=60.0, swing_deg=90.0)), 0.0
    )
    assert command.joint_degrees()[index] == pytest.approx(0.0, abs=1e-6)
    # The other joint still follows, or the switch would be an off button for
    # the whole arm.
    assert abs(command.joint_degrees()[1 - index]) > 10.0


def test_the_sideways_joint_can_be_switched_off_on_its_own():
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper

    config = Config(mirror=False, joint3_enabled=False)
    mapper = PoseMapper(config, side="Left")
    command = mapper.update(mapper.prepare(synthetic_body(elevation_deg=70.0)), 0.0)
    assert command.joint3 == pytest.approx(0.0)


def test_a_switched_off_joint_stays_off_while_the_body_is_lost():
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper

    mapper = PoseMapper(Config(mirror=False, joint3_enabled=False), side="Left")
    mapper.update(mapper.prepare(synthetic_body(elevation_deg=70.0)), 0.0)
    assert mapper.hold_command(1.0).joint3 == pytest.approx(0.0)


def yaw(points, degrees: float):
    """Turn a body about its own vertical axis, as an operator does."""
    a = math.radians(degrees)
    turned = []
    for p in points:
        turned.append(
            type(p)(
                p.x * math.cos(a) + p.z * math.sin(a),
                p.y,
                -p.x * math.sin(a) + p.z * math.cos(a),
                p.visibility,
            )
        )
    return turned


@pytest.mark.parametrize("degrees", [0.0, 10.0, 20.0, 30.0])
def test_a_turned_operator_keeps_the_scale(degrees):
    """The bug this pins: the shoulders were the ruler, and they foreshorten.

    Turning 30 degrees shrinks the shoulder span by 13% while the trunk keeps
    its length. With the shoulders as the ruler that inflated the scale until
    every limb measured longer than it is, the depth clamped flat, and one arm
    sat on its limit for 89% of a session. The trunk is measured instead.
    """
    truth = yaw(synthetic_body(elevation_deg=60.0, flexion_deg=40.0, swing_deg=30.0), degrees)
    measured = solver().world(photograph(truth))
    assert measured is not None

    upper = math.dist(
        (measured[11].x, measured[11].y, measured[11].z),
        (measured[13].x, measured[13].y, measured[13].z),
    )
    # The reconstruction is only as good as its scale, and the upper arm is
    # where a wrong scale shows up first.
    assert upper == pytest.approx(Body.upper_arm_m, rel=0.05)

    # And the angles must not care that the operator turned: they are measured
    # in a frame carried by the torso. Assuming both shoulders sat at one depth
    # broke exactly this - the arm on the far side started 0.1 m from where it
    # really was, its length constraint had no solution, and it railed against
    # its joint limit for most of a session.
    facing = synthetic_body(elevation_deg=60.0, flexion_deg=40.0, swing_deg=30.0)
    straight = arm_pose(facing, "Left")
    turned = arm_pose(measured, "Left")
    assert math.degrees(turned.elevation) == pytest.approx(
        math.degrees(straight.elevation), abs=2.0
    )
    assert math.degrees(turned.flexion) == pytest.approx(math.degrees(straight.flexion), abs=2.0)


def test_the_scale_check_ignores_a_body_walking_into_shot():
    """The bug this pins: the first frame with a body was the frame judged.

    A half-detected operator produced "your shoulders are 13 cm across" and a
    warning that then never fired again, because it had already fired.
    """
    class Right(Body):
        shoulder_width_m = 0.36
        torso_m = 0.50

    solve = LengthDepth(Right(), aspect=WIDTH / HEIGHT)
    # One nonsense frame: a body squashed to a third of its height, as a
    # partially detected one reads.
    squashed = synthetic_body()
    for p in squashed:
        p.y *= 0.33
    solve.world(photograph(squashed))
    assert not solve._checked      # said nothing, having seen one frame

    good = photograph(synthetic_body())
    for _ in range(70):
        solve.world(good)
    assert solve._checked          # judged only once it had a run of frames


def test_low_visibility_frames_do_not_count_towards_the_check():
    solve = LengthDepth(Body(), aspect=WIDTH / HEIGHT)
    unsure = photograph(synthetic_body(visibility=0.3))
    for _ in range(70):
        solve.world(unsure)
    assert solve._ratios == []


def test_the_scale_error_is_measured_not_guessed():
    """A limb cannot exceed its own length, so the excess IS the scale error.

    The first version of this warning told the operator to raise torso_m when
    raising it makes limbs read longer still - the wrong way round. The number
    is now computed from what the camera saw.
    """
    class TooBig(Body):
        # A ruler 25% too long stretches every reconstructed distance with it.
        torso_m = Body.torso_m * 1.25

    solve = LengthDepth(TooBig(), aspect=WIDTH / HEIGHT)
    # An arm straight out sideways: square to the camera, so its apparent
    # length should equal its real one and any excess is the scale.
    frame = photograph(synthetic_body(elevation_deg=90.0))
    for _ in range(70):
        solve.world(frame)

    # The ruler divided by the measured excess is the ruler it should have been.
    corrected = TooBig.torso_m / solve.scale_error()
    assert corrected == pytest.approx(Body.torso_m, rel=0.03)


# --- a measured lens, instead of one inferred from the operator -------------


@pytest.mark.parametrize(
    "elevation,flexion", [(30.0, 20.0), (60.0, 45.0), (90.0, 90.0), (120.0, 30.0)]
)
def test_a_calibrated_lens_recovers_the_angles(elevation, flexion):
    truth = synthetic_body(elevation_deg=elevation, flexion_deg=flexion)
    measured = calibrated().world(photograph(truth))
    assert measured is not None

    expected = arm_pose(truth, "Left")
    got = arm_pose(measured, "Left")
    assert math.degrees(got.elevation) == pytest.approx(math.degrees(expected.elevation), abs=0.5)
    assert math.degrees(got.flexion) == pytest.approx(math.degrees(expected.flexion), abs=0.5)


def test_the_trunk_stops_having_to_absorb_the_focal_length():
    """The point of calibrating, stated as the number it fixes.

    Uncalibrated, torso_m is two things at once - a trunk and a stand-in for
    the lens - so it has to be set to whatever makes the arithmetic close.
    That is why the shipped profile carries 0.649 m for a half-metre trunk.
    With the lens measured, the trunk is only a trunk: the value that works is
    the one a tape gives, and the inflated one now reads as a scale error.
    """
    truthful = calibrated().world(photograph(synthetic_body(elevation_deg=90.0)))

    class Inflated(Body):
        torso_m = Body.torso_m * 1.3

    inflated = calibrated(Inflated()).world(photograph(synthetic_body(elevation_deg=90.0)))

    def upper_arm(points):
        return math.dist(
            (points[11].x, points[11].y, points[11].z),
            (points[13].x, points[13].y, points[13].z),
        )

    assert upper_arm(truthful) == pytest.approx(Body.upper_arm_m, rel=0.02)
    # The lie now shows up as a limb that cannot be that long, which is exactly
    # what the existing scale-error check is built to catch.
    assert upper_arm(inflated) == pytest.approx(Body.upper_arm_m * 1.3, rel=0.03)


def test_a_calibrated_run_does_not_care_what_standoff_was_configured():
    """Distance is solved from the trunk per frame, not promised in a config.

    This is the half that had to be inverted. Uncalibrated, standoff_m divides
    back out of the reconstruction and is nearly free. Substituting a measured
    focal length while still trusting a stated standoff would have stopped that
    cancellation, turning a guessed distance into a proportional error on every
    limb - a regression dressed up as an improvement.
    """
    frame = photograph(synthetic_body(elevation_deg=70.0, flexion_deg=40.0), standoff=STANDOFF)

    class Wrong(Body):
        standoff_m = STANDOFF * 2.5      # badly wrong, and never read

    near = arm_pose(calibrated().world(frame), "Left")
    far = arm_pose(calibrated(Wrong()).world(frame), "Left")
    assert math.degrees(far.elevation) == pytest.approx(math.degrees(near.elevation), abs=1e-6)
    assert math.degrees(far.flexion) == pytest.approx(math.degrees(near.flexion), abs=1e-6)


def test_an_operator_who_walks_towards_the_camera_keeps_their_shape():
    # Solving distance per frame is what buys this: the same body at two
    # standoffs must measure the same angles, with nothing reconfigured.
    truth = synthetic_body(elevation_deg=65.0, flexion_deg=50.0, swing_deg=30.0)
    close = arm_pose(calibrated().world(photograph(truth, standoff=1.6)), "Left")
    away = arm_pose(calibrated().world(photograph(truth, standoff=3.4)), "Left")
    assert math.degrees(close.elevation) == pytest.approx(math.degrees(away.elevation), abs=0.5)
    assert math.degrees(close.flexion) == pytest.approx(math.degrees(away.flexion), abs=0.5)


def test_the_solved_distance_is_the_distance_the_operator_stood_at():
    landmarks = photograph(synthetic_body(), standoff=2.1)
    focal, depth = calibrated().scale(landmarks)
    assert focal == pytest.approx(FOCAL / WIDTH)
    assert depth == pytest.approx(2.1, rel=0.02)


def test_an_off_centre_principal_point_is_honoured():
    """What calibration measures that guessing cannot.

    The uncalibrated path assumes the lens axis passes through the middle of
    the frame. When it does not, every ray is skewed by the offset, and the
    body leans to compensate.
    """
    shifted = Intrinsics(
        fx=FOCAL, fy=FOCAL, cx=CX + 18.0, cy=CY - 11.0, dist=(), width=WIDTH, height=HEIGHT
    )

    def through(camera, cx, cy):
        # A body photographed through THAT lens, then reconstructed through it.
        points = []
        for p in synthetic_body(elevation_deg=75.0, flexion_deg=35.0):
            z = p.z + STANDOFF
            points.append(
                FakePoseLandmark(
                    (FOCAL * p.x / z + cx) / WIDTH,
                    (FOCAL * p.y / z + cy) / HEIGHT,
                    p.z,
                    p.visibility,
                )
            )
        return arm_pose(
            LengthDepth(Body(), aspect=WIDTH / HEIGHT, intrinsics=camera).world(points), "Left"
        )

    centred = through(TEST_CAMERA, CX, CY)
    offset = through(shifted, CX + 18.0, CY - 11.0)
    assert math.degrees(offset.elevation) == pytest.approx(
        math.degrees(centred.elevation), abs=0.5
    )
    assert math.degrees(offset.flexion) == pytest.approx(math.degrees(centred.flexion), abs=0.5)


# --- reading a calibration file -------------------------------------------


def test_a_calibration_file_round_trips(tmp_path):
    import json

    path = tmp_path / "camera.json"
    path.write_text(json.dumps({
        "fx": 610.5, "fy": 611.0, "cx": 641.2, "cy": 359.8,
        "dist": [0.1, -0.2, 0.0, 0.0, 0.05], "width": 1280, "height": 720,
    }))
    loaded = Intrinsics.load(path)
    assert loaded.fx == pytest.approx(610.5)
    assert loaded.width == 1280
    assert loaded.undistorted


def test_a_lens_with_no_distortion_needs_no_correction():
    assert not TEST_CAMERA.undistorted
    # And the pinhole mapping is the plain one, with no OpenCV involved.
    assert TEST_CAMERA.direction(CX / WIDTH, CY / HEIGHT) == pytest.approx((0.0, 0.0))


def test_a_file_that_is_not_a_calibration_says_so(tmp_path):
    path = tmp_path / "nope.json"
    path.write_text('{"focal": 600}')
    with pytest.raises(ValueError, match="calibrate_camera"):
        Intrinsics.load(path)


def test_distortion_is_actually_removed():
    """A barrel-distorted point must come back where the pinhole would put it."""
    pytest.importorskip("cv2")
    barrel = Intrinsics(
        fx=FOCAL, fy=FOCAL, cx=CX, cy=CY, dist=(-0.25, 0.08, 0.0, 0.0, 0.0),
        width=WIDTH, height=HEIGHT,
    )
    # Push a true ray through the distortion model by hand, then ask for it back.
    true_x, true_y = 0.30, -0.18
    r2 = true_x * true_x + true_y * true_y
    k = 1.0 + barrel.dist[0] * r2 + barrel.dist[1] * r2 * r2
    u, v = FOCAL * true_x * k + CX, FOCAL * true_y * k + CY
    got = barrel.direction(u / WIDTH, v / HEIGHT)
    assert got == pytest.approx((true_x, true_y), abs=1e-4)

