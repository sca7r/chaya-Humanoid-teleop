"""Tests for measuring arm angles off a body skeleton."""

from __future__ import annotations

import math

import pytest

from tests.synthetic import synthetic_body
from vision_teleop.pose import arm_pose, body_frame, extract_pose


def degrees(pose):
    return (math.degrees(pose.elevation), math.degrees(pose.flexion))


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("elevation", [0.0, 45.0, 90.0, 135.0, 180.0])
def test_elevation_is_recovered_for_both_arms(side, elevation):
    pose = arm_pose(synthetic_body(elevation_deg=elevation, side=side), side)
    assert pose is not None
    assert degrees(pose)[0] == pytest.approx(elevation, abs=0.5)


@pytest.mark.parametrize("flexion", [0.0, 30.0, 90.0, 120.0])
def test_flexion_is_recovered(flexion):
    pose = arm_pose(synthetic_body(elevation_deg=90.0, flexion_deg=flexion), "Left")
    assert degrees(pose)[1] == pytest.approx(flexion, abs=0.5)


def test_an_arm_at_rest_reads_zero_on_both_angles():
    # The robot's shoulder and elbow sit at their own zero to match, so a
    # resting operator must not command a pose.
    pose = arm_pose(synthetic_body(), "Left")
    assert degrees(pose) == pytest.approx((0.0, 0.0), abs=0.5)


def test_leaning_does_not_change_the_measured_angles():
    upright = arm_pose(synthetic_body(elevation_deg=70.0, flexion_deg=40.0), "Left")
    leaning = arm_pose(
        synthetic_body(elevation_deg=70.0, flexion_deg=40.0, lean_deg=25.0), "Left"
    )
    # The frame is carried by the torso, so tilting the operator must not move
    # the robot. This is the whole reason the angles are not read off the axes.
    assert degrees(leaning) == pytest.approx(degrees(upright), abs=0.5)


def test_an_unsure_landmark_yields_no_pose():
    assert arm_pose(synthetic_body(visibility=0.2), "Left") is None


def test_a_collapsed_limb_yields_no_pose():
    body = synthetic_body(elevation_deg=90.0)
    # An arm pointing at the lens foreshortens to nothing in the camera plane,
    # and a direction cannot be taken from it.
    body[13] = body[11]
    assert arm_pose(body, "Left") is None


def test_an_unknown_side_is_rejected():
    with pytest.raises(ValueError):
        arm_pose(synthetic_body(), "Middle")


def test_body_frame_is_orthonormal():
    frame = body_frame(synthetic_body(lean_deg=15.0))
    for axis in (frame.up, frame.forward, frame.left):
        assert math.sqrt(sum(c * c for c in axis)) == pytest.approx(1.0)
    for a, b in ((frame.up, frame.forward), (frame.up, frame.left),
                 (frame.forward, frame.left)):
        assert sum(p * q for p, q in zip(a, b, strict=True)) == pytest.approx(0.0, abs=1e-9)


def test_the_chest_faces_the_camera():
    # MediaPipe's z grows away from the lens, so a forward-facing chest points
    # along -z. Getting this backwards inverts every forward/back command.
    frame = body_frame(synthetic_body())
    assert frame.forward[2] < 0


def test_extract_pose_handles_an_empty_result():
    class Empty:
        pose_world_landmarks = []

    assert extract_pose(Empty()) is None
    assert extract_pose(object()) is None


# --- pose mapper -----------------------------------------------------------


def pose_mapper(side="Left", **overrides):
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper

    # synthetic_body() builds an unflipped skeleton, so these mappers must be
    # told the preview was not mirrored. mirror_body() covers the flipped case.
    overrides.setdefault("mirror", False)
    return PoseMapper(Config(**overrides), side=side)


def test_the_operators_angles_are_copied_straight_onto_the_robot():
    # No inverse kinematics on this path: what the operator's arm does is what
    # the robot's arm is told to do. Reaching forwards drives the forward
    # joint; the elbow is read from an arm across the view, which is the only
    # place a camera can see it bend.
    mapper = pose_mapper()
    forward = mapper.update(
        mapper.prepare(synthetic_body(elevation_deg=60.0, swing_deg=90.0)), 0.0
    )
    assert forward.joint_degrees()[0] == pytest.approx(60.0, abs=0.5)

    across = pose_mapper()
    bent = across.update(
        across.prepare(synthetic_body(elevation_deg=60.0, flexion_deg=40.0)), 0.0
    )
    assert bent.joint_degrees()[1] == pytest.approx(40.0, abs=0.5)


def test_a_sideways_raise_drives_the_sideways_joint_not_the_forward_one():
    # The bug this pins: with only a forward/back joint, raising an arm out to
    # the side was fed into it, so the robot reached forwards instead.
    mapper = pose_mapper(side="Right")
    command = mapper.update(
        mapper.prepare(synthetic_body(elevation_deg=70.0, swing_deg=0.0, side="Right")), 0.0
    )
    assert command.joint_degrees()[0] == pytest.approx(0.0, abs=0.5)
    assert math.degrees(command.joint3) == pytest.approx(70.0, abs=0.5)


def test_the_two_arms_abduct_outwards_on_the_same_joint_sign_rule():
    # This robot's abduction joint turns the same way for both arms, so the
    # sign has to come from which way the operator's arm actually points.
    left = pose_mapper(side="Left")
    right = pose_mapper(side="Right")
    lc = left.update(left.prepare(synthetic_body(elevation_deg=60.0, side="Left")), 0.0)
    rc = right.update(right.prepare(synthetic_body(elevation_deg=60.0, side="Right")), 0.0)
    assert lc.joint3 == pytest.approx(-rc.joint3, abs=1e-3)


def test_a_forward_reach_keeps_its_elbow():
    # Measured in 3-D, an arm reaching at the camera still has a readable
    # elbow. This is the case that used to collapse to "straight".
    mapper = pose_mapper()
    reaching = mapper.prepare(
        synthetic_body(elevation_deg=60.0, flexion_deg=50.0, swing_deg=90.0)
    )
    assert mapper.update(reaching, 0.0).joint_degrees()[1] == pytest.approx(50.0, abs=1.5)


def test_a_body_with_no_forearm_is_refused_outright():
    collapsed = synthetic_body(elevation_deg=45.0, flexion_deg=50.0)
    collapsed[15] = collapsed[13]          # wrist on top of elbow: no forearm
    # The session reads None as "no usable body" and holds the last pose.
    assert arm_pose(collapsed, "Left") is None


def test_each_mapper_reads_only_its_own_side():
    body = synthetic_body(elevation_deg=80.0, side="Right")
    left = pose_mapper("Left").prepare(body)
    right = pose_mapper("Right").prepare(body)
    assert math.degrees(right.elevation) == pytest.approx(80.0, abs=0.5)
    # The left arm was left hanging in this skeleton and must read as such.
    assert math.degrees(left.elevation) == pytest.approx(0.0, abs=0.5)


def test_an_arm_at_rest_commands_the_robot_to_its_own_zero():
    mapper = pose_mapper()
    command = mapper.update(mapper.prepare(synthetic_body()), 0.0)
    assert command.joint_degrees() == pytest.approx((0.0, 0.0), abs=0.5)


def test_the_speed_ceiling_still_applies_to_body_tracking():
    # Body tracking is noisier than hand tracking, so this guard matters more,
    # not less: a jumped skeleton must not become a jumped joint.
    mapper = pose_mapper(max_joint_speed=1.0)
    mapper.update(mapper.prepare(synthetic_body(elevation_deg=0.0)), 0.0)
    command = mapper.update(mapper.prepare(synthetic_body(elevation_deg=170.0)), 0.1)
    # 1.0 rad/s over 0.1 s is 0.1 rad, whatever the skeleton claims.
    assert command.joints.joint1 <= 0.1 + 1e-6


def test_nothing_is_held_before_the_first_measurement():
    assert pose_mapper().hold_command(1.0) is None


def test_home_is_an_arm_hanging_at_rest():
    command = pose_mapper().home_command(0.0)
    assert command.joint_degrees() == pytest.approx((0.0, 0.0), abs=0.5)
    assert command.engaged is False


def test_a_human_joint_beyond_the_robots_travel_is_clamped():
    from vision_teleop.config import ArmConfig, Config
    from vision_teleop.mapping import PoseMapper

    # OpenArm's elbow stops at 140 degrees; a human elbow folds to about 150.
    # There is no IK or workspace on this path, so this clamp is the only
    # thing between the operator's range and the robot's.
    config = Config(
        arm=ArmConfig(
            joint1_min=math.radians(-80.0), joint1_max=math.radians(200.0),
            joint2_min=0.0, joint2_max=math.radians(140.0),
        )
    )
    mapper = PoseMapper(config, side="Left")
    command = mapper.update(
        mapper.prepare(synthetic_body(elevation_deg=60.0, flexion_deg=150.0)), 0.0
    )
    assert command.joint_degrees()[1] == pytest.approx(140.0, abs=0.5)


# --- what each measurement does with the depth axis -------------------------


def test_elevation_sees_an_arm_raised_towards_the_camera():
    # The failure this guards: measured in the camera plane alone, an arm
    # reaching at the lens foreshortens and reads as LOWERED, so the robot
    # moves backwards as the operator reaches forwards.
    forward = arm_pose(synthetic_body(elevation_deg=70.0, swing_deg=90.0), "Left")
    assert math.degrees(forward.elevation) == pytest.approx(70.0, abs=1.0)


@pytest.mark.parametrize("swing", [0.0, 45.0, 90.0])
def test_elevation_is_the_same_whichever_way_the_arm_swings(swing):
    pose = arm_pose(synthetic_body(elevation_deg=55.0, swing_deg=swing), "Left")
    assert math.degrees(pose.elevation) == pytest.approx(55.0, abs=1.0)


@pytest.mark.parametrize("swing", [0.0, 30.0, 60.0, 90.0])
def test_the_elbow_is_measured_whichever_way_the_arm_points(swing):
    # Measured in 3-D, so an arm reaching at the camera keeps its elbow. In
    # the image plane alone this reads 41 degrees at a 60 degree swing and 0
    # at 90 - the failure that made a bent arm look straight.
    pose = arm_pose(synthetic_body(elevation_deg=60.0, flexion_deg=60.0, swing_deg=swing), "Left")
    assert math.degrees(pose.flexion) == pytest.approx(60.0, abs=1.0)


def test_depth_error_at_the_elbow_still_costs_accuracy():
    # Honest about the trade: 3-D is the steadiest measure available, not an
    # exact one. A three centimetre depth slip at the elbow is a real error.
    clean = arm_pose(synthetic_body(elevation_deg=90.0, flexion_deg=0.0), "Left")
    noisy = arm_pose(
        synthetic_body(elevation_deg=90.0, flexion_deg=0.0, elbow_depth_noise=0.03),
        "Left",
    )
    assert math.degrees(clean.flexion) == pytest.approx(0.0, abs=1.0)
    assert math.degrees(noisy.flexion) > 5.0


def test_the_mirrored_preview_does_not_swap_the_operators_arms():
    from vision_teleop.app import _tracked_side
    from vision_teleop.config import Config

    # The frame is flipped so the operator sees themselves as in a mirror, and
    # MediaPipe labels the flipped body. Undoing it keeps the operator's right
    # arm on the robot's right arm.
    assert _tracked_side(Config(mirror=True), "Right") == "Left"
    assert _tracked_side(Config(mirror=True), "Left") == "Right"
    assert _tracked_side(Config(mirror=False), "Right") == "Right"


def test_a_mirrored_preview_does_not_reverse_sideways_motion():
    """The bug: the operator's right arm going out sent the robot's inwards.

    Flipping the frame does two things at once - it reflects the image and it
    makes MediaPipe relabel the arms - and correcting only the labels leaves
    the lateral axis pointing the wrong way, so sideways motion inverts while
    forward and back stay correct.
    """
    from tests.synthetic import mirror_body
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper

    body = synthetic_body(elevation_deg=70.0, swing_deg=0.0, side="Right")

    plain = PoseMapper(Config(mirror=False), side="Right")
    direct = plain.update(plain.prepare(body), 0.0)

    # The same operator, seen through a mirrored preview: their right arm is
    # now reported as MediaPipe's "Left", which is why the mapper reads that
    # side. The commanded joints must come out identical.
    flipped = PoseMapper(Config(mirror=True), side="Left")
    through_mirror = flipped.update(flipped.prepare(mirror_body(body)), 0.0)

    assert through_mirror.joint3 == pytest.approx(direct.joint3, abs=1e-3)
    assert through_mirror.joints.joint1 == pytest.approx(direct.joints.joint1, abs=1e-3)


def test_a_mirrored_forward_reach_still_reads_as_forward():
    from tests.synthetic import mirror_body
    from vision_teleop.config import Config
    from vision_teleop.mapping import PoseMapper

    body = synthetic_body(elevation_deg=60.0, swing_deg=90.0, side="Right")
    plain = PoseMapper(Config(mirror=False), side="Right")
    flipped = PoseMapper(Config(mirror=True), side="Left")
    a = plain.update(plain.prepare(body), 0.0)
    b = flipped.update(flipped.prepare(mirror_body(body)), 0.0)
    assert b.joints.joint1 == pytest.approx(a.joints.joint1, abs=1e-3)
    assert math.degrees(a.joints.joint1) == pytest.approx(60.0, abs=1.0)


def test_an_arm_raised_overhead_does_not_jump_a_full_turn():
    """The bug: raising an arm past vertical flung the robot right round.

    atan2 reports (-pi, pi], so an arm a couple of degrees past vertical flips
    from +178 to -178 degrees. Followed literally that is a 356 degree command
    for a 4 degree movement.
    """
    mapper = pose_mapper()
    previous = None
    for elevation in range(150, 215, 4):
        pose = mapper.prepare(synthetic_body(elevation_deg=elevation, swing_deg=90.0))
        commanded = mapper.update(pose, elevation * 0.01).joints.joint1
        if previous is not None:
            step = abs(commanded - previous)
            assert step < math.radians(30.0), f"{math.degrees(step):.0f} deg step at {elevation}"
        previous = commanded


def test_a_frame_built_on_invented_hips_is_refused():
    """The torso frame is the reference every angle is measured in.

    A hip that MediaPipe cannot see is a hip it guesses at, and a guessed hip
    tilts the frame - so it does not corrupt one arm, it corrupts both. On a
    recorded session the hips sat below the threshold on 11% of frames while
    the shoulders and elbows were confident throughout, which read as the robot
    bending for no reason.
    """
    body = synthetic_body(elevation_deg=60.0, flexion_deg=30.0)
    for index in (23, 24):
        body[index].visibility = 0.01

    assert body_frame(body) is None
    # And the arm goes with it, however confident its own landmarks are.
    assert arm_pose(body, "Left") is None
