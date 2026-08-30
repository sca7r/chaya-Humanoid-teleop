"""Tests for the 2-link planar kinematics.

The load-bearing property is the round trip: whatever pose the IK returns for a
reachable target must put the tool back on that target when run through the FK.
Everything else is boundary behaviour.
"""

from __future__ import annotations

import math

import pytest

from vision_teleop.config import ArmConfig
from vision_teleop.kinematics import JointAngles, TwoLinkArm


@pytest.fixture
def arm() -> TwoLinkArm:
    return TwoLinkArm(ArmConfig(link1=0.12, link2=0.12))


@pytest.fixture
def uneven_arm() -> TwoLinkArm:
    # Unequal links give the workspace an inner hole, which equal links do not.
    return TwoLinkArm(ArmConfig(link1=0.15, link2=0.08))


def test_forward_kinematics_of_a_straight_arm(arm):
    x, z = arm.forward(JointAngles(0.0, 0.0))
    assert (x, z) == pytest.approx((0.24, 0.0))


def test_forward_kinematics_of_a_folded_arm(arm):
    # Elbow doubled fully back puts the tool at the base for equal links.
    x, z = arm.forward(JointAngles(0.0, math.pi))
    assert (x, z) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_forward_kinematics_pointing_up(arm):
    x, z = arm.forward(JointAngles(math.pi / 2, 0.0))
    assert (x, z) == pytest.approx((0.0, 0.24), abs=1e-9)


def test_reach_limits(arm, uneven_arm):
    assert arm.max_reach == pytest.approx(0.24)
    assert arm.min_reach == pytest.approx(0.0)
    assert uneven_arm.min_reach == pytest.approx(0.07)


@pytest.mark.parametrize(
    "x,z",
    [
        (0.15, 0.05),
        (0.10, -0.05),
        (0.20, 0.0),
        (0.05, 0.15),
        (0.12, 0.12),
        (-0.10, 0.08),
    ],
)
def test_ik_fk_round_trip(arm, x, z):
    angles = arm.inverse(x, z)
    assert arm.forward(angles) == pytest.approx((x, z), abs=1e-9)


@pytest.mark.parametrize("branch", ["up", "down"])
def test_both_elbow_branches_reach_the_same_point(arm, branch):
    angles = arm.inverse(0.15, 0.05, elbow=branch)
    assert arm.forward(angles) == pytest.approx((0.15, 0.05), abs=1e-9)


def test_elbow_branches_are_mirror_solutions(arm):
    up = arm.inverse(0.15, 0.05, elbow="up")
    down = arm.inverse(0.15, 0.05, elbow="down")
    assert up.joint2 == pytest.approx(-down.joint2)
    assert up.joint2 < 0 < down.joint2


def test_ik_rejects_an_unknown_branch(arm):
    with pytest.raises(ValueError):
        arm.inverse(0.1, 0.0, elbow="sideways")


def test_unreachable_target_is_pulled_in_along_its_own_direction(arm):
    x, z = arm.clamp_to_workspace(0.5, 0.5)
    assert math.hypot(x, z) == pytest.approx(arm.max_reach, abs=2e-3)
    # Direction preserved, so pushing past the edge slides along it.
    assert x == pytest.approx(z)


def test_target_inside_the_inner_hole_is_pushed_out(uneven_arm):
    x, z = uneven_arm.clamp_to_workspace(0.01, 0.0)
    assert math.hypot(x, z) >= uneven_arm.min_reach


def test_target_at_the_origin_picks_a_direction(uneven_arm):
    x, z = uneven_arm.clamp_to_workspace(0.0, 0.0)
    assert uneven_arm.is_reachable(x, z)


def test_ik_never_raises_on_an_out_of_reach_target(arm):
    angles = arm.inverse(10.0, 10.0)
    assert math.isfinite(angles.joint1)
    assert math.isfinite(angles.joint2)


def test_solve_reports_clamping(arm):
    _, exact = arm.solve(0.15, 0.05)
    assert exact is True
    _, exact = arm.solve(5.0, 5.0)
    assert exact is False


def test_solve_reports_clamping_from_joint_limits():
    # A joint 1 limit tight enough that a high target cannot be served.
    tight = TwoLinkArm(ArmConfig(link1=0.12, link2=0.12, joint1_min=-0.1, joint1_max=0.1))
    joints, exact = tight.solve(0.05, 0.2)
    assert exact is False
    assert -0.1 <= joints.joint1 <= 0.1


def test_clamp_joints_respects_limits():
    arm = TwoLinkArm(ArmConfig(joint1_min=-1.0, joint1_max=1.0, joint2_min=-2.0, joint2_max=2.0))
    clamped = arm.clamp_joints(JointAngles(5.0, -5.0))
    assert clamped == JointAngles(1.0, -2.0)


def test_elbow_position_is_one_link_from_the_base(arm):
    x, z = arm.elbow_position(JointAngles(0.7, -1.2))
    assert math.hypot(x, z) == pytest.approx(arm.l1)


def test_joint_angles_convert_to_degrees():
    assert JointAngles(math.pi, math.pi / 2).as_degrees() == pytest.approx((180.0, 90.0))


def test_the_default_workspace_is_fully_reachable_by_the_default_arm():
    """The shipped defaults must not fight their own limits.

    Every point of the default workspace has to be reachable without clamping
    the target or a joint - otherwise a new user's first run has the arm
    pinned against a limit through part of the frame, which reads as broken
    tracking rather than as a configuration choice.
    """
    from vision_teleop.config import WorkspaceConfig

    arm = TwoLinkArm(ArmConfig())
    ws = WorkspaceConfig()

    for i in range(13):
        for k in range(13):
            x = ws.x_min + (ws.x_max - ws.x_min) * i / 12
            z = ws.z_min + (ws.z_max - ws.z_min) * k / 12
            _, exact = arm.solve(x, z)
            assert exact, f"({x:.3f}, {z:.3f}) is not cleanly reachable"


def test_the_default_home_pose_is_on_the_same_elbow_branch_as_the_workspace():
    # Parking must not swing the elbow through the other IK solution.
    config = ArmConfig()
    working = TwoLinkArm(config).inverse(0.17, 0.02)
    assert math.copysign(1, config.home[1]) == math.copysign(1, working.joint2)


def test_arm_config_validates_its_inputs():
    with pytest.raises(ValueError):
        ArmConfig(link1=0.0)
    with pytest.raises(ValueError):
        ArmConfig(joint1_min=1.0, joint1_max=-1.0)
    with pytest.raises(ValueError):
        ArmConfig(elbow="sideways")
