"""Tests for the arm backends.

The LeRobot adapter is exercised against a duck-typed follower, so the unit
conversion - the part that damages hardware when it is wrong - is covered
without a robot or a lerobot install.
"""

from __future__ import annotations

import math

import pytest

from vision_teleop.backends import make_backend
from vision_teleop.backends.base import BackendError
from vision_teleop.backends.lerobot_arm import JointTranslator, LeRobotArm
from vision_teleop.backends.mock import MockArm
from vision_teleop.command import ArmCommand
from vision_teleop.config import Config
from vision_teleop.kinematics import JointAngles

from .synthetic import FakeLeRobot


def command(j1: float = 0.0, j2: float = 0.0, gripper: float = 1.0) -> ArmCommand:
    return ArmCommand(
        joints=JointAngles(j1, j2),
        gripper=gripper,
        gripper_closed=gripper < 0.35,
        target=(0.15, 0.05),
        reachable=True,
        engaged=True,
        timestamp=0.0,
    )


# --- factory ---------------------------------------------------------------


def test_make_backend_dispatches_on_config():
    assert isinstance(make_backend(Config(backend="mock")), MockArm)
    assert isinstance(make_backend(Config(backend="lerobot", port="/dev/null")), LeRobotArm)


def test_config_rejects_an_unknown_backend():
    with pytest.raises(ValueError):
        Config(backend="nonesuch")


# --- mock ------------------------------------------------------------------


def test_mock_records_what_it_was_sent():
    arm = MockArm()
    arm.connect()
    payload = arm.send(command(j1=math.pi / 2))
    assert payload["joint1_deg"] == pytest.approx(90.0)
    assert arm.command_count == 1
    assert len(arm.history) == 1


def test_mock_refuses_to_send_before_connect():
    with pytest.raises(RuntimeError):
        MockArm().send(command())


def test_mock_works_as_a_context_manager():
    with MockArm() as arm:
        assert arm.is_connected
        arm.send(command())
    assert not arm.is_connected


# --- LeRobot translation ---------------------------------------------------


def test_translation_produces_a_full_action_dict():
    translator = JointTranslator(Config())
    action = translator.to_action(command())
    assert set(action) == {
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "gripper.pos",
        "shoulder_pan.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
    }


def test_joints_are_converted_to_degrees():
    translator = JointTranslator(Config())
    action = translator.to_action(command(j1=math.pi / 2, j2=-math.pi / 4))
    assert action["shoulder_lift.pos"] == pytest.approx(90.0)
    assert action["elbow_flex.pos"] == pytest.approx(-45.0)


def test_offsets_and_inversion_are_applied():
    translator = JointTranslator(
        Config(joint1_offset_deg=15.0, invert_joint1=True, joint2_offset_deg=-5.0)
    )
    action = translator.to_action(command(j1=math.pi / 2, j2=math.pi / 2))
    assert action["shoulder_lift.pos"] == pytest.approx(-90.0 + 15.0)
    assert action["elbow_flex.pos"] == pytest.approx(90.0 - 5.0)


def test_gripper_maps_onto_the_configured_travel():
    translator = JointTranslator(Config(gripper_min=2.0, gripper_max=45.0))
    assert translator.to_action(command(gripper=0.0))["gripper.pos"] == pytest.approx(2.0)
    assert translator.to_action(command(gripper=1.0))["gripper.pos"] == pytest.approx(45.0)
    assert translator.to_action(command(gripper=0.5))["gripper.pos"] == pytest.approx(23.5)


def test_gripper_input_is_clamped():
    translator = JointTranslator(Config(gripper_min=2.0, gripper_max=45.0))
    assert translator.to_action(command(gripper=5.0))["gripper.pos"] == pytest.approx(45.0)
    assert translator.to_action(command(gripper=-3.0))["gripper.pos"] == pytest.approx(2.0)


def test_a_driven_motor_is_not_overwritten_by_a_fixed_one():
    # Listing shoulder_lift as fixed as well is a config mistake; the live
    # joint must win rather than the arm silently pinning itself.
    cfg = Config(fixed_motors={"shoulder_lift": 30.0, "wrist_flex": 0.0})
    action = JointTranslator(cfg).to_action(command(j1=0.0))
    assert action["shoulder_lift.pos"] == pytest.approx(0.0)


def test_fixed_motors_are_held_at_their_configured_angle():
    cfg = Config(fixed_motors={"shoulder_pan": 12.5})
    action = JointTranslator(cfg).to_action(command())
    assert action["shoulder_pan.pos"] == pytest.approx(12.5)


# --- LeRobot backend -------------------------------------------------------


def test_backend_drives_an_injected_follower():
    robot = FakeLeRobot()
    arm = LeRobotArm(Config(backend="lerobot", port="/dev/null"), robot=robot)

    arm.connect()
    assert arm.is_connected
    assert robot.connected

    arm.send(command(j1=math.pi / 4))
    assert len(robot.actions) == 1
    assert robot.actions[0]["shoulder_lift.pos"] == pytest.approx(45.0)

    arm.disconnect()
    assert not robot.connected


def test_backend_passes_the_calibrate_flag_through():
    robot = FakeLeRobot()
    LeRobotArm(Config(calibrate=False), robot=robot).connect()
    assert robot.calibrated_on_connect is False


def test_backend_rejects_a_motor_the_follower_does_not_have():
    robot = FakeLeRobot(motors=("shoulder_pan", "elbow_flex", "gripper"))
    arm = LeRobotArm(Config(joint1_motor="shoulder_lift"), robot=robot)
    with pytest.raises(BackendError, match="shoulder_lift"):
        arm.connect()


def test_backend_refuses_to_send_before_connect():
    with pytest.raises(RuntimeError):
        LeRobotArm(Config(), robot=FakeLeRobot()).send(command())


def test_backend_needs_a_port_when_it_builds_its_own_robot():
    arm = LeRobotArm(Config(backend="lerobot", port=None))
    with pytest.raises(BackendError, match="serial port"):
        arm.connect()


def test_backend_rejects_an_unsupported_robot_type():
    from vision_teleop.backends.lerobot_arm import _import_follower

    with pytest.raises(BackendError, match="Unsupported robot type"):
        _import_follower("mars_rover")


def test_backend_reports_a_missing_lerobot_helpfully(monkeypatch):
    arm = LeRobotArm(Config(backend="lerobot", port="/dev/null"))
    monkeypatch.setattr(
        "vision_teleop.backends.lerobot_arm._import_follower",
        lambda _: (_ for _ in ()).throw(ImportError("no module named lerobot")),
    )
    with pytest.raises(BackendError, match="pip install"):
        arm.connect()


# --- lerobot layout resolution ---------------------------------------------
#
# lerobot moved its SO followers from a per-model module (0.3.x) into a shared
# one (0.4.x). Both layouts are stubbed here so the resolver is tested against
# each without installing either release.


def _install_stub(monkeypatch, tmp_path, layout: str) -> None:
    root = tmp_path / layout
    package = root / "lerobot" / "robots"
    package.mkdir(parents=True)
    (root / "lerobot" / "__init__.py").write_text("")

    body = (
        "class SO101Follower:\n"
        "    pass\n"
        "class SO101FollowerConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = kwargs\n"
    )
    if layout == "v03":
        module = package / "so101_follower"
        module.mkdir()
        (module / "__init__.py").write_text(body)
        (package / "__init__.py").write_text("")
    else:
        module = package / "so_follower"
        module.mkdir()
        (module / "__init__.py").write_text(body)
        # 0.4.x has no so101_follower module at all.
        (package / "__init__.py").write_text("")

    monkeypatch.syspath_prepend(str(root))
    for name in list(__import__("sys").modules):
        if name.startswith("lerobot"):
            monkeypatch.delitem(__import__("sys").modules, name, raising=False)


@pytest.mark.parametrize("layout", ["v03", "v04"])
def test_import_follower_handles_both_lerobot_layouts(monkeypatch, tmp_path, layout):
    from vision_teleop.backends.lerobot_arm import _import_follower

    _install_stub(monkeypatch, tmp_path, layout)
    config_cls, robot_cls = _import_follower("so101_follower")
    assert robot_cls.__name__ == "SO101Follower"
    assert config_cls.__name__ == "SO101FollowerConfig"


def test_observe_filters_out_camera_frames():
    robot = FakeLeRobot()
    arm = LeRobotArm(Config(), robot=robot)
    arm.connect()
    arm.send(command())
    observation = arm.observe()
    assert "front" not in observation           # the camera value is dropped
    assert "shoulder_lift.pos" in observation


def test_observe_is_empty_before_connect():
    assert LeRobotArm(Config(), robot=FakeLeRobot()).observe() == {}


# --- ROS 2 backend --------------------------------------------------------


def ros_config(**overrides):
    """A bimanual ROS config; no ROS graph is needed to translate joints."""
    from vision_teleop.config import ArmBinding

    return Config(
        backend="ros2",
        arms=(
            ArmBinding("Left", "left_j1", "left_j4", "left_finger1", "left_finger2"),
            ArmBinding("Right", "right_j1", "right_j4", "right_finger1", "right_finger2"),
        ),
        fixed_motors={"held_joint": 0.0},
        gripper_min=0.0,
        gripper_max=-0.7854,
        **overrides,
    )


def test_ros_backend_drives_only_its_own_arms_joints():
    from vision_teleop.backends.ros2_arm import Ros2Arm

    cfg = ros_config()
    left = Ros2Arm(cfg, binding=cfg.arms[0])
    right = Ros2Arm(cfg, binding=cfg.arms[1])

    positions = left.joint_positions(command(j1=math.radians(30)))
    assert "left_j1" in positions
    # The other arm's joints must be absent, or one publisher would fight the
    # other for joints it does not own.
    assert not any(name.startswith("right_") for name in positions)

    other = right.joint_positions(command(j1=math.radians(30)))
    assert not any(name.startswith("left_") for name in other)


def test_ros_backend_publishes_undriven_joints_so_rviz_can_draw_them():
    from vision_teleop.backends.ros2_arm import Ros2Arm

    cfg = ros_config()
    positions = Ros2Arm(cfg, binding=cfg.arms[0]).joint_positions(command())
    assert "held_joint" in positions


def test_ros_backend_opens_both_jaws_together():
    from vision_teleop.backends.ros2_arm import Ros2Arm

    cfg = ros_config()
    arm = Ros2Arm(cfg, binding=cfg.arms[0])
    wide = arm.joint_positions(command(gripper=1.0))
    shut = arm.joint_positions(command(gripper=0.0))
    # Opposed axes in the URDF mean equal values open the jaws symmetrically.
    assert wide["left_finger1"] == pytest.approx(wide["left_finger2"])
    assert wide["left_finger1"] == pytest.approx(-0.7854)
    assert shut["left_finger1"] == pytest.approx(0.0)


def test_ros_backend_inverts_a_joint_that_runs_the_other_way():
    from vision_teleop.backends.ros2_arm import Ros2Arm

    cfg = ros_config(invert_joint2=True)
    positions = Ros2Arm(cfg, binding=cfg.arms[0]).joint_positions(
        command(j1=math.radians(45), j2=math.radians(-100))
    )
    assert positions["left_j4"] == pytest.approx(math.radians(100))


def test_a_mirrored_arm_gets_the_opposite_joint_sign():
    """The left and right shoulders of a humanoid turn about opposite axes.

    OpenArm's left joint1 has URDF axis 0 1 0 and travel -200..80; the right
    has 0 -1 0 and 80..200. Sending both the same number swings one arm
    forwards and the other backwards, which is what a leading "-" in the
    --arm binding exists to correct.
    """
    from vision_teleop.backends.ros2_arm import Ros2Arm
    from vision_teleop.config import ArmBinding

    cfg = Config(
        backend="ros2",
        arms=(
            ArmBinding("Left", "l_j1", "l_j4", "l_f1", invert1=True),
            ArmBinding("Right", "r_j1", "r_j4", "r_f1"),
        ),
    )
    raised = command(j1=math.radians(60.0))
    left = Ros2Arm(cfg, binding=cfg.arms[0]).joint_positions(raised)
    right = Ros2Arm(cfg, binding=cfg.arms[1]).joint_positions(raised)
    assert left["l_j1"] == pytest.approx(-right["r_j1"])
    # The elbows are NOT mirrored on this robot, so they must stay in step.
    assert left["l_j4"] == pytest.approx(right["r_j4"])
