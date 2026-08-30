"""Tests for argument parsing and config validation."""

from __future__ import annotations

import pytest

from vision_teleop.cli import apply_config_file, build_parser, config_from_args, main
from vision_teleop.config import Config


def parse(argv: list[str]):
    return config_from_args(build_parser().parse_args(argv))


def test_defaults_build_a_valid_config():
    config = parse([])
    assert config.backend == "mock"
    assert config.mirror is True
    assert config.arm.link1 == pytest.approx(0.12)


def test_workspace_and_home_are_wired_through():
    config = parse(["--workspace", "0.1", "0.3", "-0.05", "0.2", "--home", "0.1", "1.0"])
    assert config.workspace.x_min == pytest.approx(0.1)
    assert config.workspace.z_max == pytest.approx(0.2)
    assert config.arm.home == pytest.approx((0.1, 1.0))


def test_flags_invert_their_defaults():
    config = parse(["--no-mirror", "--no-clutch", "--start-disengaged", "--no-calibrate"])
    assert config.mirror is False
    assert config.fist_clutch is False
    assert config.start_engaged is False
    assert config.calibrate is False


def test_zero_max_relative_target_disables_the_cap():
    assert parse(["--max-relative-target", "0"]).max_relative_target is None
    assert parse(["--max-relative-target", "5"]).max_relative_target == pytest.approx(5.0)


def test_lerobot_settings_are_wired_through():
    config = parse(
        ["--backend", "lerobot", "--port", "/dev/ttyACM0", "--joint1-motor", "shoulder_pan"]
    )
    assert config.backend == "lerobot"
    assert config.port == "/dev/ttyACM0"
    assert config.joint1_motor == "shoulder_pan"


def test_lerobot_without_a_port_exits_with_a_message(capsys):
    assert main(["--backend", "lerobot"]) == 2
    assert "--port" in capsys.readouterr().err


def test_an_invalid_config_exits_rather_than_raising(capsys):
    # pinch_closed must be below pinch_open.
    assert main(["--pinch-closed", "2.0", "--pinch-open", "0.5"]) == 2
    assert "pinch_closed" in capsys.readouterr().err


# --- Config validation -----------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"landmark_smoothing": 1.5},
        {"handedness": "Middle"},
        {"backend": "nonesuch"},
        {"pinch_closed": 2.0, "pinch_open": 1.0},
        {"grip_close_below": 0.8, "grip_open_above": 0.2},
        {"max_joint_speed": 0.0},
        {"command_rate": 0.0},
        {"engage_frames": 0},
        {"gripper_min": 5.0, "gripper_max": 5.0},
        {"input_region": (0.8, 0.1, 0.2, 0.9)},
        {"input_region": (-0.1, 0.1, 0.5, 0.9)},
    ],
)
def test_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_config_accepts_sensible_values():
    config = Config(handedness="Left", backend="lerobot", port="COM5", command_rate=15.0)
    assert config.handedness == "Left"
    assert config.command_rate == pytest.approx(15.0)


# --- config profiles ------------------------------------------------------


def write_profile(tmp_path, body: str):
    path = tmp_path / "profile.toml"
    path.write_text(body)
    return path


def parse_with_profile(path, argv: list[str]):
    parser = build_parser()
    apply_config_file(parser, path)
    return config_from_args(parser.parse_args(argv))


def test_profile_overrides_defaults(tmp_path):
    path = write_profile(tmp_path, 'link1 = 0.15\nworkspace = [0.1, 0.3, -0.05, 0.2]\n')
    config = parse_with_profile(path, [])
    assert config.arm.link1 == pytest.approx(0.15)
    assert config.workspace.x_max == pytest.approx(0.3)


def test_explicit_flag_beats_the_profile(tmp_path):
    path = write_profile(tmp_path, 'link1 = 0.15\nmax_joint_speed = 2.0\n')
    config = parse_with_profile(path, ["--link1", "0.2"])
    assert config.arm.link1 == pytest.approx(0.2)     # flag wins
    assert config.max_joint_speed == pytest.approx(2.0)  # profile still applies


def test_unknown_profile_key_is_rejected(tmp_path):
    path = write_profile(tmp_path, "linkk1 = 0.15\n")
    with pytest.raises(ValueError, match="unknown setting"):
        apply_config_file(build_parser(), path)


def test_main_reports_a_bad_profile_without_starting(tmp_path, capsys):
    path = write_profile(tmp_path, "nope = 1\n")
    assert main(["--config", str(path)]) == 2
    assert "unknown setting" in capsys.readouterr().err


# --- bimanual arm bindings -------------------------------------------------


def test_arm_bindings_parse_into_two_arms():
    config = parse([
        "--backend", "ros2",
        "--arm", "Left:l_j1,l_j4,l_f1,l_f2",
        "--arm", "Right:r_j1,r_j4,r_f1,r_f2",
    ])
    assert [b.hand for b in config.arms] == ["Left", "Right"]
    assert config.arms[0].joint1 == "l_j1"
    assert config.arms[1].gripper_mirror == "r_f2"


def test_a_single_arm_binding_is_built_from_the_motor_flags():
    config = parse(["--joint1-motor", "shoulder", "--joint2-motor", "elbow"])
    assert len(config.arms) == 1
    assert config.arms[0].joint1 == "shoulder"
    assert config.arms[0].hand == "any"


def test_a_mirrorless_arm_binding_is_allowed():
    config = parse(["--arm", "Right:j1,j4,grip"])
    assert config.arms[0].gripper_mirror is None


def test_a_malformed_arm_binding_is_rejected():
    for bad in ["Left", "Left:only,two", "Left:a,b,c,d,e"]:
        with pytest.raises(ValueError):
            parse(["--arm", bad])
