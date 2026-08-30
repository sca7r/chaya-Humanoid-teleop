"""Tests for the hand-to-command mapping.

These cover the behaviours an operator would notice: raising a hand raises the
tool, pinching closes the gripper, a fist freezes the arm, and no amount of
hand speed produces a joint step larger than the configured ceiling.
"""

from __future__ import annotations

import math

import pytest

from vision_teleop.config import ArmConfig, Config, WorkspaceConfig
from vision_teleop.hand import build_hand_state
from vision_teleop.mapping import HandMapper

from .synthetic import SyntheticHand


def make_config(**overrides) -> Config:
    base = {
        "arm": ArmConfig(link1=0.12, link2=0.12),
        "workspace": WorkspaceConfig(x_min=0.06, x_max=0.21, z_min=-0.04, z_max=0.16),
        "input_region": (0.2, 0.15, 0.8, 0.85),
        "target_deadband": 0.0,
        "euro_min_cutoff": 60.0,   # effectively off, so tests see raw mapping
        "euro_beta": 0.0,
    }
    base.update(overrides)
    return Config(**base)


def state(hand: SyntheticHand, config: Config):
    built = build_hand_state(
        hand.landmarks(), pinch_closed=config.pinch_closed, pinch_open=config.pinch_open
    )
    assert built is not None
    return built


# --- workspace mapping -----------------------------------------------------


def test_region_corners_map_to_workspace_corners():
    cfg = make_config()
    mapper = HandMapper(cfg)
    ws = cfg.workspace

    assert mapper.hand_to_workspace((0.2, 0.85)) == pytest.approx((ws.x_min, ws.z_min))
    assert mapper.hand_to_workspace((0.8, 0.15)) == pytest.approx((ws.x_max, ws.z_max))


def test_raising_the_hand_raises_the_tool():
    mapper = HandMapper(make_config())
    low = mapper.hand_to_workspace((0.5, 0.8))
    high = mapper.hand_to_workspace((0.5, 0.2))
    assert high[1] > low[1]


def test_positions_outside_the_region_clamp_to_its_edge():
    cfg = make_config()
    mapper = HandMapper(cfg)
    assert mapper.hand_to_workspace((0.0, 0.5))[0] == pytest.approx(cfg.workspace.x_min)
    assert mapper.hand_to_workspace((1.0, 0.5))[0] == pytest.approx(cfg.workspace.x_max)


def test_invert_x_mirrors_the_reach_axis():
    normal = HandMapper(make_config())
    flipped = HandMapper(make_config(invert_x=True))
    assert normal.hand_to_workspace((0.25, 0.5))[0] < normal.hand_to_workspace((0.75, 0.5))[0]
    assert flipped.hand_to_workspace((0.25, 0.5))[0] > flipped.hand_to_workspace((0.75, 0.5))[0]


def test_in_input_region_detects_the_boundary():
    mapper = HandMapper(make_config())
    assert mapper.in_input_region((0.5, 0.5))
    assert not mapper.in_input_region((0.05, 0.5))
    assert not mapper.in_input_region((0.5, 0.95))


# --- commands --------------------------------------------------------------


def test_a_command_puts_the_tool_on_the_target():
    cfg = make_config(max_joint_speed=1000.0)
    mapper = HandMapper(cfg)
    hand = state(SyntheticHand(palm=(0.5, 0.5)), cfg)

    mapper.update(hand, 0.0)
    command = mapper.update(hand, 1 / 30)
    tool = mapper.arm.forward(command.joints)
    assert tool == pytest.approx(command.target, abs=1e-6)
    assert command.reachable


def test_moving_the_hand_moves_the_commanded_target():
    cfg = make_config(max_joint_speed=1000.0)
    mapper = HandMapper(cfg)

    first = mapper.update(state(SyntheticHand(palm=(0.35, 0.6)), cfg), 0.0)
    second = mapper.update(state(SyntheticHand(palm=(0.65, 0.3)), cfg), 1 / 30)
    assert second.target[0] > first.target[0]
    assert second.target[1] > first.target[1]


def test_pinching_closes_the_gripper():
    cfg = make_config(gripper_smoothing=1.0)
    mapper = HandMapper(cfg)

    open_cmd = mapper.update(state(SyntheticHand(pinch=1.4), cfg), 0.0)
    assert open_cmd.gripper > 0.9
    assert not open_cmd.gripper_closed

    closed_cmd = mapper.update(state(SyntheticHand(pinch=0.15), cfg), 1 / 30)
    assert closed_cmd.gripper < 0.1
    assert closed_cmd.gripper_closed


def test_gripper_does_not_chatter_inside_the_dead_band():
    cfg = make_config(gripper_smoothing=1.0)
    mapper = HandMapper(cfg)
    t = 0.0
    states = []
    # A pinch hovering right around the mid-point of the Schmitt band.
    for pinch in (0.7, 0.72, 0.69, 0.71, 0.7):
        t += 1 / 30
        states.append(mapper.update(state(SyntheticHand(pinch=pinch), cfg), t).gripper_closed)
    assert len(set(states)) == 1


# --- clutch ----------------------------------------------------------------


def test_a_fist_freezes_the_target():
    cfg = make_config(max_joint_speed=1000.0)
    mapper = HandMapper(cfg)

    mapper.update(state(SyntheticHand(palm=(0.35, 0.5), curl=0.0), cfg), 0.0)
    held = mapper.update(state(SyntheticHand(palm=(0.35, 0.5), curl=0.0), cfg), 1 / 30)

    # Hand moves right across the region, but balled into a fist.
    clutched = mapper.update(state(SyntheticHand(palm=(0.75, 0.5), curl=1.0), cfg), 2 / 30)
    assert clutched.target == pytest.approx(held.target)
    assert not clutched.engaged


def test_releasing_the_clutch_resumes_from_the_new_hand_position():
    cfg = make_config(max_joint_speed=1000.0)
    mapper = HandMapper(cfg)

    start = mapper.update(state(SyntheticHand(palm=(0.35, 0.5)), cfg), 0.0)
    mapper.update(state(SyntheticHand(palm=(0.75, 0.5), curl=1.0), cfg), 1 / 30)

    # The filter stays warm through the clutch, so releasing it resumes at the
    # new hand position rather than sliding there from the pre-clutch pose.
    resumed = mapper.update(state(SyntheticHand(palm=(0.75, 0.5), curl=0.0), cfg), 2 / 30)
    assert resumed.engaged
    assert resumed.target[0] > start.target[0]

    t = 2 / 30
    hand = state(SyntheticHand(palm=(0.75, 0.5), curl=0.0), cfg)
    for _ in range(10):
        t += 1 / 30
        resumed = mapper.update(hand, t)

    # Measured against the palm centroid the mapper actually tracks, which sits
    # a little left of the synthetic hand's nominal centre.
    expected = mapper.hand_to_workspace(hand.palm)
    assert resumed.target == pytest.approx(expected, abs=1e-3)


def test_the_clutch_freezes_the_gripper_too():
    """A fist reads as a closed pinch, which is not what the operator meant."""
    cfg = make_config(gripper_smoothing=1.0)
    mapper = HandMapper(cfg)

    before = mapper.update(state(SyntheticHand(pinch=1.4, curl=0.0), cfg), 0.0)
    during = mapper.update(state(SyntheticHand(pinch=0.1, curl=1.0), cfg), 1 / 30)
    assert during.gripper == pytest.approx(before.gripper)


def test_clutch_can_be_disabled():
    cfg = make_config(fist_clutch=False, max_joint_speed=1000.0)
    mapper = HandMapper(cfg)
    mapper.update(state(SyntheticHand(palm=(0.35, 0.5)), cfg), 0.0)
    moved = mapper.update(state(SyntheticHand(palm=(0.75, 0.5), curl=1.0), cfg), 1 / 30)
    assert moved.engaged


# --- limits ----------------------------------------------------------------


def test_no_frame_exceeds_the_joint_speed_ceiling():
    cfg = make_config(max_joint_speed=1.0)
    mapper = HandMapper(cfg)
    dt = 1 / 30

    previous = mapper.update(state(SyntheticHand(palm=(0.25, 0.85)), cfg), 0.0)
    t = 0.0
    # Snap the hand corner to corner every frame, the worst case for the arm.
    for i in range(1, 12):
        t += dt
        palm = (0.75, 0.15) if i % 2 else (0.25, 0.85)
        command = mapper.update(state(SyntheticHand(palm=palm), cfg), t)
        assert abs(command.joints.joint1 - previous.joints.joint1) <= 1.0 * dt + 1e-9
        assert abs(command.joints.joint2 - previous.joints.joint2) <= 1.0 * dt + 1e-9
        previous = command


def test_the_dead_band_suppresses_tiny_target_changes():
    cfg = make_config(target_deadband=0.01, max_joint_speed=1000.0)
    mapper = HandMapper(cfg)

    first = mapper.update(state(SyntheticHand(palm=(0.5, 0.5)), cfg), 0.0)
    # A palm shift far below one dead band of workspace travel.
    second = mapper.update(state(SyntheticHand(palm=(0.5005, 0.5)), cfg), 1 / 30)
    assert second.target == pytest.approx(first.target)


def test_joint_limits_are_respected_across_the_whole_region():
    cfg = make_config(
        arm=ArmConfig(link1=0.12, link2=0.12, joint1_min=-0.5, joint1_max=0.5),
        max_joint_speed=1000.0,
    )
    mapper = HandMapper(cfg)
    t = 0.0
    for u in (0.2, 0.4, 0.6, 0.8):
        for v in (0.15, 0.5, 0.85):
            t += 1 / 30
            command = mapper.update(state(SyntheticHand(palm=(u, v)), cfg), t)
            assert -0.5 <= command.joints.joint1 <= 0.5


def test_targets_beyond_reach_are_flagged_not_dropped():
    # A workspace deliberately wider than the arm can serve.
    cfg = make_config(
        workspace=WorkspaceConfig(x_min=0.05, x_max=0.6, z_min=-0.1, z_max=0.3),
        max_joint_speed=1000.0,
    )
    mapper = HandMapper(cfg)
    command = mapper.update(state(SyntheticHand(palm=(0.8, 0.15)), cfg), 0.0)
    assert not command.reachable
    assert math.isfinite(command.joints.joint1)


# --- hold and home ---------------------------------------------------------


def test_hold_command_is_none_before_the_first_frame():
    assert HandMapper(make_config()).hold_command(0.0) is None


def test_hold_command_repeats_the_last_pose():
    cfg = make_config(max_joint_speed=1000.0)
    mapper = HandMapper(cfg)
    live = mapper.update(state(SyntheticHand(palm=(0.6, 0.4)), cfg), 0.0)
    held = mapper.hold_command(1.0)
    assert held is not None
    assert held.target == pytest.approx(live.target)
    assert not held.engaged


def test_home_command_uses_the_configured_pose():
    cfg = make_config(arm=ArmConfig(link1=0.12, link2=0.12, home=(0.2, 1.0)))
    mapper = HandMapper(cfg)
    command = mapper.home_command(0.0)
    assert command.joints.joint1 == pytest.approx(0.2)
    assert command.joints.joint2 == pytest.approx(1.0)
    assert not command.engaged


def test_reset_clears_the_held_target():
    cfg = make_config()
    mapper = HandMapper(cfg)
    mapper.update(state(SyntheticHand(), cfg), 0.0)
    mapper.reset()
    assert mapper.hold_command(1.0) is None

