"""End-to-end tests for the control loop.

These drive :class:`~vision_teleop.session.TeleopSession` frame by frame from a
synthetic hand and a synthetic clock, with the mock arm on the other end. The
whole pipeline runs - smoothing, engagement, mapping, IK, limits, throttle -
without a camera, a model or a robot.
"""

from __future__ import annotations

import csv
import math

import pytest

from vision_teleop.backends.mock import MockArm
from vision_teleop.command import ArmCommand
from vision_teleop.config import ArmConfig, Config, WorkspaceConfig
from vision_teleop.session import TeleopSession, TeleopState

from .synthetic import SyntheticHand


def make_session(**overrides) -> tuple[TeleopSession, MockArm]:
    base = {
        "arm": ArmConfig(link1=0.12, link2=0.12),
        "workspace": WorkspaceConfig(x_min=0.06, x_max=0.21, z_min=-0.04, z_max=0.16),
        "engage_frames": 3,
        "command_rate": 1000.0,     # no throttling unless a test asks for it
        "hand_loss_timeout": 0.5,
        "max_joint_speed": 1000.0,
        "target_deadband": 0.0,
        "euro_min_cutoff": 60.0,
        "euro_beta": 0.0,
    }
    base.update(overrides)
    config = Config(**base)
    backend = MockArm()
    backend.connect()
    return TeleopSession(config, backend), backend


def feed(session: TeleopSession, hand: SyntheticHand | None, frames: int, t0: float = 0.0):
    """Run ``frames`` frames at 30 fps; returns the last FrameResult."""
    result = None
    for i in range(frames):
        landmarks = hand.landmarks() if hand is not None else None
        result = session.process(landmarks, t0 + i / 30, "Right")
    return result


# --- engagement handshake --------------------------------------------------


def test_no_hand_means_no_commands():
    session, backend = make_session()
    result = feed(session, None, 10)
    assert result.state is TeleopState.LOST
    assert backend.command_count == 0


def test_a_hand_must_persist_before_commands_flow():
    session, backend = make_session(engage_frames=5)
    result = session.process(SyntheticHand().landmarks(), 0.0, "Right")
    assert result.state is TeleopState.ACQUIRING
    assert backend.command_count == 0

    result = feed(session, SyntheticHand(), 6, t0=1 / 30)
    assert result.state is TeleopState.ENGAGED
    assert backend.command_count > 0


def test_a_single_frame_false_positive_never_reaches_the_arm():
    session, backend = make_session(engage_frames=4)
    session.process(SyntheticHand().landmarks(), 0.0, "Right")
    session.process(None, 1 / 30, "")
    assert backend.command_count == 0


def test_the_engage_key_gates_commands():
    session, backend = make_session()
    feed(session, SyntheticHand(), 6)
    sent_while_engaged = backend.command_count
    assert sent_while_engaged > 0

    session.toggle_engaged()
    result = feed(session, SyntheticHand(), 6, t0=1.0)
    assert result.state is TeleopState.DISENGAGED
    assert backend.command_count == sent_while_engaged

    session.toggle_engaged()
    feed(session, SyntheticHand(), 6, t0=2.0)
    assert backend.command_count > sent_while_engaged


def test_handedness_filter_ignores_the_wrong_hand():
    session, backend = make_session(handedness="Left")
    for i in range(10):
        session.process(SyntheticHand().landmarks(), i / 30, "Right")
    assert backend.command_count == 0

    for i in range(10):
        session.process(SyntheticHand().landmarks(), 1.0 + i / 30, "Left")
    assert backend.command_count > 0


# --- hand-loss watchdog ----------------------------------------------------


def test_a_brief_dropout_holds_the_last_pose():
    session, backend = make_session(hand_loss_timeout=0.5)
    feed(session, SyntheticHand(palm=(0.6, 0.4)), 6)
    last = backend.history[-1]

    result = session.process(None, 6 / 30 + 0.1, "")
    assert result.state is TeleopState.HOLDING
    assert backend.history[-1].target == pytest.approx(last.target)


def test_a_long_dropout_parks_the_arm_exactly_once():
    session, backend = make_session(hand_loss_timeout=0.3, arm=ArmConfig(home=(0.0, 1.2)))
    feed(session, SyntheticHand(), 6)

    result = session.process(None, 5.0, "")
    assert result.state is TeleopState.LOST
    assert result.command is not None
    assert result.command.joints.joint2 == pytest.approx(1.2)

    count_after_home = backend.command_count
    for i in range(10):
        session.process(None, 6.0 + i / 30, "")
    # Re-sending home every frame would fight anyone repositioning the arm.
    assert backend.command_count == count_after_home


def test_the_arm_re_engages_after_the_hand_comes_back():
    session, backend = make_session(hand_loss_timeout=0.3)
    feed(session, SyntheticHand(), 6)
    session.process(None, 5.0, "")
    result = feed(session, SyntheticHand(palm=(0.4, 0.6)), 6, t0=6.0)
    assert result.state is TeleopState.ENGAGED
    assert backend.command_count > 0


def test_a_degenerate_hand_is_treated_as_a_miss():
    session, backend = make_session()
    # Far enough away that the landmarks are noise, not a hand.
    result = feed(session, SyntheticHand(width=0.004), 10)
    assert result.state in (TeleopState.LOST, TeleopState.HOLDING)
    assert backend.command_count == 0


# --- throttling ------------------------------------------------------------


def test_the_command_rate_throttles_writes():
    session, backend = make_session(command_rate=10.0, engage_frames=1)
    # One second of 30 fps frames against a 10 Hz command rate.
    feed(session, SyntheticHand(), 30)
    assert 8 <= backend.command_count <= 12


def test_every_frame_is_sent_when_the_rate_is_high():
    session, backend = make_session(command_rate=1000.0, engage_frames=1)
    feed(session, SyntheticHand(), 20)
    assert backend.command_count == 20


# --- the pipeline as a whole ----------------------------------------------


def test_a_hand_sweep_produces_a_monotonic_arm_sweep():
    session, backend = make_session(engage_frames=1)
    t = 0.0
    for step in range(30):
        u = 0.25 + step * (0.5 / 29)      # sweep left to right across the region
        session.process(SyntheticHand(palm=(u, 0.5)).landmarks(), t, "Right")
        t += 1 / 30

    xs = [c.target[0] for c in backend.history]
    assert all(b >= a - 1e-9 for a, b in zip(xs, xs[1:], strict=False))
    assert xs[-1] > xs[0]


def test_every_command_respects_the_joint_speed_ceiling():
    session, backend = make_session(max_joint_speed=1.5, engage_frames=1)
    t = 0.0
    for step in range(40):
        palm = (0.75, 0.15) if step % 2 else (0.25, 0.85)
        session.process(SyntheticHand(palm=palm).landmarks(), t, "Right")
        t += 1 / 30

    dt = 1 / 30
    for a, b in zip(backend.history, backend.history[1:], strict=False):
        assert abs(b.joints.joint1 - a.joints.joint1) <= 1.5 * dt + 1e-6
        assert abs(b.joints.joint2 - a.joints.joint2) <= 1.5 * dt + 1e-6


def test_every_command_is_finite_and_within_limits():
    session, backend = make_session(engage_frames=1)
    t = 0.0
    for u in (0.0, 0.2, 0.5, 0.8, 1.0):
        for v in (0.0, 0.3, 0.6, 1.0):
            session.process(SyntheticHand(palm=(u, v)).landmarks(), t, "Right")
            t += 1 / 30

    cfg = session.config.arm
    for c in backend.history:
        assert math.isfinite(c.joints.joint1)
        assert math.isfinite(c.joints.joint2)
        assert cfg.joint1_min <= c.joints.joint1 <= cfg.joint1_max
        assert cfg.joint2_min <= c.joints.joint2 <= cfg.joint2_max
        assert 0.0 <= c.gripper <= 1.0


def _chatter(history) -> float:
    """Mean absolute joint-1 change per frame, in radians."""
    settled = history[40:]
    steps = [
        abs(b.joints.joint1 - a.joints.joint1)
        for a, b in zip(settled, settled[1:], strict=False)
    ]
    return sum(steps) / len(steps)


def _run_jittered_hand(**overrides) -> list:
    import random

    rng = random.Random(11)      # same noise for every configuration
    session, backend = make_session(engage_frames=1, max_joint_speed=1000.0, **overrides)
    t = 0.0
    for _ in range(120):
        jittered = SyntheticHand(palm=(0.5 + rng.gauss(0, 0.004), 0.5 + rng.gauss(0, 0.004)))
        session.process(jittered.landmarks(), t, "Right")
        t += 1 / 30
    return backend.history


def test_smoothing_cuts_joint_chatter_from_a_jittering_hand():
    """The point of the filter stack, measured against the same noise unfiltered."""
    unfiltered = _run_jittered_hand(landmark_smoothing=1.0, euro_min_cutoff=60.0, euro_beta=0.0)
    filtered = _run_jittered_hand(landmark_smoothing=0.25, euro_min_cutoff=0.8, euro_beta=0.01)

    assert _chatter(filtered) < _chatter(unfiltered) * 0.25


def test_a_still_hand_produces_a_practically_still_arm():
    filtered = _run_jittered_hand(landmark_smoothing=0.25, euro_min_cutoff=0.8, euro_beta=0.01)
    # A tenth of a degree per frame is below what a servo resolves.
    assert _chatter(filtered) < math.radians(0.1)


# --- recording -------------------------------------------------------------


def test_commands_can_be_recorded_to_csv(tmp_path):
    path = tmp_path / "session.csv"
    session, backend = make_session(engage_frames=1, record_path=str(path))
    feed(session, SyntheticHand(), 10)
    session.close()

    with path.open() as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == list(ArmCommand.csv_header())
    assert len(rows) == backend.command_count + 1
    assert len(rows[1]) == len(rows[0])


# --- routing hands to arms -------------------------------------------------


def test_each_binding_gets_its_own_hand():
    from vision_teleop.app import _hand_for

    left = SyntheticHand(palm=(0.3, 0.5)).landmarks()
    right = SyntheticHand(palm=(0.7, 0.5)).landmarks()
    hands = [(left, "Left"), (right, "Right")]

    assert _hand_for(hands, "Left") == (left, "Left")
    assert _hand_for(hands, "Right") == (right, "Right")


def test_a_binding_whose_hand_is_absent_sees_nothing():
    from vision_teleop.app import _hand_for

    only_right = [(SyntheticHand().landmarks(), "Right")]
    # Not "some other hand" - the left arm must read this exactly as no hand,
    # so its watchdog holds and parks instead of following the wrong hand.
    assert _hand_for(only_right, "Left") == (None, "")
    assert _hand_for([], "Right") == (None, "")


def test_a_single_arm_takes_whichever_hand_is_there():
    from vision_teleop.app import _hand_for

    points = SyntheticHand().landmarks()
    assert _hand_for([(points, "Left")], "any") == (points, "Left")
