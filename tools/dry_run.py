#!/usr/bin/env python3
"""Drive the whole pipeline from a scripted hand, with no camera and no robot.

Useful for three things: checking that a workspace and link geometry actually
produce sensible joint angles before you plug anything in, seeing what the
filters do to a chosen level of tracking noise, and having something to run in
CI that touches every stage of the control path.

    python3 tools/dry_run.py
    python3 tools/dry_run.py --noise 0.01 --link1 0.15 --link2 0.08
    python3 tools/dry_run.py --csv /tmp/dry_run.csv
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.synthetic import SyntheticHand  # noqa: E402
from vision_teleop.backends.mock import MockArm  # noqa: E402
from vision_teleop.config import ArmConfig, Config, WorkspaceConfig  # noqa: E402
from vision_teleop.session import TeleopSession  # noqa: E402


def trajectory(step: int, total: int) -> tuple[float, float, float, float]:
    """A scripted operator: sweep, pinch, clutch, release.

    Returns ``(u, v, pinch, curl)`` for one frame.
    """
    phase = step / total

    if phase < 0.3:
        # Sweep right across the input region, hand open.
        return (0.25 + phase / 0.3 * 0.5, 0.5, 1.3, 0.0)
    if phase < 0.45:
        # Hold still and close the fingers onto an object.
        return (0.75, 0.5, 1.3 - (phase - 0.3) / 0.15 * 1.1, 0.0)
    if phase < 0.7:
        # Carry it up and back to the left, still gripping.
        t = (phase - 0.45) / 0.25
        return (0.75 - t * 0.5, 0.5 - t * 0.25, 0.2, 0.0)
    if phase < 0.8:
        # Open the fingers to release.
        return (0.25, 0.25, 0.2 + (phase - 0.7) / 0.1 * 1.1, 0.0)
    # Clutch out with a fist and move the hand away, arm should not follow.
    return (0.25 + (phase - 0.8) * 2.0, 0.25, 1.3, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--noise",
        type=float,
        default=0.004,
        help="stddev of per-frame landmark jitter, normalised units",
    )
    parser.add_argument("--link1", type=float, default=0.12)
    parser.add_argument("--link2", type=float, default=0.12)
    parser.add_argument("--csv", default=None, help="write every command here")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    config = Config(
        backend="mock",
        engage_frames=3,
        command_rate=args.fps,
        arm=ArmConfig(link1=args.link1, link2=args.link2),
        workspace=WorkspaceConfig(),   # the tuned defaults
        record_path=args.csv,
    )

    backend = MockArm(log_every=0)
    backend.connect()
    session = TeleopSession(config, backend)

    t = 0.0
    for step in range(args.frames):
        u, v, pinch, curl = trajectory(step, args.frames)
        hand = SyntheticHand(
            palm=(u + rng.gauss(0, args.noise), v + rng.gauss(0, args.noise)),
            width=0.12,
            pinch=pinch,
            curl=curl,
        )
        session.process(hand.landmarks(), t, "Right")
        t += 1.0 / args.fps

    session.close()
    backend.disconnect()

    history = backend.history
    if not history:
        print("No commands were produced - check the engagement settings.")
        return 1

    j1 = [math.degrees(c.joints.joint1) for c in history]
    j2 = [math.degrees(c.joints.joint2) for c in history]
    steps = [
        abs(b.joints.joint1 - a.joints.joint1)
        for a, b in zip(history, history[1:], strict=False)
    ]
    clamped = sum(1 for c in history if not c.reachable)
    grips = sum(1 for a, b in zip(history, history[1:], strict=False)
                if a.gripper_closed != b.gripper_closed)

    print(f"frames processed     {args.frames}")
    print(f"commands sent        {len(history)}")
    print(f"joint 1 range        {min(j1):+7.1f} .. {max(j1):+7.1f} deg")
    print(f"joint 2 range        {min(j2):+7.1f} .. {max(j2):+7.1f} deg")
    print(f"peak joint speed     {max(steps) * args.fps:6.2f} rad/s "
          f"(ceiling {config.max_joint_speed:.2f})")
    print(f"targets clamped      {clamped} of {len(history)}")
    print(f"gripper transitions  {grips}")
    if args.csv:
        print(f"commands written to  {args.csv}")

    # The invariants the arm's safety depends on.
    assert max(steps) * args.fps <= config.max_joint_speed + 1e-6, "speed ceiling breached"
    assert all(math.isfinite(v) for v in j1 + j2), "non-finite joint angle"
    print("\ninvariants held: finite angles, speed ceiling respected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
