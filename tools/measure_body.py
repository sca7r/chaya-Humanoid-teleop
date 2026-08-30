#!/usr/bin/env python3
"""Measure the one number that cannot be taken with a tape: shoulder_width_m.

``--depth lengths`` turns a limb's apparent size into an angle, and the scale
that makes apparent sizes into metres comes from ``shoulder_width_m`` at
``standoff_m``. That makes it a stand-in for the camera's focal length rather
than an anatomy question - and MediaPipe's shoulder landmarks are not where a
tape naturally goes, so a correctly measured body still gives the wrong number.

This measures it instead, from limbs whose length you DO know. A limb square to
the camera spans ``L * f / D`` in the image, so

    shoulder_width = shoulder_span_on_screen * L / (that limb's span on screen)

needs no depth at all. Four limbs and the torso give five answers; they should
agree, and where they do not the report says which measurement to distrust.

    python3 tools/measure_body.py --config configs/openarm.toml

**Hold a T-pose**: face the camera square on, both arms straight out to the
sides at shoulder height, palms forward, elbows locked. Every segment is then
in the image plane, which is the only pose where its apparent length means what
this arithmetic assumes.

Sweeping an arm and taking the largest span was tried first and is worse: the
maximum is whatever frame the landmarks jittered outward on, and a limb that
never happened to come square is simply under-measured with nothing to say so.
A held pose is measured with a median, and left against right says whether the
body was actually square.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2  # noqa: E402

from vision_teleop.cli import apply_config_file, build_parser, config_from_args  # noqa: E402
from vision_teleop.overlay import draw_pose  # noqa: E402
from vision_teleop.pose import extract_image_landmarks  # noqa: E402
from vision_teleop.tracker import PoseTracker  # noqa: E402

MIN_VISIBILITY = 0.6


def span(a, b, aspect: float) -> float:
    """Distance between two landmarks, in units of frame width."""
    return ((a.x - b.x) ** 2 + ((a.y - b.y) / aspect) ** 2) ** 0.5


WINDOW = "T-pose: arms straight out, face the lens"


def annotate(frame, points, aspect: float, banner: str) -> bool:
    """Draw the skeleton and the three things the operator has to get right.

    Used by the countdown and by the measurement itself, so what someone sees
    while getting into position is exactly what is about to be measured - a
    preview that only appears once recording starts is a preview of a decision
    already made.

    Returns whether the pose is currently good enough to measure.
    """
    draw_pose(frame, points)

    # Left against right, on BOTH segments. Showing only the upper arm is worse
    # than showing nothing: the operator squares up the number on screen, the
    # forearm stays crooked, and the run looks fine until the numbers come out.
    skews = {}
    for name, (la, lb, ra, rb) in (("upper", (11, 13, 12, 14)), ("fore", (13, 15, 14, 16))):
        left = span(points[la], points[lb], aspect)
        right = span(points[ra], points[rb], aspect)
        skews[name] = abs(left - right) / ((left + right) / 2.0) if left + right > 0 else 0.0
    square = max(skews.values()) < 0.03

    # The hips are the bottom of the ruler. Standing close enough to push them
    # past the frame edge does not lose the measurement - it makes MediaPipe
    # invent one, which is worse, because it looks like data. This is what made
    # torso_m wander across four sessions.
    hips = all(
        float(getattr(points[i], "visibility", 1.0)) >= MIN_VISIBILITY and points[i].y < 0.98
        for i in (23, 24)
    )

    ready = square and hips
    cv2.putText(
        frame,
        f"{banner}   upper {skews['upper'] * 100:4.1f}%   fore {skews['fore'] * 100:4.1f}%",
        (16, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (110, 220, 120) if square else (40, 170, 255),
        2,
        cv2.LINE_AA,
    )
    if not hips:
        cv2.putText(frame, "STEP BACK - HIPS NOT IN FRAME", (16, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 255), 3, cv2.LINE_AA)
    elif not square:
        cv2.putText(frame, "BOTH ARM FIGURES MUST BE UNDER 3%", (16, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 170, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "READY - HOLD STILL", (16, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (110, 220, 120), 3, cv2.LINE_AA)
    return ready


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="profile to read tapes from")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--countdown",
        type=float,
        default=20.0,
        help="seconds to get into position before measuring starts",
    )
    args, rest = parser.parse_known_args()

    teleop_parser = build_parser()
    if args.config is not None:
        apply_config_file(teleop_parser, args.config)
    config = config_from_args(teleop_parser.parse_args(rest))

    capture = cv2.VideoCapture(config.camera_index)
    if not capture.isOpened():
        print("Could not open the camera.", file=sys.stderr)
        return 2
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    # Every segment the T-pose puts in the image plane, measured every frame.
    tracks: dict[str, list[float]] = {
        "shoulders": [],
        "torso": [],
        "left upper arm": [],
        "right upper arm": [],
        "left forearm": [],
        "right forearm": [],
    }

    with PoseTracker(config) as tracker:
        # The model takes a couple of seconds to load and the camera a moment
        # to settle. Both happen before the countdown, or they would be spent
        # inside the window while the operator holds a pose nobody is watching.
        for _ in range(10):
            capture.read()

        # The countdown is spent in front of the preview, not blind. The
        # operator has to launch this and then walk back far enough for their
        # hips to be in shot, and five silent seconds at a keyboard is not
        # enough for that - every early run measured somebody still walking.
        print(
            f"  {args.countdown:.0f} s to get into position - walk back until the "
            "window says your hips are in frame.",
            flush=True,
        )
        # One clock across both phases. MediaPipe's VIDEO mode refuses a
        # timestamp that goes backwards, and the countdown and the measurement
        # are the same stream of frames to it, however differently they are
        # treated here.
        lead = time.monotonic()

        def stamp() -> int:
            return int((time.monotonic() - lead) * 1000)

        while (left := args.countdown - (time.monotonic() - lead)) > 0:
            ok, frame = capture.read()
            if not ok:
                continue
            if config.mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            points = extract_image_landmarks(tracker.detect(rgb, stamp()))
            if points is not None:
                annotate(frame, points, w / h, f"GET IN POSITION - {left:4.1f}s")
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                capture.release()
                cv2.destroyAllWindows()
                print("Stopped.", file=sys.stderr)
                return 1

        print(
            f"GO - hold the T-pose for {args.seconds:.0f} s: "
            "arms straight out, facing the lens.\n"
        )
        start = time.monotonic()
        announced = 0

        while (elapsed := time.monotonic() - start) < args.seconds:
            ok, frame = capture.read()
            if not ok:
                continue
            if config.mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            aspect = w / h
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            points = extract_image_landmarks(tracker.detect(rgb, stamp()))
            if points is None:
                continue

            def seen(*indices) -> bool:
                return all(getattr(points[i], "visibility", 1.0) >= MIN_VISIBILITY for i in indices)

            if seen(11, 12):
                tracks["shoulders"].append(span(points[11], points[12], aspect))
            if seen(11, 12, 23, 24):
                # Left and right sides averaged: one hip is often the less
                # certain of the two, and the spine is the mean of them.
                tracks["torso"].append(
                    (span(points[11], points[23], aspect) + span(points[12], points[24], aspect))
                    / 2.0
                )
            for side, shoulder, elbow, wrist in (("left", 11, 13, 15), ("right", 12, 14, 16)):
                if seen(shoulder, elbow):
                    tracks[f"{side} upper arm"].append(
                        span(points[shoulder], points[elbow], aspect)
                    )
                if seen(elbow, wrist):
                    tracks[f"{side} forearm"].append(span(points[elbow], points[wrist], aspect))

            annotate(frame, points, aspect, f"{args.seconds - elapsed:4.1f}s left")
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

            if int(elapsed) > announced:
                announced = int(elapsed)
                print(
                    f"  {args.seconds - elapsed:4.0f} s left"
                    f"   frames with a body: {len(tracks['shoulders'])}"
                )

    capture.release()
    cv2.destroyAllWindows()
    if len(tracks["shoulders"]) < 10:
        print(
            "Not enough frames with a visible body - stand in shot and try again.",
            file=sys.stderr,
        )
        return 1

    seen_span = {name: statistics.median(v) for name, v in tracks.items() if len(v) >= 10}

    # Refuse rather than report. Every number below is a ratio against another
    # segment, so one missing limb does not degrade the answer gracefully - it
    # produces a confident, wrong one. A run with no right arm once printed a
    # 13.8 cm shoulder width and a paste-ready block underneath it.
    missing = [
        name
        for name in (
            "torso", "left upper arm", "right upper arm", "left forearm", "right forearm"
        )
        if name not in seen_span
    ]
    if missing:
        print(
            "Not measured on enough frames: " + ", ".join(missing) + ".\n"
            "Stand further back so your whole body is in frame, with both arms\n"
            "clear of the background, and try again.",
            file=sys.stderr,
        )
        return 1

    shoulder_span = seen_span["shoulders"]
    upper = statistics.mean(
        [v for k, v in seen_span.items() if k.endswith("upper arm")]
    )
    # Shoulders run about 1.3 upper arms across. Far outside that and the body
    # was turned side-on, which collapses the span towards nothing.
    if not 0.8 <= shoulder_span / upper <= 2.0:
        print(
            f"Your shoulders measure {shoulder_span / upper:.2f} upper arms across, "
            "which no body does.\nYou were turned side-on to the camera, or only "
            "part of you was detected.\nFace the lens square and try again.",
            file=sys.stderr,
        )
        return 1
    print(f"\nshoulder span on screen  {shoulder_span:.4f} of the frame width")

    tapes = {
        "torso": config.torso_m,
        "left upper arm": config.upper_arm_m,
        "right upper arm": config.upper_arm_m,
        "left forearm": config.forearm_m,
        "right forearm": config.forearm_m,
    }
    estimates = {
        name: shoulder_span * tapes[name] / seen
        for name, seen in seen_span.items()
        if name in tapes
    }

    print("\nshoulder_width_m implied by each measurement you gave:")
    for name, value in sorted(estimates.items()):
        print(f"  {name:<16} {value:.3f} m   (on screen {seen_span[name]:.4f})")

    # What the profile actually wants is the distance between MediaPipe's
    # LANDMARKS, which is not where a tape goes. Only the ratio of a length to
    # the scale matters, so anchoring on one tape number fixes the scale and
    # the rest of the set follows from what the camera just measured. Every
    # segment then reads zero lean in this pose, which is the point: a limb
    # that measures shorter than configured has its shortfall explained as
    # lean, and that lean is invented.
    scale = config.upper_arm_m / statistics.mean(
        [v for k, v in seen_span.items() if k.endswith("upper arm")]
    )
    print("\nPaste into your profile - landmark distances, anchored on your")
    print(f"upper-arm tape of {config.upper_arm_m:.3f} m:\n")
    for key, name in (
        ("upper_arm_m", "upper arm"),
        ("forearm_m", "forearm"),
        ("shoulder_width_m", "shoulders"),
        ("torso_m", "torso"),
    ):
        if name == "shoulders":
            seen = seen_span["shoulders"]
        elif name == "torso":
            seen = seen_span.get("torso")
        else:
            seen = statistics.mean([v for k, v in seen_span.items() if k.endswith(name)])
        if seen is not None:
            print(f"  {key} = {seen * scale:.3f}")

    # What each disagreement means, so the number is not adopted blindly.
    #
    # Which invariant to test matters. Per-segment symmetry is the obvious
    # check and it is the wrong one: MediaPipe places the elbow at slightly
    # different points along each arm, so an upper arm reading short comes with
    # a forearm reading long on the same side, and both trip a per-segment
    # threshold on a body that was perfectly square. What a body cannot do is
    # have two different-length ARMS - shoulder to wrist is the real constraint,
    # and the elbow's wander cancels out of it. Measured on one operator: 8.9%
    # and 8.2% per segment against 0.46% on the totals.
    def asymmetry(a: str, b: str | None = None) -> float | None:
        def side(prefix: str) -> float | None:
            first = seen_span.get(f"{prefix} {a}")
            if first is None:
                return None
            if b is None:
                return first
            second = seen_span.get(f"{prefix} {b}")
            return None if second is None else first + second

        left, right = side("left"), side("right")
        if left is None or right is None:
            return None
        return abs(left - right) / ((left + right) / 2.0)

    whole = asymmetry("upper arm", "forearm")
    if whole is not None and whole > 0.05:
        print(
            f"\nYour two arms differ by {whole * 100:.1f}% end to end, which a body "
            "cannot do.\nYou were turned away from the camera, or one arm was not "
            "straight. Hold the\npose square and try again - nothing below is "
            "trustworthy until that is fixed."
        )
    else:
        for limb in ("upper arm", "forearm"):
            skew = asymmetry(limb)
            if skew is not None and skew > 0.05:
                print(
                    f"\nYour two {limb}s differ by {skew * 100:.1f}% while your arms "
                    f"match end to end.\nThat is MediaPipe sliding the elbow along the "
                    "arm, not your posture - long sleeves\nand a dark top are the usual "
                    "cause. The two sides err in opposite directions, so\nthe averages "
                    "below largely cancel it, but a contrasting short-sleeved top\n"
                    "would measure this better."
                )

    print(
        "\nThese will not match your tape, and should not: a landmark is not a\n"
        "shoulder tip or a wrist crease. What matters is that they match each\n"
        "other and the camera, which they now do."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
