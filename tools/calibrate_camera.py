#!/usr/bin/env python3
"""Measure the lens once, so that measuring a body is not also measuring a lens.

Without this, ``--depth lengths`` has no idea what camera it is looking
through, so it infers one: ``focal = trunk_on_screen * standoff / torso_m``.
That works, but it makes ``torso_m`` do two jobs at once - it is both your
hip-to-shoulder distance and a stand-in for the focal length - and the lens
wins. It is why the shipped profile carries ``torso_m = 0.649`` for an operator
whose trunk is nowhere near 65 cm: the extra 30% is the lens, hiding inside an
anatomy number.

A chessboard separates them. OpenCV solves the pinhole model from a board of
known geometry held at enough angles, and afterwards the focal length is a
measured property of the camera, ``torso_m`` is a distance you can check with a
tape, and how far you stand from the lens is solved per frame instead of being
promised in a config file.

    python3 tools/calibrate_camera.py --config configs/openarm.toml

Print a chessboard (a 10x7 board of squares gives the default 9x6 INNER
corners), tape it to something rigid and flat - a clipboard, not your hand -
and hold it in front of the camera. SPACE keeps the view the detector has
found, and about a dozen views solve it. Then ``--calibration`` on the teleop:

    python3 -m vision_teleop --config configs/openarm.toml \\
        --calibration ~/.cache/vision-teleop/camera.json

**Vary the angle, not just the position.** Fifteen views of a board held flat
and square to the lens are fifteen copies of the same equation, and the solver
cannot separate focal length from distance out of them. Tilt it: near and far,
each corner of the frame, leaning left, right, top away, bottom away. The
report at the end says whether the set was actually varied.

Intrinsics belong to a lens AT A RESOLUTION. Calibrate at the resolution you
teleoperate at, or the principal point lands in the wrong place; the file
records what it was measured at and the teleop refuses to guess.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vision_teleop.cli import apply_config_file, build_parser, config_from_args  # noqa: E402
from vision_teleop.tracker import default_model_path  # noqa: E402

# Below about this many views the solve is under-determined in practice, whatever
# OpenCV reports back as a residual.
MIN_VIEWS = 8
# A reprojection error worse than this means the corners and the model disagree
# by most of a pixel, which is a board that flexed or a view that blurred.
GOOD_RMS_PX = 1.0
# How far the board must have moved since the last kept view for a new one to
# count, as a mean corner displacement in pixels. A held SPACE auto-repeats,
# and a burst of near-identical frames is one equation copied, not several
# views - which matters far more now that a view count ends the session.
MIN_SHIFT_PX = 40.0


def main() -> int:
    # Line-buffered, or a run whose output is piped shows nothing until it
    # exits - and this one is meant to be read while it is still going.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="profile, for camera settings")
    parser.add_argument("--cols", type=int, default=9, help="INNER corners across")
    parser.add_argument("--rows", type=int, default=6, help="INNER corners down")
    parser.add_argument(
        "--square",
        type=float,
        default=0.025,
        help="printed square edge, metres; only scales the board distances, not the lens",
    )
    parser.add_argument(
        "--views",
        type=int,
        default=15,
        help="stop and solve automatically once this many views are kept",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the intrinsics (default: alongside the models)",
    )
    args, rest = parser.parse_known_args()

    teleop_parser = build_parser()
    if args.config is not None:
        apply_config_file(teleop_parser, args.config)
    config = config_from_args(teleop_parser.parse_args(rest))
    out = args.out or default_model_path("camera.json")

    import cv2
    import numpy as np

    # One board, in its own coordinates: z = 0, squares of a known size. The
    # same array is reused for every view, which is what makes the solve
    # possible at all - the board is rigid, only the camera's view of it moves.
    board = np.zeros((args.rows * args.cols, 3), np.float32)
    board[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * args.square

    capture = cv2.VideoCapture(config.camera_index)
    if not capture.isOpened():
        print("Could not open the camera.", file=sys.stderr)
        return 2
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    object_points: list = []
    image_points: list = []
    size: tuple[int, int] | None = None

    notice = ""
    print(
        f"Hold a {args.cols}x{args.rows} inner-corner board up to the camera.\n"
        f"  SPACE  keep this view     it solves and saves itself at {args.views} views\n"
        "  ENTER  solve now with what has been kept so far\n"
        "Tilt the board between views - copies of one angle do not add information.\n"
    )

    while True:
        ok, frame = capture.read()
        if not ok:
            continue
        # NOT mirrored, unlike the teleop preview: flipping the frame flips the
        # board's handedness with it, and the solver would fit a lens that does
        # not exist.
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (grey.shape[1], grey.shape[0])

        found, corners = cv2.findChessboardCorners(
            grey,
            (args.cols, args.rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK,
        )
        if found:
            # Corner positions to sub-pixel accuracy. Whole-pixel corners put a
            # systematic error straight into the focal length.
            corners = cv2.cornerSubPix(
                grey,
                corners,
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
            )
            cv2.drawChessboardCorners(frame, (args.cols, args.rows), corners, found)

        colour = (110, 220, 120) if found else (60, 60, 255)
        cv2.putText(
            frame,
            f"{'BOARD FOUND - SPACE to keep' if found else 'no board'}    "
            f"kept: {len(image_points)}/{args.views}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
            cv2.LINE_AA,
        )
        if notice:
            cv2.putText(
                frame, notice, (16, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 170, 255), 2, cv2.LINE_AA,
            )
        cv2.imshow("camera calibration", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            shift = (
                float(np.mean(np.linalg.norm(corners - image_points[-1], axis=-1)))
                if image_points
                else MIN_SHIFT_PX
            )
            if shift < MIN_SHIFT_PX:
                # Refused rather than kept: with a target count ending the run,
                # letting auto-repeat through would finish the session on a set
                # of duplicates and write a confident, wrong lens.
                notice = "too close to the last view - move or tilt the board"
            else:
                notice = ""
                object_points.append(board.copy())
                image_points.append(corners)
                print(f"  kept view {len(image_points)} of {args.views}")
                if len(image_points) >= args.views:
                    print(f"\n{args.views} views kept - solving and saving.")
                    break
        # Every key that ends the loop ends it the same way: stop capturing and
        # solve what was collected. There is deliberately no keystroke that
        # discards the session - thirty-seven views were once thrown away by
        # one press of Esc, and a tool that can lose an operator's work to a
        # single key is a badly designed tool. Ctrl-C still abandons it.
        if key in (13, 10, ord("q"), 27):
            break

    capture.release()
    cv2.destroyAllWindows()

    if len(image_points) < MIN_VIEWS:
        print(
            f"Only {len(image_points)} views - {MIN_VIEWS} is the fewest worth solving. "
            "Nothing written.",
            file=sys.stderr,
        )
        return 1

    print(f"\nSolving from {len(image_points)} views...")
    rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, size, None, None
    )

    # Which views the model fits badly. A single blurred or bowed view drags
    # the whole solve, and the summary RMS averages that away into something
    # that merely looks mediocre - so the per-view spread is what says whether
    # the problem is one bad capture or the whole session.
    def view_errors(matrix, dist, rvecs, tvecs, keep=None):
        keep = range(len(object_points)) if keep is None else keep
        out = []
        for slot, i in enumerate(keep):
            projected, _ = cv2.projectPoints(
                object_points[i], rvecs[slot], tvecs[slot], matrix, dist
            )
            out.append(
                float(cv2.norm(image_points[i], projected, cv2.NORM_L2))
                / math.sqrt(len(projected))
            )
        return out

    errors = view_errors(matrix, dist, rvecs, tvecs)
    median = sorted(errors)[len(errors) // 2]
    # Anything several times the typical view is a capture that went wrong, not
    # a lens that is hard to model. Dropping it is only honest if what remains
    # is still enough views to solve from.
    good = [i for i, e in enumerate(errors) if e <= max(2.0 * median, 0.5)]
    print("  per-view error       "
          + "  ".join(f"{e:.2f}" for e in errors))
    if len(good) < len(errors) and len(good) >= MIN_VIEWS:
        retry_rms, retry_matrix, retry_dist, retry_rvecs, retry_tvecs = cv2.calibrateCamera(
            [object_points[i] for i in good], [image_points[i] for i in good],
            size, None, None,
        )
        print(
            f"\n  Dropped {len(errors) - len(good)} view(s) the model could not fit; "
            f"re-solved from {len(good)}: {retry_rms:.3f} px "
            f"(fx {float(retry_matrix[0, 0]):.2f}, fy {float(retry_matrix[1, 1]):.2f})"
        )
        if retry_rms < rms:
            rms, matrix, dist = retry_rms, retry_matrix, retry_dist
            print("  Keeping the re-solve; the dropped views were the problem.")
        else:
            print("  Keeping the full solve; dropping them did not help.")


    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    width, height = size

    print(f"  reprojection error   {rms:.3f} px")
    print(f"  focal length         fx {fx:8.2f}   fy {fy:8.2f}  px")
    print(f"  principal point      cx {cx:8.2f}   cy {cy:8.2f}  px  "
          f"(frame centre is {width / 2:.1f}, {height / 2:.1f})")
    print(f"  distortion           {', '.join(f'{c:+.4f}' for c in dist.ravel()[:5])}")

    # What the numbers have to clear before they are worth trusting. Each of
    # these is a way to get a confident-looking solve that is wrong.
    complaints = []
    if rms > GOOD_RMS_PX:
        complaints.append(
            f"Reprojection error is {rms:.2f} px, against 0.1-0.5 for a good "
            "solve. Causes, in the order they are usually to blame: the board "
            "moved as the view was kept (blur), the camera refocused between "
            "views so the focal length was not constant, the board was not "
            "flat, or the stream is compressed enough to move the corners. "
            "NOT --square: a planar target's scale is absorbed exactly by the "
            "per-view translations and cannot change the pixel error."
        )
    if abs(fx - fy) / max(fx, fy) > 0.10:
        complaints.append(
            f"fx and fy differ by {100 * abs(fx - fy) / max(fx, fy):.0f}%. Webcam "
            "pixels are square, so this is a solve that has not converged - "
            "usually too few angles."
        )
    if abs(cx - width / 2) > 0.15 * width or abs(cy - height / 2) > 0.15 * height:
        complaints.append(
            "The principal point is far from the frame centre, which a webcam's "
            "is not. Same cause: the board never moved off-centre enough to "
            "pin it down."
        )
    # Angular spread of the board across the views. A set of near-identical
    # rotations cannot separate focal length from distance, and that degeneracy
    # is invisible in the residual - it fits the views it was given perfectly.
    import numpy as _np

    spread = float(_np.degrees(_np.std(_np.array([r.ravel() for r in rvecs]), axis=0)).max())
    if spread < 10.0:
        complaints.append(
            f"The board was held at nearly one angle ({spread:.0f} deg of variation). "
            "Tilt it towards each edge of the frame and re-run; the residual "
            "cannot see this problem."
        )

    if complaints:
        print("\nThis solve is not trustworthy:")
        for note in complaints:
            print(f"  - {note}")
        print("\nWritten anyway, so you can compare against a second attempt.")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "dist": [float(c) for c in dist.ravel()[:5]],
                "width": width,
                "height": height,
                "rms_px": float(rms),
                "views": len(image_points),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWritten to {out}")
    print(f"\nUse it:  python3 -m vision_teleop --config <profile> --calibration {out}")
    print(
        "\nThen re-measure torso_m as an actual distance. It has been carrying the\n"
        "focal length as well as your trunk; with the lens measured it only has to\n"
        "be your trunk, and the old value will now read as a scale error."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
