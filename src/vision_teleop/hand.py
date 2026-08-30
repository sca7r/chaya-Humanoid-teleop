"""Turning 21 raw landmarks into the few numbers the controller actually uses.

MediaPipe hands back a 21-point skeleton in normalised image coordinates. The
controller needs only four things from it:

* where the hand is (:attr:`HandState.palm`), which drives arm position;
* how open it is (:attr:`HandState.openness`), which drives the gripper;
* how tightly it is balled up (:attr:`HandState.fist`), which is the clutch;
* how big it appears (:attr:`HandState.palm_width`), which normalises the other
  two so they do not change meaning as the operator leans towards the camera.

Everything here is scale-invariant for that last reason: pinch distance is
measured in palm widths, not pixels, so a hand held near the lens and the same
gesture held far from it produce the same command.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .config import (
    CURL_PAIRS,
    INDEX_MCP,
    INDEX_TIP,
    PALM_LANDMARKS,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
)
from .geometry import Point, centroid, distance, remap

Point3 = tuple[float, float, float]

# A palm narrower than this fraction of the frame is either a false positive or
# a hand so far away that its landmarks are mostly noise.
MIN_PALM_WIDTH = 0.02


@dataclass(slots=True, frozen=True)
class HandState:
    """Scale-invariant summary of one tracked hand."""

    palm: Point            # palm centre, normalised image coordinates
    wrist: Point           # wrist landmark, normalised image coordinates
    palm_width: float      # index-MCP to pinky-MCP, normalised image units
    pinch: float           # thumb-to-index distance, in palm widths
    openness: float        # pinch mapped onto [0, 1]: 0 closed, 1 open
    fist: float            # 0 open hand .. 1 tightly closed fist
    handedness: str        # "Left", "Right" or "" when unreported


def palm_centre(landmarks: Sequence[Point3]) -> Point:
    """Centroid of the wrist and the four knuckles.

    More stable than the wrist alone, which swings widely as the hand rotates,
    and than the bounding-box centre, which shifts as fingers extend.
    """
    pts: list[Point] = [(landmarks[i][0], landmarks[i][1]) for i in PALM_LANDMARKS]
    return centroid(pts)


def palm_width(landmarks: Sequence[Point3]) -> float:
    """Distance from the index knuckle to the pinky knuckle.

    Used as the length unit that makes every other measurement independent of
    how far the hand is from the camera.
    """
    a = (landmarks[INDEX_MCP][0], landmarks[INDEX_MCP][1])
    b = (landmarks[PINKY_MCP][0], landmarks[PINKY_MCP][1])
    return distance(a, b)


def pinch_distance(landmarks: Sequence[Point3], width: float) -> float:
    """Thumb-tip to index-tip distance, expressed in palm widths."""
    if width < MIN_PALM_WIDTH:
        return 0.0
    a = (landmarks[THUMB_TIP][0], landmarks[THUMB_TIP][1])
    b = (landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1])
    return distance(a, b) / width


def fist_score(landmarks: Sequence[Point3], width: float) -> float:
    """How balled-up the hand is, from 0 (splayed) to 1 (tight fist).

    Scored by curl: the mean fingertip-to-knuckle distance, in palm widths. An
    extended finger sits roughly two palm widths from its knuckle, a curled one
    well under half of that, so the two states separate cleanly.
    """
    if width < MIN_PALM_WIDTH:
        return 0.0

    total = 0.0
    for tip_idx, mcp_idx in CURL_PAIRS:
        tip = (landmarks[tip_idx][0], landmarks[tip_idx][1])
        mcp = (landmarks[mcp_idx][0], landmarks[mcp_idx][1])
        total += distance(tip, mcp) / width
    mean_extension = total / len(CURL_PAIRS)

    # 0.6 palm widths and below reads as fully curled, 1.6 and above as fully
    # extended; the score is the inverted, clamped position between them.
    return 1.0 - remap(mean_extension, 0.6, 1.6, 0.0, 1.0)


def build_hand_state(
    landmarks: Sequence[Point3],
    *,
    pinch_closed: float,
    pinch_open: float,
    handedness: str = "",
) -> HandState | None:
    """Summarise one frame of landmarks, or ``None`` if they are unusable.

    ``pinch_closed`` and ``pinch_open`` are the pinch distances (in palm
    widths) that map onto a fully closed and fully open gripper.
    """
    if len(landmarks) < 21:
        return None

    width = palm_width(landmarks)
    if width < MIN_PALM_WIDTH:
        return None

    pinch = pinch_distance(landmarks, width)
    return HandState(
        palm=palm_centre(landmarks),
        wrist=(landmarks[WRIST][0], landmarks[WRIST][1]),
        palm_width=width,
        pinch=pinch,
        openness=remap(pinch, pinch_closed, pinch_open, 0.0, 1.0),
        fist=fist_score(landmarks, width),
        handedness=handedness,
    )


def extract_landmarks(result: object) -> list[tuple[list[Point3], str]]:
    """Pull every hand out of a MediaPipe ``HandLandmarkerResult``.

    Returns one ``(landmarks, handedness)`` pair per detected hand, in the
    order MediaPipe reported them, and an empty list when nothing was found.
    Landmarks are duck-typed (anything with ``.x``, ``.y`` and ``.z``) so this
    stays testable without MediaPipe installed.
    """
    hand_landmarks = getattr(result, "hand_landmarks", None)
    if not hand_landmarks:
        return []

    categories = getattr(result, "handedness", None) or []
    hands: list[tuple[list[Point3], str]] = []
    for index, landmarks in enumerate(hand_landmarks):
        points: list[Point3] = [
            (float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))) for lm in landmarks
        ]
        label = ""
        if index < len(categories) and categories[index]:
            label = str(getattr(categories[index][0], "category_name", "") or "")
        hands.append((points, label))
    return hands
