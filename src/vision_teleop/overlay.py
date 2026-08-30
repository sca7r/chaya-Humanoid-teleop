"""The operator's view.

Teleoperation is a closed loop through a human, and the human needs to see what
the robot is being told - not just their own hand. So the overlay draws three
things side by side: the tracked skeleton, the live input region the hand must
stay inside, and a scale drawing of the arm pose actually being commanded, with
its workspace and reach limits. When the arm stops following, this is what
shows you whether the hand was lost, the target left the workspace, or the
clutch is engaged.

OpenCV is imported at module load here, unlike elsewhere in the package: this
module is only ever imported by the display path.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .command import ArmCommand
from .config import (
    AMBER,
    CYAN,
    DIM,
    FINGER_CHAINS,
    FINGERTIPS,
    GREEN,
    GREY,
    POSE_EDGES,
    POSE_JOINTS,
    RED,
    WHITE,
    Config,
)
from .geometry import clamp
from .kinematics import TwoLinkArm

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Side panel showing the arm, as a fraction of frame width.
PANEL_FRACTION = 0.3
PANEL_MARGIN = 16


def draw_landmarks(frame: np.ndarray, landmarks: list[tuple[float, float, float]]) -> None:
    """Draw the hand skeleton in image coordinates."""
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]

    for chain in FINGER_CHAINS:
        for a, b in zip(chain, chain[1:], strict=False):
            cv2.line(frame, pts[a], pts[b], GREY, 2, cv2.LINE_AA)

    for i, p in enumerate(pts):
        colour = CYAN if i in FINGERTIPS else DIM
        cv2.circle(frame, p, 4 if i in FINGERTIPS else 3, colour, -1, cv2.LINE_AA)


def draw_pose(frame: np.ndarray, landmarks, min_visibility: float = 0.5) -> None:
    """Draw the tracked body over the operator, so tracking can be checked.

    The body path commands joints measured off these bones, so seeing them is
    the difference between "the robot is not following" and "the robot is
    following exactly what it was told". A landmark MediaPipe is unsure of is
    drawn amber and its bones are skipped - that is the state where the arm
    holds rather than moves.
    """
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    seen = [float(getattr(lm, "visibility", 1.0)) >= min_visibility for lm in landmarks]

    for a, b in POSE_EDGES:
        if seen[a] and seen[b]:
            cv2.line(frame, pts[a], pts[b], CYAN, 2, cv2.LINE_AA)

    for index in POSE_JOINTS:
        cv2.circle(frame, pts[index], 5, WHITE if seen[index] else AMBER, -1, cv2.LINE_AA)


def draw_input_region(frame: np.ndarray, config: Config, inside: bool) -> None:
    """Outline the sub-rectangle of the frame that maps onto the workspace."""
    h, w = frame.shape[:2]
    u_min, v_min, u_max, v_max = config.input_region
    p1 = (int(u_min * w), int(v_min * h))
    p2 = (int(u_max * w), int(v_max * h))
    cv2.rectangle(frame, p1, p2, GREEN if inside else AMBER, 1, cv2.LINE_AA)
    cv2.putText(frame, "input region", (p1[0] + 6, p1[1] + 18), FONT, 0.45, DIM, 1, cv2.LINE_AA)


def draw_palm_marker(frame: np.ndarray, palm: tuple[float, float], engaged: bool) -> None:
    """Mark the palm centre - the point that is actually driving the arm."""
    h, w = frame.shape[:2]
    c = (int(palm[0] * w), int(palm[1] * h))
    colour = CYAN if engaged else AMBER
    cv2.circle(frame, c, 10, colour, 2, cv2.LINE_AA)
    cv2.circle(frame, c, 2, colour, -1, cv2.LINE_AA)
    cv2.line(frame, (c[0] - 16, c[1]), (c[0] - 6, c[1]), colour, 1, cv2.LINE_AA)
    cv2.line(frame, (c[0] + 6, c[1]), (c[0] + 16, c[1]), colour, 1, cv2.LINE_AA)


def draw_arm_panel(
    frame: np.ndarray,
    arm: TwoLinkArm,
    command: ArmCommand,
    config: Config,
    slot: int = 0,
) -> None:
    """Scale drawing of the commanded arm pose, workspace and reach limit.

    ``slot`` stacks panels down the right edge, so a bimanual rig shows one
    per arm instead of drawing both on top of each other.

    Drawn into its own image and pasted, so OpenCV clips anything that runs
    past the edge - the reach circle of a long-armed configuration, say -
    instead of scrawling it across the operator's view of their own hand.
    """
    w = frame.shape[1]
    size = int(w * PANEL_FRACTION)
    x0 = w - size - PANEL_MARGIN
    y0 = PANEL_MARGIN + slot * (size + PANEL_MARGIN)
    x1, y1 = x0 + size, y0 + size

    panel = (frame[y0:y1, x0:x1].astype(np.float32) * 0.3).astype(np.uint8)

    # Metres to panel pixels. The arm only works in +x, so the base sits at the
    # lower left and the scale fits full reach inside the panel.
    reach = arm.max_reach
    scale = (size * 0.72) / max(reach, 1e-6)
    base = (int(size * 0.14), int(size * 0.80))

    def to_px(x: float, z: float) -> tuple[int, int]:
        return (base[0] + int(x * scale), base[1] - int(z * scale))

    # Reach limits.
    for radius in (reach, arm.min_reach):
        if radius > 1e-6:
            cv2.circle(panel, base, int(radius * scale), DIM, 1, cv2.LINE_AA)

    # Configured workspace rectangle.
    ws = config.workspace
    cv2.rectangle(panel, to_px(ws.x_min, ws.z_max), to_px(ws.x_max, ws.z_min), GREY, 1, cv2.LINE_AA)

    # The arm itself.
    elbow = arm.elbow_position(command.joints)
    tool = arm.forward(command.joints)
    e_px, t_px = to_px(*elbow), to_px(*tool)
    link_colour = CYAN if command.engaged else AMBER
    cv2.line(panel, base, e_px, link_colour, 3, cv2.LINE_AA)
    cv2.line(panel, e_px, t_px, link_colour, 3, cv2.LINE_AA)
    cv2.circle(panel, base, 5, WHITE, -1, cv2.LINE_AA)
    cv2.circle(panel, e_px, 4, WHITE, -1, cv2.LINE_AA)

    _draw_jaws(panel, e_px, t_px, command.gripper)

    # Commanded target, which differs from the tool when limits are biting.
    cv2.drawMarker(
        panel,
        to_px(*command.target),
        GREEN if command.reachable else RED,
        cv2.MARKER_CROSS,
        12,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(panel, "commanded pose", (8, size - 10), FONT, 0.42, GREY, 1, cv2.LINE_AA)

    frame[y0:y1, x0:x1] = panel
    cv2.rectangle(frame, (x0, y0), (x1, y1), DIM, 1, cv2.LINE_AA)


def draw_joint_panel(
    frame: np.ndarray,
    command: ArmCommand,
    config: Config,
    slot: int = 0,
    label: str = "",
) -> None:
    """One bar per driven joint, against that joint's own travel.

    The body path has no workspace and no inverse kinematics, so the scale
    drawing of a two-link arm that the hand path shows would be a picture of a
    robot that does not exist. What there is to see here is three angles and
    how close each one is to the limit that will stop it.
    """
    w = frame.shape[1]
    size = int(w * PANEL_FRACTION)
    x0 = w - size - PANEL_MARGIN
    y0 = PANEL_MARGIN + slot * (size // 2 + PANEL_MARGIN)
    x1, y1 = x0 + size, y0 + size // 2

    panel = (frame[y0:y1, x0:x1].astype(np.float32) * 0.3).astype(np.uint8)
    arm = config.arm
    sideways = command.joint3 if command.joint3 is not None else 0.0
    rows = (
        ("shoulder fwd/back", command.joints.joint1, arm.joint1_min, arm.joint1_max,
         config.joint1_enabled),
        ("elbow", command.joints.joint2, arm.joint2_min, arm.joint2_max, config.joint2_enabled),
        ("shoulder sideways", sideways, arm.joint3_min, arm.joint3_max, config.joint3_enabled),
    )

    cv2.putText(panel, label or "commanded", (10, 20), FONT, 0.45, GREY, 1, cv2.LINE_AA)
    for index, (name, value, low, high, live) in enumerate(rows):
        top = 34 + index * 34
        cv2.putText(panel, name, (10, top), FONT, 0.38, GREY if live else DIM, 1, cv2.LINE_AA)

        track_left, track_right = 10, size - 60
        y = top + 12
        cv2.line(panel, (track_left, y), (track_right, y), DIM, 1, cv2.LINE_AA)

        fraction = clamp((value - low) / (high - low) if high > low else 0.5, 0.0, 1.0)
        x = int(track_left + fraction * (track_right - track_left))
        # Amber within a few degrees of a limit: that is where the clamp, not
        # the operator, is deciding where the arm goes.
        edge = 0.03
        colour = DIM if not live else (AMBER if fraction < edge or fraction > 1 - edge else CYAN)
        cv2.circle(panel, (x, y), 5, colour, -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "off" if not live else f"{math.degrees(value):+6.1f}",
            (track_right + 6, y + 4),
            FONT,
            0.4,
            colour,
            1,
            cv2.LINE_AA,
        )

    frame[y0:y1, x0:x1] = panel
    cv2.rectangle(frame, (x0, y0), (x1, y1), DIM, 1, cv2.LINE_AA)


def _draw_jaws(
    panel: np.ndarray,
    elbow: tuple[int, int],
    tool: tuple[int, int],
    opening: float,
) -> None:
    """Two jaws at the tool, opening across the forearm's own axis."""
    dx, dy = tool[0] - elbow[0], tool[1] - elbow[1]
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return

    # Unit vector along the forearm, and its perpendicular.
    ax, ay = dx / length, dy / length
    px, py = -ay, ax

    gap = 4.0 + opening * 9.0
    reach = 11.0
    for side in (1.0, -1.0):
        root = (int(tool[0] + px * gap * side), int(tool[1] + py * gap * side))
        tip = (int(root[0] + ax * reach), int(root[1] + ay * reach))
        cv2.line(panel, root, tip, GREEN, 2, cv2.LINE_AA)


def draw_status(
    frame: np.ndarray,
    command: ArmCommand | None,
    *,
    fps: float,
    backend: str,
    tracked: bool,
    clutched: bool,
    engaged: bool,
    body: bool = False,
) -> None:
    """Text readout along the left edge.

    ``body`` switches the wording to the body tracker's. The two paths measure
    different things, and a readout that says "no hand" while the body tracker
    is running, or quotes a workspace target on a path that has no workspace,
    sends you debugging the wrong half of the pipeline.
    """
    lines: list[tuple[str, tuple[int, int, int]]] = []

    if not tracked:
        state, colour = ("NO BODY" if body else "NO HAND"), RED
    elif not engaged:
        state, colour = "DISENGAGED", AMBER
    elif clutched:
        state, colour = "CLUTCH", AMBER
    else:
        state, colour = "TRACKING", GREEN
    lines.append((f"{state}   {fps:5.1f} fps   backend: {backend}", colour))

    if command is not None and body:
        j1, j2 = command.joint_degrees()
        sideways = math.degrees(command.joint3) if command.joint3 is not None else 0.0
        lines.append((f"shoulder fwd/back {j1:+7.1f}   sideways {sideways:+7.1f}", WHITE))
        lines.append((f"elbow             {j2:+7.1f}", WHITE))
    elif command is not None:
        j1, j2 = command.joint_degrees()
        lines.append((f"j1 {j1:+7.1f} deg   j2 {j2:+7.1f} deg", WHITE))
        lines.append(
            (
                f"target  x {command.target[0]:+.3f} m   z {command.target[1]:+.3f} m"
                + ("" if command.reachable else "   CLAMPED"),
                WHITE if command.reachable else AMBER,
            )
        )
        grip = "closed" if command.gripper_closed else "open"
        lines.append((f"gripper {command.gripper:4.2f}  ({grip})", WHITE))

    y = 28
    for text, line_colour in lines:
        cv2.putText(frame, text, (16, y), FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (16, y), FONT, 0.55, line_colour, 1, cv2.LINE_AA)
        y += 26

    hint = (
        "q/esc quit   space engage/disengage"
        if body
        else "q/esc quit   space engage/disengage   fist = clutch   pinch = grip"
    )
    cv2.putText(
        frame,
        hint,
        (16, frame.shape[0] - 16),
        FONT,
        0.45,
        DIM,
        1,
        cv2.LINE_AA,
    )


def draw_gripper_bar(frame: np.ndarray, opening: float, closed: bool) -> None:
    """Vertical bar showing the commanded gripper opening."""
    h = frame.shape[0]
    x, top, bottom = 16, h - 190, h - 50
    cv2.rectangle(frame, (x, top), (x + 14, bottom), DIM, 1, cv2.LINE_AA)
    fill_top = int(bottom - (bottom - top) * clamp(opening, 0.0, 1.0))
    cv2.rectangle(frame, (x + 1, fill_top), (x + 13, bottom - 1), RED if closed else GREEN, -1)
    cv2.putText(frame, "grip", (x - 2, top - 8), FONT, 0.42, GREY, 1, cv2.LINE_AA)
