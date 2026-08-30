"""Depth from limb lengths you measured, for a camera that cannot see depth.

A single camera cannot see how far away anything is, but it can see
foreshortening: an upper arm measured at 0.35 m that spans only 0.20 m on
screen must be leaning into or out of the picture. That is enough to rebuild
the missing axis, using arithmetic on numbers taken with a tape rather than a
neural network's guess.

Everything here produces the same thing :mod:`vision_teleop.pose` already
consumes - landmarks in metres, x right, y down, z away from the camera - so
nothing downstream knows the difference.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from pathlib import Path
from typing import Any

from dataclasses import dataclass

from .geometry import dot
from .pose import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER

logger = logging.getLogger(__name__)

Vec3 = tuple[float, float, float]


@dataclass(slots=True, frozen=True)
class Landmark:
    """A point in metres in the camera's frame, shaped like MediaPipe's."""

    x: float
    y: float
    z: float
    visibility: float


@dataclass(slots=True, frozen=True)
class Intrinsics:
    """A measured lens: focal length, principal point and distortion, in pixels.

    Written by ``tools/calibrate_camera.py``. Having these changes which
    unknown the trunk is asked to solve - see :meth:`LengthDepth.scale` - and
    that is the whole reason they are worth measuring.

    They belong to a lens AT A RESOLUTION: ``cx`` and ``cy`` are pixel
    positions, so the same camera calibrated at 1280x720 and run at 640x480
    puts the principal point in the wrong place. The capture size is recorded
    here so the mismatch can be caught rather than silently absorbed.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...]
    width: int
    height: int

    @classmethod
    def load(cls, path: str | Path) -> Intrinsics:
        """Read a calibration file, or raise with a message worth reading."""
        data = json.loads(Path(path).read_text())
        try:
            return cls(
                fx=float(data["fx"]),
                fy=float(data["fy"]),
                cx=float(data["cx"]),
                cy=float(data["cy"]),
                dist=tuple(float(c) for c in data.get("dist", ())),
                width=int(data["width"]),
                height=int(data["height"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{path} is not a camera calibration written by "
                f"tools/calibrate_camera.py: {exc}"
            ) from None

    @property
    def undistorted(self) -> bool:
        """Whether the lens has any distortion worth correcting."""
        return any(abs(c) > 1e-9 for c in self.dist)

    def direction(self, x: float, y: float) -> tuple[float, float]:
        """A normalised image point to ``(X/Z, Y/Z)``, with the lens taken out.

        This is the one place the pinhole model is applied. Everything
        downstream works in these ratios, which is why an uncalibrated run can
        substitute its own estimate of them and nothing else has to change.
        """
        u, v = x * self.width, y * self.height
        if not self.undistorted:
            return ((u - self.cx) / self.fx, (v - self.cy) / self.fy)

        # Brown-Conrady inversion has no closed form, and OpenCV is already a
        # hard dependency of this project - but it is imported here rather than
        # at module scope so the pure-maths path stays importable (and testable)
        # without it.
        import cv2
        import numpy as np

        point = np.array([[[u, v]]], dtype=np.float64)
        matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )
        out = cv2.undistortPoints(point, matrix, np.array(self.dist, dtype=np.float64))
        return (float(out[0, 0, 0]), float(out[0, 0, 1]))

# How many frames the checks below watch before saying anything. The first
# frame with a body in it is the frame the operator is still walking into shot
# on, and judging a tape measure by it is how you get told your shoulders are
# 13 cm across.
CHECK_FRAMES = 60
# Below this share of frames, a limb measuring too long is a tracking glitch
# rather than a measurement that disagrees with the body.
CLAMP_SHARE = 0.25
CHECK_VISIBILITY = 0.6


class LengthDepth:
    """Rebuild 3-D landmarks from image landmarks and measured limb lengths.

    Stateless: every frame is solved from scratch, so a frame the tracker got
    wrong cannot poison the ones after it.
    """

    __slots__ = (
        "config", "aspect", "intrinsics",
        "_ratios", "_limbs", "_clamps", "_solves", "_checked",
    )

    def __init__(
        self,
        config: Any,
        aspect: float = 16.0 / 9.0,
        intrinsics: Intrinsics | None = None,
    ) -> None:
        self.config = config
        # Normalised landmarks are scaled by width and height separately, so y
        # has to be put back into x's units before any of this is geometry.
        self.aspect = aspect
        # A measured lens, when there is one. Everything below works the same
        # either way; only :meth:`scale` changes what it solves for.
        self.intrinsics = intrinsics
        # Everything below exists only to check the configured tape measures
        # against the body actually in front of the camera, over enough frames
        # to be worth reporting.
        self._ratios: list[float] = []
        # Apparent limb length over configured limb length. It reaches 1.0 when
        # a limb comes square to the camera and cannot legitimately exceed it,
        # so the largest values in a session say exactly how wrong the scale is.
        self._limbs: list[float] = []
        self._clamps = 0
        self._solves = 0
        self._checked = False

    def _ray(self, landmark: Any) -> Vec3:
        """Unit-depth direction to a landmark, in normalised-width units.

        Uncalibrated, the lens is guessed at: the principal point is assumed to
        be the middle of the frame and the pixels square, so an offset from the
        centre is all there is to go on. Calibrated, the same quantity is the
        real one, distortion removed, scaled by the measured focal length so
        that every caller's ``rx / focal`` still means ``X / Z``.
        """
        if self.intrinsics is None:
            return (float(landmark.x) - 0.5, (float(landmark.y) - 0.5) / self.aspect, 1.0)
        dx, dy = self.intrinsics.direction(float(landmark.x), float(landmark.y))
        focal = self.intrinsics.fx / self.intrinsics.width
        return (focal * dx, focal * dy, 1.0)

    def _trunk_span(self, landmarks: Any) -> float:
        """How much of the frame the trunk covers, averaged over both sides.

        One hip is routinely the less certain of the two, and the spine is the
        mean of them.
        """
        sides = []
        for shoulder, hip in ((LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP)):
            a, b = self._ray(landmarks[shoulder]), self._ray(landmarks[hip])
            sides.append(math.hypot(a[0] - b[0], a[1] - b[1]))
        return sum(sides) / len(sides)

    def scale(self, landmarks: Any) -> tuple[float, float] | None:
        """Focal length and how far away the operator is, as ``(focal, depth)``.

        The trunk is the ruler either way - it is always in shot and, unlike
        the shoulders, keeps its length when the operator turns. What changes
        is which unknown it is spent on.

        **No calibration.** The lens is unknown and the standoff is taken on
        trust, so the trunk solves the focal length. Note what this does: the
        depth then divides straight back out (``X = rx / focal * standoff``
        with ``focal`` proportional to ``standoff``), so ``standoff_m`` affects
        perspective by a couple of degrees and nothing else - and ``torso_m``
        silently absorbs the focal length, which is why a real 0.5 m trunk has
        to be configured as 0.649 to make the arithmetic come out.

        **Calibrated.** The lens is measured, so the trunk solves the distance
        instead, per frame. ``torso_m`` goes back to being a distance a tape
        can check, ``standoff_m`` is not read at all, and the operator can walk
        towards the camera without the reconstruction stretching.

        Getting this round the wrong way is the trap: keeping the standoff
        fixed while substituting a real focal length would stop that
        cancellation, and every error in a number nobody measures would become
        a proportional error in every limb.
        """
        span = self._trunk_span(landmarks)
        if span < 1e-6:
            return None
        if self.intrinsics is None:
            return (span * self.config.standoff_m / self.config.torso_m, self.config.standoff_m)
        focal = self.intrinsics.fx / self.intrinsics.width
        return (focal, self.config.torso_m * focal / span)

    def _place_pair(
        self,
        landmarks: Any,
        focal: float,
        left_index: int,
        right_index: int,
        offset: float,
        depth: float,
    ) -> dict[int, Vec3]:
        """A left/right pair slid along its own rays by ``offset`` in depth."""
        out = {}
        for index, sign in ((left_index, 1.0), (right_index, -1.0)):
            rx, ry, _ = self._ray(landmarks[index])
            z = depth + sign * offset
            out[index] = (rx / focal * z, ry / focal * z, z)
        return out

    def _yaw_offset(self, landmarks: Any, focal: float, depth: float) -> float:
        """How far the left shoulder is nearer the camera than the right one.

        Both rays are known and so is the distance between their endpoints, so
        the turn follows: slide the two shoulders symmetrically along their own
        rays until they are ``shoulder_width_m`` apart. Which one comes forward
        is the same near/far question as a limb, answered the same way - by the
        sign of MediaPipe's own z.
        """
        rays = {}
        for index in (LEFT_SHOULDER, RIGHT_SHOULDER):
            rx, ry, _ = self._ray(landmarks[index])
            rays[index] = (rx / focal, ry / focal, 1.0)

        left, right = rays[LEFT_SHOULDER], rays[RIGHT_SHOULDER]
        # Separation squared as a function of the symmetric depth offset d:
        # |L(depth+d) - R(depth-d)|^2, a quadratic in d.
        sum_r = (left[0] + right[0], left[1] + right[1], 2.0)
        dif_r = (left[0] - right[0], left[1] - right[1], 0.0)
        a = dot(sum_r, sum_r)
        b = 2.0 * depth * dot(sum_r, dif_r)
        c = depth * depth * dot(dif_r, dif_r) - self.config.shoulder_width_m ** 2
        disc = b * b - 4.0 * a * c
        # Too narrow on screen for the width configured even face-on: the
        # operator is more turned than this model can express, so square them
        # up rather than inventing a turn from a negative root.
        if disc < 0.0 or a < 1e-12:
            return 0.0
        # The quadratic gives the size of the turn; MediaPipe's z gives its
        # direction. Its z grows away from the camera, and this offset is added
        # to the LEFT shoulder, so the two share a sign. Getting that backwards
        # turns the body the wrong way and doubles the error it was meant to
        # remove.
        d = abs((-b + math.sqrt(disc)) / (2.0 * a))
        hint = float(landmarks[LEFT_SHOULDER].z) - float(landmarks[RIGHT_SHOULDER].z)
        return d if hint > 0.0 else -d

    def _hip_share(self, landmarks: Any) -> float:
        """Hip width over shoulder width, read off the image.

        A turn foreshortens both by the same factor, so their ratio on screen
        is their ratio in metres - which is what says how far the hips turn
        when the shoulders turn, without a tape to the hips.
        """
        shoulders = self._ray(landmarks[LEFT_SHOULDER]), self._ray(landmarks[RIGHT_SHOULDER])
        hips = self._ray(landmarks[LEFT_HIP]), self._ray(landmarks[RIGHT_HIP])
        wide = math.hypot(shoulders[0][0] - shoulders[1][0], shoulders[0][1] - shoulders[1][1])
        narrow = math.hypot(hips[0][0] - hips[1][0], hips[0][1] - hips[1][1])
        return narrow / wide if wide > 1e-9 else 0.0

    def _place_shoulders(self, landmarks: Any, focal: float, depth: float) -> dict[int, Vec3]:
        """The two shoulders, turned out of the standoff plane by the operator.

        Both rays are known and so is the distance between their endpoints, so
        the yaw follows: put the midpoint at the standoff and slide the two
        shoulders symmetrically along their own rays until they are
        ``shoulder_width_m`` apart. Which one comes forward is the same near/far
        question as a limb, answered the same way - by the sign of MediaPipe's
        own z.
        """
        return self._place_pair(
            landmarks,
            focal,
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            self._yaw_offset(landmarks, focal, depth),
            depth,
        )

    def _place_limb(
        self,
        landmark: Any,
        anchor_landmark: Any,
        anchor: Vec3,
        length: float,
        focal: float,
    ) -> Vec3 | None:
        """The end of a limb of known ``length`` hanging off ``anchor``.

        Solves |Z*r - anchor| = length for the depth Z along the landmark's own
        ray. Two roots, mirrored about the tangent point: the limb leaning
        towards the camera, and the limb leaning the same amount away. Nothing
        in the image tells them apart, so MediaPipe's own z - which way, not
        how far - chooses.
        """
        rx, ry, _ = self._ray(landmark)
        r = (rx / focal, ry / focal, 1.0)

        a = dot(r, r)
        b = -2.0 * dot(r, anchor)
        c = dot(anchor, anchor) - length * length
        disc = b * b - 4.0 * a * c
        self._solves += 1
        # Where the limb would end if it were square to the camera: the ray at
        # the anchor's own depth. Its distance from the anchor is the limb's
        # apparent length in metres.
        flat = (r[0] * anchor[2], r[1] * anchor[2], anchor[2])
        self._limbs.append(
            math.dist(flat, anchor) / length if length > 0.0 else 0.0
        )
        if disc < 0.0:
            # The limb measures longer on screen than it is, which is not
            # possible: the operator is nearer than the stated standoff, the
            # shoulder width is over-measured, or a limb was mistyped. Counted
            # rather than announced - one bad frame proves nothing, and a
            # quarter of them is a measurement that disagrees with the body.
            self._clamps += 1
            disc = 0.0
        root = math.sqrt(disc) / (2.0 * a)
        middle = -b / (2.0 * a)

        near, far = middle - root, middle + root
        # Which way MediaPipe thinks the limb leans. Its z grows away from the
        # camera, in the same units as x, and only its sign is used.
        hint = float(landmark.z) - float(anchor_landmark.z)
        if abs(hint) < 1e-6:
            # No lean either way. The two roots have closed up on the tangent
            # point by now, and the flatter of them is the limb lying square to
            # the camera, which is what a zero hint means.
            chosen = near if abs(near - anchor[2]) <= abs(far - anchor[2]) else far
        else:
            chosen = near if hint < 0.0 else far

        if chosen <= 0.0:
            return None
        return (r[0] * chosen, r[1] * chosen, chosen)

    def scale_error(self) -> float | None:
        """How many times too long limbs are measuring, or ``None`` if unknown.

        A limb cannot be longer than it is, so the top of the distribution of
        apparent lengths is pure scale error, and it divides straight out of
        the ruler.
        """
        if not self._limbs:
            return None
        if len(self._limbs) > 20:
            return statistics.quantiles(self._limbs, n=20)[-1]
        return max(self._limbs)

    def _sample_scale(self, points: list[Landmark], landmarks: Any) -> None:
        """Collect the torso check over a run of frames, then report it once.

        Waiting is the point: the operator walking into shot, half detected,
        produces a torso that means nothing, and that was the frame the first
        version of this reported on.
        """
        if self._checked:
            return
        if any(
            float(getattr(landmarks[i], "visibility", 1.0)) < CHECK_VISIBILITY
            for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
        ):
            return

        width = math.dist(
            (points[LEFT_SHOULDER].x, points[LEFT_SHOULDER].y, points[LEFT_SHOULDER].z),
            (points[RIGHT_SHOULDER].x, points[RIGHT_SHOULDER].y, points[RIGHT_SHOULDER].z),
        )
        if width > 0.0:
            self._ratios.append(width / self.config.shoulder_width_m)
        if len(self._ratios) < CHECK_FRAMES:
            return

        self._checked = True
        ratio = statistics.median(self._ratios)
        over = self.scale_error()
        clamped = self._clamps / self._solves if self._solves else 0.0
        if abs(ratio - 1.0) < 0.10 and clamped < CLAMP_SHARE:
            # Say so when it passes. Silence is ambiguous - it reads the same
            # whether the scale was checked and found good or whether the body
            # was never visible enough to judge - and this check is the only
            # thing standing behind the configured numbers.
            logger.info(
                "Scale checked over %d frames: shoulders reconstruct within %.0f%% of the "
                "%.2f m configured, %.0f%% of limbs clamped. torso_m = %.3f is consistent.",
                CHECK_FRAMES,
                100.0 * abs(ratio - 1.0),
                self.config.shoulder_width_m,
                100.0 * clamped,
                self.config.torso_m,
            )
            return
        if abs(ratio - 1.0) >= 0.10:
            logger.warning(
                "Over %d frames your shoulders reconstruct %.0f%% off the %.2f m configured "
                "(%.2f m). The torso is the ruler, so either it is mis-measured or you are "
                "standing turned away from the camera, which foreshortens the shoulders but "
                "not the trunk.",
                CHECK_FRAMES,
                100.0 * abs(ratio - 1.0),
                self.config.shoulder_width_m,
                self.config.shoulder_width_m * ratio,
            )
        if over is not None and clamped >= CLAMP_SHARE:
            logger.warning(
                "%.0f%% of limbs measured longer than configured, so their depth reads flat. "
                "At the 95th percentile they measure %.2f times their length, which is the "
                "scale being that much too large: set torso_m = %.3f (from %.3f).",
                100.0 * self._clamps / self._solves,
                over,
                self.config.torso_m / over,
                self.config.torso_m,
            )

    def world(self, landmarks: Any) -> list[Landmark] | None:
        """Image landmarks to metric landmarks, or ``None`` if unusable."""
        if landmarks is None:
            return None
        solved = self.scale(landmarks)
        if solved is None:
            return None
        focal, depth = solved

        cfg = self.config
        points = [Landmark(0.0, 0.0, 0.0, 0.0) for _ in landmarks]

        def visibility(index: int) -> float:
            return float(getattr(landmarks[index], "visibility", 1.0))

        # The whole trunk turns together: the hips by less than the shoulders
        # only because they are narrower. Leaving them square while the
        # shoulders turned left the torso frame twisted, and every angle
        # measured in it with it.
        offset = self._yaw_offset(landmarks, focal, depth)
        placed = self._place_pair(landmarks, focal, LEFT_SHOULDER, RIGHT_SHOULDER, offset, depth)
        placed |= self._place_pair(
            landmarks, focal, LEFT_HIP, RIGHT_HIP, offset * self._hip_share(landmarks), depth
        )
        for index, place in placed.items():
            points[index] = Landmark(*place, visibility(index))

        self._sample_scale(points, landmarks)

        for shoulder, elbow, wrist in ((LEFT_SHOULDER, 13, 15), (RIGHT_SHOULDER, 14, 16)):
            anchor = (points[shoulder].x, points[shoulder].y, points[shoulder].z)
            upper = self._place_limb(
                landmarks[elbow], landmarks[shoulder], anchor, cfg.upper_arm_m, focal
            )
            if upper is None:
                return None
            points[elbow] = Landmark(*upper, visibility(elbow))
            fore = self._place_limb(
                landmarks[wrist], landmarks[elbow], upper, cfg.forearm_m, focal
            )
            if fore is None:
                return None
            points[wrist] = Landmark(*fore, visibility(wrist))

        return points
