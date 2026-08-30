"""The control loop, with no camera and no window attached.

Everything between "here are 21 landmarks" and "the backend has been written
to" lives here: smoothing, the engagement state machine, the hand-loss
watchdog, the command throttle and the CSV recorder. :mod:`vision_teleop.app`
adds the webcam and the overlay on top.

Splitting it this way is what makes the loop testable. The whole pipeline can
be driven frame by frame from a synthetic hand, at a synthetic clock, with the
mock backend recording what came out - no camera, no model download, no robot.

The state machine
-----------------
``LOST`` -> a hand appears -> ``ACQUIRING`` (for ``engage_frames`` frames, to
ride out a single-frame false positive) -> ``ENGAGED``. From ``ENGAGED``, a
lost hand holds the last pose for ``hand_loss_timeout`` seconds - long enough
to survive a hand briefly leaving frame - and then sends the arm home rather
than leaving it stranded mid-reach with nobody watching it.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .backends.base import ArmBackend
from .command import ArmCommand
from .config import Config
from .hand import HandState
from .mapping import HandMapper

logger = logging.getLogger(__name__)

Point3 = tuple[float, float, float]


class TeleopState(Enum):
    """Where the operator stands in the engagement handshake."""

    LOST = "lost"            # no hand, nothing being commanded
    ACQUIRING = "acquiring"  # a hand is visible but not yet trusted
    ENGAGED = "engaged"      # commands are flowing
    HOLDING = "holding"      # hand vanished; last pose held pending timeout
    DISENGAGED = "disengaged"  # operator pressed the engage key off


@dataclass(slots=True)
class FrameResult:
    """What one processed frame produced, for the overlay and the tests."""

    state: TeleopState
    hand: HandState | None
    landmarks: list[Point3] | None
    command: ArmCommand | None
    sent: bool
    clutched: bool


class TeleopSession:
    """Drives one arm backend from a stream of hand landmarks."""

    def __init__(
        self,
        config: Config,
        backend: ArmBackend,
        mapper: Any | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.mapper = mapper if mapper is not None else HandMapper(config)

        self.state = TeleopState.LOST
        self.user_engaged = config.start_engaged

        self._streak = 0
        self._last_seen: float | None = None
        self._last_sent_at: float | None = None
        self._went_home = False
        self._engaged_once = False
        self._commands_sent = 0

        self._recorder: Any = None
        self._record_file: Any = None
        if config.record_path:
            self._open_recorder(Path(config.record_path))

    # -- recording --------------------------------------------------------

    def _open_recorder(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._record_file = path.open("w", newline="", encoding="utf-8")
        self._recorder = csv.writer(self._record_file)
        self._recorder.writerow(ArmCommand.csv_header())
        logger.info("Recording commands to %s", path)

    def close(self) -> None:
        """Flush the recorder. The backend is owned by the caller."""
        if self._record_file is not None:
            self._record_file.close()
            self._record_file = None
            self._recorder = None

    # -- controls ---------------------------------------------------------

    def toggle_engaged(self) -> bool:
        """Flip the operator's engage switch; returns the new value."""
        self.user_engaged = not self.user_engaged
        if not self.user_engaged:
            self.state = TeleopState.DISENGAGED
            self._streak = 0
        logger.info("Teleop %s", "engaged" if self.user_engaged else "disengaged")
        return self.user_engaged

    @property
    def commands_sent(self) -> int:
        return self._commands_sent

    # -- the loop ---------------------------------------------------------

    def process(
        self,
        landmarks: Sequence[Point3] | None,
        timestamp: float,
        handedness: str = "",
    ) -> FrameResult:
        """Handle one frame. ``landmarks`` is ``None`` when no hand was seen."""
        if landmarks is None or not self._accepts(handedness):
            return self._handle_missing(timestamp)
        return self._handle_hand(landmarks, timestamp, handedness)

    def _accepts(self, handedness: str) -> bool:
        """Whether a detected hand matches the configured handedness filter."""
        wanted = self.config.handedness
        return wanted == "any" or not handedness or handedness == wanted

    def _handle_hand(
        self,
        landmarks: Sequence[Point3],
        timestamp: float,
        handedness: str,
    ) -> FrameResult:
        self.mapper.handedness = handedness
        hand = self.mapper.prepare(landmarks)
        if hand is None:
            # Something arrived but describes a hand or a body too degenerate
            # to measure; treat the frame as a miss rather than acting on noise.
            return self._handle_missing(timestamp)
        smoothed = self.mapper.landmarks

        self._last_seen = timestamp
        self._went_home = False
        self._streak += 1

        # Disengaged by the operator, or still earning the handshake: the
        # command is computed (so the filters stay warm and the overlay keeps
        # drawing) but never sent.
        if not self.user_engaged or self._streak < self.config.engage_frames:
            self.state = (
                TeleopState.DISENGAGED if not self.user_engaged else TeleopState.ACQUIRING
            )
            command = self.mapper.update(hand, timestamp, engaged=False)
            return FrameResult(
                self.state, hand, smoothed, command, False, self.mapper.stats.clutched
            )

        self.state = TeleopState.ENGAGED
        self._engaged_once = True
        command = self.mapper.update(hand, timestamp, engaged=True)
        sent = self._maybe_send(command)
        return FrameResult(self.state, hand, smoothed, command, sent, self.mapper.stats.clutched)

    def _handle_missing(self, timestamp: float) -> FrameResult:
        """No usable hand this frame: hold, then go home."""
        self._streak = 0
        self.mapper.reset_input()

        if self._last_seen is None or not self._engaged_once:
            # Either no hand has ever been seen, or one was seen but never
            # cleared the engagement handshake. A one-frame false positive
            # lands here, and must not leave a pose behind to be held.
            self.state = TeleopState.DISENGAGED if not self.user_engaged else TeleopState.LOST
            return FrameResult(self.state, None, None, None, False, False)

        elapsed = timestamp - self._last_seen
        if elapsed < self.config.hand_loss_timeout:
            self.state = TeleopState.HOLDING
            command = self.mapper.hold_command(timestamp)
            sent = self._maybe_send(command)
            return FrameResult(self.state, None, None, command, sent, False)

        self.state = TeleopState.LOST
        if self._went_home:
            return FrameResult(self.state, None, None, None, False, False)

        # One deliberate move to the parked pose, then silence until a hand
        # comes back: repeating it every frame would fight a physical nudge.
        command = self.mapper.home_command(timestamp)
        self._send(command)
        self._went_home = True
        # A hand returning after a park must re-earn engagement before its pose
        # is trusted enough to be held through the next dropout.
        self._engaged_once = False
        self.mapper.reset()
        logger.info("Hand lost for %.2fs - arm sent home", elapsed)
        return FrameResult(self.state, None, None, command, True, False)

    # -- output -----------------------------------------------------------

    def _maybe_send(self, command: ArmCommand | None) -> bool:
        """Send, unless the previous write was too recent.

        Frames are processed at camera rate; motors are written at
        ``command_rate``. Decoupling them keeps a 60 fps camera from flooding a
        serial bus that is comfortable at 30 Hz.
        """
        if command is None:
            return False
        min_interval = 1.0 / self.config.command_rate
        if self._last_sent_at is not None and command.timestamp - self._last_sent_at < min_interval:
            return False
        self._send(command)
        return True

    def _send(self, command: ArmCommand) -> None:
        self.backend.send(command)
        self._last_sent_at = command.timestamp
        self._commands_sent += 1
        if self._recorder is not None:
            self._recorder.writerow(command.as_row())
