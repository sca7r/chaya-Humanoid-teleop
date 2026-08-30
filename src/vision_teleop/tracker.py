"""Hand detection: model acquisition and a MediaPipe wrapper.

:class:`HandTracker` is a context manager, so the underlying landmarker is
always released, and it handles model download robustly - atomic write, retries
and a size sanity-check - instead of failing on a truncated file.

MediaPipe is imported lazily inside the methods that need it. That keeps this
module importable (for documentation and for the control-side tests) on a
machine with no MediaPipe wheel available.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import TracebackType
from typing import Any

from .config import MODEL_MIN_BYTES, Config

logger = logging.getLogger(__name__)


def default_model_path(filename: str = "hand_landmarker.task") -> Path:
    """Where a model is cached when no explicit path is configured."""
    cache = Path(
        os.environ.get("VISION_TELEOP_CACHE") or Path.home() / ".cache" / "vision-teleop"
    )
    return cache / filename


def ensure_model(config: Config, url: str | None = None, filename: str | None = None) -> Path:
    """Return a path to a valid model file, downloading it if necessary."""
    if filename is not None:
        path = default_model_path(filename)
    else:
        path = Path(config.model_path) if config.model_path else default_model_path()
    url = url or config.model_url

    if path.exists() and path.stat().st_size >= MODEL_MIN_BYTES:
        logger.debug("Using cached model at %s", path)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for attempt in range(1, config.download_retries + 1):
        logger.info(
            "Downloading %s (attempt %d/%d)...",
            path.name,
            attempt,
            config.download_retries,
        )
        try:
            _download_atomic(url, path, config.download_timeout)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = exc
            logger.warning("Download failed: %s", exc)
            time.sleep(min(2.0 * attempt, 5.0))
            continue

        if path.stat().st_size >= MODEL_MIN_BYTES:
            logger.info("Model ready at %s", path)
            return path

        last_error = RuntimeError(f"Downloaded file is too small ({path.stat().st_size} bytes)")
        path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Could not obtain the hand-landmarker model after {config.download_retries} "
        f"attempts: {last_error}. Download it manually and pass --model PATH."
    )


def _download_atomic(url: str, dest: Path, timeout: float) -> None:
    """Download ``url`` to a temp file, then atomically move it into place."""
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            while chunk := resp.read(64 * 1024):
                out.write(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


class HandTracker:
    """Context-managed wrapper around MediaPipe's HandLandmarker (VIDEO mode).

    As many hands are tracked as there are arm bindings, so a bimanual robot
    asks for two and a single arm asks for one. MediaPipe tags each hand it
    finds as Left or Right, and that tag is what routes a hand to its arm.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._landmarker: Any = None

    def __enter__(self) -> HandTracker:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = ensure_model(self._config)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=len(self._config.arms),
            min_hand_detection_confidence=self._config.min_detection_confidence,
            min_hand_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        logger.info("Hand tracker initialised")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, rgb_frame: Any, timestamp_ms: int) -> Any:
        """Run detection on an RGB frame; returns MediaPipe's result object."""
        if self._landmarker is None:
            raise RuntimeError("HandTracker must be used as a context manager")
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self._landmarker.detect_for_video(image, timestamp_ms)


class PoseTracker:
    """Context-managed wrapper around MediaPipe's PoseLandmarker (VIDEO mode).

    One person is tracked. A second body in frame would be a bystander, and a
    bystander must not be able to take the robot.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._landmarker: Any = None

    def __enter__(self) -> PoseTracker:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = ensure_model(
            self._config,
            url=self._config.pose_model_url,
            filename="pose_landmarker_lite.task",
        )
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self._config.min_detection_confidence,
            min_pose_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        logger.info("Body tracker initialised")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, rgb_frame: Any, timestamp_ms: int) -> Any:
        """Run detection on an RGB frame; returns MediaPipe's result object."""
        if self._landmarker is None:
            raise RuntimeError("PoseTracker must be used as a context manager")
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self._landmarker.detect_for_video(image, timestamp_ms)
