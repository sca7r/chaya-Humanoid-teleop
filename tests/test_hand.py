"""Tests for landmark-to-hand-state extraction.

Scale invariance is the property under test: the same gesture at two distances
from the camera must produce the same numbers, or the arm's behaviour would
change as the operator leans in.
"""

from __future__ import annotations

import pytest

from vision_teleop.hand import (
    build_hand_state,
    extract_landmarks,
    fist_score,
    palm_centre,
    palm_width,
    pinch_distance,
)

from .synthetic import FakeResult, SyntheticHand


def test_palm_centre_tracks_the_hand():
    left = palm_centre(SyntheticHand(palm=(0.3, 0.5)).landmarks())
    right = palm_centre(SyntheticHand(palm=(0.7, 0.5)).landmarks())
    assert right[0] > left[0]
    assert left[1] == pytest.approx(right[1])


def test_palm_width_scales_with_apparent_hand_size():
    near = palm_width(SyntheticHand(width=0.2).landmarks())
    far = palm_width(SyntheticHand(width=0.1).landmarks())
    assert near == pytest.approx(2 * far, rel=0.05)


def test_pinch_distance_is_measured_in_palm_widths():
    near = SyntheticHand(width=0.2, pinch=0.8)
    far = SyntheticHand(width=0.08, pinch=0.8)
    near_pinch = pinch_distance(near.landmarks(), palm_width(near.landmarks()))
    far_pinch = pinch_distance(far.landmarks(), palm_width(far.landmarks()))
    assert near_pinch == pytest.approx(far_pinch, rel=0.05)


def test_fist_score_separates_an_open_hand_from_a_fist():
    open_hand = SyntheticHand(curl=0.0).landmarks()
    fist = SyntheticHand(curl=1.0).landmarks()
    assert fist_score(open_hand, palm_width(open_hand)) < 0.3
    assert fist_score(fist, palm_width(fist)) > 0.7


def test_fist_score_is_scale_invariant():
    big = SyntheticHand(width=0.25, curl=1.0).landmarks()
    small = SyntheticHand(width=0.07, curl=1.0).landmarks()
    assert fist_score(big, palm_width(big)) == pytest.approx(
        fist_score(small, palm_width(small)), abs=0.05
    )


def test_build_hand_state_maps_pinch_onto_openness():
    closed = build_hand_state(
        SyntheticHand(pinch=0.2).landmarks(), pinch_closed=0.35, pinch_open=1.05
    )
    open_ = build_hand_state(
        SyntheticHand(pinch=1.4).landmarks(), pinch_closed=0.35, pinch_open=1.05
    )
    assert closed is not None and open_ is not None
    assert closed.openness == pytest.approx(0.0)
    assert open_.openness == pytest.approx(1.0)


def test_build_hand_state_rejects_a_degenerate_hand():
    # Too far away to measure: better no command than a command built on noise.
    tiny = SyntheticHand(width=0.005).landmarks()
    assert build_hand_state(tiny, pinch_closed=0.35, pinch_open=1.05) is None


def test_build_hand_state_rejects_a_short_landmark_list():
    assert build_hand_state([(0.0, 0.0, 0.0)] * 5, pinch_closed=0.3, pinch_open=1.0) is None


def test_build_hand_state_carries_handedness():
    state = build_hand_state(
        SyntheticHand().landmarks(), pinch_closed=0.35, pinch_open=1.05, handedness="Left"
    )
    assert state is not None
    assert state.handedness == "Left"


def test_extract_landmarks_reads_a_mediapipe_shaped_result():
    points = SyntheticHand().landmarks()
    extracted = extract_landmarks(FakeResult(points, "Right"))
    assert len(extracted) == 1
    landmarks, handedness = extracted[0]
    assert len(landmarks) == 21
    assert handedness == "Right"
    assert landmarks[0] == pytest.approx(points[0])


def test_extract_landmarks_reads_both_hands_with_their_own_labels():
    left = SyntheticHand(palm=(0.3, 0.5)).landmarks()
    right = SyntheticHand(palm=(0.7, 0.5)).landmarks()
    extracted = extract_landmarks(FakeResult.with_hands([(left, "Left"), (right, "Right")]))
    assert [label for _, label in extracted] == ["Left", "Right"]
    # The pairing must survive: each label keeps its own landmarks.
    assert extracted[0][0][0] == pytest.approx(left[0])
    assert extracted[1][0][0] == pytest.approx(right[0])


def test_extract_landmarks_returns_nothing_when_no_hand_was_found():
    assert extract_landmarks(FakeResult(None)) == []
    assert extract_landmarks(object()) == []
