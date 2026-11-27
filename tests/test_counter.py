"""Unit tests with synthetic keypoints - no camera or pose model needed."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pullup_counter import (  # noqa: E402
    L_ELBOW, L_SHOULDER, L_WRIST, NOSE, R_ELBOW, R_SHOULDER, R_WRIST,
    MotionDetector, PullUpCounter, angle, draw_centered, draw_panel, draw_person,
)

FPS = 30


def hanging_pose(shoulder_y: float, arms_bent: bool) -> dict:
    """Wrists fixed on the bar (y=0.20); shoulders move up and down."""
    p = {L_WRIST: (0.40, 0.20), R_WRIST: (0.60, 0.20),
         L_SHOULDER: (0.42, shoulder_y), R_SHOULDER: (0.58, shoulder_y)}
    mid = (0.20 + shoulder_y) / 2
    off = 0.08 if arms_bent else 0.005
    p[L_ELBOW] = (0.41 - off, mid)
    p[R_ELBOW] = (0.59 + off, mid)
    p[NOSE] = (0.5, shoulder_y - 0.08)
    return p


def do_reps(counter: PullUpCounter, n: int, t: float = 0.0) -> tuple[dict, float]:
    state = {}
    for _ in range(n):
        for y in np.linspace(0.45, 0.24, 15):          # pull up
            t += 1 / FPS
            state = counter.update(hanging_pose(y, y < 0.3), t)
        for y in np.linspace(0.24, 0.45, 15):          # lower down
            t += 1 / FPS
            state = counter.update(hanging_pose(y, y < 0.3), t)
    return state, t


def test_angle():
    assert angle((1, 0), (0, 0), (0, 1)) == pytest.approx(90)
    assert angle((-1, 0), (0, 0), (1, 0)) == pytest.approx(180)
    assert angle((0, 0), (0, 0), (1, 1)) == 0.0


def test_counts_reps_and_is_active():
    c = PullUpCounter()
    state, _ = do_reps(c, 3)
    assert state["count"] == 3
    assert state["active"] and state["hanging"]


def test_hanging_still_becomes_inactive():
    c = PullUpCounter()
    _, t = do_reps(c, 1)
    for _ in range(60):  # 2 s motionless, more than ACTIVE_WINDOW after the rep
        t += 2 / FPS
        state = c.update(hanging_pose(0.45, False), t)
    assert state["count"] == 1 and not state["active"]


def test_standing_is_not_pull_ups():
    c = PullUpCounter()
    standing = {L_SHOULDER: (0.42, 0.3), R_SHOULDER: (0.58, 0.3), L_ELBOW: (0.42, 0.45),
                R_ELBOW: (0.58, 0.45), L_WRIST: (0.42, 0.6), R_WRIST: (0.58, 0.6)}
    state = c.update(standing, 1.0)
    assert not state["hanging"] and not state["active"] and state["count"] == 0


def test_missing_keypoints_and_reset():
    c = PullUpCounter()
    do_reps(c, 2)
    assert c.update({}, 100.0)["active"] is False
    c.reset()
    assert c.count == 0 and c.stage is None


def test_motion_detector():
    m = MotionDetector()
    a = np.zeros((240, 320, 3), np.uint8)
    b = a.copy()
    cv2.rectangle(b, (50, 50), (150, 150), (255, 255, 255), -1)
    assert m.update(a) is False      # first frame: nothing to compare
    assert m.update(a) is False      # identical frame
    assert m.update(b) is True       # large change


def test_drawing_does_not_crash():
    img = np.zeros((480, 640, 3), np.uint8)
    draw_person(img, {L_SHOULDER: (100, 100), R_SHOULDER: (200, 100), NOSE: (150, 60)}, show_labels=True)
    draw_panel(img, [("Pull-ups: 0", (255, 255, 255))])
    draw_centered(img, "No person detected", (0, 0, 255))
    assert img.any()
