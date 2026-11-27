# Pull-up Counter

Real-time pull-up counter using pose estimation. Point a webcam at the bar (or pass a video file) and it:

- puts **red markers** on the nose, shoulders, elbows, wrists, hips, knees and ankles, joined by a skeleton;
- **counts repetitions** and shows whether the person is currently doing pull-ups;
- shows **motion detection** (frame differencing) and the live elbow angle;
- displays **"No person detected"** when nobody is in the frame.

Built with **MediaPipe Pose Landmarker** (Tasks API) and **OpenCV**.

## Quick start

```bash
git clone https://github.com/FranciscoCarvalho23/pullup-counter
cd pullup-counter
pip install -r requirements.txt
python pullup_counter.py                     # webcam 0
python pullup_counter.py --camera 1          # another webcam
python pullup_counter.py --video workout.mp4 # video file
python pullup_counter.py --labels            # show keypoint names
```

The pose model (`pose_landmarker_lite.task`, ~5 MB) is downloaded automatically on the first run.
Keys: **Q / Esc** quit, **R** reset the counter.

## How it works

1. **Pose** — MediaPipe returns 33 landmarks per frame; only those with visibility ≥ 0.5 are used.
2. **Hanging** — the person is considered on the bar when both wrists are above the shoulders.
3. **Rep state machine** — mean elbow angle (smoothed with an EMA):
   - `down`: arms almost straight (angle > 150°)
   - `up`: chin over the bar (nose at or above the wrist line) **or** elbows strongly bent (< 70°)
   - one rep is counted on every `down → up` transition, so half reps from a bent-arm start are not counted.
4. **"Doing pull-ups"** — hanging **and** either vertical shoulder movement over the last second or a rep in the last 3 s. Someone just hanging still, or standing, is "Not doing pull-ups".
5. **Motion** — independent of the pose: Gaussian-blurred frame difference; motion if > 1% of the pixels change.

## Tests

```bash
pip install pytest
pytest
```

The counting logic, motion detector and drawing are tested with synthetic keypoints, so the tests need neither a camera nor the pose model.

## Limitations and tuning

- Works best with the camera facing the person, whole upper body visible. From the side one arm hides the other and the elbow angle is less reliable.
- Thresholds (`DOWN_ANGLE`, `UP_ANGLE`, `MOTION_THRESH` in `PullUpCounter`) may need adjusting for your camera angle.
- The "elbows < 70°" condition can count a rep where the chin does not clear the bar; remove it from `is_up` for stricter counting.
- The logic has been validated with synthetic keypoint sequences; real-world accuracy depends on camera placement.

## Related projects

- [vigia](https://github.com/FranciscoCarvalho23/vigia) — object detection, tracking and video analytics (YOLO11 + ByteTrack).
- [siteguard](https://github.com/FranciscoCarvalho23/siteguard) — PPE compliance detection with a fine-tuned YOLO11, ONNX Runtime and FastAPI.

## License

MIT
