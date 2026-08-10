# play-chords-with-hand

Point your index finger at a chord on screen and it plays. Real-time hand
tracking with MediaPipe, hit testing against a ring of chord wedges, and an
additive synthesiser rendering the audio live.

Built for macOS; the only platform-specific parts are the camera permissions
and the Continuity Camera note below.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# MediaPipe model weights, 8 MB, not tracked in git
curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Run

```bash
python main.py
```

| Key | Action |
| --- | --- |
| `P` | toggle hover / pinch triggering |
| `H` | show or hide the hand skeleton |
| `Q` or `ESC` | quit |

Chords sit in a ring around the centre of the frame, numbered in progression
order clockwise from the top. Point outward and the wedge your fingertip lands
in plays; the hole in the middle is a rest position that plays nothing, so you
can drop back to centre to stop.

## Songs

```bash
python main.py                      # Just the Two of Us (default)
python main.py --song c-major       # every diatonic seventh in C
python chords.py just-the-two-of-us # print the voicings without running anything
```

**Just the Two of Us** is the 4-bar loop
`| Dbmaj9 | C7b9 | Fm9 | Ebm9  Ab13 |`. Sweep the ring 1 -> 2 -> 3 -> 4 -> 5
in time and you are playing the song; hold on 1 to rest on the tonic.

Add your own in `SONGS` in `chords.py` as `(label, root note, quality)`, using
any quality from `QUALITIES`. The wheel resizes itself to however many chords
you list.

In **hover** mode a chord sounds whenever your fingertip is inside its wedge.
In **pinch** mode the wedge only selects; the chord sounds while thumb and
index touch, so you control when notes start and stop.

## Files

| File | Role |
| --- | --- |
| `main.py` | camera loop, hand tracking, hit testing, drawing |
| `synth.py` | additive synthesiser on its own audio thread |
| `chords.py` | chord tables and MIDI-to-frequency maths |
| `hand_landmarker.task` | MediaPipe model weights (7.8 MB) |

Each module runs standalone for debugging:

```bash
python chords.py   # prints the frequencies of every chord
python synth.py    # plays four chords, no camera needed
```

## Notes on this MediaPipe version

This project uses **mediapipe 1.0**, where `mp.solutions.hands` no longer
exists. Nearly every tutorial online targets the old API and will not run.
The current entry point is:

```python
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
```

Other things worth knowing:

- The model file is **not** bundled with the package. Re-download it with:
  ```bash
  curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  ```
- Landmarks are normalised to `0.0-1.0`, not pixels. Multiply by frame width
  and height. Do any cropping *before* detection or the coordinates map into
  the wrong image.
- `detect_for_video` requires strictly increasing timestamps.
- Frames must be RGB. Passing OpenCV's native BGR does not error, it just
  detects badly.
- Mirroring the frame swaps `result.handedness`, so "Left" means the user's
  right hand. This project ignores handedness entirely.

## Tweaks

- Chords: edit `SONGS` in `chords.py`. `QUALITIES` has triads, sevenths,
  ninths, `dom7b9`, `dom13` and `min11`.
- Voicing register: `UPPER_LOW` / `UPPER_HIGH` in `chords.py`.
- Ring size: `INNER_RADIUS_RATIO` / `OUTER_RADIUS_RATIO` in `main.py`. The
  wedge count follows the length of `PALETTE` automatically.
- Retrigger sensitivity: `DWELL_FRAMES` (higher is steadier, slower).
- Pinch sensitivity: `PINCH_RATIO` (higher triggers more easily).
- Tone: `HARMONICS` in `synth.py`, or `ATTACK_SECONDS` / `RELEASE_SECONDS`
  for how sharply notes start and stop.

## Picking the right camera

macOS hands OpenCV bare device indices with no names, and a **Continuity
Camera** (a nearby iPhone) can take index 0 away from the built-in FaceTime HD
camera. If the wrong one opens:

```bash
python main.py --list-cameras   # shows a frame from each index, any key to advance
python main.py --camera 1       # then run with the index you recognised
```

To make it stick, edit `CAMERA_INDEX` in `main.py`.

To stop the iPhone offering itself at all, turn it off on the phone:
**Settings > General > AirPlay & Continuity > Continuity Camera**.

macOS needs camera permission for whichever app launches Python
(System Settings > Privacy & Security > Camera).
