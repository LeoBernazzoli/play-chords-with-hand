# play-chords-with-hand

Play chords in the air. Your webcam tracks your hand, a ring of chord wedges is
drawn over the video, and pointing at one plays it through a synthesiser
generated sample by sample in real time.

No MIDI files, no audio samples, no chord library. The sound is computed from
frequencies, and the frequencies are computed from music theory.

```
camera -> square crop -> MediaPipe -> fingertip (x, y) -> hit test -> synth
 OpenCV      numpy        landmarks      pure math        pure math   audio thread
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# MediaPipe model weights, 8 MB, not tracked in git
curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python main.py
```

Built and tested on macOS with Python 3.12.

## Playing it

Chords sit in a ring, numbered in progression order clockwise from the top.
Point outward and the wedge your fingertip lands in plays. The hole in the
middle is a rest position: drop back to the centre to stop, without having to
take your hand out of frame.

| Key | Action |
| --- | --- |
| `M` | chord-set menu — point at a row and hold to pick it, `M` or `ESC` closes |
| `P` | hover / pinch triggering |
| `H` | show or hide the hand skeleton |
| `Q` or `ESC` | quit |

The menu is navigated the same way as the wheel: hold your fingertip over a row
and it fills up, committing when the bar completes. Nothing is selected by
passing over it, so you can move freely without triggering a change.

**Hover** mode plays a chord whenever your fingertip is inside its wedge.
**Pinch** mode makes the wedge only select, and the chord sounds while thumb
and index touch — so you control exactly when notes start and stop.

## Chord sets

Six are built in, switchable from the `M` menu without restarting.

| Set | Chords | What it is |
| --- | --- | --- |
| Just the Two of Us | 5 | `Dbmaj9 C7b9 Fm9 Ebm9 Ab13` — the four-bar loop |
| Fly Me to the Moon | 7 | the A section, a full lap of the circle of fifths |
| Autumn Leaves | 7 | ii-V-I in Bb major, then the same turn in G minor |
| Pop axis | 4 | I-V-vi-IV in C, the four chords behind half of pop |
| Blues in C | 3 | three dominant sevenths, big targets, no wrong order |
| C major jam | 6 | every diatonic seventh in C, so any order works |

The wheel resizes itself to the number of chords, so *Blues in C* gives you
three 120° targets to learn on, while *Autumn Leaves* asks for real aim.

```bash
python main.py --song blues-in-c   # start on a different set
python main.py --list-cameras      # if the wrong camera opens
python chords.py autumn-leaves     # print the voicings, no camera or audio
```

## How it works

Three files, one job each.

### `main.py` — vision and interaction

Each frame is mirrored, cropped square, and handed to MediaPipe's
`HandLandmarker`, which returns 21 landmarks. Only the index fingertip
(landmark 8) matters for aiming; the thumb tip and wrist are used to detect a
pinch.

Hit testing is polar rather than rectangular. The fingertip is converted to an
angle and a radius from the centre: the angle picks the wedge, and the radius
acts as an on/off gate through the rest zone in the middle. This suits pointing
far better than a grid, because a hand naturally pivots around a point.

### `synth.py` — audio

A `sounddevice` output stream calls back on a real-time audio thread roughly
every 11 ms, and that callback synthesises the waveform additively from sine
harmonics. The video loop never touches audio directly; it just says which
chord should be sounding.

### `chords.py` — music theory

Chords are stored as a root note and a quality (`maj9`, `dom7b9`, `min11`…),
never as raw frequencies. Frequencies are derived on load:
`440 · 2^((n − 69) / 12)`.

## Details worth a look

Most of the work in this project went into four problems that are invisible
when solved and obvious when not.

**Voice leading by register folding.** Stacking chord tones upward from the
root makes progressions lurch in parallel — the sound of a chord chart being
read aloud. Instead, `voice()` keeps the root in the bass and folds every other
tone into one narrow register. Because consecutive chords share that band, they
land on nearly the same notes:

```
Ebm9   bass 51   upper 61 65 66
Ab13   bass 44   upper 60 65 66
```

One semitone of movement across a chord change, for free, with no per-chord
voicings written by hand.

**Click-free audio.** Three separate causes of clicks, three fixes: oscillator
phase is carried across callback buffers rather than restarting at zero;
amplitude is ramped rather than stepped; and chord changes crossfade between
two voice banks, so a new chord fades in while the old one fades out instead of
being cut off.

**Debounced triggering.** The tracked fingertip jitters by a pixel or two. A
naive hit test retriggers dozens of times a second along a wedge border, which
sounds like a machine gun. A wedge has to hold for several consecutive frames
before it commits.

**Drawing a ring segment.** OpenCV has no annulus primitive. The tempting trick
— an arc stroked at the band width — is geometrically equivalent but renders as
a teardrop at this thickness. Each wedge is built explicitly instead: out along
the outer arc, back along the inner, closed into a polygon.

## Notes on MediaPipe 1.0

This project targets **mediapipe 1.0**, where `mp.solutions.hands` no longer
exists. Most tutorials online still use it and will not run. The current entry
point is:

```python
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
```

Things the migration does not advertise:

- The model file is **not** bundled with the package; download it yourself.
- Landmarks are normalised to `0.0–1.0`, not pixels. Multiply by frame width
  and height, and do any cropping *before* detection or the coordinates map
  into the wrong image.
- `detect_for_video` rejects any timestamp that does not strictly increase.
- Frames must be RGB. Passing OpenCV's native BGR does not raise, it just
  detects badly.
- Mirroring the frame swaps `result.handedness`, so "Left" means the user's
  right hand.

## Picking the right camera

macOS hands OpenCV bare device indices with no names, and a Continuity Camera
(a nearby iPhone) can take index 0 from the built-in webcam.

```bash
python main.py --list-cameras   # a frame from each index, any key to advance
python main.py --camera 1       # then run with the one you recognised
```

Set `CAMERA_INDEX` in `main.py` to make it stick, or turn the phone off as a
camera under **Settings → General → AirPlay & Continuity → Continuity Camera**.

macOS also needs camera permission for whichever app launches Python
(System Settings → Privacy & Security → Camera).

## Extending it

Add a chord set to `SONGS` in `chords.py` as `(label, root note, quality)`
entries, using any quality in `QUALITIES` — triads, sevenths, ninths,
`dom7b9`, `dom13`, `min11`, `min7b5`. It appears in the `M` menu on the next
run, the wheel resizes to however many chords you list, and the menu rows
shrink to keep fitting.

Other knobs: `DWELL_FRAMES` and `PINCH_RATIO` in `main.py` for trigger feel,
`INNER_RADIUS_RATIO` / `OUTER_RADIUS_RATIO` for the ring, `HARMONICS` and the
attack/release times in `synth.py` for tone, and `UPPER_LOW` / `UPPER_HIGH` in
`chords.py` for the voicing register.

## Built with

Python 3.12 · MediaPipe 1.0 · OpenCV · NumPy · sounddevice
