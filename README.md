# play-chords-with-hand

[![CI](https://github.com/LeoBernazzoli/play-chords-with-hand/actions/workflows/ci.yml/badge.svg)](https://github.com/LeoBernazzoli/play-chords-with-hand/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Play chords in the air.** Your webcam tracks your hand, a ring of chord
wedges is drawn over the video, and pointing at one plays it through a
synthesiser generated sample by sample in real time.

## Quickstart

You need a webcam and Python 3.12. Built and tested on macOS.

```bash
git clone https://github.com/LeoBernazzoli/play-chords-with-hand.git
cd play-chords-with-hand
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# MediaPipe model weights, 8 MB, not tracked in git
curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python main.py
```

Point your index finger at a wedge to play its chord, and move it into the
hole in the middle to stop. On the first run, macOS asks you to let your
terminal use the camera.

| Key | Action |
| --- | --- |
| `M` | chord-set menu — point at a row and hold to pick it |
| `S` | cycle the instrument sound |
| `P` | hover / pinch triggering |
| `H` | show or hide the hand skeleton |
| `Q` or `ESC` | quit |

```bash
python main.py --song blues-in-c --sound rhodes
python main.py --list-cameras      # if the wrong camera opens
python chords.py autumn-leaves     # print voicings, no camera or audio
python synth.py                    # play every timbre, no camera
```

## Tests

```bash
pip install --group dev    # pytest and ruff, needs pip 25.1 or newer
pytest
```

`tests/test_chords.py` checks note names, frequencies and voicings.
`tests/test_synth.py` renders the synthesiser offline into NumPy arrays and
checks what you would hear: the partials of each timbre, the release times,
and the click metric from [Experiment 3](#experiment-3--why-did-it-sound-so-bad)
across note, chord and timbre changes. `tests/test_main.py` starts the app
without the model and checks that it says how to download it. None of them
needs a camera or a sound card, so [CI](.github/workflows/ci.yml) runs them,
with `ruff`, on every pull request.

## License

MIT. See [LICENSE](LICENSE).

---

No MIDI files, no audio samples, no chord library. The sound is computed from
frequencies, the frequencies are computed from music theory, and the theory is
about 60 lines of Python.

```
camera -> square crop -> MediaPipe -> fingertip (x, y) -> hit test -> synth
 OpenCV      numpy        landmarks      pure math        pure math   audio thread
```

This README is written as a lab notebook rather than a product page. The
project was an excuse to learn three things I had never done — real-time hand
tracking, audio synthesis from scratch, and gesture interaction design — so
what follows is what I tried, what worked, and what I still do not understand.

---

## The question

*Can you make a musical instrument where the only input is where your hand is
in space?*

Not a hand-controlled MIDI trigger; an instrument. That means the interaction
has to feel deliberate: no accidental notes, no lag between pointing and sound,
and some way to stop playing that is not "leave the frame".

---

## Experiment 1 — where do you put the chords?

**First attempt: a grid of rectangles along the bottom of the frame.** It
worked and felt wrong. Your hand pivots around your elbow and wrist, so it
naturally moves in arcs, and a rectangular grid asks it to move in straight
lines. Reaching the far-left box meant moving your whole arm.

**Second attempt: a ring of wedges, hit-tested in polar coordinates.** The
fingertip is converted to an angle and a radius from the centre of the frame.
The angle picks the chord; the radius decides whether anything plays at all.

The second version is better for a reason I did not anticipate. Because the
radius is a separate axis, the hole in the middle of the ring became a **rest
position** — drop your hand toward the centre and everything stops. That solved
the "how do you stop playing" problem for free, and it only exists because of
the coordinate system, not because I designed it.

> **Learned:** choosing a coordinate system that matches the body's natural
> movement gives you affordances you did not plan for. The grid version could
> not have had a rest zone without adding a separate gesture.

## Experiment 2 — the machine gun problem

The first working version retriggered the chord about thirty times a second.
The tracked fingertip jitters by a pixel or two even when your hand is still,
so on a wedge border it flickers between two answers and fires constantly.

Fix: a wedge must be the answer for several consecutive frames before it
commits. Four frames for the chord wheel, eighteen for the menu.

The asymmetry is the interesting part. On the wheel you want the chord *now*,
so the threshold has to stay under perceptual latency. In a menu the opposite
is true: sweeping your hand across the screen passes over every row on the way
to the one you want, and a fast threshold means you select three things by
accident.

> **Learned:** debouncing is not one constant. The right dwell time depends on
> whether crossing a target is meaningful or incidental.

## Experiment 3 — why did it sound so bad?

The first synthesiser was correct and unlistenable. Three separate causes,
found one at a time:

1. **A click every 11 ms.** Each audio callback restarted its oscillators at
   phase zero, so every buffer boundary was a step discontinuity. Fix: carry
   the phase across callbacks.
2. **A click on every note.** Amplitude jumped from 0 to 1 instantly. Fix: ramp
   it over ~40 ms.
3. **A click on every chord change.** Even with 1 and 2 fixed, switching
   frequencies mid-note breaks the waveform. Fix: two voice banks, with the new
   chord fading in on one while the old fades out on the other.

Then, adding selectable instruments reintroduced the same class of bug: if
timbre is a global setting, changing it rewrites the harmonics of notes that
are already sounding, which is a discontinuity again. Fix: **timbre is stored
per bank**, so an organ chord finishes fading out as an organ while the strings
swell in beside it.

I only trusted this because I measured it rather than listened for it. Driving
the audio callback offline and taking `max(abs(diff(signal)))` gives a number:
anything above roughly 0.15 is audible as a click at these amplitudes.

```
single timbre switch : 0.021
rapid triple switch  : 0.020
all five timbres     : 0.021
```

> **Learned:** "it sounds fine" is not a test. A discontinuity metric turns an
> audio bug into a number you can regress against, and it caught a mistake I
> had introduced deliberately — an early version zeroed the amplitude of the
> incoming bank, which is inaudible on a single switch and clicks loudly if you
> switch twice quickly.

## Experiment 4 — chords that sound like a person played them

Stacking chord tones upward from the root is correct music theory and sounds
mechanical, because consecutive chords leap in parallel.

The fix is voicing. `voice()` keeps the root in the bass and folds every other
tone into one narrow register (MIDI 58–74). Because all chords share that band,
consecutive chords land on nearly the same notes:

```
Ebm9   bass 51   upper 61 65 66
Ab13   bass 44   upper 60 65 66
```

One semitone of movement across a chord change, with no per-chord voicings
written by hand. It is about six lines of code and it is the single biggest
difference in how musical the project sounds.

> **Learned:** a chord chart says *which notes*. Voicing decides *which
> octaves*, and that is where most of the musicality lives. This was the most
> surprising result in the project — I expected the synthesiser to matter more
> than the note layout, and it was the other way round.

## Experiment 5 — five instruments from sine waves

Each timbre is a list of `(frequency ratio, amplitude)` partials plus an
envelope:

| Sound | Idea |
| --- | --- |
| organ | a few integer harmonics, fast attack |
| rhodes | strong fundamental, a touch of the 5th partial |
| strings | six harmonics and a 350 ms swell, so chords arrive rather than switch |
| clarinet | **odd** partials only — a closed cylindrical pipe suppresses the even ones, and that absence is the entire character |
| bell | partials at 2.76 and 5.40, deliberately not whole multiples |

> **Learned:** timbre is mostly which partials are *missing*, and inharmonic
> ratios are what separate "a bell" from "a note with extra harmonics". The
> clarinet is the clearest demonstration: nothing was added to make it sound
> like a clarinet, the even harmonics were removed.

---

## What I did not learn

Honest list of what is still unresolved.

**Why the menu's number keys do not work.** `M` opens the menu, so keystrokes
clearly reach the app, and the digit branch reads correctly. I never found it.
I worked around it by making the menu navigable by pointing, which is a better
interaction anyway — but a workaround is not an explanation, and if the digits
are genuinely being dropped then `P`, `S` and `H` may be unreliable too.

**How to pick the right camera on macOS.** `cv2.VideoCapture(0)` means "the
first device AVFoundation lists", and a nearby iPhone offering itself as a
Continuity Camera can take that slot. OpenCV cannot report device names on
macOS at all, so there is no way to ask for "the built-in one". The project
works around this with a `--camera` flag and a preview tool. Selecting by name
via `system_profiler` might work, but I have not verified that its ordering
matches OpenCV's in both states (phone present and absent), so I did not ship
a guess.

**Whether the instrument is actually playable.** I can verify that hit testing
is correct, that the audio has no discontinuities, and that nothing crashes.
Whether a person can hit the chord they meant, in time, is not something my
tests can answer.

**Latency, unmeasured.** The path from photons to sound crosses camera
exposure, MediaPipe inference, the dwell delay, and the audio buffer. I know
the dwell is ~130 ms and the audio block is ~11 ms; the rest I never
instrumented. For an instrument this is the number that matters most, and I do
not know it.

**Notes that decay.** The envelope is attack/sustain/release, so the rhodes and
bell sustain forever instead of ringing and fading. A real decay stage would
need per-note timing rather than per-bank, which the two-bank design does not
currently express.

**One hand, six voices.** `num_hands=1` and `VOICES_PER_BANK = 6` are both
arbitrary limits I never pushed on. Two hands could mean melody plus chords, or
left hand for bass — untried.

---

## Chord sets

Six are built in, switchable from the `M` menu without restarting.

| Set | Chords | What it is |
| --- | --- | --- |
| Just the Two of Us | 5 | `Dbmaj9 C7b9 Fm9 Ebm9 Ab13` |
| Fly Me to the Moon | 7 | the A section, a full lap of the circle of fifths |
| Autumn Leaves | 7 | ii-V-I in Bb major, then the same turn in G minor |
| Pop axis | 4 | I-V-vi-IV in C |
| Blues in C | 3 | three dominant sevenths, big targets |
| C major jam | 6 | every diatonic seventh in C |

The wheel resizes to the number of chords, so *Blues in C* gives three 120°
targets to learn on while *Autumn Leaves* asks for real aim.

## The code

| File | Role |
| --- | --- |
| `main.py` | capture, tracking, polar hit testing, all drawing |
| `synth.py` | additive synthesis on the audio thread |
| `chords.py` | note names, chord qualities, voicing, song presets |
| `tests/` | pytest suite, no camera or sound card needed |

Add a chord set to `SONGS` in `chords.py` as `(label, root note, quality)`
entries, or an instrument to `TIMBRES` in `synth.py` as a list of partials.
Both appear in the app on the next run with no other changes.

## Notes on MediaPipe 1.0

This targets **mediapipe 1.0**, where `mp.solutions.hands` no longer exists.
Most tutorials online still use it and will not run. The current entry point:

```python
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
```

Things the migration does not advertise:

- The model file is **not** bundled with the package; download it yourself.
- Landmarks are normalised to `0.0–1.0`, not pixels. Multiply by frame size,
  and crop *before* detection or the coordinates map into the wrong image.
- `detect_for_video` rejects any timestamp that does not strictly increase.
- Frames must be RGB. Passing OpenCV's native BGR does not raise, it just
  detects badly.
- Mirroring the frame swaps `result.handedness`.

## Built with

Python 3.12 · MediaPipe 1.0 · OpenCV · NumPy · sounddevice
