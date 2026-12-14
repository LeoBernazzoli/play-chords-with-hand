"""synth.py rendered offline into NumPy arrays, with no audio device.

`Synth.render()` is exactly what the audio callback plays, so these tests look
at the real signal: its spectrum, its envelopes, and the click metric from
Experiment 3 in the README.
"""

import math

import numpy as np
import pytest

from chords import SONGS, build_palette
from synth import BLOCK_SIZE, SAMPLE_RATE, TIMBRES, VOICES_PER_BANK, Synth

# Experiment 3's click metric is the largest jump between consecutive samples.
# Clean playback measures 0.02 to 0.03 in these tests, the README puts an
# audible click at about 0.15, and the limit sits between the two so that a
# new discontinuity fails a test before anyone can hear it.
CLICK_LIMIT = 0.05

# Every partial of this note, the bell's 2.76 and 5.40 included, lands on a
# whole number of hertz: one bin each in a one-second spectrum.
NOTE_HZ = 250.0

CHORD = build_palette()[0]


def render_blocks(synth: Synth, count: int) -> np.ndarray:
    """Render buffer after buffer, the way the audio thread pulls them."""
    return np.concatenate([synth.render(BLOCK_SIZE) for _ in range(count)])


def render_seconds(synth: Synth, seconds: float) -> np.ndarray:
    return render_blocks(synth, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))


def largest_jump(signal: np.ndarray) -> float:
    """The click metric: the biggest change between two consecutive samples."""
    return float(np.abs(np.diff(signal)).max())


def note_spectrum(timbre: str) -> np.ndarray:
    """Magnitude per 1 Hz bin of one second of a held NOTE_HZ note."""
    synth = Synth(timbre=timbre)
    synth.set_chord("note", [NOTE_HZ])
    synth.render(SAMPLE_RATE)  # let the attack finish
    signal = synth.render(SAMPLE_RATE)
    return np.abs(np.fft.rfft(signal * np.hanning(signal.size)))


def test_render_is_silent_until_a_chord_is_set():
    block = Synth().render(BLOCK_SIZE)
    assert block.dtype == np.float32
    assert block.shape == (BLOCK_SIZE,)
    assert not block.any()


@pytest.mark.parametrize("timbre", TIMBRES)
def test_partials_follow_the_timbre_table(timbre):
    magnitude = note_spectrum(timbre)
    fundamental = magnitude[round(NOTE_HZ)]
    assert magnitude.argmax() == round(NOTE_HZ)
    for ratio, amplitude in TIMBRES[timbre]["harmonics"]:
        relative = magnitude[round(ratio * NOTE_HZ)] / fundamental
        assert relative == pytest.approx(amplitude, abs=0.02)


def test_clarinet_has_no_even_harmonics():
    def even_to_fundamental(timbre: str) -> float:
        magnitude = note_spectrum(timbre)
        even = max(magnitude[round(n * NOTE_HZ)] for n in (2, 4, 6))
        return even / magnitude[round(NOTE_HZ)]

    # Experiment 5: the clarinet is defined by what is missing.
    assert even_to_fundamental("clarinet") < 1e-6
    assert even_to_fundamental("organ") > 0.1  # the same measurement does see them


@pytest.mark.parametrize("timbre", TIMBRES)
def test_all_off_fades_out_over_the_release_time(timbre):
    synth = Synth(timbre=timbre)
    synth.set_chord(CHORD["name"], CHORD["freqs"])
    render_seconds(synth, 1.0)

    synth.all_off()
    release_blocks = math.ceil(TIMBRES[timbre]["release"] * SAMPLE_RATE / BLOCK_SIZE)
    halfway = render_blocks(synth, release_blocks // 2)
    assert np.abs(halfway[-BLOCK_SIZE:]).max() > 0.02  # still sounding
    render_blocks(synth, release_blocks - release_blocks // 2)
    assert not synth.render(BLOCK_SIZE).any()  # then exactly silent


def test_setting_the_sounding_chord_again_changes_nothing():
    # main.py calls set_chord on every video frame while a wedge is held.
    steady, repeated = Synth(), Synth()
    for synth in (steady, repeated):
        synth.set_chord(CHORD["name"], CHORD["freqs"])
        render_blocks(synth, 10)
    repeated.set_chord(CHORD["name"], CHORD["freqs"])
    assert repeated.current == CHORD["name"]
    assert np.array_equal(render_blocks(steady, 10), render_blocks(repeated, 10))


def test_notes_start_and_stop_without_clicks():
    synth = Synth()
    chunks = []
    for chord in build_palette():
        synth.set_chord(chord["name"], chord["freqs"])
        chunks.append(render_seconds(synth, 0.3))
        synth.all_off()
        chunks.append(render_seconds(synth, 0.3))
    assert largest_jump(np.concatenate(chunks)) < CLICK_LIMIT


@pytest.mark.parametrize("song", SONGS)
def test_chord_changes_crossfade_without_clicks(song):
    synth = Synth()
    chunks = []
    for chord in build_palette(song) * 2:
        synth.set_chord(chord["name"], chord["freqs"])
        chunks.append(render_seconds(synth, 0.25))
    assert largest_jump(np.concatenate(chunks)) < CLICK_LIMIT


# (starting timbre, timbres to switch to, buffers between switches). Three
# buffers is about one video frame, and the app reads one key per frame, so the
# rapid case goes through every timbre twice as fast as S can switch them:
# each switch lands while the previous timbre is still releasing.
TIMBRE_SWITCHES = {
    "single switch": ("organ", ["strings"], 40),
    "rapid switches": ("organ", list(TIMBRES)[1:] + list(TIMBRES), 3),
    "all five timbres": ("bell", list(TIMBRES), 20),
}


@pytest.mark.parametrize(
    ("start", "switches", "gap"), TIMBRE_SWITCHES.values(), ids=TIMBRE_SWITCHES
)
def test_timbre_switches_crossfade_without_clicks(start, switches, gap):
    synth = Synth(timbre=start)
    synth.set_chord(CHORD["name"], CHORD["freqs"])
    chunks = [render_seconds(synth, 0.5)]
    for timbre in switches:
        synth.set_timbre(timbre)
        chunks.append(render_blocks(synth, gap))
    chunks.append(render_seconds(synth, 1.0))
    assert synth.timbre == switches[-1]
    assert largest_jump(np.concatenate(chunks)) < CLICK_LIMIT


def test_a_timbre_switch_lets_the_old_sound_fade_out_unchanged():
    # Experiment 3: timbre is stored per bank, so the organ chord fades out as
    # an organ while the strings swell in beside it. One buffer after the
    # switch the strings are still nearly silent, so the output should match
    # a plain release of the organ.
    switched, released = Synth(timbre="organ"), Synth(timbre="organ")
    for synth in (switched, released):
        synth.set_chord(CHORD["name"], CHORD["freqs"])
        render_seconds(synth, 0.5)
    switched.set_timbre("strings")
    released.all_off()
    difference = switched.render(BLOCK_SIZE) - released.render(BLOCK_SIZE)
    assert np.abs(difference).max() < 0.01


def test_every_preset_chord_fits_in_one_voice_bank():
    for song in SONGS:
        assert all(len(chord["freqs"]) <= VOICES_PER_BANK for chord in build_palette(song))
