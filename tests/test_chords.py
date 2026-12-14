"""Note names, frequencies, voicings and song presets in chords.py."""

import subprocess
import sys
from pathlib import Path

import pytest

from chords import (
    QUALITIES,
    SONGS,
    UPPER_HIGH,
    UPPER_LOW,
    build_palette,
    midi_to_freq,
    note_to_midi,
    voice,
)

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("name", "midi"),
    [("C4", 60), ("A4", 69), ("A0", 21), ("Db3", 49), ("Eb3", 51), ("Ab2", 44), ("B2", 47)],
)
def test_note_to_midi(name, midi):
    assert note_to_midi(name) == midi


@pytest.mark.parametrize(
    ("sharp", "flat"), [("C#", "Db"), ("D#", "Eb"), ("F#", "Gb"), ("G#", "Ab"), ("A#", "Bb")]
)
def test_sharp_and_flat_spellings_are_the_same_note(sharp, flat):
    assert note_to_midi(f"{sharp}3") == note_to_midi(f"{flat}3")


@pytest.mark.parametrize("name", ["H3", "X4"])
def test_note_to_midi_rejects_unknown_names(name):
    with pytest.raises(ValueError, match="unknown note name"):
        note_to_midi(name)


@pytest.mark.parametrize(
    ("midi", "hz"),
    [(69, 440.0), (57, 220.0), (21, 27.5), (60, 261.6256)],
)
def test_midi_to_freq(midi, hz):
    assert midi_to_freq(midi) == pytest.approx(hz, abs=1e-4)


def test_octaves_double_and_semitones_divide_them_evenly():
    for note in range(21, 97):
        assert midi_to_freq(note + 12) == pytest.approx(2 * midi_to_freq(note))
        assert midi_to_freq(note + 1) / midi_to_freq(note) == pytest.approx(2 ** (1 / 12))


def test_voicing_example_from_the_readme():
    # Experiment 4: one semitone of movement across this chord change.
    assert voice(note_to_midi("Eb3"), "min9") == [51, 61, 65, 66]
    assert voice(note_to_midi("Ab2"), "dom13") == [44, 60, 65, 66]


@pytest.mark.parametrize("quality", QUALITIES)
def test_voicing_keeps_the_root_in_the_bass_and_folds_the_rest(quality):
    for root in range(note_to_midi("C2"), note_to_midi("C4")):
        bass, *upper = voice(root, quality)
        assert bass == root
        assert upper == sorted(set(upper))
        assert all(UPPER_LOW <= note <= UPPER_HIGH for note in upper)
        # Folding moves notes by whole octaves, so no chord tone is lost or changed.
        expected = {(root + interval) % 12 for interval in QUALITIES[quality][1:]}
        assert {note % 12 for note in upper} == expected


@pytest.mark.parametrize("song", SONGS)
def test_palette_has_one_numbered_chord_per_song_entry(song):
    palette = build_palette(song)
    chords = SONGS[song]["chords"]
    assert [chord["name"] for chord in palette] == [label for label, _, _ in chords]
    assert [chord["step"] for chord in palette] == list(range(1, len(chords) + 1))
    for chord, (_, root, quality) in zip(palette, chords, strict=True):
        assert chord["notes"] == voice(note_to_midi(root), quality)
        assert chord["freqs"] == [midi_to_freq(note) for note in chord["notes"]]


def test_palette_frequencies():
    cm7 = build_palette("autumn-leaves")[0]
    assert cm7["name"] == "Cm7"
    assert cm7["notes"] == [48, 58, 63, 67]
    assert cm7["freqs"] == pytest.approx([130.81, 233.08, 311.13, 392.00], abs=0.01)


def test_build_palette_rejects_an_unknown_song():
    with pytest.raises(ValueError, match="unknown song 'nope'"):
        build_palette("nope")


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "chords.py", *args], cwd=REPO, capture_output=True, text=True, check=False
    )


def test_cli_prints_the_voicings_of_a_song():
    result = run_cli("autumn-leaves")
    assert result.returncode == 0
    lines = result.stdout.splitlines()
    assert lines[0] == "Autumn Leaves  --  ii-V-I in Bb major, then the same turn in G minor"
    assert lines[2] == "1.      Cm7  midi[ 48  58  63  67 ]   130.8  233.1  311.1  392.0 Hz"
    assert len(lines) == 2 + len(SONGS["autumn-leaves"]["chords"])


def test_cli_rejects_an_unknown_song():
    result = run_cli("nope")
    assert result.returncode == 1
    assert result.stderr.startswith("unknown song 'nope'. try: just-the-two-of-us")
