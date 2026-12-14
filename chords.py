"""Music theory: note names, chord qualities, voicing, and song presets.

No audio and no vision here on purpose -- this module is pure data and math,
so you can poke at it from a REPL without opening a camera or a speaker.

    python chords.py                       # default song
    python chords.py just-the-two-of-us    # any song by name
"""

SEMITONES = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

# Semitone offsets from the root. Extensions past 12 are deliberate: the
# voicing step folds them back into a fixed register.
QUALITIES = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "dom7": [0, 4, 7, 10],
    "maj9": [0, 4, 11, 14],  # 5th dropped, it adds nothing here
    "min9": [0, 3, 10, 14],
    "dom9": [0, 4, 10, 14],
    "dom7b9": [0, 4, 10, 13],  # altered dominant, wants to resolve
    "dom13": [0, 4, 10, 21],
    "min11": [0, 3, 10, 17],
    "min7b5": [0, 3, 6, 10],  # half-diminished, the ii of a minor key
}

# Every chord's upper notes get folded into this band. Because they all share
# one narrow register, consecutive chords move by a semitone or two instead of
# leaping in parallel -- voice leading for free, and the reason this sounds
# like a keyboard player rather than a chord chart.
UPPER_LOW, UPPER_HIGH = 58, 74


def note_to_midi(name: str) -> int:
    """'Db3' -> MIDI note number. Middle C is C4 = 60."""
    octave = int(name[-1])
    pitch = name[:-1]
    if pitch not in SEMITONES:
        raise ValueError(f"unknown note name: {name}")
    return (octave + 1) * 12 + SEMITONES[pitch]


def midi_to_freq(note: int) -> float:
    """MIDI note number -> frequency in Hz. 69 (A4) is the 440 Hz anchor."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def voice(root: int, quality: str) -> list[int]:
    """Root in the bass, everything else folded into the upper register."""
    upper = []
    for interval in QUALITIES[quality][1:]:
        note = root + interval
        while note < UPPER_LOW:
            note += 12
        while note > UPPER_HIGH:
            note -= 12
        upper.append(note)
    return [root] + sorted(set(upper))


# (label, root note, quality). Wheel order is progression order, clockwise
# from the top, so playing the song is a sweep around the ring.
SONGS = {
    "just-the-two-of-us": {
        "title": "Just the Two of Us",
        "note": "4-bar loop: | Dbmaj9 | C7b9 | Fm9 | Ebm9  Ab13 |",
        "chords": [
            ("Dbmaj9", "Db3", "maj9"),
            ("C7b9", "C3", "dom7b9"),
            ("Fm9", "F3", "min9"),
            ("Ebm9", "Eb3", "min9"),
            ("Ab13", "Ab2", "dom13"),
        ],
    },
    "fly-me-to-the-moon": {
        "title": "Fly Me to the Moon",
        "note": "the A section: a full lap of the circle of fifths",
        "chords": [
            ("Am7", "A2", "min7"),
            ("Dm7", "D3", "min7"),
            ("G7", "G3", "dom7"),
            ("Cmaj7", "C3", "maj7"),
            ("Fmaj7", "F3", "maj7"),
            ("Bm7b5", "B2", "min7b5"),
            ("E7", "E3", "dom7"),
        ],
    },
    "autumn-leaves": {
        "title": "Autumn Leaves",
        "note": "ii-V-I in Bb major, then the same turn in G minor",
        "chords": [
            ("Cm7", "C3", "min7"),
            ("F7", "F3", "dom7"),
            ("Bbmaj7", "Bb2", "maj7"),
            ("Ebmaj7", "Eb3", "maj7"),
            ("Am7b5", "A2", "min7b5"),
            ("D7b9", "D3", "dom7b9"),
            ("Gm9", "G3", "min9"),
        ],
    },
    "pop-axis": {
        "title": "Pop axis",
        "note": "I-V-vi-IV in C: plain triads, the four chords behind everything",
        "chords": [
            ("C", "C3", "maj"),
            ("G", "G3", "maj"),
            ("Am", "A2", "min"),
            ("F", "F3", "maj"),
        ],
    },
    "blues-in-c": {
        "title": "Blues in C",
        "note": "three dominant sevenths, big targets, no wrong order",
        "chords": [
            ("C7", "C3", "dom7"),
            ("F7", "F3", "dom7"),
            ("G7", "G3", "dom7"),
        ],
    },
    "c-major": {
        "title": "C major jam",
        "note": "every diatonic seventh in C, so any order works",
        "chords": [
            ("Cmaj7", "C3", "maj7"),
            ("Dm7", "D3", "min7"),
            ("Em7", "E3", "min7"),
            ("Fmaj7", "F3", "maj7"),
            ("G7", "G3", "dom7"),
            ("Am7", "A3", "min7"),
        ],
    },
}

DEFAULT_SONG = "just-the-two-of-us"


def build_palette(song: str = DEFAULT_SONG) -> list[dict]:
    """Precompute frequencies once at startup so the video loop stays cheap."""
    if song not in SONGS:
        raise ValueError(f"unknown song '{song}'. try: {', '.join(SONGS)}")
    palette = []
    for step, (label, root_name, quality) in enumerate(SONGS[song]["chords"], start=1):
        notes = voice(note_to_midi(root_name), quality)
        palette.append(
            {
                "name": label,
                "step": step,
                "notes": notes,
                "freqs": [midi_to_freq(n) for n in notes],
            }
        )
    return palette


if __name__ == "__main__":
    import sys

    key = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SONG
    try:
        palette = build_palette(key)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    song = SONGS[key]
    print(f"{song['title']}  --  {song['note']}\n")
    for chord in palette:
        notes = " ".join(f"{n:3d}" for n in chord["notes"])
        freqs = " ".join(f"{f:6.1f}" for f in chord["freqs"])
        print(f"{chord['step']}. {chord['name']:>8}  midi[{notes} ]  {freqs} Hz")
