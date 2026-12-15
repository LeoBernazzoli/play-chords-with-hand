"""Additive synthesiser driven from another thread.

Design notes, because the non-obvious parts are what make it sound good:

* sounddevice calls `_callback` on a real-time audio thread, and the callback
  only copies out what `render()` returns. Neither may do slow work (no
  printing, no OpenCV, no allocation storms) or you get dropouts. The video
  loop talks to the synth only through `set_chord()` / `all_off()`.
* Oscillator phase is carried across callbacks. Restarting each buffer at phase
  zero is the classic cause of a click every ~10 ms.
* Amplitude is ramped, never stepped. A hard 0 -> 1 jump is a click.
* Two voice banks. A new chord fades in on the idle bank while the old one
  fades out, so chord changes crossfade instead of cutting.
* Timbre is stored per bank, not globally. Swapping the harmonics of a note
  that is already sounding changes the waveform shape instantly, which is a
  click; routing the new timbre onto the idle bank lets the old one fade out
  still playing its own harmonics.
"""

import threading
from collections.abc import Sequence

import numpy as np

SAMPLE_RATE = 48000
BLOCK_SIZE = 512  # ~10.7 ms per callback
VOICES_PER_BANK = 6  # max notes in one chord
MASTER_GAIN = 0.22

# Each timbre is a list of (frequency ratio, relative amplitude) partials plus
# the envelope that suits it. Ratios need not be integers: the bell owes its
# character to partials that are deliberately not whole multiples, which is
# what stops it sounding like a pitched note with extra harmonics.
TIMBRES = {
    "organ": {
        "harmonics": ((1.0, 1.00), (2.0, 0.28), (3.0, 0.12)),
        "attack": 0.04,
        "release": 0.18,
        "gain": 1.00,
    },
    "rhodes": {
        "harmonics": ((1.0, 1.00), (2.0, 0.12), (3.0, 0.05), (5.0, 0.09)),
        "attack": 0.01,
        "release": 0.40,
        "gain": 1.05,
    },
    "strings": {
        "harmonics": ((1.0, 1.00), (2.0, 0.50), (3.0, 0.33), (4.0, 0.25), (5.0, 0.20), (6.0, 0.16)),
        "attack": 0.35,  # slow swell, so chords arrive rather than switch
        "release": 0.55,
        "gain": 0.90,
    },
    "clarinet": {
        # Odd partials only. A cylindrical pipe closed at one end suppresses the
        # even ones, and that absence is the whole character of the sound.
        "harmonics": ((1.0, 1.00), (3.0, 0.35), (5.0, 0.20), (7.0, 0.10)),
        "attack": 0.05,
        "release": 0.20,
        "gain": 0.95,
    },
    "bell": {
        "harmonics": ((1.0, 1.00), (2.76, 0.40), (5.40, 0.20)),
        "attack": 0.005,
        "release": 0.90,
        "gain": 0.85,
    },
}

DEFAULT_TIMBRE = "organ"
_MAX_PARTIALS = max(len(spec["harmonics"]) for spec in TIMBRES.values())


class Synth:
    def __init__(self, samplerate: int = SAMPLE_RATE, timbre: str = DEFAULT_TIMBRE):
        self.samplerate = samplerate
        self._lock = threading.Lock()

        self._freqs = np.zeros((2, VOICES_PER_BANK), dtype=np.float64)
        self._phase = np.zeros((2, VOICES_PER_BANK, _MAX_PARTIALS), dtype=np.float64)
        self._amp = np.zeros(2, dtype=np.float64)  # current envelope level
        self._target = np.zeros(2, dtype=np.float64)  # where it is heading
        self._active_bank = 0
        self._current = None  # label of sounding chord
        self._current_freqs: list[float] = []
        self._timbre = timbre
        self._bank_timbre = [timbre, timbre]
        self._stream = None  # a sounddevice.OutputStream between start() and stop()

    def start(self) -> None:
        """Open the audio device and start playing whatever `render()` produces."""
        # Imported here, not at the top: importing sounddevice initialises
        # PortAudio, which fails on a Linux machine with no sound server (a CI
        # runner, say), and rendering offline needs none of it.
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=self.samplerate,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "Synth":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def current(self) -> str | None:
        """Label of the chord currently sounding, or None."""
        return self._current

    @property
    def timbre(self) -> str:
        return self._timbre

    def set_chord(self, label: str, freqs: Sequence[float]) -> None:
        """Crossfade to a new chord. Repeat calls with the same label are free."""
        if label == self._current:
            return
        self._start(label, freqs)

    def set_timbre(self, name: str) -> None:
        """Switch instrument, crossfading if something is already sounding."""
        if name == self._timbre:
            return
        self._timbre = name
        if self._current is not None:
            self._start(self._current, self._current_freqs)

    def _start(self, label: str, freqs: Sequence[float]) -> None:
        """Fade the current bank out and the idle one in with the new sound.

        The idle bank's amplitude is left where it is rather than zeroed: on a
        rapid second switch it is still in release, and forcing it to silence
        would be the very discontinuity the crossfade exists to avoid.
        """
        freqs = list(freqs[:VOICES_PER_BANK])
        with self._lock:
            idle = 1 - self._active_bank
            self._freqs[idle] = 0.0
            self._freqs[idle, : len(freqs)] = freqs
            self._target[idle] = 1.0
            self._target[self._active_bank] = 0.0
            self._bank_timbre[idle] = self._timbre
            self._active_bank = idle
            self._current = label
            self._current_freqs = freqs

    def all_off(self) -> None:
        """Release everything. Safe to call every frame."""
        if self._current is None:
            return
        with self._lock:
            self._target[:] = 0.0
            self._current = None

    def _envelope_end(self, current: float, target: float, frames: int, spec: dict) -> float:
        """Where the envelope lands after `frames` samples, rate-limited.

        Attack and release come from the bank's own timbre, which is what makes
        the strings swell in while an organ chord is still fading out.
        """
        if target > current:
            step = frames / (spec["attack"] * self.samplerate)
            return min(target, current + step)
        step = frames / (spec["release"] * self.samplerate)
        return max(target, current - step)

    def render(self, frames: int) -> np.ndarray:
        """The next `frames` samples as float32, advancing envelopes and phases.

        While the stream runs, only the audio thread may call this. With no
        stream started, calling it directly synthesises the same audio offline,
        which is how the tests examine the waveform.
        """
        with self._lock:
            freqs = self._freqs.copy()
            targets = self._target.copy()
            specs = [TIMBRES[name] for name in self._bank_timbre]

        mix = np.zeros(frames, dtype=np.float64)
        ramp = np.arange(frames, dtype=np.float64)

        for bank in range(2):
            spec = specs[bank]
            start_amp = self._amp[bank]
            end_amp = self._envelope_end(start_amp, targets[bank], frames, spec)
            self._amp[bank] = end_amp

            # Fully silent and staying silent: nothing to render.
            if start_amp <= 0.0 and end_amp <= 0.0:
                continue

            envelope = np.linspace(start_amp, end_amp, frames, endpoint=False)
            bank_signal = np.zeros(frames, dtype=np.float64)
            harmonics = spec["harmonics"]
            voice_count = 0

            for voice in range(VOICES_PER_BANK):
                freq = freqs[bank, voice]
                if freq <= 0.0:
                    continue
                voice_count += 1
                for h_index, (ratio, h_amp) in enumerate(harmonics):
                    increment = 2.0 * np.pi * freq * ratio / self.samplerate
                    phase = self._phase[bank, voice, h_index]
                    bank_signal += np.sin(phase + increment * ramp) * h_amp
                    # Keep phase continuous into the next buffer.
                    self._phase[bank, voice, h_index] = (phase + increment * frames) % (2.0 * np.pi)

            if voice_count:
                bank_signal /= voice_count * sum(amp for _, amp in harmonics)
                mix += bank_signal * envelope * spec["gain"]

        # tanh keeps peaks polite if both banks overlap mid-crossfade.
        return np.tanh(mix * MASTER_GAIN * 1.5).astype(np.float32)

    def _callback(self, outdata, frames, _time_info, _status) -> None:
        outdata[:, 0] = self.render(frames)


if __name__ == "__main__":
    # Standalone check: no camera, no hands. Every timbre, one lap each.
    import time

    from chords import build_palette

    palette = build_palette()
    with Synth() as synth:
        for name in TIMBRES:
            print(f"--- {name} ---")
            synth.set_timbre(name)
            for chord in palette:
                print("  ", chord["name"])
                synth.set_chord(chord["name"], chord["freqs"])
                time.sleep(0.9)
        synth.all_off()
        time.sleep(1.0)
