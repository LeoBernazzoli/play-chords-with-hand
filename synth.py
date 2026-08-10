"""Additive synthesiser driven from another thread.

Design notes, because the non-obvious parts are what make it sound good:

* sounddevice calls `_callback` on a real-time audio thread. It must never do
  slow work (no printing, no OpenCV, no allocation storms) or you get dropouts.
  The video loop talks to it only through `set_chord()` / `all_off()`.
* Oscillator phase is carried across callbacks. Restarting each buffer at phase
  zero is the classic cause of a click every ~10 ms.
* Amplitude is ramped, never stepped. A hard 0 -> 1 jump is a click.
* Two voice banks. A new chord fades in on the idle bank while the old one
  fades out, so chord changes crossfade instead of cutting.
"""

import threading
from collections.abc import Sequence

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 48000
BLOCK_SIZE = 512  # ~10.7 ms per callback
VOICES_PER_BANK = 6  # max notes in one chord
ATTACK_SECONDS = 0.04
RELEASE_SECONDS = 0.18
MASTER_GAIN = 0.22

# (frequency ratio, relative amplitude) -- a few harmonics make it read as an
# organ rather than a test tone.
HARMONICS = ((1.0, 1.00), (2.0, 0.28), (3.0, 0.12))
_HARMONIC_SUM = sum(amp for _, amp in HARMONICS)


class Synth:
    def __init__(self, samplerate: int = SAMPLE_RATE):
        self.samplerate = samplerate
        self._lock = threading.Lock()

        self._freqs = np.zeros((2, VOICES_PER_BANK), dtype=np.float64)
        self._phase = np.zeros((2, VOICES_PER_BANK, len(HARMONICS)), dtype=np.float64)
        self._amp = np.zeros(2, dtype=np.float64)  # current envelope level
        self._target = np.zeros(2, dtype=np.float64)  # where it is heading
        self._active_bank = 0
        self._current = None  # label of sounding chord

        self._stream = sd.OutputStream(
            samplerate=samplerate,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=self._callback,
        )

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()

    def __enter__(self) -> "Synth":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def current(self) -> str | None:
        """Label of the chord currently sounding, or None."""
        return self._current

    def set_chord(self, label: str, freqs: Sequence[float]) -> None:
        """Crossfade to a new chord. Repeat calls with the same label are free."""
        if label == self._current:
            return
        if len(freqs) > VOICES_PER_BANK:
            freqs = freqs[:VOICES_PER_BANK]

        with self._lock:
            idle = 1 - self._active_bank
            self._freqs[idle] = 0.0
            self._freqs[idle, : len(freqs)] = freqs
            self._target[idle] = 1.0
            self._target[self._active_bank] = 0.0
            self._active_bank = idle
            self._current = label

    def all_off(self) -> None:
        """Release everything. Safe to call every frame."""
        if self._current is None:
            return
        with self._lock:
            self._target[:] = 0.0
            self._current = None

    def _envelope_end(self, current: float, target: float, frames: int) -> float:
        """Where the envelope lands after `frames` samples, rate-limited."""
        if target > current:
            step = frames / (ATTACK_SECONDS * self.samplerate)
            return min(target, current + step)
        step = frames / (RELEASE_SECONDS * self.samplerate)
        return max(target, current - step)

    def _callback(self, outdata, frames, _time_info, _status) -> None:
        with self._lock:
            freqs = self._freqs.copy()
            targets = self._target.copy()

        mix = np.zeros(frames, dtype=np.float64)
        ramp = np.arange(frames, dtype=np.float64)

        for bank in range(2):
            start_amp = self._amp[bank]
            end_amp = self._envelope_end(start_amp, targets[bank], frames)
            self._amp[bank] = end_amp

            # Fully silent and staying silent: nothing to render.
            if start_amp <= 0.0 and end_amp <= 0.0:
                continue

            envelope = np.linspace(start_amp, end_amp, frames, endpoint=False)
            bank_signal = np.zeros(frames, dtype=np.float64)
            voice_count = 0

            for voice in range(VOICES_PER_BANK):
                freq = freqs[bank, voice]
                if freq <= 0.0:
                    continue
                voice_count += 1
                for h_index, (ratio, h_amp) in enumerate(HARMONICS):
                    increment = 2.0 * np.pi * freq * ratio / self.samplerate
                    phase = self._phase[bank, voice, h_index]
                    bank_signal += np.sin(phase + increment * ramp) * h_amp
                    # Keep phase continuous into the next buffer.
                    self._phase[bank, voice, h_index] = (phase + increment * frames) % (2.0 * np.pi)

            if voice_count:
                bank_signal /= voice_count * _HARMONIC_SUM
                mix += bank_signal * envelope

        # tanh keeps peaks polite if both banks overlap mid-crossfade.
        outdata[:] = np.tanh(mix * MASTER_GAIN * 1.5).reshape(-1, 1).astype(np.float32)


if __name__ == "__main__":
    # Standalone check: no camera, no hands. Should be four clean chords.
    import time

    from chords import build_palette

    palette = build_palette()
    with Synth() as synth:
        for _ in range(2):
            for chord in palette:
                print("playing", chord["name"])
                synth.set_chord(chord["name"], chord["freqs"])
                time.sleep(1.0)
        synth.all_off()
        time.sleep(0.5)
