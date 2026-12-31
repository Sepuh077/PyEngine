"""Generate simple test .wav files for the audio example.

example_audio.py calls generate() itself and keeps the files in a temporary
folder. Run this script directly to write them to examples/sounds/, or pass
another folder: python examples/generate_test_sounds.py OUTPUT_DIR
"""
import math
import os
import random
import struct
import sys
import wave

SAMPLE_RATE = 44100
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
SOUND_FILES = ("tone_440hz.wav", "tone_660hz.wav", "square_220hz.wav", "noise_burst.wav", "chirp_up.wav")


def _write_wav(path: str, samples: list[float], sample_rate: int = SAMPLE_RATE):
    """Write mono 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = [int(max(-1.0, min(1.0, s)) * 32767) for s in samples]
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


def sine_tone(freq: float, duration: float, volume: float = 0.5) -> list[float]:
    n = int(SAMPLE_RATE * duration)
    return [volume * math.sin(2 * math.pi * freq * i / SAMPLE_RATE) for i in range(n)]


def square_tone(freq: float, duration: float, volume: float = 0.4) -> list[float]:
    n = int(SAMPLE_RATE * duration)
    period = SAMPLE_RATE / freq
    return [volume * (1.0 if (i % period) < period / 2 else -1.0) for i in range(n)]


def noise_burst(duration: float, volume: float = 0.3) -> list[float]:
    rng = random.Random(42)
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        env = 1.0 - i / n  # fade out
        samples.append(volume * env * (rng.random() * 2.0 - 1.0))
    return samples


def chirp(f_start: float, f_end: float, duration: float, volume: float = 0.5) -> list[float]:
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = f_start + (f_end - f_start) * (t / duration)
        samples.append(volume * math.sin(2 * math.pi * freq * t))
    return samples


def generate(output_dir=OUTPUT_DIR, verbose: bool = False) -> list[str]:
    """Write every test sound into output_dir and return the file paths."""
    output_dir = os.fspath(output_dir)
    files = {
        "tone_440hz.wav": sine_tone(440, 1.5),
        "tone_660hz.wav": sine_tone(660, 1.0, 0.4),
        "square_220hz.wav": square_tone(220, 1.0),
        "noise_burst.wav": noise_burst(0.8),
        "chirp_up.wav": chirp(200, 1200, 1.2),
    }
    paths = []
    for name, samples in files.items():
        path = os.path.join(output_dir, name)
        _write_wav(path, samples)
        paths.append(path)
        if verbose:
            print(f"  wrote {path} ({len(samples)} samples, {len(samples)/SAMPLE_RATE:.2f}s)")
    return paths


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else OUTPUT_DIR, verbose=True)
    print("Done - all test sounds generated.")
