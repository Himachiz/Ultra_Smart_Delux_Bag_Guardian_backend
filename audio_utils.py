from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from config import TARGET_SAMPLE_RATE


class InvalidAudioError(ValueError):
    """Raised when uploaded audio bytes cannot be decoded as valid audio."""


def load_wav_bytes_to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes into a 1D float32 numpy array at 16 kHz mono in [-1.0, 1.0]."""
    if not raw_bytes or len(raw_bytes) < 44:
        raise InvalidAudioError("Audio payload is empty or shorter than a 44-byte WAV header.")

    try:
        audio, sample_rate = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise InvalidAudioError(f"Failed to decode WAV file: {exc}") from exc

    if audio.size == 0:
        raise InvalidAudioError("Decoded WAV contains zero audio samples.")

    # Convert multi-channel to mono by averaging channels
    mono = audio.mean(axis=1).astype(np.float32)

    # Resample to 16 kHz if needed
    if sample_rate != TARGET_SAMPLE_RATE:
        gcd = math.gcd(int(sample_rate), int(TARGET_SAMPLE_RATE))
        up = TARGET_SAMPLE_RATE // gcd
        down = int(sample_rate) // gcd
        mono = resample_poly(mono, up, down).astype(np.float32)

    # Guard against NaN/Inf and clip safely
    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    max_abs = float(np.max(np.abs(mono)))
    if max_abs > 1.0:
        mono = mono / max_abs

    return mono


def encode_16k_pcm16_wav(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode 1D float32 samples [-1.0, 1.0] into a clean 44-byte header 16-bit mono PCM WAV for ESP32."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def convert_wav_bytes_for_esp32(raw_bytes: bytes, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Normalize any uploaded WAV file into standard 16 kHz, 16-bit, mono PCM WAV for easy ESP32 playback."""
    mono = load_wav_bytes_to_16k_mono(raw_bytes)
    if sample_rate != TARGET_SAMPLE_RATE:
        gcd = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
        mono = resample_poly(mono, sample_rate // gcd, TARGET_SAMPLE_RATE // gcd).astype(np.float32)
    return encode_16k_pcm16_wav(mono, sample_rate=sample_rate)


def generate_default_chime_wav(path: Path) -> None:
    """Create a pleasant two-tone verification success chime (16 kHz, 16-bit mono WAV) if missing."""
    if path.exists():
        return
    sr = TARGET_SAMPLE_RATE
    t1 = np.linspace(0, 0.18, int(sr * 0.18), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False, dtype=np.float32)

    # C5 (523.25 Hz) -> G5 (783.99 Hz) with smooth fade-out envelopes
    tone1 = 0.55 * np.sin(2 * np.pi * 523.25 * t1) * np.exp(-4.0 * t1)
    gap = np.zeros(int(sr * 0.04), dtype=np.float32)
    tone2 = 0.60 * np.sin(2 * np.pi * 783.99 * t2) * np.exp(-3.5 * t2)

    waveform = np.concatenate([tone1, gap, tone2])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_16k_pcm16_wav(waveform, sample_rate=sr))
