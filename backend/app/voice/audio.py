"""Small, dependency-light audio helpers. Raw audio is processed in memory only: it is never
written to disk or logged."""
import io
import wave

import numpy as np

STT_RATE = 16_000  # Whisper and the emotion model both expect 16 kHz mono


def resample(samples: np.ndarray, from_rate: int, to_rate: int = STT_RATE) -> np.ndarray:
    """Mono float32 resampling. Integer ratios (48k->16k) average blocks, which doubles as a
    simple low-pass filter; other ratios use linear interpolation."""
    if from_rate == to_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    if from_rate % to_rate == 0:
        k = from_rate // to_rate
        usable = (samples.size // k) * k
        return samples[:usable].reshape(-1, k).mean(axis=1).astype(np.float32)
    n_out = int(samples.size * to_rate / from_rate)
    x_new = np.linspace(0, samples.size - 1, n_out)
    out: np.ndarray = np.interp(x_new, np.arange(samples.size), samples).astype(np.float32)
    return out


def int16_to_float(pcm: np.ndarray) -> np.ndarray:
    out: np.ndarray = (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    return out


def float_to_int16(samples: np.ndarray) -> np.ndarray:
    out: np.ndarray = (samples.clip(-1.0, 1.0) * 32767.0).astype(np.int16)
    return out


def to_wav_bytes(samples: np.ndarray, rate: int = STT_RATE) -> bytes:
    """16-bit mono WAV in memory (for the STT upload)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(float_to_int16(samples).tobytes())
    return buf.getvalue()


def rms_db(samples: np.ndarray) -> float:
    """Level in dBFS (0 = full scale). Silence returns a floor value, never -inf."""
    if samples.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return max(-100.0, 20.0 * float(np.log10(max(rms, 1e-10))))
