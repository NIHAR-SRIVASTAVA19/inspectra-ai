"""Video helpers: ffmpeg audio extraction and timestamp-accurate frame sampling."""
import shutil
import subprocess
from pathlib import Path

import cv2
from pydantic import BaseModel


class VideoProcessingError(RuntimeError):
    pass


class ExtractedFrame(BaseModel):
    timestamp_seconds: float  # frame_index / fps, relative to the start of the source video
    jpeg: bytes


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise VideoProcessingError(f"'{binary}' not found on PATH (install FFmpeg)")
    return path


def has_audio_stream(video: Path) -> bool:
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=False)
    return out.returncode == 0 and out.stdout.strip() != ""


def extract_audio(video: Path, dest: Path) -> Path:
    """Mono 16 kHz MP3 (small enough for the STT upload limit)."""
    proc = subprocess.run(
        [_require("ffmpeg"), "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k", str(dest)],
        capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dest.exists():
        raise VideoProcessingError(f"Audio extraction failed: {proc.stderr[:300]}")
    return dest


def video_duration(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or total <= 0:
            raise VideoProcessingError("Video has no readable frames")
        return float(total / fps)
    finally:
        cap.release()


def extract_frames(video: Path, interval_s: float, max_frames: int) -> list[ExtractedFrame]:
    """Uniform sampling every `interval_s` seconds (interval widens automatically so at most
    `max_frames` are produced). Timestamp is the frame's own index / fps, not a seek estimate.
    No visual de-duplication on purpose: a small change (e.g. one LED turning amber) must not
    be dropped as 'similar'."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise VideoProcessingError("Cannot open video file")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise VideoProcessingError("Video has no readable frames")
        duration = total / fps
        interval = max(interval_s, duration / max_frames)
        wanted = {round(k * interval * fps) for k in range(int(duration / interval) + 1)}
        wanted = {i for i in wanted if i < total}

        frames: list[ExtractedFrame] = []
        for index in range(total):
            if not cap.grab():
                break
            if index not in wanted:
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                frames.append(ExtractedFrame(timestamp_seconds=round(index / fps, 3),
                                             jpeg=bytes(buf)))
        return frames
    finally:
        cap.release()
