"""Generate the synthetic demo walkthrough video (65 s) with narration and ground truth.

Frames are drawn programmatically (no real footage); narration is synthesised with Piper.
Because we draw every frame, we know exactly what is visible and when. That ground truth
(demo_r12_ground_truth.json) is used to test frame timestamps independently of any model.

Requires: ffmpeg on PATH, models/piper voice (python scripts/download_models.py).
Run:  python data/synthetic/make_video.py
"""
import json
import math
import shutil
import subprocess
import tempfile
import warnings
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "video"
VOICE = ROOT / "models" / "piper" / "en_US-lessac-medium.onnx"
W, H, FPS, DURATION = 1280, 720, 10, 65

GREEN, AMBER, RED = (0, 200, 80), (255, 160, 0), (220, 40, 40)
BG, METAL, DARK = (38, 42, 50), (90, 96, 108), (20, 22, 26)

SCENES = [  # (start, end, name, description)
    (0, 15, "front", "Front view of the rack: six servers, all status LEDs green."),
    (15, 35, "fan_tray", "Fan tray close-up: four fans; tray LED turns amber at 18 s; "
                         "display shows FAN 3 at 2400 RPM from 18 s."),
    (35, 50, "pdu", "PDU panels: PDU-A green LED, LOAD 38%; PDU-B amber LED, LOAD 62%."),
    (50, 65, "rear", "Rear view: a cable bundle covers part of the exhaust grille."),
]
AMBER_LED_FROM_FAN_TRAY = 18.0
NARRATION = [  # (start seconds, text)
    (0.5, "Starting the inspection of Server Rack R twelve, front view. "
          "All status lights on the servers look green."),
    (16.0, "Now looking at the fan tray at the top of the rack. "
           "I can hear fan three making a grinding noise."),
    (22.0, "The status light on the tray has turned amber, "
           "and the display shows fan three at twenty four hundred RPM."),
    (36.0, "Moving to the power distribution units. "
           "PDU B shows a steady amber light and carries sixty two percent of the load."),
    (51.0, "At the rear, a cable bundle is covering part of the exhaust grille "
           "and may restrict airflow."),
]


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def led(d: ImageDraw.ImageDraw, x: int, y: int, r: int, color: tuple[int, int, int]) -> None:
    d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(230, 230, 230), width=2)


def frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    if t < 15:
        d.text((40, 24), "FRONT VIEW  |  RACK R-12", fill=(220, 220, 220), font=font(34))
        d.rectangle((340, 90, 940, 680), outline=METAL, width=6, fill=DARK)
        for i in range(6):
            y = 110 + i * 92
            d.rectangle((360, y, 920, y + 78), fill=(54, 58, 68), outline=METAL, width=2)
            d.text((380, y + 24), f"SERVER {i + 1}", fill=(200, 200, 200), font=font(24))
            led(d, 880, y + 39, 11, GREEN)
    elif t < 35:
        d.text((40, 24), "FAN TRAY", fill=(220, 220, 220), font=font(34))
        degraded = t >= AMBER_LED_FROM_FAN_TRAY
        led(d, 1150, 70, 26, AMBER if degraded else GREEN)
        d.text((1010, 110), "TRAY STATUS", fill=(200, 200, 200), font=font(22))
        for i in range(4):
            cx, cy = 200 + i * 290, 330
            slow = degraded and i == 2
            d.ellipse((cx - 120, cy - 120, cx + 120, cy + 120), fill=DARK,
                      outline=AMBER if slow else METAL, width=6)
            ang = t * (1.5 if slow else 14.0)
            for b in range(4):
                a = ang + b * math.pi / 2
                d.line((cx, cy, cx + 105 * math.cos(a), cy + 105 * math.sin(a)),
                       fill=(170, 175, 185), width=14)
            d.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill=METAL)
            d.text((cx - 38, cy + 140), f"FAN {i + 1}", fill=(220, 220, 220), font=font(28))
        d.rectangle((420, 560, 860, 650), fill=(10, 30, 15), outline=METAL, width=3)
        rpm = "2400" if degraded else "6150"
        d.text((445, 585), f"FAN 3: {rpm} RPM", fill=AMBER if degraded else GREEN,
               font=font(38))
    elif t < 50:
        d.text((40, 24), "POWER DISTRIBUTION UNITS", fill=(220, 220, 220), font=font(34))
        for name, x, color, load in (("PDU-A", 140, GREEN, 38), ("PDU-B", 720, AMBER, 62)):
            d.rectangle((x, 140, x + 420, 600), fill=DARK, outline=METAL, width=5)
            d.text((x + 150, 160), name, fill=(220, 220, 220), font=font(40))
            led(d, x + 210, 270, 30, color)
            d.rectangle((x + 60, 360, x + 360, 450), fill=(10, 30, 15), outline=METAL, width=3)
            d.text((x + 90, 385), f"LOAD {load}%", fill=(120, 255, 160), font=font(40))
            for k in range(6):
                d.rectangle((x + 40 + k * 60, 510, x + 80 + k * 60, 560), fill=METAL)
    else:
        d.text((40, 24), "REAR VIEW  |  EXHAUST", fill=(220, 220, 220), font=font(34))
        d.rectangle((340, 90, 940, 680), outline=METAL, width=6, fill=DARK)
        for gx in range(360, 920, 30):
            d.line((gx, 110, gx, 660), fill=(70, 74, 84), width=3)
        for k in range(14):  # cable bundle across the grille
            y = 300 + k * 7
            d.line((330, y, 600, y + 40, 950, y + 10), fill=(120 + k * 3, 80, 40), width=9)
    return img


def synthesize_narration(path: Path) -> list[dict[str, object]]:
    from piper import PiperVoice  # noqa: PLC0415

    voice = PiperVoice.load(str(VOICE))
    rate = voice.config.sample_rate
    track = np.zeros(int(DURATION * rate), dtype=np.int16)
    truth: list[dict[str, object]] = []
    prev_end = 0.0
    for start, text in NARRATION:
        pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
        samples = np.frombuffer(pcm, dtype=np.int16)
        end = start + len(samples) / rate
        assert start >= prev_end, f"narration overlaps at {start}"
        assert end <= DURATION, "narration longer than video"
        track[int(start * rate): int(start * rate) + len(samples)] = samples
        truth.append({"start": start, "end": round(end, 2), "text": text})
        prev_end = end
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(track.tobytes())
    return truth


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not VOICE.exists():
        raise SystemExit("Piper voice missing: run python scripts/download_models.py")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i in range(DURATION * FPS):
            frame(i / FPS).save(tmp_dir / f"f{i:05d}.png")
        narration = synthesize_narration(tmp_dir / "narration.wav")
        mp4 = OUT_DIR / "demo_r12.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
             str(tmp_dir / "f%05d.png"), "-i", str(tmp_dir / "narration.wav"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-c:a", "aac",
             "-b:a", "96k", "-shortest", str(mp4)], check=True)
        shutil.copy(tmp_dir / "narration.wav", OUT_DIR / "demo_r12_narration.wav")
    truth = {
        "video": "demo_r12.mp4", "duration_s": DURATION, "fps": FPS, "resolution": [W, H],
        "scenes": [{"start": s, "end": e, "name": n, "description": d} for s, e, n, d in SCENES],
        "amber_led_visible_intervals": [[AMBER_LED_FROM_FAN_TRAY, 35], [35, 50]],
        "amber_rgb": list(AMBER),
        "narration": narration,
        "note": "Synthetic, programmatically drawn frames; narration synthesised with Piper.",
    }
    (OUT_DIR / "demo_r12_ground_truth.json").write_text(json.dumps(truth, indent=2), "utf-8")
    print("wrote", mp4, f"({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
