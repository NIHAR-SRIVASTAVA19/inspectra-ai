"""Hard-case PDFs for the document reader (all synthetic):

  R12_Fan_Log_Tables_and_Charts.pdf   digital; a ruled table, a raster chart, a vector bar chart
  R12_Scanned_Service_Record.pdf      image-only (no text layer), slightly rotated and noisy

    python data/synthetic/make_documents_extra.py

`docs_extra/ground_truth.json` lists the facts each file contains, for the tests."""
import io
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

OUT = Path(__file__).parent / "docs_extra"
W, H = 595, 842
MARGIN = 56

TABLE_ROWS = [
    ("Fan", "Position", "Speed (rpm)", "Limit (rpm)", "Status"),
    ("Fan 1", "Front left", "6150", "3000", "OK"),
    ("Fan 2", "Front right", "6090", "3000", "OK"),
    ("Fan 3", "Rear left", "2400", "3000", "BELOW LIMIT"),
    ("Fan 4", "Rear right", "6120", "3000", "OK"),
]
BARS = [("09:00", 31.2), ("09:30", 31.8), ("10:00", 33.0), ("10:30", 38.6), ("11:00", 41.9)]


def _footer(page: pymupdf.Page, text: str) -> None:
    page.insert_text((MARGIN, 30), "Rack R-12 fan log - SYNTHETIC DOCUMENT", fontname="helv",
                     fontsize=8)
    page.insert_text((250, 820), text, fontname="helv", fontsize=8)


def _table(page: pymupdf.Page, top: float) -> float:
    widths = [70, 100, 90, 90, 100]
    row_h = 24
    x0 = MARGIN
    for r, row in enumerate(TABLE_ROWS):
        x = x0
        for w, cell in zip(widths, row, strict=True):
            page.draw_rect(pymupdf.Rect(x, top + r * row_h, x + w, top + (r + 1) * row_h),
                           color=(0, 0, 0), width=0.8)
            page.insert_text((x + 5, top + r * row_h + 16), cell,
                             fontname="hebo" if r == 0 else "helv", fontsize=10)
            x += w
    return top + len(TABLE_ROWS) * row_h


def _raster_chart() -> bytes:
    minutes = np.arange(0, 61, 2)
    speed = np.where(minutes < 22, 6100, 6100 - (minutes - 22) * 95)
    speed = np.clip(speed, 2200, 6100)
    fig, ax = plt.subplots(figsize=(5.4, 2.8), dpi=150)
    ax.plot(minutes, speed, color="tab:blue", linewidth=2, label="Fan 3 speed")
    ax.axhline(3000, color="tab:red", linestyle="--", label="Minimum 3000 rpm")
    ax.set_title("Fan 3 speed, 18 November 2026")
    ax.set_xlabel("Minutes after 10:00 UTC")
    ax.set_ylabel("Speed (rpm)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _vector_bars(page: pymupdf.Page, top: float) -> None:
    """A bar chart made of drawn rectangles and text, no embedded image."""
    base, left, bar_w, scale = top + 150, MARGIN + 30, 40, 3.2
    page.insert_text((left, top - 6), "Exhaust temperature by half hour (degrees C)",
                     fontname="hebo", fontsize=10)
    page.draw_line((left - 5, base), (left + len(BARS) * 60, base), width=1)
    page.draw_line((left - 5, base), (left - 5, top + 5), width=1)
    for i, (label, value) in enumerate(BARS):
        x = left + i * 60
        page.draw_rect(pymupdf.Rect(x, base - value * scale, x + bar_w, base),
                       fill=(0.2, 0.4, 0.8), color=(0, 0, 0))
        page.insert_text((x + 2, base - value * scale - 4), f"{value}", fontname="helv",
                         fontsize=9)
        page.insert_text((x + 2, base + 14), label, fontname="helv", fontsize=9)


def make_digital() -> int:
    doc = pymupdf.open()
    p1 = doc.new_page(width=W, height=H)
    _footer(p1, "Page 1 of 2")
    p1.insert_text((MARGIN, 100), "1 Fan speed readings", fontname="hebo", fontsize=14)
    p1.insert_text((MARGIN, 124), "Table 1 lists the fan speeds recorded on 18 November 2026.",
                   fontname="helv", fontsize=10)
    p1.insert_text((MARGIN, 160), "Table 1. Fan speed readings on 18 November 2026",
                   fontname="helv", fontsize=10)
    end = _table(p1, 172)
    p1.insert_text((MARGIN, end + 30), "Fan 3 is the only fan below its 3000 rpm limit.",
                   fontname="helv", fontsize=10)

    p2 = doc.new_page(width=W, height=H)
    _footer(p2, "Page 2 of 2")
    p2.insert_text((MARGIN, 100), "2 Trends", fontname="hebo", fontsize=14)
    p2.insert_image(pymupdf.Rect(MARGIN, 120, MARGIN + 400, 120 + 207), stream=_raster_chart())
    p2.insert_text((MARGIN, 345), "Figure 1. Fan 3 speed fell below the 3000 rpm limit "
                   "at about 10:22.", fontname="helv", fontsize=10)
    _vector_bars(p2, 400)
    p2.insert_text((MARGIN, 600), "Figure 2. Exhaust temperature rose after the fan slowed.",
                   fontname="helv", fontsize=10)
    doc.save(OUT / "R12_Fan_Log_Tables_and_Charts.pdf")
    return doc.page_count


SERVICE_TEXT = [
    ("h", "Service Record SR-2026-118"),
    ("p", "Date of service: 12 October 2026. Asset: ASSET-012, Server Rack R-12, Data Hall B."),
    ("p", "Work done: the bearing of fan 3 was replaced because of a grinding noise."),
    ("p", "The torque on the fan mounting screws was set to 1.2 Nm."),
    ("p", "After the repair, fan 3 ran at 6100 rpm, above the 3000 rpm minimum."),
    ("p", "Next service is due in April 2027. This is a synthetic document."),
]


def make_scanned() -> int:
    page_doc = pymupdf.open()
    page = page_doc.new_page(width=W, height=H)
    y = 110.0
    for kind, text in SERVICE_TEXT:
        page.insert_text((MARGIN, y), text, fontname="hebo" if kind == "h" else "helv",
                         fontsize=16 if kind == "h" else 11)
        y += 38 if kind == "h" else 30
    pix = page.get_pixmap(dpi=150)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
    rng = np.random.default_rng(3)
    matrix = cv2.getRotationMatrix2D((pix.w / 2, pix.h / 2), 0.6, 1.0)  # slightly crooked scan
    img = cv2.warpAffine(img, matrix, (pix.w, pix.h), borderValue=(255, 255, 255))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    scan = pymupdf.open()
    sp = scan.new_page(width=W, height=H)
    sp.insert_image(sp.rect, stream=jpg.tobytes())  # image only: there is no text layer
    scan.save(OUT / "R12_Scanned_Service_Record.pdf")
    return scan.page_count


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print("digital pages:", make_digital(), "| scanned pages:", make_scanned())
    (OUT / "ground_truth.json").write_text(json.dumps({
        "R12_Fan_Log_Tables_and_Charts.pdf": {
            "table_rows": [list(r) for r in TABLE_ROWS],
            "raster_chart": {"title": "Fan 3 speed, 18 November 2026", "limit_rpm": 3000},
            "vector_chart_values": dict(BARS),
        },
        "R12_Scanned_Service_Record.pdf": {
            "phrases": ["SR-2026-118", "12 October 2026", "bearing of fan 3 was replaced",
                        "1.2 Nm", "6100 rpm", "April 2027"],
            "has_text_layer": False,
        }}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
