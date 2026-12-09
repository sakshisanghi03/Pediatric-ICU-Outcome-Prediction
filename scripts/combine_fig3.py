"""Combine the two Fig 3 SHAP panels into a PLOS-ready TIFF."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGE_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "image_output"
DPI = 300
WIDTH_IN = 7.5
HEIGHT_IN = 8.75
OUTPUT = IMAGE_DIR / "Fig3.tif"


def main():
    panels = []
    for filename in ("Fig3A.tif", "Fig3B.tif"):
        with Image.open(IMAGE_DIR / filename) as image:
            panels.append(image.convert("RGB"))

    canvas_width = round(WIDTH_IN * DPI)
    canvas_height = round(HEIGHT_IN * DPI)
    panel_height = canvas_height // 2
    margin = 30
    label_height = 110
    panel_width = canvas_width - 2 * margin

    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    try:
        label_font = ImageFont.truetype(font_path, 72)
    except OSError:
        label_font = ImageFont.load_default()

    for index, panel in enumerate(panels):
        available_height = panel_height - label_height
        scale = min(panel_width / panel.width, available_height / panel.height)
        resized = panel.resize(
            (round(panel.width * scale), round(panel.height * scale)),
            Image.Resampling.LANCZOS,
        )
        top = index * panel_height + label_height
        left = (canvas_width - resized.width) // 2
        canvas.paste(resized, (left, top))
        draw.text((margin, index * panel_height + 12),
                  "AB"[index], fill="black", font=label_font)

    canvas.save(OUTPUT, format="TIFF", compression="tiff_lzw",
                dpi=(DPI, DPI))
    if OUTPUT.stat().st_size >= 10_000_000:
        raise ValueError("Combined Fig3 TIFF exceeds 10 MB")


if __name__ == "__main__":
    main()
