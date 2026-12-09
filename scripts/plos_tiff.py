"""Export a live Matplotlib plot at its final print size."""
from io import BytesIO
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.text import Text
from PIL import Image


def save_plos_tiff(fig, output):
    """Format the figure for print, then save a 300 DPI LZW-compressed TIFF."""
    output = Path(output)
    width, height = fig.get_size_inches()
    scale = min(7.5 / width, 8.75 / height, 1)
    fig.set_size_inches(max(2.63, width * scale), height * scale)
    fig.canvas.draw()  # Materialize tick labels before applying the print font.
    font_manager.findfont("Arial", fallback_to_default=False)
    for label in fig.findobj(Text):
        label.set_fontfamily("Arial")
        label.set_fontsize(max(8, min(12, label.get_fontsize() * scale)))

    # Single-axis charts can reclaim space after their labels change size.
    # The flow chart and the SHAP charts use explicitly positioned elements.
    if len(fig.axes) == 1 and fig.axes[0].axison and not fig.legends:
        fig.tight_layout(pad=1)

    buffer = BytesIO()
    with rc_context({"savefig.bbox": None}):
        fig.savefig(buffer, format="tiff", dpi=300, facecolor="white",
                    transparent=False, pil_kwargs={"compression": "tiff_lzw"})
    if buffer.tell() >= 10_000_000:
        raise ValueError(f"{output.name} exceeds the TIFF size limit")
    buffer.seek(0)
    with Image.open(buffer) as image:
        dpi_x, dpi_y = image.info["dpi"]
        if not (dpi_x == dpi_y == 300 and 2.63 <= image.width / dpi_x <= 7.5
                and image.height / dpi_y <= 8.75):
            raise ValueError(f"{output.name} has unexpected print dimensions")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(buffer.getvalue())
