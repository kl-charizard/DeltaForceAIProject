"""Crop the status bar (which shows a local config.json path) out of the tab screenshots."""
from pathlib import Path
from PIL import Image

SRC = Path("tools/shots")
DST = Path("docs/screenshots")
CROP_BOTTOM = 34  # status bar height in px

NAMES = {
    "0_run.png": "run.png",
    "1_label.png": "label.png",
    "2_dataset.png": "dataset.png",
    "3_train.png": "train.png",
    "4_export.png": "export.png",
    "5_settings.png": "settings.png",
}

DST.mkdir(parents=True, exist_ok=True)
for src_name, dst_name in NAMES.items():
    src = SRC / src_name
    if not src.exists():
        print(f"missing: {src}")
        continue
    with Image.open(src) as im:
        w, h = im.size
        out = im.crop((0, 0, w, h - CROP_BOTTOM))
        out.save(DST / dst_name, optimize=True)
    print(f"{src_name} {w}x{h} -> {dst_name} {w}x{h - CROP_BOTTOM}")
