import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

DEFAULT_CLASSES_TEXT = "alive\ndead"


@dataclass(frozen=True)
class UploadFile:
    name: str
    contents: bytes


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    stem = re.sub(r"[^0-9A-Za-z_\-]+", "_", stem)
    return stem or "file"


def is_zip(name: str) -> bool:
    return name.lower().endswith(".zip")


def is_image(name: str) -> bool:
    return name.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    )


def is_txt(name: str) -> bool:
    return name.lower().endswith(".txt")


def load_mixed_files(uploaded_files) -> list[UploadFile]:
    """Accepts image/.txt and/or zip(s) containing them."""
    if not uploaded_files:
        return []
    expanded: list[UploadFile] = []
    for f in uploaded_files:
        contents = f.getvalue()
        if is_zip(f.name):
            with zipfile.ZipFile(io.BytesIO(contents), "r") as z:
                for info in z.infolist():
                    if not info.is_dir():
                        expanded.append(
                            UploadFile(Path(info.filename).name, z.read(info))
                        )
        else:
            expanded.append(UploadFile(f.name, contents))
    dedup = {f.name: f for f in expanded}  # last wins
    return list(dedup.values())


def parse_class_names(text: str) -> dict[int, str]:
    return {
        i: ln.strip()
        for i, ln in enumerate((text or "").splitlines())
        if ln.strip()
    }


def parse_yolo_txt(b: bytes):
    """
    Returns list of boxes: (cls, xc, yc, w, h)
    YOLO format: class x_center y_center width height (normalized)
    """
    boxes = []
    for line in b.decode("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
        except Exception:
            continue
        boxes.append((cls, xc, yc, w, h))
    return boxes


def overlay_boxes(
    img_bytes: bytes,
    boxes,
    names: dict[int, str],
    show_ids: set[int] | None,
):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    colors = ["lime", "red", "cyan", "yellow", "magenta", "orange", "blue", "white"]
    W, H = img.size

    for cls, xc, yc, w, h in boxes:
        if show_ids is not None and cls not in show_ids:
            continue

        x0, y0 = (xc - w / 2) * W, (yc - h / 2) * H
        x1, y1 = (xc + w / 2) * W, (yc + h / 2) * H

        # clip for display
        x0 = max(0, min(W - 1, x0))
        y0 = max(0, min(H - 1, y0))
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))

        color = colors[cls % len(colors)]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = names.get(cls, f"ID {cls}")
        draw.text((x0 + 2, y0 + 2), label, fill=color)

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


st.markdown(
    """
# Checker + counter online

Want to know how many objects and images you have annotated and verify the annotations? Upload images (`.png/.jpg`) together with their annotation files (`.txt`) here.
"""
)

counting_upload = st.file_uploader(
    "Upload images (`.png/.jpg`) and annotations (`.txt`).",
    type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff", "txt", "zip"],
    accept_multiple_files=True,
)

class_names_input = st.text_area(
    "Object names (e.g., for yeast: first line `alive`, second line `dead`. For contaminants: `lacto` and `pedio`).",
    value=DEFAULT_CLASSES_TEXT,
    height=120,
)

files = load_mixed_files(counting_upload)

imgs_dict = {sanitize_stem(f.name): f.contents for f in files if is_image(f.name)}
lbls_dict = {sanitize_stem(f.name): f.contents for f in files if is_txt(f.name)}

class_names = parse_class_names(class_names_input)

img_keys = set(imgs_dict.keys())
lbl_keys = set(lbls_dict.keys())
paired_keys = sorted(img_keys & lbl_keys)

missing_lbls = sorted(img_keys - lbl_keys)
missing_imgs = sorted(lbl_keys - img_keys)

all_boxes = []
per_image_counts = {}

for _stem in lbls_dict:
    _boxes = parse_yolo_txt(lbls_dict[_stem])
    all_boxes.extend(_boxes)
    per_image_counts[_stem] = len(_boxes)

global_counts = Counter(b[0] for b in all_boxes)
total_objects = sum(global_counts.values())

n_images = len(img_keys)
n_labels = len(lbl_keys)
n_pairs = len(paired_keys)

mean_per_labeled = (
    (sum(per_image_counts.values()) / len(per_image_counts)) if per_image_counts else 0.0
)
n_with_objects = sum(1 for v in per_image_counts.values() if v > 0)

summary_md = f"""
### Counter
- **Number of images:** {n_images}
- **Number of annotation files:** {n_labels}
- **Number of pairs (image + annotation):** {n_pairs}
- **Total labeled objects:** {total_objects}
- **Files with >=1 object:** {n_with_objects}
- **Objects per image (average):** {mean_per_labeled:.3f}
"""

if global_counts:
    summary_md += "\n**By object class:**\n"
    for cls_id, count in sorted(global_counts.items()):
        name = class_names.get(cls_id, f"Class {cls_id}")
        pct = (100.0 * count / total_objects) if total_objects else 0.0
        summary_md += f"- **{name}:** {count} ({pct:.1f}%)\n"

if not imgs_dict and not lbls_dict:
    st.info("_Upload images (`.png/.jpg`) and annotations (`.txt`)._")
else:
    st.markdown(summary_md)

    if missing_lbls:
        st.warning(f"Warning: {len(missing_lbls)} images are missing matching .txt files.")
    if missing_imgs:
        st.warning(f"Warning: {len(missing_imgs)} label files are missing matching images.")

    st.markdown("### Visual check")

    selector = st.selectbox(
        "Select image to review:",
        options=paired_keys,
        index=0 if paired_keys else None,
    )

    cls_filter = None
    if global_counts:
        cls_options = [
            f"{class_names.get(k, k)} ({k})" for k in sorted(global_counts.keys())
        ]
        cls_map = {
            f"{class_names.get(k, k)} ({k})": k for k in sorted(global_counts.keys())
        }
        selected = st.multiselect(
            "Filter by class:",
            options=cls_options,
            default=cls_options,
        )
        cls_filter = {cls_map[s] for s in selected}

    if selector:
        stem = selector
        boxes = parse_yolo_txt(lbls_dict[stem])
        show_ids = cls_filter if cls_filter is not None else None
        img_out = overlay_boxes(imgs_dict[stem], boxes, class_names, show_ids)

        st.image(img_out, caption=f"Current image: {stem}")
        st.markdown(
            f"**Labeled objects on this image:** {len(boxes)}"
        )
    else:
        st.info("_No paired image+label tiles to display._")
