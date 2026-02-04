import hashlib
import io
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from PIL import Image

# --- constants ---
TILE = 640
PAD_RGB = (0, 0, 0)


@dataclass(frozen=True)
class UploadFile:
    name: str
    contents: bytes


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    stem = re.sub(r"[^0-9A-Za-z_\-]+", "_", stem)
    return stem or "image"


def is_image(name: str) -> bool:
    return name.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    )


def load_mixed_files(uploaded_files) -> list[UploadFile]:
    if not uploaded_files:
        return []
    expanded: list[UploadFile] = []
    for f in uploaded_files:
        contents = f.getvalue()
        if f.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(contents), "r") as z:
                for info in z.infolist():
                    if not info.is_dir():
                        expanded.append(
                            UploadFile(Path(info.filename).name, z.read(info))
                        )
        else:
            expanded.append(UploadFile(f.name, contents))
    return expanded


def build_tiles_zip(uploaded_images):
    """Crops images into 640x640 tiles with progress reporting."""
    out = io.BytesIO()

    progress = st.progress(0, text="Slicing in progress")
    status = st.empty()
    total = len(uploaded_images)

    # OPTIMIZATION: Use ZIP_STORED. It's much faster for image data.
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for idx, (name, b) in enumerate(uploaded_images, start=1):
            status.text(f"Slicing {name}...")

            stem = sanitize_stem(name)
            img = Image.open(io.BytesIO(b)).convert("RGB")
            w, h = img.size
            nx, ny = math.ceil(w / TILE), math.ceil(h / TILE)

            for r in range(ny):
                for c in range(nx):
                    tile = Image.new("RGB", (TILE, TILE), PAD_RGB)
                    tile.paste(
                        img.crop(
                            (
                                c * TILE,
                                r * TILE,
                                (c + 1) * TILE,
                                (r + 1) * TILE,
                            )
                        ),
                        (0, 0),
                    )

                    t_name = f"{stem}_row{r}_col{c}.png"
                    buf = io.BytesIO()
                    tile.save(buf, format="PNG")

                    z.writestr(f"tiles/{t_name}", buf.getvalue())

            progress.progress(idx / total, text=f"Slicing progress {idx}/{total}")

    status.text("Done.")
    return out.getvalue()


def images_fingerprint(uploaded_images: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for name, b in uploaded_images:
        h.update(name.encode("utf-8"))
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


st.markdown(
    """
# Online slicer
This app takes uploaded images and slices them into smaller 640x640 images, which are then annotated (e.g., for detecting yeast, contaminants, etc.)
"""
)

tiling_upload = st.file_uploader(
    "Upload images of any size (the resulting images come as a .zip)",
    type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff", "zip"],
    accept_multiple_files=True,
)

files = load_mixed_files(tiling_upload)
imgs = [(f.name, f.contents) for f in files if is_image(f.name)]

if not imgs:
    st.info("_No images were uploaded._")
else:
    current_key = images_fingerprint(imgs)
    if st.session_state.get("last_key") != current_key:
        st.session_state.pop("zip_data", None)
        st.session_state.pop("last_count", None)
        st.session_state["last_key"] = current_key

    if st.button("Start slicing"):
        st.session_state["zip_data"] = build_tiles_zip(imgs)
        st.session_state["last_count"] = len(imgs)

    if "zip_data" in st.session_state:
        st.success(f"OK: **{st.session_state['last_count']} images** were sliced.")
        st.download_button(
            "Download sliced images (ZIP)",
            data=st.session_state["zip_data"],
            file_name="sliced_dataset.zip",
        )
    else:
        st.info("Click 'Start slicing' to process the images.")
