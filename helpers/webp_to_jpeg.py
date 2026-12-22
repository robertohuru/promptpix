"""Convert a WebP image to JPEG.

Accepts any of:
  - an HTTP(S) URL returning image/webp
  - a base64 data URI string (data:image/webp;base64,...)
  - a text file containing such a data URI
  - a regular .webp file path

Usage:
  python webp_to_jpeg.py <url | data-uri | file> <output.jpg>

Requires: pip install requests pillow
"""
import base64
import io
import os

import requests
from PIL import Image


def _to_jpeg_bytes(raw: bytes, quality: int = 90) -> bytes:
    img = Image.open(io.BytesIO(raw))

    # JPEG has no alpha channel: flatten transparency onto a white background.
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.getchannel("A"))
        img = background
    else:
        img = img.convert("RGB")

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, optimize=True)
    return out.getvalue()


def decode_data_uri(data_uri: str) -> bytes:
    """Decode 'data:image/webp;base64,....' into raw bytes."""
    header, sep, payload = data_uri.strip().partition(",")
    if not sep or not header.startswith("data:") or ";base64" not in header:
        raise ValueError("Not a base64 data URI")
    payload = "".join(payload.split())  # drop any stray whitespace/newlines
    payload += "=" * (-len(payload) % 4)  # repair missing padding
    return base64.b64decode(payload)


def load_image_bytes(source: str) -> bytes:
    """Return raw image bytes from a URL, data URI, or file path."""
    source = source.strip()

    if source.startswith("data:"):
        return decode_data_uri(source)

    if source.startswith(("http://", "https://")):
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "image/webp" not in content_type:
            raise ValueError(f"Expected image/webp, got {content_type!r}")
        return resp.content

    if os.path.isfile(source):
        with open(source, "rb") as f:
            data = f.read()
        # A text file holding a data URI, versus a real binary image file
        if data.lstrip()[:5] == b"data:":
            return decode_data_uri(data.decode("ascii"))
        return data

    raise ValueError("Source is not a URL, data URI, or existing file")


def webp_to_jpeg(source: str, dest_path: str, quality: int = 90) -> None:
    jpeg = _to_jpeg_bytes(load_image_bytes(source), quality)
    with open(dest_path, "wb") as f:
        f.write(jpeg)


if __name__ == "__main__":
    source = "source.webp"
    dest_path = os.path.join(os.environ.get(
        "OUTPUT_DIR", "data/outputs"), "source.jpg")
    webp_to_jpeg(source, dest_path)
    print(f"Saved {dest_path}")
