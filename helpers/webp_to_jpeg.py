"""Convert a WebP image to JPEG.

Accepts any of:
  - an HTTP(S) URL returning image/webp
  - a base64 data URI string (data:image/webp;base64,...)
  - a text file containing such a data URI
  - a regular .webp file path

Usage:
  python helpers\\webp_to_jpeg.py <url | data-uri | file> [output] [-q QUALITY]

  output may be a .jpg file or a folder. If omitted, the result goes to
  OUTPUT_DIR (default data/outputs) as <source name>.jpg.

Requires: pip install requests pillow python-dotenv
"""
import argparse
import base64
import io
import os
from pathlib import Path
from urllib.parse import urlparse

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


def default_name(source: str) -> str:
    """<stem>.jpg from a file path or URL; 'converted.jpg' for a data URI."""
    source = source.strip()
    if source.startswith("data:"):
        return "converted.jpg"
    is_url = source.startswith(("http://", "https://"))
    path = urlparse(source).path if is_url else source
    stem = Path(path).stem
    return f"{stem or 'converted'}.jpg"


def main():
    from dotenv import load_dotenv
    project = Path(__file__).resolve().parent.parent
    load_dotenv(project / ".env")

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source",
                    help="URL, data URI, data-URI text file, or .webp file")
    ap.add_argument("output", nargs="?",
                    help="output .jpg file or folder (default: OUTPUT_DIR)")
    ap.add_argument("-q", "--quality", type=int, default=90,
                    help="JPEG quality 1-95 (default 90)")
    args = ap.parse_args()

    if args.output is None:
        # relative paths count from the project folder
        out_dir = project / (os.environ.get("OUTPUT_DIR") or "data/outputs")
        dest = out_dir / default_name(args.source)
    else:
        dest = Path(args.output)
        if dest.is_dir() or args.output.endswith(("/", "\\")):
            dest = dest / default_name(args.source)
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        webp_to_jpeg(args.source, str(dest), args.quality)
    except (ValueError, OSError, requests.RequestException) as e:
        raise SystemExit(f"Failed: {e}")
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
