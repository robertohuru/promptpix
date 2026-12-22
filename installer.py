"""Download stable-diffusion.cpp (sd-cli) and the FLUX.2 Klein 4B model files.

Used by `sd_edit.py init`. Downloads resume after an interruption (from a
.part file) and are checked against the SHA-256 that GitHub/Hugging Face
publish. Nothing that already exists is downloaded again.
"""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import click
import requests

RELEASES_API = ("https://api.github.com/repos/leejet/stable-diffusion.cpp"
                "/releases/latest")
HEADERS = {"User-Agent": "imagetool-init"}

# file name in SD_MODELS -> (Hugging Face repo, path in the repo)
MODEL_FILES = {
    "flux-2-klein-4b-Q8_0.gguf":
        ("leejet/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf"),
    "Qwen3-4B-Q4_K_M.gguf":
        ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
    "flux2-vae.safetensors":
        ("black-forest-labs/FLUX.2-klein-4B",
         "vae/diffusion_pytorch_model.safetensors"),
}

# sd-cli build -> release asset names (Windows); CUDA also needs the runtime
BUILD_ASSETS = {
    "cpu": ["-bin-win-cpu-x64.zip"],
    "vulkan": ["-bin-win-vulkan-x64.zip"],
    "cuda": ["-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip"],
}


class Item:
    """One thing to download: a model file or a release zip."""

    def __init__(self, label, url, dest: Path, size=0, sha256=None):
        self.label, self.url, self.dest = label, url, dest
        self.size, self.sha256 = size, sha256


def _gb(n) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


def model_items(models_dir: Path) -> list:
    """Model files that are missing in models_dir."""
    items = []
    for name, (repo, path) in MODEL_FILES.items():
        dest = models_dir / name
        if dest.exists():
            continue
        # size and SHA-256 from the model API; the download's etag is a
        # Xet content hash, not the file's SHA-256
        r = requests.get(f"https://huggingface.co/api/models/{repo}",
                         params={"blobs": "true"}, headers=HEADERS,
                         timeout=30)
        r.raise_for_status()
        info = next((f for f in r.json().get("siblings", [])
                     if f.get("rfilename") == path), {})
        lfs = info.get("lfs") or {}
        items.append(Item(name,
                          f"https://huggingface.co/{repo}/resolve/main/{path}",
                          dest, lfs.get("size") or info.get("size") or 0,
                          lfs.get("sha256")))
    return items


def build_items(build: str, tmp_dir: Path) -> list:
    """Release zips for one sd-cli build (cpu, vulkan or cuda)."""
    if sys.platform != "win32":
        raise click.ClickException(
            "init downloads Windows builds only. Get sd-cli for your system "
            "from github.com/leejet/stable-diffusion.cpp/releases and set "
            "SD_CLI.")
    r = requests.get(RELEASES_API, timeout=30,
                     headers={**HEADERS,
                              "Accept": "application/vnd.github+json"})
    r.raise_for_status()
    assets = r.json().get("assets", [])
    items = []
    for suffix in BUILD_ASSETS[build]:
        match = [a for a in assets if a["name"].endswith(suffix)]
        if not match:
            raise click.ClickException(
                f"No release asset ending in {suffix} in the latest "
                "stable-diffusion.cpp release.")
        a = match[0]
        digest = a.get("digest") or ""
        items.append(Item(a["name"], a["browser_download_url"],
                          tmp_dir / a["name"], a.get("size", 0),
                          digest.split(":", 1)[1]
                          if digest.startswith("sha256:") else None))
    return items


def check_space(items, folder: Path):
    """Fail early if the drive of folder cannot hold the downloads."""
    need = sum(i.size for i in items if not i.dest.exists())
    if not need:
        return
    probe = folder
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < need * 1.05:
        raise click.ClickException(
            f"Not enough disk space on {probe.anchor}: {_gb(need)} needed, "
            f"{_gb(free)} free.")


def download(item: Item):
    """Download item.url to item.dest, resuming a .part file if present."""
    if item.dest.exists():
        return
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    part = item.dest.with_name(item.dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if item.size and have > item.size:
        part.unlink()
        have = 0
    if not item.size or have < item.size:
        headers = dict(HEADERS)
        if have:
            headers["Range"] = f"bytes={have}-"
        with requests.get(item.url, headers=headers, stream=True,
                          timeout=60) as r:
            if have and r.status_code != 206:  # server ignored the range
                have = 0
            r.raise_for_status()
            total = have + int(r.headers.get("content-length", 0))
            with open(part, "ab" if have else "wb") as f, \
                    click.progressbar(length=total or 1,
                                      label=f"  {item.label}",
                                      show_pos=False) as bar:
                bar.update(have)
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    if item.sha256:
        click.echo(f"  checking {item.label}...")
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != item.sha256:
            part.unlink()
            raise click.ClickException(
                f"{item.label}: checksum mismatch, deleted the download. "
                "Run init again.")
    part.replace(item.dest)


def unpack(zip_path: Path, target_dir: Path) -> Path:
    """Extract a release zip into target_dir; return the sd-cli.exe in it."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target_dir)
    zip_path.unlink()
    found = sorted(target_dir.rglob("sd-cli.exe"))
    return found[0] if found else None


def install_build(build: str, target_dir: Path) -> Path:
    """Download and unpack one sd-cli build; return its sd-cli.exe."""
    tmp = target_dir.parent / ".downloads"
    items = build_items(build, tmp)
    check_space(items, target_dir)
    for item in items:
        download(item)
    exe = None
    for item in items:
        exe = unpack(item.dest, target_dir) or exe
    shutil.rmtree(tmp, ignore_errors=True)
    if not exe:
        raise click.ClickException(f"No sd-cli.exe found in {target_dir}")
    return exe


def install_models(models_dir: Path):
    """Download the model files that are missing in models_dir."""
    items = model_items(models_dir)
    check_space(items, models_dir)
    for item in items:
        download(item)
