"""Edit one image, or a whole folder of images, with FLUX.2 Klein 4B on CPU
using stable-diffusion.cpp (sd-cli).

Usage (Windows):
  # one image
  python sd_edit.py "make the sweater red" -i photo.jpg -o edited.png
  python sd_edit.py "remove watermarks" -i photo.jpg -o edited.png

  # every image in a folder, same edit applied to each -> results in OUTPUT_DIR
  # (default data\\outputs); single / --combine without -o also write there
  python sd_edit.py "make the sweater red" -i C:\\photos
  python sd_edit.py "make the sweater red" -i C:\\photos -o C:\\photos_out

  # all images in the folder used TOGETHER as references for ONE result
  python sd_edit.py "put the person from image 1 in the scene from image 2" -i C:\\photos --combine -o result.png

Folder mode skips images that already have an output, so you can stop (Ctrl+C)
and re-run later to resume. Use --overwrite to redo them.

SETUP
  1. Download the Windows CPU build of stable-diffusion.cpp
     (sd-master-...-bin-win-cpu-x64.zip) from
     https://github.com/leejet/stable-diffusion.cpp/releases and unzip it fully.
  2. Put these three files in one models folder:
       flux-2-klein-4b-Q8_0.gguf   huggingface.co/leejet/FLUX.2-klein-4B-GGUF
       Qwen3-4B-Q4_K_M.gguf        huggingface.co/unsloth/Qwen3-4B-GGUF
       flux2-vae.safetensors       huggingface.co/black-forest-labs/FLUX.2-klein-4B
                                   (vae/diffusion_pytorch_model.safetensors, renamed)
  3. Set SD_CLI / SD_MODELS in .env (or edit CONFIG below).

Settings are read from .env next to this script (shell variables win).

Requires: pip install pillow python-dotenv
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

# .env next to this script; variables already set in the shell take precedence
load_dotenv(Path(__file__).resolve().parent / ".env")

# ----------------------------- CONFIG ---------------------------------------
SD_CLI = os.environ.get(
    "SD_CLI", r"B:\AI\tools\stable-diffusion.cpp\sd-cli.exe")
MODELS = Path(os.environ.get(
    "SD_MODELS", r"B:\AI\models\flux2-klein"))

DIFFUSION = MODELS / "flux-2-klein-4b-Q8_0.gguf"
LLM = MODELS / "Qwen3-4B-Q4_K_M.gguf"
VAE = MODELS / "flux2-vae.safetensors"
THREADS = os.cpu_count() or 4  # lower this if the PC becomes unresponsive
# -----------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def output_file(arg, default_dir: Path, default_name: str) -> Path:
    """Output path for single/--combine mode: no -o -> default_dir/default_name;
    -o pointing at a folder (existing, or ending in a slash) -> folder/default_name."""
    if arg is None:
        out = default_dir / default_name
    else:
        out = Path(arg)
        if out.is_dir() or arg.endswith(("/", "\\")):
            out = out / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def prepare_input(src: Path, max_side: int, tmpdir: str, name: str):
    """Downscale (CPU time grows fast with size) and snap to multiples of 16."""
    img = Image.open(src).convert("RGB")
    orig = img.size
    scale = 1.0 if max_side <= 0 else min(1.0, max_side / max(img.size))
    w = max(16, int(img.width * scale) // 16 * 16)
    h = max(16, int(img.height * scale) // 16 * 16)
    img = img.resize((w, h), Image.LANCZOS)
    tmp = os.path.join(tmpdir, name)
    img.save(tmp)
    return tmp, w, h, orig


def run_sd(refs, size, prompt, out_path, steps, seed, restore_to=None):
    """Run sd-cli; if restore_to=(w, h) is given, resize the result to that size."""
    w, h = size
    cmd = [
        SD_CLI,
        "--diffusion-model", str(DIFFUSION),
        "--vae", str(VAE),
        "--llm", str(LLM),
        "-p", prompt,
        "--steps", str(steps),
        "--cfg-scale", "1.0",
        "-W", str(w), "-H", str(h),
        "-s", str(seed),
        "-t", str(THREADS),
        "--diffusion-fa", "--vae-tiling",
        "-o", str(out_path),
    ]
    for r in refs:
        cmd += ["-r", r]
    subprocess.run(cmd, check=True)
    if restore_to and tuple(restore_to) != (w, h):
        res = Image.open(out_path)
        res.load()
        res.resize(tuple(restore_to), Image.LANCZOS).save(out_path)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "prompt", help="what to change, e.g. 'remove the watermark'")
    ap.add_argument("-i", "--input", help="an image file, or a folder of images",
                    default=os.environ.get("INPUT_DIR", "data/inputs"))
    ap.add_argument(
        "-o", "--output",
        help="output file (single image / --combine) or folder (batch). "
             "Default: OUTPUT_DIR (data/outputs), as <name>_edited.png / combined.png "
             "for single / --combine")
    ap.add_argument("--combine", action="store_true",
                    help="use all images in the folder together as references for ONE output")
    ap.add_argument("--max-side", type=int, default=768,
                    help="longest side in px the model works at (smaller = faster). "
                         "0 = no downscaling (slow, needs lots of RAM on big photos)")
    ap.add_argument("--working-size", action="store_true",
                    help="keep the smaller working size instead of resizing results back to the original size")
    ap.add_argument("--steps", type=int, default=4,
                    help="Klein 4B is distilled for 4 steps")
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--overwrite", action="store_true",
                    help="redo images that already have an output")
    args = ap.parse_args()

    for p in (Path(SD_CLI), DIFFUSION, LLM, VAE):
        if not p.exists():
            sys.exit(
                f"Missing file: {p}\nEdit CONFIG at the top of this script (see SETUP).")

    default_dir = Path(os.environ.get("OUTPUT_DIR", "data/outputs"))
    src = Path(args.input)
    if not src.exists():
        sys.exit(f"Input not found: {src}")

    with tempfile.TemporaryDirectory() as tmp:
        # ---- single image -------------------------------------------------
        if src.is_file():
            out = output_file(args.output, default_dir,
                              f"{src.stem}_edited.png")
            ref, w, h, orig = prepare_input(src, args.max_side, tmp, "in0.png")
            print(
                f"Editing {src.name} at {w}x{h} on {THREADS} threads (several minutes)...")
            run_sd([ref], (w, h), args.prompt, out, args.steps, args.seed,
                   None if args.working_size else orig)
            print(f"Saved {out}")
            return

        images = list_images(src)
        if not images:
            sys.exit(
                f"No images ({', '.join(sorted(IMAGE_EXTS))}) found in {src}")

        # ---- several images -> one result ---------------------------------
        if args.combine:
            out = output_file(args.output, default_dir, "combined.png")
            prepared = [prepare_input(
                p, args.max_side, tmp, f"in{i}.png") for i, p in enumerate(images)]
            w, h, orig = prepared[0][1:]  # output size follows the first image
            print(f"Combining {len(images)} images as references (output {w}x{h}): "
                  + ", ".join(p.name for p in images))
            run_sd([p[0] for p in prepared], (w, h), args.prompt, out, args.steps, args.seed,
                   None if args.working_size else orig)
            print(f"Saved {out}")
            return

        # ---- batch: same edit on every image ------------------------------
        out_dir = Path(args.output) if args.output else default_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        done, skipped, failed = 0, 0, []
        t_all = time.time()
        for i, img_path in enumerate(images, 1):
            out = out_dir / f"{img_path.stem}_edited.png"
            tag = f"[{i}/{len(images)}] {img_path.name}"
            if out.exists() and not args.overwrite:
                print(f"{tag}: already done, skipping")
                skipped += 1
                continue
            try:
                ref, w, h, orig = prepare_input(
                    img_path, args.max_side, tmp, "in.png")
                print(f"{tag}: editing at {w}x{h}...")
                t0 = time.time()
                run_sd([ref], (w, h), args.prompt, out, args.steps, args.seed,
                       None if args.working_size else orig)
                print(f"{tag}: saved {out} ({time.time() - t0:.0f}s)")
                done += 1
            except KeyboardInterrupt:
                print("\nStopped. Re-run the same command to resume.")
                break
            except Exception as e:  # keep going; one bad file shouldn't stop the batch
                print(f"{tag}: FAILED ({e})")
                failed.append(img_path.name)
        print(f"\nDone: {done} edited, {skipped} skipped, {len(failed)} failed "
              f"in {(time.time() - t_all) / 60:.1f} min. Output folder: {out_dir}")
        if failed:
            print("Failed:", ", ".join(failed))
            sys.exit(1)


if __name__ == "__main__":
    main()
