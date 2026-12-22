"""Edit photos with a text prompt using FLUX.2 Klein 4B through
stable-diffusion.cpp (sd-cli). Runs on a capable GPU when one is available,
otherwise on the CPU. Setup (sd-cli builds, model files, .env): README.md.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import click
from dotenv import load_dotenv
from PIL import Image

# .env next to this script; variables already set in the shell take precedence
load_dotenv(Path(__file__).resolve().parent / ".env")

import devices  # noqa: E402  (reads SD_MIN_VRAM_GB, so after load_dotenv)

# ----------------------------- CONFIG ---------------------------------------
SD_CLI = os.environ.get(
    "SD_CLI", r"B:\AI\tools\stable-diffusion.cpp\sd-cli.exe")
# optional second build with GPU support (CUDA for NVIDIA, Vulkan for any GPU)
SD_CLI_GPU = os.environ.get("SD_CLI_GPU", "")
MODELS = Path(os.environ.get(
    "SD_MODELS", r"B:\AI\models\flux2-klein"))

DIFFUSION = MODELS / "flux-2-klein-4b-Q8_0.gguf"
LLM = MODELS / "Qwen3-4B-Q4_K_M.gguf"
VAE = MODELS / "flux2-vae.safetensors"
THREADS = os.cpu_count() or 4  # lower this if the PC becomes unresponsive
# -----------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

NO_GPU_HELP = (
    "No GPU is available to sd-cli: the configured build only supports the "
    "CPU.\nInstall a GPU build of stable-diffusion.cpp (cuda12 for NVIDIA, "
    "vulkan for AMD/Intel/NVIDIA)\nand set SD_CLI_GPU in .env to its "
    "sd-cli.exe. Check the result with --list-devices.")


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def output_file(arg, default_dir: Path, default_name: str) -> Path:
    """Output path for single/--combine mode.

    No -o -> default_dir/default_name; -o pointing at a folder (existing, or
    ending in a slash) -> folder/default_name.
    """
    if arg is None:
        out = default_dir / default_name
    else:
        out = Path(arg)
        if out.is_dir() or arg.endswith(("/", "\\")):
            out = out / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def prepare_input(src: Path, max_side: int, tmpdir: str, name: str):
    """Downscale (time grows fast with size) and snap to multiples of 16."""
    img = Image.open(src).convert("RGB")
    orig = img.size
    scale = 1.0 if max_side <= 0 else min(1.0, max_side / max(img.size))
    w = max(16, int(img.width * scale) // 16 * 16)
    h = max(16, int(img.height * scale) // 16 * 16)
    img = img.resize((w, h), Image.LANCZOS)
    tmp = os.path.join(tmpdir, name)
    img.save(tmp)
    return tmp, w, h, orig


def stdin_is_terminal() -> bool:
    """True when someone can answer questions (not piped or scheduled)."""
    return sys.stdin.isatty()


# ----------------------------- devices --------------------------------------

def cpu_command() -> list:
    """sd-cli invocation for a CPU run."""
    if Path(SD_CLI).exists():
        return [SD_CLI]
    if SD_CLI_GPU and Path(SD_CLI_GPU).exists():
        return [SD_CLI_GPU, "--backend", "CPU"]  # GPU builds include the CPU
    raise click.ClickException(
        f"sd-cli not found: {SD_CLI}\nSet SD_CLI in .env (see README.md).")


def choose_device(choice: str, interactive: bool):
    """Return (GPU device or None for CPU, fall back to CPU on failure?)."""
    choice = choice.strip().lower()
    if choice == "cpu":
        return None, False
    gpus = devices.find_gpus(SD_CLI_GPU, SD_CLI)

    if choice not in ("auto", "gpu"):  # a device name such as vulkan0
        for dev in gpus:
            if dev.name.lower() == choice:
                return dev, False
        names = ", ".join(["cpu"] + [d.name for d in gpus])
        raise click.BadParameter(
            f"no device {choice!r}; available: {names}",
            param_hint="'--device'")

    if choice == "gpu":
        if not gpus:
            raise click.UsageError(NO_GPU_HELP)
        if not gpus[0].capable:
            click.secho(f"Warning: {gpus[0].label()}: {gpus[0].problem()}",
                        fg="yellow")
        return gpus[0], False

    # auto
    if gpus and gpus[0].capable:
        return gpus[0], True
    if gpus and interactive:
        dev = gpus[0]
        click.secho(f"Found {dev.label()}", fg="cyan")
        click.echo(f"It is not used automatically: {dev.problem()}.")
        if click.confirm("Use it anyway?", default=False):
            return dev, True
    return None, False


class Runner:
    """Runs sd-cli on the chosen device. If the device was picked
    automatically and the GPU run fails, switches to the CPU for good."""

    def __init__(self, device, fallback: bool):
        self.device = device
        self.fallback = fallback

    @property
    def where(self) -> str:
        if self.device:
            return f"GPU {self.device.label()}"
        return f"CPU ({THREADS} threads)"

    def run(self, refs, size, prompt, out_path, steps, seed,
            restore_to=None):
        try:
            self._run(refs, size, prompt, out_path, steps, seed, restore_to)
        except subprocess.CalledProcessError:
            if not (self.device and self.fallback):
                raise
            click.secho(f"GPU run failed on {self.device.name}; using the "
                        "CPU from now on.", fg="yellow")
            self.device = None
            self._run(refs, size, prompt, out_path, steps, seed, restore_to)

    def _run(self, refs, size, prompt, out_path, steps, seed, restore_to):
        """Run sd-cli; if restore_to=(w, h), resize the result to that."""
        w, h = size
        if self.device:
            cmd = [self.device.cli, "--backend", self.device.name]
        else:
            cmd = cpu_command()
        cmd += [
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


def show_devices(ctx, _param, value):
    """--list-devices: print what each sd-cli build can use, then exit."""
    if not value or ctx.resilient_parsing:
        return
    for label, cli in (("SD_CLI", SD_CLI), ("SD_CLI_GPU", SD_CLI_GPU)):
        click.secho(f"{label}: {cli or '(not set)'}", bold=True)
        if not cli:
            continue
        if not Path(cli).exists():
            click.secho("  not found", fg="red")
            continue
        devs = devices.list_devices(cli)
        if not devs:
            click.secho("  could not list devices", fg="red")
        for dev in devs:
            if not dev.is_gpu:
                click.echo(f"  {dev.label()}")
            elif dev.capable:
                click.secho(f"  {dev.label()}  [used by --device auto]",
                            fg="green")
            else:
                click.secho(f"  {dev.label()}  [only with --device gpu: "
                            f"{dev.problem()}]", fg="yellow")
    gpus = devices.find_gpus(SD_CLI_GPU, SD_CLI)
    best = gpus[0] if gpus and gpus[0].capable else None
    click.echo(f"\n--device auto would use: "
               f"{best.label() if best else 'CPU'}")
    if not gpus:
        click.echo("\n" + NO_GPU_HELP)
    ctx.exit()


# ----------------------------- CLI ------------------------------------------

@click.command(context_settings={"help_option_names": ["-h", "--help"],
                                 "max_content_width": 100})
@click.argument("prompt", required=False)
@click.option("-i", "--input", "input_path",
              type=click.Path(exists=True, path_type=Path),
              default=lambda: os.environ.get("INPUT_DIR", "data/inputs"),
              show_default="INPUT_DIR or data/inputs",
              help="An image file, or a folder of images.")
@click.option("-o", "--output",
              help="Output file (single image / --combine) or folder "
                   "(batch). Default: OUTPUT_DIR (data/outputs), as "
                   "<name>_edited.png / combined.png.")
@click.option("--combine", is_flag=True,
              help="Use all images in the folder together as references "
                   "for ONE output.")
@click.option("-d", "--device", metavar="auto|gpu|cpu|NAME",
              default=lambda: os.environ.get("SD_DEVICE", "auto"),
              show_default="SD_DEVICE or auto",
              help="auto: a capable GPU if there is one, else the CPU. "
                   "gpu: the best GPU, even a weak one. NAME: a device "
                   "from --list-devices, e.g. vulkan0.")
@click.option("--max-side", type=click.IntRange(min=0), default=768,
              show_default=True,
              help="Longest side in px the model works at (smaller = "
                   "faster). 0 = no downscaling (slow, lots of memory).")
@click.option("--working-size", is_flag=True,
              help="Keep the working size instead of resizing results back "
                   "to the original size.")
@click.option("--steps", type=click.IntRange(min=1), default=4,
              show_default=True, help="Klein 4B is distilled for 4 steps.")
@click.option("--seed", type=int, default=-1, show_default=True,
              help="-1 = random.")
@click.option("--overwrite", is_flag=True,
              help="Redo images that already have an output.")
@click.option("-y", "--yes", is_flag=True,
              help="Don't ask anything; use the defaults.")
@click.option("--list-devices", is_flag=True, expose_value=False,
              is_eager=True, callback=show_devices,
              help="Show the devices sd-cli can use, and exit.")
def main(prompt, input_path, output, combine, device, max_side,
         working_size, steps, seed, overwrite, yes):
    """Edit an image, or every image in a folder, as PROMPT describes.

    \b
    Examples:
      sd_edit.py "remove watermarks"            # data/inputs -> data/outputs
      sd_edit.py "make the sweater red" -i photo.jpg
      sd_edit.py "make the sweater red" -i C:\\photos -o C:\\photos_out
      sd_edit.py "put the person from image 1 in the scene from image 2" \\
                 -i C:\\photos --combine -o result.png
      sd_edit.py --list-devices

    Without PROMPT you are asked for it. A folder run skips images that
    already have an output, so you can stop it (Ctrl+C) and re-run the same
    command to resume.
    """
    interactive = stdin_is_terminal() and not yes

    for p in (DIFFUSION, LLM, VAE):
        if not p.exists():
            raise click.ClickException(
                f"Missing model file: {p}\nSet SD_MODELS in .env "
                "(see README.md).")

    if not prompt:
        if not interactive:
            raise click.UsageError("Missing argument 'PROMPT'.")
        prompt = click.prompt("What should change in the image(s)?")

    gpu, fallback = choose_device(device, interactive)
    runner = Runner(gpu, fallback)
    if not gpu:
        cpu_command()  # fail early if there is no CPU build either
    click.secho(f"Device: {runner.where}", fg="cyan")
    restore = not working_size  # resize results back to the original size
    default_dir = Path(os.environ.get("OUTPUT_DIR", "data/outputs"))
    src = input_path

    with tempfile.TemporaryDirectory() as tmp:
        # ---- single image ---------------------------------------------------
        if src.is_file():
            out = output_file(output, default_dir, f"{src.stem}_edited.png")
            ref, w, h, orig = prepare_input(src, max_side, tmp, "in0.png")
            click.echo(f"Editing {src.name} at {w}x{h}...")
            t0 = time.time()
            runner.run([ref], (w, h), prompt, out, steps, seed,
                       orig if restore else None)
            click.secho(f"Saved {out} ({time.time() - t0:.0f}s)", fg="green")
            return

        images = list_images(src)
        if not images:
            raise click.ClickException(
                f"No images ({', '.join(sorted(IMAGE_EXTS))}) in {src}")

        # ---- several images -> one result -----------------------------------
        if combine:
            out = output_file(output, default_dir, "combined.png")
            prepared = [prepare_input(p, max_side, tmp, f"in{i}.png")
                        for i, p in enumerate(images)]
            w, h, orig = prepared[0][1:]  # output size follows the 1st image
            click.echo(f"Combining {len(images)} images as references "
                       f"(output {w}x{h}): "
                       + ", ".join(p.name for p in images))
            t0 = time.time()
            runner.run([p[0] for p in prepared], (w, h), prompt, out, steps,
                       seed, orig if restore else None)
            click.secho(f"Saved {out} ({time.time() - t0:.0f}s)", fg="green")
            return

        # ---- batch: same edit on every image --------------------------------
        out_dir = Path(output) if output else default_dir
        todo = [p for p in images if overwrite
                or not (out_dir / f"{p.stem}_edited.png").exists()]
        click.echo(f"{len(images)} images in {src}: {len(todo)} to edit, "
                   f"{len(images) - len(todo)} already done -> {out_dir}")
        if not todo:
            return
        if interactive and not click.confirm(
                f'Apply "{prompt}" to {len(todo)} images?', default=True):
            return
        out_dir.mkdir(parents=True, exist_ok=True)

        done, failed = 0, []
        t_all = time.time()
        for i, img_path in enumerate(todo, 1):
            out = out_dir / f"{img_path.stem}_edited.png"
            tag = f"[{i}/{len(todo)}] {img_path.name}"
            try:
                ref, w, h, orig = prepare_input(
                    img_path, max_side, tmp, "in.png")
                click.echo(f"{tag}: editing at {w}x{h}...")
                t0 = time.time()
                runner.run([ref], (w, h), prompt, out, steps, seed,
                           orig if restore else None)
                click.secho(f"{tag}: saved {out} ({time.time() - t0:.0f}s)",
                            fg="green")
                done += 1
            except KeyboardInterrupt:
                click.echo("\nStopped. Re-run the same command to resume.")
                break
            except Exception as e:  # one bad file shouldn't stop the batch
                click.secho(f"{tag}: FAILED ({e})", fg="red")
                failed.append(img_path.name)
        click.echo(f"\nDone: {done} edited, {len(failed)} failed in "
                   f"{(time.time() - t_all) / 60:.1f} min. "
                   f"Output folder: {out_dir}")
        if failed:
            click.secho("Failed: " + ", ".join(failed), fg="red")
            sys.exit(1)


if __name__ == "__main__":
    main()
