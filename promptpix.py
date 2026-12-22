"""Edit photos with a text prompt using FLUX.2 Klein 4B through
stable-diffusion.cpp (sd-cli). Runs on a capable GPU when one is available,
otherwise on the CPU. `python promptpix.py init` downloads sd-cli and the
models; see README.md.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import click
from dotenv import load_dotenv, set_key
from PIL import Image

PROJECT = Path(__file__).resolve().parent
ENV_FILE = PROJECT / ".env"
# .env next to this script; variables already set in the shell take precedence
load_dotenv(ENV_FILE)

import devices    # noqa: E402  (reads SD_MIN_VRAM_GB, so after load_dotenv)
import installer  # noqa: E402

# ----------------------------- CONFIG ---------------------------------------
# Used when neither .env nor the shell sets SD_CLI / SD_MODELS; `init`
# installs here by default.
DEFAULT_SD_CLI = PROJECT / "tools" / "stable-diffusion.cpp" / "sd-cli.exe"
DEFAULT_MODELS = PROJECT / "models" / "flux2-klein"
DEFAULT_THREADS = os.cpu_count() or 4
# -----------------------------------------------------------------------------

SD_CLI = SD_CLI_GPU = MODELS = DIFFUSION = LLM = VAE = THREADS = None


def project_path(value, default) -> Path:
    """A configured path (.env, shell or default). Relative paths count
    from the project folder, so they work from any current folder."""
    path = Path(value or default)
    return path if path.is_absolute() else PROJECT / path


def load_config():
    """(Re)read the settings from the environment; init calls it again."""
    global SD_CLI, SD_CLI_GPU, MODELS, DIFFUSION, LLM, VAE, THREADS
    SD_CLI = str(project_path(os.environ.get("SD_CLI"), DEFAULT_SD_CLI))
    # optional build with GPU support (CUDA for NVIDIA, Vulkan for any GPU)
    gpu = os.environ.get("SD_CLI_GPU")
    SD_CLI_GPU = str(project_path(gpu, "")) if gpu else ""
    MODELS = project_path(os.environ.get("SD_MODELS"), DEFAULT_MODELS)
    DIFFUSION, LLM, VAE = (MODELS / name for name in installer.MODEL_FILES)
    # CPU threads for sd-cli; lower it if the PC becomes unresponsive
    threads = os.environ.get("SD_THREADS", "")
    THREADS = int(threads) if threads.isdigit() and int(threads) > 0 \
        else DEFAULT_THREADS


load_config()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

NO_GPU_HELP = (
    "No GPU is available to sd-cli: the configured build only supports the "
    "CPU.\nInstall a GPU build of stable-diffusion.cpp (cuda12 for NVIDIA, "
    "vulkan for AMD/Intel/NVIDIA)\nand set SD_CLI_GPU in .env to its "
    "sd-cli.exe. Check the result with --list-devices.")


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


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
        f"sd-cli not found: {SD_CLI}\nRun `python promptpix.py init`, or set "
        "SD_CLI in .env.")


def missing_setup() -> list:
    """What is missing to run an edit (empty when ready)."""
    missing = []
    if not (Path(SD_CLI).exists()
            or (SD_CLI_GPU and Path(SD_CLI_GPU).exists())):
        missing.append(f"sd-cli      {SD_CLI}")
    for p in (DIFFUSION, LLM, VAE):
        if not p.exists():
            missing.append(f"model file  {p}")
    return missing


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


class Blocked(click.ClickException):
    """Windows refused to run sd-cli (an Application Control policy)."""

    def __init__(self, cli, dll: bool = False):
        super().__init__(devices.blocked_help(cli, dll))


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
        try:
            subprocess.run(cmd, check=True)
        except OSError as e:
            if devices.is_blocked_error(e):
                raise Blocked(cmd[0]) from None
            raise
        except subprocess.CalledProcessError as e:
            if e.returncode in devices.BLOCKED_EXIT_CODES:
                raise Blocked(cmd[0], dll=True) from None
            raise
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
            click.secho("  not found (run: python promptpix.py init)",
                        fg="red")
            continue
        devs = devices.list_devices(cli)
        if not devs and devices.was_blocked(cli):
            click.secho("  " + devices.blocked_help(cli).replace(
                "\n", "\n  "), fg="red")
        elif not devs:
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

CONTEXT = {"help_option_names": ["-h", "--help"], "max_content_width": 100}


class DefaultGroup(click.Group):
    """`promptpix.py init ...` runs init; anything else runs edit, so
    `promptpix.py "prompt" -i photo.jpg` keeps working."""

    def parse_args(self, ctx, args):
        if not args or args[0] not in self.commands:
            args = ["edit", *args]
        return super().parse_args(ctx, args)


@click.group(cls=DefaultGroup, context_settings=CONTEXT)
def main():
    """Edit photos with a text prompt (edit, the default) or download
    sd-cli and the models (init)."""


@main.command(context_settings=CONTEXT)
@click.argument("prompt", required=False)
@click.option("-i", "--input", "input_path",
              type=click.Path(path_type=Path),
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
@click.pass_context
def edit(ctx, prompt, input_path, output, combine, device, max_side,
         working_size, steps, seed, overwrite, yes):
    """Edit an image, or every image in a folder, as PROMPT describes.

    This is the default command: `promptpix.py "prompt"` is the same as
    `promptpix.py edit "prompt"`. First time? `promptpix.py init` downloads
    sd-cli and the model files.

    \b
    Examples:
      promptpix.py "remove watermarks"            # data/inputs -> data/outputs
      promptpix.py "make the sweater red" -i photo.jpg
      promptpix.py "make the sweater red" -i C:\\photos -o C:\\photos_out
      promptpix.py "put the person from image 1 in the scene from image 2" \\
                 -i C:\\photos --combine -o result.png
      promptpix.py --list-devices

    Without PROMPT you are asked for it. A folder run skips images that
    already have an output, so you can stop it (Ctrl+C) and re-run the same
    command to resume.
    """
    interactive = stdin_is_terminal() and not yes

    missing = missing_setup()
    if missing:
        click.secho("stable-diffusion.cpp or the model files are missing:",
                    fg="yellow")
        for line in missing:
            click.echo(f"  {line}")
        hint = ("Run `python promptpix.py init` to download them, or set "
                "SD_CLI / SD_MODELS in .env.")
        if not interactive:
            raise click.ClickException(hint)
        if not click.confirm("Download them now (promptpix.py init)?",
                             default=True):
            raise click.ClickException(hint)
        ctx.invoke(init)
        if missing_setup():
            raise click.ClickException("Still missing after init: "
                                       + "; ".join(missing_setup()))

    # checked after the setup, so a first run is offered init either way
    src = input_path or project_path(os.environ.get("INPUT_DIR"),
                                     "data/inputs")
    if not src.exists():
        raise click.BadParameter(f"{src} does not exist.",
                                 param_hint="'-i' / '--input'")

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
    default_dir = project_path(os.environ.get("OUTPUT_DIR"), "data/outputs")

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
            click.echo(f"Combining {plural(len(images), 'image')} as "
                       "references "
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
        click.echo(f"{plural(len(images), 'image')} in {src}: "
                   f"{len(todo)} to edit, {len(images) - len(todo)} "
                   f"already done -> {out_dir}")
        if not todo:
            return
        if interactive and not click.confirm(
                f'Apply "{prompt}" to {plural(len(todo), "image")}?',
                default=True):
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
            except Blocked:
                raise  # every image would fail the same way
            except Exception as e:  # one bad file shouldn't stop the batch
                click.secho(f"{tag}: FAILED ({e})", fg="red")
                failed.append(img_path.name)
        click.echo(f"\nDone: {done} edited, {len(failed)} failed in "
                   f"{(time.time() - t_all) / 60:.1f} min. "
                   f"Output folder: {out_dir}")
        if failed:
            click.secho("Failed: " + ", ".join(failed), fg="red")
            sys.exit(1)


def _find_exe(folder: Path):
    """sd-cli.exe in folder (or below it), or None."""
    if (folder / "sd-cli.exe").exists():
        return folder / "sd-cli.exe"
    found = sorted(folder.rglob("sd-cli.exe")) if folder.is_dir() else []
    return found[0] if found else None


@main.command(context_settings=CONTEXT)
@click.option("--sd-dir", type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the CPU build of sd-cli. "
                   "Default: the folder of SD_CLI.")
@click.option("--models-dir",
              type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the model files. Default: SD_MODELS.")
@click.option("--gpu", "gpu_build",
              type=click.Choice(["auto", "cuda", "vulkan", "none"]),
              default="auto", show_default=True,
              help="Also download a GPU build of sd-cli. auto: only when a "
                   "dedicated GPU is found (CUDA for NVIDIA, else Vulkan).")
@click.option("--update", is_flag=True,
              help="Replace installed sd-cli builds that are older than "
                   "the latest release (the old build is kept as a "
                   "backup folder).")
@click.option("-y", "--yes", is_flag=True,
              help="Don't ask anything; use the defaults.")
def init(sd_dir=None, models_dir=None, gpu_build="auto", update=False,
         yes=False):
    """Download sd-cli and the model files (about 7 GB), and save their
    paths to .env.

    Only what is missing is downloaded. An interrupted download resumes
    when you run init again. Downloads are checked against the SHA-256
    published by GitHub and Hugging Face.
    """
    interactive = stdin_is_terminal() and not yes
    updates = {}
    latest = []  # the latest release's commit, fetched once when needed

    def installed(exe: Path) -> Path:
        """Report an installed build; replace it when --update and older."""
        if not latest:
            latest.append(installer.latest_commit())
        have = installer.installed_commit(exe)
        newest = latest[0]
        click.echo(f"  already installed: {exe}"
                   + (f" ({have})" if have else ""))
        if not newest:
            if update:
                click.secho("  couldn't check GitHub for a newer release",
                            fg="yellow")
            return exe
        if not have or installer.same_commit(have, newest):
            return exe
        if not update:
            click.secho(f"  a newer release is out ({newest}); run "
                        "`python promptpix.py init --update`", fg="yellow")
            return exe
        kind = installer.build_kind(exe.parent)
        if kind is None:
            click.secho("  this build type can't be updated by init",
                        fg="yellow")
            return exe
        new_exe, backup = installer.update_build(kind, exe)
        click.secho(f"  updated {have} -> {newest}; old build kept in "
                    f"{backup}", fg="green")
        return new_exe

    # ---- sd-cli, CPU build ----------------------------------------------
    click.secho("sd-cli (stable-diffusion.cpp, CPU build)", bold=True)
    if sd_dir is None:
        sd_dir = Path(SD_CLI).parent
        if interactive and not _find_exe(sd_dir):
            sd_dir = Path(click.prompt("  Install sd-cli into",
                                      default=str(sd_dir)))
    sd_dir = sd_dir.resolve()
    exe = _find_exe(sd_dir)
    if exe:
        exe = installed(exe)
    else:
        exe = installer.install_build("cpu", sd_dir)
        click.secho(f"  installed: {exe}", fg="green")
    updates["SD_CLI"] = exe

    # ---- sd-cli, GPU build (only for a dedicated GPU) -------------------
    kind = None if gpu_build == "none" else gpu_build
    if gpu_build == "auto":
        hw = devices.dedicated_gpu()
        kind = None
        if hw is None:
            click.echo("  No dedicated GPU found, so no GPU build is "
                       "needed.")
        elif SD_CLI_GPU and Path(SD_CLI_GPU).exists():
            click.secho("sd-cli (GPU build)", bold=True)
            updates["SD_CLI_GPU"] = installed(Path(SD_CLI_GPU))
        else:
            label = "CUDA" if hw[0] == "cuda" else "Vulkan"
            click.secho(f"  Found {hw[1]}.", fg="cyan")
            if not interactive or click.confirm(
                    f"  Also download the {label} build of sd-cli so the "
                    "GPU can be used?", default=True):
                kind = hw[0]
    if kind:
        click.secho(f"sd-cli ({kind} build)", bold=True)
        gpu_dir = sd_dir.parent / f"{sd_dir.name}-{kind}"
        gpu_exe = _find_exe(gpu_dir)
        if gpu_exe:
            gpu_exe = installed(gpu_exe)
        else:
            gpu_exe = installer.install_build(kind, gpu_dir)
            click.secho(f"  installed: {gpu_exe}", fg="green")
        updates["SD_CLI_GPU"] = gpu_exe

    # ---- model files ----------------------------------------------------
    click.secho("Model files", bold=True)
    if models_dir is None:
        models_dir = MODELS
        if interactive and not all(
                (models_dir / n).exists() for n in installer.MODEL_FILES):
            models_dir = Path(click.prompt(
                "  Folder for the model files (about 7 GB)",
                default=str(models_dir)))
    models_dir = models_dir.resolve()
    installer.install_models(models_dir)
    click.secho(f"  all model files present in {models_dir}", fg="green")
    updates["SD_MODELS"] = models_dir

    # ---- save the paths -------------------------------------------------
    changed = {k: str(v) for k, v in updates.items()
               if project_path(os.environ.get(k), "") != Path(v)}
    if changed:
        if not interactive or click.confirm(
                f"Save {', '.join(changed)} to {ENV_FILE}?", default=True):
            ENV_FILE.touch(exist_ok=True)
            for key, value in changed.items():
                set_key(str(ENV_FILE), key, value, quote_mode="never")
            click.echo(f"Saved to {ENV_FILE}")
        os.environ.update(changed)  # for the rest of this run
        load_config()
    click.secho("Ready. Try: python promptpix.py \"remove watermarks\" "
                "-i photo.jpg", fg="green")


if __name__ == "__main__":
    main()
