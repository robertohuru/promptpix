# Changelog

All notable changes to promptpix are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `requirements.txt` and `requirements-dev.txt` pin exact versions, so
  installs are repeatable. Dependabot proposes updates weekly.

## [0.1.2] - 2026-12-22

### Changed

- `init` warns before downloading a file that has no published SHA-256,
  because it can't be verified after the download.

## [0.1.1] - 2026-12-22

### Changed

- When Windows blocks sd-cli (Smart App Control, App Control for Business
  or AppLocker; WinError 4551), the edit stops with a message that names the
  program and explains what to do, instead of a traceback. A batch stops at
  the first block instead of failing every image, and `--list-devices` says
  the build is blocked instead of "could not list devices".

## [0.1.0] - 2026-12-22

First release.

### Added

- `promptpix "prompt"` edits a single image, every image in a folder (batch),
  or several images combined as references for one result (`--combine`),
  using FLUX.2 Klein 4B through stable-diffusion.cpp's `sd-cli`.
- Batch mode resumes: images whose `<stem>_edited.png` exists are skipped
  unless `--overwrite` is given. Ctrl+C stops cleanly, and one failed image
  does not stop the batch.
- GPU support: `--device auto|cpu|gpu|<name>` and `--list-devices`. `auto`
  picks a capable dedicated GPU (CUDA > ROCm > Vulkan, at least 6 GB VRAM),
  asks before using a weaker one, and falls back to the CPU if the GPU run
  fails.
- `promptpix init` downloads sd-cli (the CPU build, plus a CUDA or Vulkan
  build when a dedicated GPU is found) and the model files (about 7 GB).
  Downloads resume after an interruption and are checked against SHA-256.
- `init --update` replaces an outdated sd-cli build and keeps the old one as
  `<folder>.<commit>`. Plain `init` reports when a newer build is available.
- Running an edit with a missing setup offers to run `init` first.
- `promptpix.cmd` launcher, which runs the tool with the project's `.venv`
  from any folder.
- `helpers/webp_to_jpeg.py` command line, and `helpers/download.py` for
  pulling source photos from Postgres.
- Settings in `.env` (`SD_CLI`, `SD_CLI_GPU`, `SD_MODELS`, `SD_DEVICE`,
  `SD_THREADS`, `GITHUB_TOKEN`, ...). Relative paths count from the project
  folder.
- pytest suite (138 tests) that runs without sd-cli, the network or the real
  `.env`.
- README, `.env.example`, MIT license, and generated example images.

[Unreleased]: https://github.com/robertohuru/promptpix/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/robertohuru/promptpix/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/robertohuru/promptpix/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/robertohuru/promptpix/releases/tag/v0.1.0
