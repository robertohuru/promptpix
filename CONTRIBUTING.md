# Contributing to promptpix

Thanks for your interest in improving promptpix. Bug reports, fixes, docs and
new ideas are all welcome.

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/robertohuru/promptpix/issues). For a bug,
include:

- the command you ran and its full output;
- the output of `python promptpix.py --list-devices`;
- your Windows version, Python version, and GPU (if any);
- the sd-cli commit (`sd-cli --version`), if the problem is in an edit.

Please don't attach private photos. A small public or generated image that
shows the problem is enough.

To report a security problem, see [SECURITY.md](SECURITY.md) instead of
opening an issue.

## Setting up

You need Windows and Python 3.12.

```powershell
git clone https://github.com/robertohuru/promptpix.git
cd promptpix
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

The tests take about a second and need neither sd-cli nor the models. To try
real edits, run `python promptpix.py init` once (about 7 GB of downloads); see
the [README](README.md#setup).

## Making a change

1. Fork the repo and create a branch from `main`.
2. Make your change, with tests for any new or changed behaviour.
3. Run `.venv\Scripts\python.exe -m pytest` and make sure everything passes.
   CI runs the same suite on Windows for every pull request.
4. For a user-facing change, add a line under an `Unreleased` heading at the
   top of [CHANGELOG.md](CHANGELOG.md).
5. If you change what `init` asks, prints or where it puts files, update the
   "The init command" section of the README.
6. Open a pull request describing what changed and why.

Small, focused pull requests are easier to review than large ones.

## Code style

- Plain Python scripts using the standard library, Pillow, python-dotenv,
  Click and requests. Please discuss a new dependency in an issue first.
- Keep lines at most 79 characters.
- Settings come from environment variables (see `.env.example`), with
  defaults in the `CONFIG` block at the top of the file.
- Keep the output name `<stem>_edited.png`: batch mode uses it to skip images
  that are already done.
- Windows and PowerShell are the main environment. Use `pathlib` for paths.

## Tests

`tests/conftest.py` isolates every test automatically. Keep it that way:

- Tests must not run sd-cli, `nvidia-smi` or `vulkaninfo`. Use the `tools`
  fixture to fake their output, and `sd_runs` to record sd-cli calls.
- Tests must not use the network. Fake downloads with the `FakeServer` in
  `tests/test_installer.py`.
- Tests must not read or write your real `.env`. The suite fails if it
  changes during a run.

When you add logic, check that a test fails without it.

## Using AI tools

AI coding assistants are fine to use. If you do:

- You are the author and are responsible for every line: review it, test it,
  and make sure you can explain it.
- Mention it in the pull request description, for example "Written with help
  from <tool>". You may also add an `Assisted-by: <tool>` line to commit
  messages.
- Don't list an AI tool as a co-author (`Co-authored-by:`) or let it sign off
  commits.

## License

By contributing, you agree that your contributions are licensed under the
[MIT License](LICENSE) that covers this project.
