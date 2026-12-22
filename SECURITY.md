# Security policy

## Supported versions

Security fixes go into the latest release only. Please update to the
[latest release](https://github.com/robertohuru/promptpix/releases/latest)
before reporting.

| Version | Supported |
|---|---|
| 0.1.x (latest) | Yes |
| Older | No |

## Reporting a vulnerability

Please **don't** open a public issue for a security problem. Report it
privately in one of these ways:

- **Preferred:** use GitHub's
  [Report a vulnerability](https://github.com/robertohuru/promptpix/security/advisories/new)
  form (Security tab). Only you and the maintainer can see the report.
- Or email [robertohuru@gmail.com](mailto:robertohuru@gmail.com) with
  "promptpix security" in the subject.

Include:

- what the problem is and what an attacker could do with it;
- the steps or files needed to reproduce it;
- the promptpix version (a release tag or commit) and your Windows version.

You can expect a reply within 7 days. Once the problem is confirmed, a fix is
released as soon as possible, and you are credited in the release notes
unless you prefer not to be. Please give a reasonable time for a fix before
disclosing the problem publicly.

## What is in scope

promptpix runs locally, but `init` downloads and runs programs, and `.env`
can hold credentials. Reports about these are especially welcome:

- downloads that are not verified: `init` checks each file against the
  SHA-256 that GitHub or Hugging Face publishes for it, and a way around
  that check is a vulnerability;
- files written outside the folders you chose, for example from a crafted
  release zip or `.env` value;
- secrets from `.env` (database credentials, `GITHUB_TOKEN`) being printed,
  logged or sent anywhere they shouldn't go;
- running unintended commands, for example through a prompt or file name.

## What is out of scope

- Problems in [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
  (`sd-cli`) or in the model files: please report those to their projects.
- Windows blocking the unsigned `sd-cli.exe` (Smart App Control, App Control
  for Business, AppLocker). That is the policy working as intended; see the
  README's Troubleshooting section.
- Images the model produces from a prompt.
