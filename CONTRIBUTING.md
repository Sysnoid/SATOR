# Contributing

Thanks for your interest in contributing! Please:

1. Discuss big changes in an issue first.
2. Fork the repo and create a feature branch.
3. Follow the code style in this repo.
4. Update docs and CHANGELOG when user-facing behavior changes.

## Publication policy

Ship product source, regression tests that exercise shipped behavior, runnable
examples, and the documentation, licenses and configuration needed to use them.
Keep internal plans, notebooks, development probes and benchmark campaigns in
ignored working directories. Use `private/` for working data.

Keep all datasets local, including third-party downloads, synthetic datasets,
processed extracts and records copied into source, Markdown, archives or figures.
An example that uses external data should name its source, explain how to obtain
it, and accept a local input. Tests and examples can construct small artificial
inputs in code.

Public documentation may include a purpose-made diagram or a reviewed
illustration made from an artificial example. Keep raw plots, saved results,
training artifacts, customer material and credentials in private working storage.
Git ignores new JSON files and raster images by default. For a new public
configuration file or illustration, review its contents and add its path
alongside the existing exceptions in `.gitignore`.

Before committing, inspect the filenames with `git diff --staged --name-status`
and the contents with `git diff --staged`. Open new binary assets individually.
Ignore rules help with known paths and formats. Data embedded in a source file
and changes to already tracked files require a content review.

## Red–green–refactor

1. **Red.** For a bug or new behavior, write or select the smallest test that
   exercises it. Run that test against the current code and confirm it fails
   for the reason you expect. A setup error tells you nothing about the bug.
2. **Green.** Make the smallest change that satisfies the test. Rerun the same
   test and check that it passes.
3. **Refactor.** If the change needs cleanup, simplify it and rerun the focused
   tests. For a pure refactor, start with passing tests that cover the behavior
   you intend to preserve. For a docs-only change, check the affected links,
   examples, or commands directly.

In the pull request for a behavior change, give the focused test command, what
failed before the change, and what passed afterward. The regression test and
fix can ship in one passing commit.

## Checks before pushing

Run these from the repository root for Python changes. They match the lint,
format, and unit-test commands in [CI](.github/workflows/ci.yml).

```sh
ruff check sator_os_engine tests examples
ruff format --check sator_os_engine tests examples
pytest -q tests/unit
```

Run the relevant integration tests when changing an API endpoint. For dead-code
review, use `vulture sator_os_engine --min-confidence 100`. The
[test guide](tests/how_to_run_tests.md) covers individual tests and slow runs.

## Git commits

- Keep each commit focused on one change a reviewer could explain or revert.
  Include its regression test and any docs needed to use it.
- Start the subject with an imperative verb and name the observable change.
  Aim for 72 characters or fewer. For example, `Retain one control well when
  expanding replicate batches` tells a reviewer which behavior to check.
- When the reason or impact is unclear from the subject, leave a blank line
  and explain the previous behavior, why it mattered, and what changes for
  callers. Mention compatibility or migration steps when relevant. Link the
  issue if one exists.
- Before committing, read `git diff --staged` and confirm the staged patch
  matches the subject. Keep unrelated work in a separate commit.

## Development quickstart
- Create and activate a virtualenv, then run `python -m pip install -e ".[dev,mcp]"` from the repository root to install the test dependencies used by CI. See [docs/03-installation.md](docs/03-installation.md) for CPU and GPU installs and containers.
- Run the server locally: `sator-server`.
- Examples live in `examples/`; tests in `tests/`.

## Licensing of contributions
- By submitting a contribution, you agree to license your work under the
  repository’s license (Apache‑2.0). This ensures a uniform, permissive
  license for the whole project.

## DCO (Developer Certificate of Origin) sign‑off (optional)
- If your company requires it, add a `Signed-off-by: Your Name <email>` line to
  your commit messages (`git commit -s`). We will accept contributions with or
  without DCO, but enabling it may help your internal compliance.

## Reporting vulnerabilities
Please see `SECURITY.md` for how to report security issues.

