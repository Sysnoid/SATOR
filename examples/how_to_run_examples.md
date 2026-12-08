# How to run the examples

This file is the short "setup and run" recipe that lives next to the
demo scripts. For the full, illustrated walkthrough of what each demo
does and the expected figures, see
[`docs/13-examples.md`](../docs/13-examples.md).

---

## 1. Start the server (in a separate terminal)

- Windows PowerShell
  - `.\.venv\Scripts\Activate.ps1`
  - `$env:SATOR_API_KEY = "dev-key"`
  - `python -m sator_os_engine.server.main`
- Linux / macOS
  - `source .venv/bin/activate`
  - `export SATOR_API_KEY=dev-key`
  - `python -m sator_os_engine.server.main`

If the server runs elsewhere, set `SATOR_BASE_URL` (default is
`http://localhost:8080`). For the HTTPS option see
[`docs/11-local-https-setup.md`](../docs/11-local-https-setup.md) and
[`docs/10-operations.md`](../docs/10-operations.md).

## 2. Install plotting dependencies (first time only)

```powershell
pip install matplotlib scikit-learn httpx
```

## 3. Run a demo

The examples share a tiny helper (`examples/_common.py`) that submits
the request, polls the job, and saves both the request and result
JSON under `examples/responses/`. Because the helper sits next to the
demos, run them from the repo root so Python can resolve
`import _common`:

```powershell
python .\examples\demo_09_pharma_tablet_pca.py
```

Use the save button in a Matplotlib figure window to keep a plot from your run.

## 4. Configuration

- API key: `SATOR_API_KEY` (defaults to `dev-key`)
- Server address: `SATOR_BASE_URL` (defaults to `http://localhost:8080`;
  use `https://localhost:8443` for TLS)

If you see HTTP 401/403, check the API key. If you see 422, print the
server error by temporarily adding `print(r.text)` before raising in
the script to view validation details.

## 5. First-batch screening

This example does not need the server. From the repository root:

```powershell
python .\examples\screening_coating_panels.py
```

It prints an unfilled twelve-panel coating run sheet, the manager's budget summary, a synthetic filled sheet, and a comparison with the Sobol design. The request those panels correspond to is `POST /v1/design` with `intent` set to `screening`.

## 5.1 Shared oven

From the repository root, run the simulated panel study:

```powershell
python .\examples\split_plot_shared_oven.py
```

The example books eight oven cycles and sixteen panels, fills a synthetic sheet,
and prints a decision in minutes. The equivalent request uses `POST /v1/design`
with `intent` set to `split_plot`.

To check the between-block calculation against a local export of `nlme::Oats`,
run `python examples/split_plot_oats_check.py path/to/oats.csv`. The CSV needs
the original `Block`, `Variety`, `nitro`, and `yield` columns. Both examples run
without a server.

## 6. Cascaded tanks

The replay does not need the server. From the repository root:

```powershell
python -m examples.process_cascaded_tanks.replay
```

It fetches the Cascaded Tanks archive when the local file does not match the published checksum, fits on the estimation record, and writes the held-out free-run plot and error table. `python -m examples.process_cascaded_tanks.schedule` compares simulated pump schedules and needs a running server. The protocol is in `examples/process_cascaded_tanks/README.md`.

## 7. Materials decisions

These five examples run locally. On the first run, each downloads any required measurements missing from its `data/` directory. Later runs reuse the local inputs. Pass `--fetch` to request a fresh download. Plots and error tables go to `outputs/`. Git ignores both directories.

```powershell
python .\examples\materials_drying\run.py
python .\examples\materials_viscosity\run.py
python .\examples\materials_cure\run.py
python .\examples\materials_hydration\run.py
python .\examples\materials_strength\run.py
```

Drying scores the time to reach 13% wet basis on an unseen temperature and slice thickness. Viscosity scores an unseen xanthan flow curve. Cure scores the time to 50% conversion on a held-out isothermal hold and a held-out ramp. Hydration scores seven-day heat and the main peak from the last calorimetry sample at or before 8 h. Strength scores 28-day compressive strength twice: a day-7 forecast, and a retrospective reconstruction that may use a later break. The protocol for each example is the docstring of its `run.py`.

## 8. What each demo does

See [§13 Examples](../docs/13-examples.md) for the full index, the
two flagship audit demos (`demo_09`, `demo_10`) with embedded
figures, and a short tour of the simpler demos `demo_01`–`demo_08`.
