# Cascaded tanks replay

Fit a two-tank model on one pump record and predict the lower-tank sensor on a
withheld record. The example downloads the authors' benchmark into its local
`data/` directory and writes predictions, figures, and scores to `artifacts/`.

From the repository root:

```powershell
python -m examples.process_cascaded_tanks.replay
```

That command downloads the authors' zip if the local MD5 does not match, fits on the
estimation record only, and writes:

- `artifacts/heldout_replay.png` — withheld pump voltage, both free runs, residuals
- `artifacts/estimation_io.png` — estimation input and output, with both fits
- `artifacts/error_table.csv` — free-run RMSE, peak error, and timing error
- `artifacts/candidates.csv` — estimation free-run scores used to freeze the balance
- `artifacts/summary.txt` — units, initialization, overflow choice, and the table

## Source

Schoukens, Mattsson, Wigren and Noël, Cascaded tanks benchmark combining soft and
hard nonlinearities, 4TU.ResearchData, version 1, https://doi.org/10.4121/12960104.v1

Benchmark page: https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks

Direct file, the URL recorded by `nonlinear_benchmarks.Cascaded_Tanks`, checked
against the published MD5 `f832776ed1efdca4572338f467b7baec` (7,520,592 bytes):

```text
https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5
```

The numeric source is `dataBenchmark.mat`. `dataBenchmark.csv` is the same series
rounded by the authors; the loader checks it and does not fit on it. Sampling
period, split, and units are taken from the file: `Ts = 4 s`, estimation
(`uEst`, `yEst`) and test (`uVal`, `yVal`), both in volts.

## What is measured

The input is the pump voltage, held constant between samples. The output is the
lower-tank capacitive sensor. It is not calibrated to a height. The upper tank
is not in the files, so its level is latent. The sensor scale of that level
cannot be separated from the orifice and pump coefficients, and is not estimated.

## Initial conditions

Two scores are reported. Parameters are frozen before either one.

- Shared state. The 2016 paper says the unknown initial state is the same on
  both records and defines the RMS error on every test sample. The initial state
  is estimated on the estimation record and reused. The first measured outputs
  are not equal, so that shared measured level is not exact. The summary prints
  the gap.
- Initialization window. The current benchmark loader allows the first 50 test
  outputs to set the initial state only. The RMS error on the remaining samples,
  in volts, is the benchmark figure of merit. After those 50 samples the model
  runs free. The test output is not fed back at later samples.

The upper-tank level is never measured, so it is never read from the test record
except as whatever value the 50-sample state fit implies.

## Overflow

The estimation output sits on a hard 10 V ceiling. That ceiling is applied as one
limit on the measured voltage. A sensor rail and a lower-tank lip are not
separated. Upper-tank overflow is compared on the estimation free-run: excess
pump flow can be lost to the reservoir, or routed into the lower tank. A free
routing fraction is kept only when it lowers the estimation free-run RMSE by at
least 0.01 V and by at least 2% relative to the simpler candidate.

## Scores

RMSE and peak absolute error are in volts, on the samples named in the table.
A rapid change is a 5-sample slope at or above the 90th percentile of that slope
on the estimation record. Peaks closer than 20 samples are merged. Timing error
is the lag, from −40 s to +40 s, that best aligns an 11-sample window. A positive
lag means the prediction arrives later. A lag on the edge of the search is censored.

## Simulated schedules

After the replay has written `artifacts/volume_model.json`, and with the SATOR
server running:

```powershell
python -m examples.process_cascaded_tanks.schedule
```

This compares a constant pump voltage with schedules proposed through
`SatorClient`. Both use the estimation-record initial state, the
estimation-record pump bounds, an 8 V level limit and a 6 V setpoint. The
horizon is 200 samples. These sequences are simulated. They are not the
measured test input. Pumping effort is the mean pump voltage in volts, a proxy
because the benchmark input is not a measured flow.

The operating rule is declared before the ranking. A schedule must stay within
the 8 V ceiling. Among those that do, the lower tracking RMSE wins. Mean
voltage breaks a tie only inside 0.01 V. A separate energy comparison uses a
0.05 V tracking tolerance and does not change the recommendation. The request
sent to SATOR minimizes tracking RMSE. To rank the simulated schedules saved
by the preceding command, run:

```powershell
python -m examples.process_cascaded_tanks.decide
```

This step reads your local simulated campaign, evaluates Sobol proposals
under the same trial budget, and checks the chosen schedules under the
robustness scenarios. To compare both search methods from identical starts,
use the paired campaign below.

A fresh pair gives SATOR and Sobol the same eight starts and twelve unique new
evaluations. Start the server with TLS off, then:

```powershell
$env:SATOR_ENABLE_TLS = "false"
$env:SATOR_API_KEY = "dev-key"
$env:SATOR_HTTP_PORT = "8091"
python -m sator_os_engine.server.main
```

```powershell
$env:SATOR_BASE_URL = "http://localhost:8091"
python -m examples.process_cascaded_tanks.campaigns
```

The paired runs write their results under `artifacts/fresh_campaigns/`.

After that comparison has written `artifacts/schedule_comparison.json`:

```powershell
python -m examples.process_cascaded_tanks.robustness
```

This replays the constant pump and the saved proposal under one change at a time:
a 20% shift of one dynamic parameter, a different initial level, or a 0.3 V
bias on the delivered pump voltage. It records limit crossings and when the
preferred schedule changes. These runs are simulated.

```powershell
python -m examples.process_cascaded_tanks.limit_sensitivity
```

This finds the smallest one-parameter shift that pushes the constant pump
through the 8 V limit, then repeats the estimation free run at that shift.
