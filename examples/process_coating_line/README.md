# Coating-line pilot

One command answers whether a faster web speed still meets an illustrative dry-loading band on the Warwick comma coater, and which two runs to measure next.

From the repository root:

```powershell
python -m examples.process_coating_line.run
```

The archive is the supplementary zip for Román-Ramírez and colleagues, SHA-256 `1697536c8db4c225c6149c461684707444251a15531ae0a966843001e99ddad0`, 41,540,212 bytes:

```text
https://pmc-oa-opendata.s3.amazonaws.com/PMC8703052.1/mmc1.zip
```

The loader reads the `Design matrix and Responses` sheet in a local copy of
`Operating variables and responses.xlsx`. It fits the model on the development
runs and scores the reserved runs after fixing the model, band and incumbent.
Display readings are identified separately from inlet measurements. The
illustrative dry-loading band is ±15 g/m² around the development median.

Outputs are written under `artifacts/`: `audit.txt`, `validation.csv`, `confirmation.txt`, and `decision.json`.
