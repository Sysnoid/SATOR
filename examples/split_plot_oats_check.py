"""Report between-block yield contrasts from a local nlme::Oats CSV.

    python examples/split_plot_oats_check.py path/to/oats.csv

The CSV needs Block, Variety, nitro and yield columns. For each block, include
Golden Rain and Victory at nitrogen levels 0 and 0.6. A full export works:

    Rscript -e "write.csv(nlme::Oats, 'path/to/oats.csv', row.names=FALSE)"
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sator_os_engine.core.optimizer.split_plot import oats_contrast_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute split-plot contrasts from local yield measurements.")
    parser.add_argument("csv", type=Path, help="Local CSV with Block, Variety, nitro and yield columns.")
    args = parser.parse_args()
    try:
        with args.csv.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            missing = {"Block", "Variety", "nitro", "yield"} - set(reader.fieldnames or [])
            if missing:
                parser.error(f"missing CSV columns: {', '.join(sorted(missing))}")
            report = oats_contrast_report(list(reader))
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        parser.error(f"could not compute the contrasts from {args.csv}: {error}")
    if report["independent_blocks"] == 0:
        parser.error("the CSV must contain at least one complete block")
    print(report["origin"])
    print(
        "Mapping: "
        f"{report['mapping']['high_cycle_level']} minus {report['mapping']['low_cycle_level']} "
        "is the whole-plot contrast. Nitrogen 0.6 minus 0 is the subplot contrast."
    )
    print(f"Blocks {report['independent_blocks']}, df {report['degrees_of_freedom']}.")
    for name in ("temperature", "thickness", "interaction"):
        contrast = report["contrasts"][name]
        standard_error = contrast["standard_error"]
        uncertainty = "SE unavailable with one block" if standard_error is None else f"SE {standard_error:.6f}"
        print(f"  {contrast['label']}: {contrast['estimate']:.6f} ({uncertainty})")


if __name__ == "__main__":
    main()
