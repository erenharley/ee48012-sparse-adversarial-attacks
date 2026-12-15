"""Compare fixed and learned Grad-CAM masks on matched test images."""

import csv, sys
from pathlib import Path


def paired(folder):
    """Report gains, losses and net changes in attack success for each pixel budget."""
    with (folder / "outcomes.csv").open() as f:
        rows = list(csv.DictReader(f))
    print("Condition,Gained,Lost,Net,Change_pp")
    for k in ["U256", "U512", "T256", "T512"]:
        d = [int(r[k + "LC"]) - int(r[k + "C"]) for r in rows]
        print(k, d.count(1), d.count(-1), sum(d), round(100 * sum(d) / len(d), 2), sep=",")


if __name__ == "__main__":
    paired(Path(sys.argv[1]))
