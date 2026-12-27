"""Convert two raw output directories to the numerical archive in the current directory."""

from pathlib import Path
import csv
import gzip
import json
import sys


def export(batch, p):
    d = Path.cwd()
    with gzip.open(d / f"batch{batch}.csv.gz", "wt") as out:
        w = csv.writer(out)
        for i, line in enumerate(open(p / "trajectories.jsonl")):
            x = json.loads(line)
            r = {
                key: x[key]
                for key in ["problem", "temperature", "repeat", "stop", "seed"]
            }
            ids = x["ids"]
            r.update(
                length=len(ids),
                repeat4=int(
                    len(set(zip(*[ids[j:32] for j in range(4)])))
                    < max(0, min(32, len(ids)) - 3)
                ),
            )
            for j in [*range(32), 47, 63, 79, 95]:
                r[f"m{j}"] = ""
            for a in x["positions"]:
                r["m" + str(a["step"])] = a["Tmelt"]
            if not i:
                w.writerow(r)
            w.writerow(r.values())


if __name__ == "__main__":
    first, second = sys.argv[1:]
    export(1, Path(first))
    export(2, Path(second))
