"""Build results/drift_summary.csv from every results/drift_<jobID>.out (stdlib only, runs on the Mac).

    python drift-adapter/scripts/collect_drift.py

One row per (job, policy), read from the `RESULT {...}` lines printed by drift_runner.py.
"""
import csv
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
COLUMNS = ["job_id", "date", "node", "commit", "args", "dataset", "protocol", "rounds", "n_per_domain",
           "seed", "views", "policy", "acc", "recovery", "per_round", "retention"]


def main():
    rows = []
    for path in sorted(RESULTS.glob("drift_*.out")):
        m = re.match(r"^drift_(\d+)$", path.stem)
        if not m:
            continue
        lines = path.read_text(errors="replace").splitlines()
        head = {}
        for line in lines[:12]:
            h = re.match(r"^(date|node|commit|args):\s*(.*)$", line)
            if h:
                head[h.group(1)] = h.group(2)
        for line in lines:
            if not line.startswith("RESULT "):
                continue
            r = json.loads(line[len("RESULT "):])
            rows.append({"job_id": m.group(1), **{k: head.get(k, "") for k in ("date", "node", "commit", "args")},
                         **{k: r.get(k) for k in COLUMNS if k in r},
                         "acc": round(r["acc"], 2),
                         "recovery": round(r["recovery"], 2) if r.get("recovery") is not None else "",
                         "per_round": json.dumps([round(a, 2) for a in r["per_round"]]),
                         "retention": json.dumps(r["retention"], sort_keys=True) if r.get("retention") else ""})
    rows.sort(key=lambda r: (int(r["job_id"]), r["policy"]))
    with open(RESULTS / "drift_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {RESULTS / 'drift_summary.csv'}")


if __name__ == "__main__":
    main()
