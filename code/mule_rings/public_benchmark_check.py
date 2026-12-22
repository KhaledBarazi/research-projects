"""Why IBM's public AMLSim sample was not used to score the detector.

In the sample networks (20,000 accounts each), ordinary pairs of accounts pay each other exactly once. Every pair
that repeats a payment touches a laundering ring. One line of code finds rings, so a good score would mean little.

Run:  python public_benchmark_check.py FOLDER      with the .tgz samples from github.com/IBM/AMLSim unpacked
"""
import json
import sys
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    out = {}
    for name in ("20K_cycle200", "20K_fanin200", "20K_fanin200cycle200"):
        folder = Path(sys.argv[1]) / name
        nodes, tx = pd.read_csv(folder / "nodes.csv"), pd.read_csv(folder / "transactions.csv")
        bad = set(nodes[nodes.isFraud == 1].nodeid)
        pairs = tx.groupby(["sourceNodeId", "targetNodeId"]).size()
        repeat = pairs[pairs > 1].reset_index()
        flagged = set(repeat.sourceNodeId) | set(repeat.targetNodeId)
        out[name] = dict(laundering_accounts=len(bad), flagged=len(flagged), precision=len(flagged & bad) / len(flagged), recall=len(flagged & bad) / len(bad))
    print(json.dumps(out, indent=1))
    (Path(__file__).resolve().parent / "results/public_benchmark.json").write_text(json.dumps(out, indent=1))
