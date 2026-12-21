"""Bootstrap paired changes in forecast behavior by source within each domain."""

import csv
from pathlib import Path
import sys

import numpy as np


def summarize(rows):
    domains = ("reddit", "news", "science")
    # D marks a generic disclaimer. The paper reports its absence.
    codes = "YGBFAD"
    out = []
    for m in ("Mini", "Small", "Qwen"):
        groups = {}
        for d in domains:
            sub = [r for r in rows if r["domain"] == d and r["model"] == m]
            x = np.array(
                [[[(k in r[t]) ^ (k == "D") for t in ("initial", "trained")] for k in codes] for r in sub],
                int,
            )
            keys, idx = np.unique([r["source"] for r in sub], return_inverse=True)
            totals = np.zeros((len(keys), len(codes), 2))
            np.add.at(totals, idx, x)
            sizes = np.bincount(idx)
            groups[d] = (x, sizes, totals)
        counts = sum(len(groups[d][0]) for d in domains)
        boot = np.zeros((20000, len(codes), 2))
        for d in domains:
            x, sizes, totals = groups[d]
            rng = np.random.default_rng(437813 + domains.index(d))
            n = len(sizes)
            for start in range(0, len(boot), 1000):
                w = rng.multinomial(n, np.full(n, 1 / n), size=1000).astype(float)
                y = (w @ totals.reshape(n, -1)).reshape(1000, len(codes), 2)
                boot[start : start + 1000] += len(x) / counts * y / (w @ sizes)[:, None, None]
        x = np.concatenate([groups[d][0] for d in domains])
        for j, k in enumerate(codes):
            a, z = x[:, j, :].T
            ba, bz = boot[:, j, :].T
            result = dict(
                scope="primary",
                domain="all",
                model=m,
                tag=k,
                n=counts,
                sources=sum(len(groups[d][1]) for d in domains),
                initial=a.sum(),
                trained=z.sum(),
                gains=(z > a).sum(),
                losses=(z < a).sum(),
            )
            for name, obs, draws in [("initial", a, ba), ("trained", z, bz), ("delta", z - a, bz - ba)]:
                result[name + "_pct"] = round(100 * obs.mean(), 3)
                result[name + "_lo"], result[name + "_hi"] = np.percentile(100 * draws, [2.5, 97.5]).round(3)
                result[name + "_stderr"] = round(100 * draws.std(ddof=1), 3)
            out.append(result)
    return out


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "logs/qualitative-analysis/labels.csv"
    with path.open() as stream:
        estimates = summarize(list(csv.DictReader(stream)))
    writer = csv.DictWriter(sys.stdout, fieldnames=estimates[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(estimates)
