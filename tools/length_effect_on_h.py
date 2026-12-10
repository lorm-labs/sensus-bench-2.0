#!/usr/bin/env python3
"""The within-pair, within-model association between reply length and passing a change pair (needs numpy).

    python3 tools/length_effect_on_h.py eval [--B 10000] [--out eval/results/length-effect-on-h.json]

For every scored row and every change pair, the outcome is 1 when the pair passes (both replies fully pass, worst case) and 0
otherwise. The relative length of a pair of replies is z = words / L - 1, where words is the number of words in the two
replies together and L is the mean of that number over the rows that produced both replies to the pair. So z is 0 for a
pair of average length and 1 for one twice as long. The outcome is regressed on z by least squares with a fixed effect for
the pair and a fixed effect for the row, so the slope is read only from how a row's length against its peers varies from
pair to pair. A pair in which a row did not produce both replies has no length and is left out for that row. The 95%
interval resamples whole problem groups (numpy PCG64, seed_from_label("<seed_label>|length-on-h|B=<B>")) and refits.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scorer"))
import sensus_scorer as S  # noqa: E402


def slope(y, z, pair, model, n_pair, n_model):
    """Least squares slope of y on z with pair and model fixed effects, by alternating projections (exact for any panel)."""
    def demean(v):
        v = v.astype(float).copy()
        for _ in range(200):
            before = v.copy()
            v -= (np.bincount(pair, v, n_pair) / np.maximum(np.bincount(pair, minlength=n_pair), 1))[pair]
            v -= (np.bincount(model, v, n_model) / np.maximum(np.bincount(model, minlength=n_model), 1))[model]
            if np.abs(v - before).max() < 1e-12:
                break
        return v
    zt, yt = demean(z), demean(y)
    den = float(zt @ zt)
    return float(zt @ yt) / den if den > 1e-12 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = S.Data(a.data)
    models = [m["id"] for m in d.models if m.get("scored", True)]
    gids = [g["group_id"] for g in d.groups]
    gi = {g: i for i, g in enumerate(gids)}
    rows = []
    for mi, m in enumerate(models):
        res = S.score_model(d, m)["_replies"]
        for pi, (pid, g, ca, cb) in enumerate(d.pairs):
            ra, rb = d.resp[(m, ca)].get("reply"), d.resp[(m, cb)].get("reply")
            if not (res[ca].usable and res[cb].usable) or ra is None or rb is None:
                continue
            rows.append((pi, mi, gi[g], float(res[ca].f_lo * res[cb].f_lo), len(str(ra).split()) + len(str(rb).split())))
    pair = np.array([r[0] for r in rows]); model = np.array([r[1] for r in rows]); grp = np.array([r[2] for r in rows])
    y = np.array([r[3] for r in rows]); words = np.array([r[4] for r in rows], dtype=float)
    n_pair, n_model = len(d.pairs), len(models)
    L = (np.bincount(pair, words, n_pair) / np.maximum(np.bincount(pair, minlength=n_pair), 1))[pair]
    z = words / L - 1.0
    beta = slope(y, z, pair, model, n_pair, n_model)
    seed = S.seed_from_label("%s|length-on-h|B=%d" % (d.config["seed_label"], a.B))
    rng = np.random.Generator(np.random.PCG64(seed))
    by_group = [np.flatnonzero(grp == g) for g in range(len(gids))]
    boots = np.empty(a.B)
    for b in range(a.B):
        draw = rng.integers(0, len(gids), len(gids))
        idx, pid = [], []
        for k, g in enumerate(draw):          # a group drawn twice enters as two groups, each with its own pair effects
            idx.append(by_group[g]); pid.append(pair[by_group[g]] + k * n_pair)
        idx = np.concatenate(idx); pid = np.unique(np.concatenate(pid), return_inverse=True)[1]
        boots[b] = slope(y[idx], z[idx], pid, model[idx], int(pid.max()) + 1, n_model)
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    out = {"test": "least squares slope of the pair pass (0 or 1) on the relative length of the pair's two replies, with pair and row fixed effects",
           "rows": len(models), "pairs": n_pair, "observations": len(rows), "left_out_for_a_missing_reply": n_pair * len(models) - len(rows),
           "slope_per_doubling": round(beta, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6),
           "resamples": a.B, "seed": "0x%016x" % seed, "canary": d.config.get("canary", "")}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as h:
            json.dump(out, h, indent=1)
            h.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "canary"}, indent=1))


if __name__ == "__main__":
    main()
