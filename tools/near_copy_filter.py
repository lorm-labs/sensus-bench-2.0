#!/usr/bin/env python3
"""Write a copy of the training data without the conversations closest to the scored problems (Python 3.9+, standard library only).

    python3 tools/near_copy_filter.py OUT_DIR

A conversation is dropped when its problem statement has a word similarity of 0.6 or more to any scored problem (letters-only Jaccard, as in
tools/template_check.py) or has the same ordered sequence of 3 or more numbers as one. Writes OUT_DIR/train.jsonl, OUT_DIR/val.jsonl and
OUT_DIR/filter-stats.json. Applied to the larger training set of the scored rows, it wrote the released training/train.jsonl and training/val.jsonl (311 and 9
conversations dropped). Run on the released files it drops none. docs/DATASET.md, Training conversations, and eval/results/retrain-8b-check.json and retrain-0.6b-check.json give the retraining checks.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import template_check as T  # noqa: E402


def main(out):
    os.makedirs(out, exist_ok=True)
    groups = list(T.read_jsonl(os.path.join(ROOT, "eval", "groups.jsonl")))
    gw = [T.words(g["problem"]) for g in groups]
    gn = {T.numbers(g["problem"]) for g in groups if len(T.numbers(g["problem"])) >= 3}
    stats = {}
    for split in ("train", "val"):
        keep, drop, probs_drop, probs_all = [], 0, set(), set()
        with open(os.path.join(ROOT, "training", "%s.jsonl" % split), encoding="utf-8") as h:
            lines = [l for l in h if l.strip()]
        for l in lines:
            row = json.loads(l)
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            prob = user.split("Work so far")[0].strip()
            probs_all.add(prob)
            near = max(T.jaccard(T.words(prob), x) for x in gw) >= 0.6 or (len(T.numbers(prob)) >= 3 and T.numbers(prob) in gn)
            if near:
                drop += 1
                probs_drop.add(prob)
            else:
                keep.append(l)
        with open(os.path.join(out, "%s.jsonl" % split), "w", encoding="utf-8") as h:
            h.writelines(keep)
        stats[split] = {"conversations": len(lines), "dropped": drop, "kept": len(keep), "problems": len(probs_all), "problems_dropped": len(probs_drop)}
    with open(os.path.join(out, "filter-stats.json"), "w") as h:
        json.dump(stats, h, indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "near-copy-filtered")
