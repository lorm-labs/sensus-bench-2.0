#!/usr/bin/env python3
"""Offline check of the SENSUS Bench 2.0 training conversations (Python 3.9+, standard library only, no network).

    python3 verify.py

Checks the SHA-256 and the row count of train.jsonl and val.jsonl, that every row is exactly one system, one user and one assistant message of non-empty text,
that no row is repeated, and that recipe.json names the same fingerprints and counts. Exit 0 when all hold.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {
    "train.jsonl": ("4a8461cbe2e7cca108794d28e2561ba4d0dd46437a047c970bcf6bee67ff74de", 1165),
    "val.jsonl": ("4ca31912897173fd2e71bfd9ee9c274c95584c6cbecc925604573f4431545035", 70),
}


def main():
    problems = []
    for name, (digest, count) in EXPECTED.items():
        raw = open(os.path.join(HERE, name), "rb").read()
        if hashlib.sha256(raw).hexdigest() != digest:
            problems.append("fingerprint differs: " + name)
        rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
        if len(rows) != count:
            problems.append("%s: %d rows, expected %d" % (name, len(rows), count))
        if len({json.dumps(r, sort_keys=True) for r in rows}) != len(rows):
            problems.append("%s: a row is repeated" % name)
        for r in rows:
            m = r.get("messages")
            if set(r) != {"messages"} or not isinstance(m, list) or [x.get("role") for x in m] != ["system", "user", "assistant"]:
                problems.append("%s: a row is not system, user, assistant" % name)
                break
            if any(set(x) != {"role", "content"} or not isinstance(x["content"], str) or not x["content"].strip() for x in m):
                problems.append("%s: a message is empty or malformed" % name)
                break
    recipe = json.load(open(os.path.join(HERE, "recipe.json")))
    if recipe["training_sha256"] != EXPECTED["train.jsonl"][0] or recipe["validation_sha256"] != EXPECTED["val.jsonl"][0]:
        problems.append("recipe.json names other fingerprints")
    if recipe["training_conversations"] != 1165 or recipe["validation_conversations"] != 70:
        problems.append("recipe.json names other counts")
    if problems:
        print("TRAINING DATA CHECK FAILED")
        for p in problems:
            print("  " + p)
        return 1
    print("Verified: 1165 training and 70 validation conversations. Fingerprints, structure and recipe agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
