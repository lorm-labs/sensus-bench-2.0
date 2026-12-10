"""Compare a scorer result (result.json) with the published board (expected/full-board.csv): every figure, rank, rank range and separation group.
Usage: python3 tools/compare_board.py result.json expected/full-board.csv     Prints one line per row and exits 1 on any difference."""
import csv, json, sys
res = json.load(open(sys.argv[1]))["rows"]
bad = 0
for row in csv.DictReader(open(sys.argv[2])):
    x = res[row["row_id"]]
    want = [row["rank"], row["groups"], row["reply_length_words"], row["rank_range_low"], row["rank_range_high"], row["separated_from_models"], row["separation_groups"]]
    got = [x["rank"], x["groups"], x["reply_length_words"], x["rank_range"][0], x["rank_range"][1], x["separated_from_models"], x["separation_groups"]]
    for k in ("H", "mean_reply_score", "full_pass_rate", "false_statement_rate"):
        for f in ("worst_case", "best_case", "ci_low", "ci_high"):
            want.append(row[f"{k}_{f}"]); got.append(x[k][f])
    diff = [(w, g) for w, g in zip(want, got) if str(w) != str(g) and not (str(w).replace(".", "", 1).isdigit() and float(w) == float(g))]
    bad += bool(diff)
    print(row["row_id"], "OK" if not diff else f"DIFFERS {diff}")
print("REPRODUCED: all 14 rows match" if not bad else f"{bad} rows differ")
sys.exit(1 if bad else 0)
