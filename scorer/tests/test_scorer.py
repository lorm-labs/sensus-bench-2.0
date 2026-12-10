"""Tests of the reference scorer on a hand-made data folder."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sensus_scorer as S

ROOT = os.path.join(HERE, "..", "..")


def variant(vid, gate=True):
    return {"variant_id": vid, "checklist": [{"id": "C1", "gated_on": []}, {"id": "C2", "gated_on": ["C1"] if gate else []}],
            "critical": [{"id": "CE1"}, {"id": "CE9"}]}


def group(gid):
    return {"group_id": gid, "stratum": "X-3", "weight": 0.5, "variants": [variant("V1"), variant("V2")],
            "change_pairs": [{"pair_id": gid + "-P1", "variants": ["V1", "V2"]}]}


def call(rid, judge, c1, c2, flag=False):
    return {"response_id": rid, "judge": judge, "status": "ok", "criteria": {"C1": c1, "C2": c2}, "critical": {"CE1": flag, "CE9": False}}


def reply(model, case, text="a reply with words", state="usable"):
    r = {"response_id": model + "|" + case, "model": model, "case_id": case, "state": state}
    if state == "usable":
        r["reply"] = text
    return r


def dump(obj, path):
    with open(path, "w") as h:
        json.dump(obj, h)


def write(folder, groups, responses, judgments, seat_rule=None):
    def jl(name, rows):
        with open(os.path.join(folder, name), "w") as h:
            for r in rows:
                h.write(json.dumps(r) + "\n")
    jl("groups.jsonl", groups)
    jl("responses.jsonl", responses)
    jl("judgments.jsonl", judgments)
    dump({"panel": ["j1", "j2", "j3"], "seat_rule": seat_rule or {"reserve": "r", "seats": {}}, "seed_label": "test"}, os.path.join(folder, "config.json"))
    dump({"models": [{"id": "m1", "label": "M1", "kind": "x", "base": ""}, {"id": "m2", "label": "M2", "kind": "x", "base": ""}]}, os.path.join(folder, "models.json"))
    dump({"judges": ["j1", "j2", "j3", "r"]}, os.path.join(folder, "judges.json"))


class HandMade(unittest.TestCase):
    def build(self):
        tmp = tempfile.mkdtemp()
        groups = [group("G1"), group("G2")]
        resp, jud = [], []
        for m in ("m1", "m2"):
            for g in ("G1", "G2"):
                for v in ("V1", "V2"):
                    case = "%s:%s" % (g, v)
                    resp.append(reply(m, case, state="infra_failed" if (m == "m2" and case == "G2:V1") else "usable"))
        for r in resp:
            if r["state"] != "usable":
                continue
            m, case = r["model"], r["case_id"]
            if m == "m1" and case == "G1:V2":
                # C1: one met, two unmet -> unmet; C2 met by two judges but its prerequisite C1 is unmet -> unmet
                jud += [call(r["response_id"], "j1", "met", "met"), call(r["response_id"], "j2", "unmet", "met"), call(r["response_id"], "j3", "unmet", "met")]
            elif m == "m2" and case == "G1:V1":
                # two of the three judges did not answer: nothing is decided
                jud += [call(r["response_id"], "j1", "met", "met"), {"response_id": r["response_id"], "judge": "j2", "status": "missing"}, {"response_id": r["response_id"], "judge": "j3", "status": "withheld"}]
            else:
                jud += [call(r["response_id"], j, "met", "met") for j in ("j1", "j2", "j3")]
        write(tmp, groups, resp, jud)
        return S.Data(tmp)

    def test_h_bounds_prerequisite_and_failed_reply(self):
        d = self.build()
        res = S.board(d, B=400, quiet=True)
        f1, f2 = res["figures"]["m1"], res["figures"]["m2"]
        # m1: G1 pair fails (V2 is not a full pass because of the prerequisite), G2 pair passes -> H = 0.5 in both cases
        self.assertEqual((f1["H"]["lo"], f1["H"]["up"]), (0.5, 0.5))
        # m2: G1:V1 has no decided line, so the pair is a pass only in the best case; G2 has a failed reply -> 0
        self.assertEqual((f2["H"]["lo"], f2["H"]["up"]), (0.0, 0.5))
        # full-pass rate, weighted over the two groups: G1 has one decided full pass in the worst case and two in the best, G2 has one (the other reply failed)
        self.assertEqual(f2["full_pass_rate"]["lo"], 0.5)
        self.assertEqual(f2["full_pass_rate"]["up"], 0.75)
        # the failed reply is not a usable reply: it makes no false statement and has no length
        self.assertEqual(f2["false_statement_rate"]["groups"], 2)
        self.assertEqual(res["order"], ["m1", "m2"])

    def test_no_interval_under_30_groups(self):
        res = S.board(self.build(), B=400, quiet=True)
        self.assertIsNone(res["figures"]["m1"]["H"]["interval_lo"])

    def test_seat_rule(self):
        d = self.build()
        rid = "m1|G2:V1"
        d.calls[("j1", rid)] = call(rid, "j1", "met", "met")
        d.calls[("j2", rid)] = call(rid, "j2", "unmet", "met")
        d.calls[("j3", rid)] = call(rid, "j3", "unmet", "met")
        case = d.cases["G2:V1"]
        plain = S.score_reply(d, case, d.resp[("m1", "G2:V1")], "m1", None)
        self.assertEqual((plain.f_lo, plain.f_up), (0, 0))               # C1 is unmet by two of three judges
        d.calls[("j1", rid)] = call(rid, "j1", "met", "met")
        d.calls[("j3", rid)] = call(rid, "j3", "met", "met")
        d.calls[("j2", rid)] = call(rid, "j2", "unmet", "met")
        self.assertEqual(S.score_reply(d, case, d.resp[("m1", "G2:V1")], "m1", None).f_lo, 1)
        swapped = S.score_reply(d, case, d.resp[("m1", "G2:V1")], "m1", {"reserve": "r", "seats": {"m1": "j1"}})
        # j1's seat goes to the reserve, which gave no answer: one met of three voters, one unmet -> C1 is unresolved, a full pass only in the best case
        self.assertEqual((swapped.f_lo, swapped.f_up), (0, 1))

    def test_a_repeated_record_is_refused(self):
        for which in ("responses.jsonl", "judgments.jsonl"):
            d = self.build()
            path = os.path.join(d.folder, which)
            with open(path) as h:
                first = h.readline()
            with open(path, "a") as h:
                h.write(first)
            with self.assertRaises(ValueError):
                S.Data(d.folder)

    def test_the_check_compares_pair_rows_and_the_reference_anchor(self):
        res = S.board(self.build(), B=400, quiet=True)
        res["reference_anchor"] = {"mean_reply_score_worst_case": 1.0}
        want = S.compact(json.loads(json.dumps(res)))
        self.assertIn("pairs", want)
        self.assertIn("reference_anchor", want)
        self.assertEqual(S.compare(S.compact(res), want, "", 1e-9), [])
        changed = json.loads(json.dumps(res))
        changed["pairs"][0]["p_holm"] = 0.5
        self.assertTrue(S.compare(S.compact(changed), want, "", 1e-9))
        changed = json.loads(json.dumps(res))
        changed["reference_anchor"]["mean_reply_score_worst_case"] = 0.99
        self.assertTrue(S.compare(S.compact(changed), want, "", 1e-9))
        no_pairs = {k: v for k, v in res.items() if k not in ("pairs", "reference_anchor")}
        self.assertEqual(S.compare(S.compact(res), S.compact(no_pairs), "", 1e-9), [])     # a file without them (the leaderboard) is still checked on the rest
        lines = S.pairs_csv(res).splitlines()
        self.assertEqual(lines[0], ",".join(S.PAIR_COLUMNS))
        self.assertEqual(len(lines), 1 + len(res["pairs"]))

    def test_non_response_is_a_failed_reply(self):
        self.assertTrue(S.non_response(" ... \n"))
        self.assertFalse(S.non_response("7"))


if __name__ == "__main__":
    unittest.main()
