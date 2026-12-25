"""Tests of the draws in scripts/check_log.py: python3 -m unittest discover -s scripts/tests

world-server has the tests on whole logs, with chain and words; these need no build."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_log  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / "web-client/test/fixtures/observatory"


def hashed(text):
    return check_log.blake3(text.encode()).hex()


def lot(seq, secret, ended=None):
    return {"seq": seq, "kind": "lot", "tick": None, "data": {"day_utc": "2026-12-25", "secret_hash": hashed(secret), "ended": ended}}


def watch(seq, tick, secret, secret_seq, among=8192):
    value = hashed(f"{secret}|{seq}|{tick}")[:16]
    return {"seq": seq, "kind": "watch", "tick": tick, "data": {
        "stage": "opened", "candidates": among, "secret_seq": secret_seq, "value": value, "index": int(value, 16) % among}}


def check(*entries):
    faults = check_log.Faults()
    return check_log.check_draws({e["seq"]: e for e in entries}, faults), list(faults)


class Draws(unittest.TestCase):
    def test_a_log_from_before_there_were_secrets_has_no_fault(self):
        before = {"seq": 1, "kind": "watch", "tick": 9, "data": {"stage": "opened", "number": 1}}
        self.assertEqual(check(before), ((0, 0, 0, 1), []))
        # It goes on with a newer server.
        self.assertEqual(check(before, lot(2, "a"), watch(3, 9, "a", 2)), ((0, 1, 0, 1), []))

    def test_the_draws_of_a_day_are_checked_when_its_secret_is_out(self):
        day = [lot(1, "a"), watch(2, 9, "a", 1), watch(3, 77, "a", 1, 5)]
        self.assertEqual(check(*day), ((0, 2, 0, 0), []))
        over = lot(4, "b", {"seq": 1, "day_utc": "2026-12-25", "secret": "a"})
        self.assertEqual(check(*day, over, watch(5, 80, "b", 4)), ((2, 1, 0, 0), []))
        lost = lot(4, "b", {"seq": 1, "day_utc": "2026-12-25", "secret": None})
        self.assertEqual(check(*day, lost), ((0, 0, 2, 0), []))

    def test_a_draw_that_does_not_follow_is_named(self):
        over = lot(4, "b", {"seq": 1, "day_utc": "2026-12-25", "secret": "a"})
        chosen = watch(2, 9, "a", 1)
        chosen["data"]["index"] += 1
        self.assertEqual([seq for seq, _ in check(lot(1, "a"), chosen, over)[1]], [2])
        self.assertEqual([seq for seq, _ in check(lot(1, "a"), watch(2, 9, "other", 1), over)[1]], [2])
        self.assertEqual([seq for seq, _ in check(lot(1, "a"), watch(2, 9, "a", 3), over)[1]], [2])
        wrong = lot(4, "b", {"seq": 1, "day_utc": "2026-12-25", "secret": "c"})
        self.assertEqual([seq for seq, _ in check(lot(1, "a"), watch(2, 9, "a", 1), wrong)[1]], [4])
        self.assertEqual([seq for seq, _ in check(lot(1, "a"), lot(4, "b"))[1]], [4])

    def test_the_example_of_the_contract_follows_the_rule(self):
        def answer(name):
            return json.loads((EXAMPLES / f"{name}.json").read_text())["answer"]

        ended = answer("log.lots")["entries"][0]["data"]["ended"]
        for name in ("watch.opened", "watch.opened_in_place"):
            draw = answer(name)["draw"]
            self.assertEqual((ended["seq"], hashed(ended["secret"])), (draw["secret_seq"], draw["secret_hash"]))
            value = hashed(f"{ended['secret']}|{draw['seq']}|{draw['tick']}")[:16]
            self.assertEqual((draw["value"], draw["index"]), (value, int(value, 16) % draw["candidates"]))


if __name__ == "__main__":
    unittest.main()
