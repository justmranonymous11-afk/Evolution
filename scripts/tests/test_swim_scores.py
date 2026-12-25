"""Tests of scripts/swim_scores.py: python3 -m unittest discover -s scripts/tests"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import swim_scores  # noqa: E402

COMMIT = "89dd04166a0dca1661092fdbf4f7d7a3548350e7"


class Runs(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def run_of(self, name, speeds, rate=0.05, asked=None, start="aa", scenario="none", sessions=((0, False),)):
        """A run folder with one score for each of `speeds`, every 20,000 ticks."""
        folder = Path(self.folder.name) / name
        folder.mkdir()
        identity = {"seed": 7, "profile": "v21-r2", "scenario": scenario, "start_tick": 0, "start_state_blake3": start}
        if asked is not None:
            identity["mutation_rate"] = asked
        engines = [{"from_tick": tick, "engine": {"build_commit": COMMIT, "build_dirty": dirty}} for tick, dirty in sessions]
        physics = {"profile": "v21-r2" if rate == 0.05 else "custom", "switches": {"mutation_rate": rate}}
        (folder / "run.json").write_text(json.dumps({"identity": identity, "source": None, "start_physics": physics, "sessions": engines}))
        (folder / "scores.jsonl").write_text("".join(json.dumps({
            "tick": 20000 * (k + 1), "cohort_size": 32, "cohort_tier": 1, "rotations": {"count": 8, "positive_taxis_gain": 3},
            "world_settings": {"v_ratio": speed, "taxis_gain": 0.001}}) + "\n" for k, speed in enumerate(speeds)))
        return folder

    def rows(self, *folders):
        return list(swim_scores.repeated(folders))

    def test_a_world_of_the_present_physics_counts(self):
        [row] = self.rows(self.run_of("a", [0.3]))
        self.assertEqual((row["not_counted"], row["mutation_rate"], row["way"], row["repeat_of"]), (None, 0.05, "own_settings", None))

    def test_another_mutation_rate_is_a_variant_and_said_in_words(self):
        [row] = self.rows(self.run_of("fast", [0.3], 0.2, 0.2))
        self.assertEqual((row["mutation_rate"], row["way"], row["profile"]), (0.2, "variant_mutation_rate", "v21-r2 with mutation rate 0.2"))
        self.assertEqual(row["not_counted"], {"reason": "variant", "text":
            "The chance that a newborn has a mutation is 20 % in this world. In the present physics it is 5 %."})
        # Nobody asked for this rate, so something is wrong with the run.
        with self.assertRaises(SystemExit):
            self.rows(self.run_of("odd", [0.3], 0.2))

    def test_the_same_world_again_is_a_repeat(self):
        first, again = self.run_of("first", [0.1, 0.2, 0.3]), self.run_of("again", [0.1, 0.2])
        rows = self.rows(first, again)
        self.assertEqual([r["repeat_of"] for r in rows], [None] * 3 + [r["id"] for r in rows[:2]])
        self.assertEqual(len({r["id"] for r in rows}), 5)
        # Another beginning is another world, whatever its seed.
        self.assertEqual([r["repeat_of"] for r in self.rows(first, self.run_of("other", [0.1], start="bb"))], [None] * 4)
        with self.assertRaises(SystemExit):
            self.rows(first, self.run_of("unlike", [0.1, 0.25]))
        # Where it goes further than the first one, it repeats nothing.
        self.assertEqual([r["repeat_of"] is None for r in self.rows(again, first)], [True, True, False, False, True])

    def test_a_commit_is_named_only_when_one_unchanged_program_did_it_all(self):
        clean = self.run_of("clean", [0.1, 0.2], sessions=((0, False), (20000, True)))
        self.assertEqual([r["engine_commit"] for r in self.rows(clean)], [COMMIT, None])


if __name__ == "__main__":
    unittest.main()
