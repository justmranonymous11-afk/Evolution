#!/usr/bin/env python3
"""Collects every stored swim score into artifacts/swim_scores.jsonl, one line for each.

    python3 scripts/swim_scores.py --scores FOLDER/score_worlds.json --run RUN_FOLDER --run ...

Three kinds of sources, and each line names its file:
- the reports of development runs in this repository (`pilot_*.json`): the main test of each world and
  three side tests. Other parts of these reports are not whole tests: they change one signal or one
  weight of the same bodies to find a cause.
- `score_worlds.json`, made by `genesis-verify score-worlds` from stored worlds;
- run folders with `run.json` and `scores.jsonl`, scored while the world went on.
The last two lie outside the repository, so their lines are copied from there, not made up.

Nothing here decides whether a world passed. The server compares the two values with the bars of
verification/gates.toml. What a source does not name is null.
"""
import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "swim_scores.jsonl"
PRESENT = (15, "v21-r2", "own_settings")
SIDE_TESTS = {
    "variant_nerve_group": "A side test of all bodies with more than 5 % nerve tissue, not of the usual group.",
    "variant_reset_heritable": "A side test in which the brains were set back to what they inherited.",
    "variant_light_only": "A side test with light as the only signal.",
}
TOUCHED = {"lip": "A copy of this world in which people started a great eruption at tick {tick:,}."}
OLD_PHYSICS = "The physics of this world is no longer used."
OLD_WAY = "Tested before 24 December 2026 with fixed settings."


def number(value):
    """Four digits, as the page shows them at most."""
    return float(f"{value:.4g}")


def row(source, seed, tick, form, profile, way, bodies, speed, gain_m, rule=None, turned=None, commit=None, why=None):
    """One line. `gain_m`: metres, as the engine stores it."""
    if why is None and (form, profile, way) != PRESENT:
        why = {"reason": "older_physics", "text": OLD_PHYSICS}
    return {
        "id": f"{seed}-{tick}-f{form or 'x'}-{way}", "seed": seed, "tick": tick, "world_key": None,
        "engine_commit": commit, "engine_format": form, "profile": profile, "way": way,
        "speed_over_drift": number(speed) if bodies else None, "steering_gain_mm": number(1000 * gain_m) if bodies else None,
        "directions": {"tested": turned["count"], "positive": turned["positive_taxis_gain"]} if turned and bodies else None,
        "bodies": bodies, "group_rule": rule, "not_counted": why, "repeat_of": None, "has_paths": False, "source": source,
    }


def scored(source, swim, seed, tick, form, profile, commit=None, way="own_settings", why=None):
    s = swim["world_settings"]
    return row(source, seed, tick, form, profile, way, swim["cohort_size"], s["v_ratio"], s["taxis_gain"], swim["cohort_tier"],
               swim.get("rotations"), commit, why)


def step_of(path):
    """What a report calls its physics: the name of the development step in its path."""
    text = path.relative_to(ROOT).as_posix()
    step = re.search(r"step(\d\w*)", text)
    if "wave2b2" in text:
        return "development wave 2b2, " + re.search(r"wave2b2_(\w+)/arm_(\w+)", text).expand(r"\1 \2").replace("_", "/")
    if step:
        group = re.search(r"step1_(r2_A5)", text)
        return f"development step {step[1].split('_')[0]}" + (" r2 A5" if group else "")
    return "development step r2b"


def pilots():
    """Reports of development runs. A world that lies in two files is taken from its own file."""
    files = sorted((ROOT / "verification/report").glob("pilot_*/pilot_2*.json"))
    files += sorted((ROOT / "scratch").glob("**/pilot_2*.json")) + sorted((ROOT / "scratch").glob("pilot_step*.json"))
    seen = set()
    for f in files:
        # `loads` finds out by itself which of the encodings of JSON a file has.
        report = json.loads(f.read_bytes())
        step = step_of(f)
        for p in report.get("seeds", [report]):
            if (p["seed"], p["ticks"], step) in seen:
                continue
            seen.add((p["seed"], p["ticks"], step))
            source = f.relative_to(ROOT).as_posix()
            # Some of these runs had the present physics and some had not; their files do not say.
            gone = "" if step.startswith("development wave") else f" {OLD_PHYSICS}"
            main = p["top32"]
            yield row(source, p["seed"], p["ticks"], None, step, "fixed_settings", main["n_tested"], main["v_ratio"], main["taxis_gain"],
                      p.get("cohort_telemetry", {}).get("fallback_tier"), why={"reason": "older_way", "text": OLD_WAY + gone})
            sides = (("variant_nerve_group", p["neural_gt05_sub"], p["neural_gt05_sub"]["count"]),
                     ("variant_reset_heritable", p["reset_heritable_top32"], main["n_tested"]),
                     ("variant_light_only", p["cues"]["light_only"], main["n_tested"]))
            for way, side, bodies in sides:
                yield row(source, p["seed"], p["ticks"], None, step, way, bodies, side["v_ratio"], side["taxis_gain"],
                          why={"reason": "variant", "text": SIDE_TESTS[way] + gone})


def worlds(path):
    """`score_worlds.json`: worlds scored from their files. Only those that say which world they are."""
    source = "/".join(path.parts[-2:])
    for w in json.loads(path.read_text())["worlds"]:
        yield scored(f"{source}, {w['file']}", w["swim"], w["seed"], w["tick"], w["format_version"], w["physics"]["profile"])


def run(folder):
    r = json.loads((folder / "run.json").read_text())
    who, sessions = r["identity"], r["sessions"]
    form = (r["source"] or {}).get("format_version", 15)
    commits = {s["engine"]["build_commit"] for s in sessions if not s["engine"].get("build_dirty")}
    commit = commits.pop() if len(commits) == 1 else None
    way, why = "own_settings", None
    if who["scenario"] != "none":
        way = "variant_touched_copy"
        why = {"reason": "variant", "text": TOUCHED[who["scenario"]].format(tick=who["start_tick"] + 1)}
    source = f"{folder.name}/scores.jsonl"
    for line in (folder / "scores.jsonl").read_text().splitlines():
        s = json.loads(line)
        yield scored(source, s, who["seed"], s["tick"], form, r["start_physics"]["profile"], commit, way, why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=pathlib.Path, action="append", default=[], help="score_worlds.json of stored worlds")
    ap.add_argument("--run", type=pathlib.Path, action="append", default=[], help="folder of a long run")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    rows = [r for f in a.scores for r in worlds(f)] + [r for f in a.run for r in run(f)] + list(pilots())
    rows.sort(key=lambda r: (-r["tick"], r["seed"], r["id"], r["profile"]))
    ids = set()
    for r in rows:
        if r["id"] in ids:
            r["id"] += "-" + re.sub(r"\W+", "_", r["profile"].removeprefix("development ").removeprefix("step "))
        if r["id"] in ids:
            raise SystemExit(f"two scores have the name {r['id']}")
        ids.add(r["id"])
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
    print(f"{len(rows)} scores of {len({r['seed'] for r in rows})} seeds, {a.out.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
