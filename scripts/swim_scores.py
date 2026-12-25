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

A test counts when the world has the present physics and was tested in the present way. The mutation rate
belongs to the physics: a world with the settings of the present profile and another rate is neither a
world of the present physics nor one of an older one. Its rows are kept as a variant and say so in words.

A run that began with the same state and the same settings as another one computes the same world again.
Its rows name the row they repeat, and this script stops when the two do not agree.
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
# The chance that a newborn has a mutation, in the present profile. Ultraviolet light raises it.
MUTATION_RATE = 0.05
OTHER_RATE = "The chance that a newborn has a mutation is {rate:.3g} % in this world. In the present physics it is {present:.3g} %."
TOUCHED = {"lip": "A copy of this world in which people started a great eruption at tick {tick:,}."}
OLD_PHYSICS = "The physics of this world is no longer used."
OLD_WAY = "Tested before 24 December 2026 with fixed settings."


def number(value):
    """Four digits, as the page shows them at most."""
    return float(f"{value:.4g}")


def row(source, seed, tick, form, profile, way, bodies, speed, gain_m, rule=None, turned=None, commit=None, why=None, rate=None):
    """One line. `gain_m`: metres, as the engine stores it. `rate`: the mutation rate of the world."""
    if why is None and (form, profile, way) != PRESENT:
        why = {"reason": "older_physics", "text": OLD_PHYSICS}
    return {
        "id": f"{seed}-{tick}-f{form or 'x'}-{way}", "seed": seed, "tick": tick, "world_key": None,
        "engine_commit": commit, "engine_format": form, "profile": profile, "mutation_rate": rate, "way": way,
        "speed_over_drift": number(speed) if bodies else None, "steering_gain_mm": number(1000 * gain_m) if bodies else None,
        "directions": {"tested": turned["count"], "positive": turned["positive_taxis_gain"]} if turned and bodies else None,
        "bodies": bodies, "group_rule": rule, "not_counted": why, "repeat_of": None, "has_paths": False, "source": source,
    }


def scored(source, swim, seed, tick, form, profile, commit=None, way="own_settings", why=None, rate=None):
    s = swim["world_settings"]
    return row(source, seed, tick, form, profile, way, swim["cohort_size"], s["v_ratio"], s["taxis_gain"], swim["cohort_tier"],
               swim.get("rotations"), commit, why, rate)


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
            rate = p.get("mutation_rate", report.get("config", {}).get("mutation_rate"))
            main = p["top32"]
            yield row(source, p["seed"], p["ticks"], None, step, "fixed_settings", main["n_tested"], main["v_ratio"], main["taxis_gain"],
                      p.get("cohort_telemetry", {}).get("fallback_tier"), why={"reason": "older_way", "text": OLD_WAY + gone}, rate=rate)
            sides = (("variant_nerve_group", p["neural_gt05_sub"], p["neural_gt05_sub"]["count"]),
                     ("variant_reset_heritable", p["reset_heritable_top32"], main["n_tested"]),
                     ("variant_light_only", p["cues"]["light_only"], main["n_tested"]))
            for way, side, bodies in sides:
                yield row(source, p["seed"], p["ticks"], None, step, way, bodies, side["v_ratio"], side["taxis_gain"],
                          why={"reason": "variant", "text": SIDE_TESTS[way] + gone}, rate=rate)


def worlds(path):
    """`score_worlds.json`: worlds scored from their files. Only those that say which world they are."""
    source = "/".join(path.parts[-2:])
    for w in json.loads(path.read_text())["worlds"]:
        physics = w["physics"]
        yield scored(f"{source}, {w['file']}", w["swim"], w["seed"], w["tick"], w["format_version"], physics["profile"],
                     rate=physics["switches"].get("mutation_rate"))


def commit_at(sessions, tick):
    """The commit that computed a world up to this tick. None when more than one did, or a program built from changed files."""
    engines = [s["engine"] for s in sessions if s["from_tick"] < tick]
    commits = {None if e.get("build_dirty") else e["build_commit"] for e in engines}
    return commits.pop() if len(commits) == 1 else None


def run(folder):
    r = json.loads((folder / "run.json").read_text())
    who, physics = r["identity"], r["start_physics"]
    form = (r["source"] or {}).get("format_version", 15)
    profile, rate = physics["profile"], physics["switches"]["mutation_rate"]
    way, why = "own_settings", None
    if who["scenario"] != "none":
        way = "variant_touched_copy"
        why = {"reason": "variant", "text": TOUCHED[who["scenario"]].format(tick=who["start_tick"] + 1)}
    if rate != MUTATION_RATE:
        if who.get("mutation_rate") != rate or way != "own_settings":
            raise SystemExit(f"{folder}: a mutation rate of {rate} that nobody asked for, or in a touched copy")
        # The settings of a profile and another rate have no name of their own.
        profile, way = f"{who['profile']} with mutation rate {rate}", "variant_mutation_rate"
        why = {"reason": "variant", "text": OTHER_RATE.format(rate=100 * rate, present=100 * MUTATION_RATE)}
    source = f"{folder.name}/scores.jsonl"
    rows = [json.loads(line) for line in (folder / "scores.jsonl").read_text().splitlines()]
    return [scored(source, s, who["seed"], s["tick"], form, profile, commit_at(r["sessions"], s["tick"]), way, why, rate) for s in rows]


def repeated(runs):
    """The rows of all runs. A run that is another one again gets rows that name those they repeat."""
    first = {}
    for folder in runs:
        r = json.loads((folder / "run.json").read_text())
        who, rows = r["identity"], run(folder)
        # The state holds the seed and every setting.
        same = first.setdefault((who["start_state_blake3"], who["scenario"]), {x["tick"]: x for x in rows})
        for x in rows:
            if same.get(x["tick"]) is x:
                yield x
                continue
            what = same.get(x["tick"])
            told = ("speed_over_drift", "steering_gain_mm", "directions", "bodies", "group_rule", "mutation_rate")
            if what is None or any(x[k] != what[k] for k in told):
                raise SystemExit(f"{folder}: tick {x['tick']} is not what {what and what['source']} has, though both began alike")
            yield {**x, "id": f"{x['id']}-repeat", "repeat_of": x["id"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=pathlib.Path, action="append", default=[], help="score_worlds.json of stored worlds")
    ap.add_argument("--run", type=pathlib.Path, action="append", default=[], help="folder of a long run")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    rows = [r for f in a.scores for r in worlds(f)] + list(repeated(a.run)) + list(pilots())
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
