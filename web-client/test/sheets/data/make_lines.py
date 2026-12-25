#!/usr/bin/env python3
"""Whole lines with every stored body on them, read from a history file, for the tests and the test page.

    python3 test/sheets/data/make_lines.py <history.sqlite> <out.json> [--id N] [--commit HASH]

The answers are made by the functions of scripts/contract_fixtures.py, so they have the shape of the
contract. Without --id it takes the body whose line shows the most parts in the stored copies.
"""
import argparse
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4] / "scripts"))
import contract_fixtures as cf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("history")
ap.add_argument("out")
ap.add_argument("--id", type=int)
ap.add_argument("--commit", default="89dd04166a0dca1661092fdbf4f7d7a3548350e7")
a = ap.parse_args()


def parts_of(w, ident):
    """How much there is to see on the first line: different bodies in the stored copies, then their parts."""
    seen, at, until = [], ident, w.head + 1
    while at in w.rows:
        birth = w.rows[at][3]
        for tick, c in w.copies.items():
            if birth <= tick < until and at in c["awake"]:
                seen.append((at, c["awake"][at]["nodes"]))
        until, at = birth, w.rows[at][1]
    return len({i for i, _ in seen}) * 1000 + len({k for _, k in seen}) * 100 + sum(k for _, k in seen)


with tempfile.TemporaryDirectory() as folder:
    w = cf.World(cf.zstd(), a.history, folder, a.commit)
    newest = max(w.copies)
    ident = a.id or max(w.copies[newest]["awake"], key=lambda i: parts_of(w, i))
    out = {"_source": {"file": pathlib.Path(a.history).name, "tick": w.head, "copies": sorted(w.copies),
                       "note": "read from a real history file by make_lines.py; nothing in it is made up"},
           "lines": {}, "portraits": {}, "fates": {}}
    for follow in ("first", "second"):
        line = cf.line_of(w, ident, w.head, follow)
        out["lines"][follow] = line
        for s in line["steps"]:
            for c in s["copies"]:
                out["portraits"][f"{c['tick']}/{s['id']}"] = cf.portrait_of(w, s["id"], c["tick"])
    text = json.dumps(out, separators=(",", ":"))
    pathlib.Path(a.out).write_text(text + "\n")
    print(ident, {f: [(c["tick"], s["id"], c["nodes"]) for s in l["steps"] for c in s["copies"]] for f, l in out["lines"].items()},
          {f: l["steps_back"] for f, l in out["lines"].items()}, len(text))
