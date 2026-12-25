#!/usr/bin/env python3
"""Checks a people log without the server: does the chain hold, and is everything as it was written?

    python3 scripts/check_log.py people.sqlite
    python3 scripts/check_log.py people.sqlite --contains HASH --record canonical.record.sqlite

- Every entry must hold the hash of the one before it and its own. A changed, missing or added entry
  shows, and the first one that does not fit is named.
- Words lie apart from the entries. Those that are still there must be the ones that were hashed.
  Hidden and deleted words are no fault: the entry keeps their hash.
- Every specimen and every stored way of a watch must have the digest that its entry names, and the
  numbers of a watch must follow from its way.
- The lot of the watches is drawn with a secret for each day. Its hash comes into the log when the day
  begins, the secret itself with the entry of the next day. From then on every draw of that day must
  follow from the secret, the number of its entry and its tick. The draws of a day that is not over
  cannot be checked yet, and those from before there were secrets follow from entry and tick alone, which
  the log does not say. Which body has the drawn place needs the world at that tick.
- `--contains`: a hash that somebody noted earlier must still be in the log. A log that was written anew
  from the start, or whose newest entries were cut off, holds in itself: only this shows it.
- `--record`: the family record of the world. Parents, birth and genes of the specimens must agree, and
  what the collection says about their descendants is counted again.

It only reads, also while the server runs, and holds nothing up: it takes all rows at once and
computes afterwards. The end of the log lies in the file with the ending -wal while the server runs, so
copy that one too. Exit code 1 when something does not fit. Only the standard
library is needed; the module `blake3` is used when it is there.
"""
import argparse
import json
import math
import pathlib
import sqlite3
import struct
import sys

FIRST = b"genesis log 1"
COLUMNS = ("seq", "utc", "kind", "world_key", "tick", "cell", "organism", "body", "text_hash", "author", "prev", "hash")
NAMED = 20

# ------------------------------------------------------------------ BLAKE3

IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
ORDER = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START, CHUNK_END, PARENT, ROOT_NODE = 1, 2, 4, 8


def compress(cv, block, counter, size, flags):
    m = list(struct.unpack("<16I", block.ljust(64, b"\0")))
    v = [*cv, *IV[:4], counter & 0xFFFFFFFF, counter >> 32, size, flags]

    def mix(a, b, c, d, x, y):
        for add, r1, r2 in ((x, 16, 12), (y, 8, 7)):
            v[a] = (v[a] + v[b] + add) & 0xFFFFFFFF
            t = v[d] ^ v[a]
            v[d] = (t >> r1 | t << 32 - r1) & 0xFFFFFFFF
            v[c] = (v[c] + v[d]) & 0xFFFFFFFF
            t = v[b] ^ v[c]
            v[b] = (t >> r2 | t << 32 - r2) & 0xFFFFFFFF

    for turn in range(7):
        for i in range(4):
            mix(i, 4 + i, 8 + i, 12 + i, m[2 * i], m[2 * i + 1])
        for i in range(4):
            mix(i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, m[8 + 2 * i], m[9 + 2 * i])
        if turn < 6:
            m = [m[k] for k in ORDER]
    return [v[i] ^ v[i + 8] for i in range(8)]


def own_blake3(data):
    """The 32 bytes of the hash, without any module. About 60 kB a second."""
    def chunk(k):
        part, cv = data[1024 * k:1024 * (k + 1)], IV
        blocks = [part[i:i + 64] for i in range(0, len(part), 64)] or [b""]
        for i, b in enumerate(blocks[:-1]):
            cv = compress(cv, b, k, 64, CHUNK_START if i == 0 else 0)
        return cv, blocks[-1], k, len(blocks[-1]), (CHUNK_START if len(blocks) == 1 else 0) | CHUNK_END

    def tree(first, count):
        if count == 1:
            return chunk(first)
        left = 1 << (count - 1).bit_length() - 1
        block = b"".join(struct.pack("<8I", *compress(*tree(a, n))) for a, n in ((first, left), (first + left, count - left)))
        return IV, block, 0, 64, PARENT

    cv, block, counter, size, flags = tree(0, max(1, math.ceil(len(data) / 1024)))
    return struct.pack("<8I", *compress(cv, block, counter, size, flags | ROOT_NODE))


try:
    import blake3 as module

    def blake3(data):
        return module.blake3(data).digest()
except ImportError:
    blake3 = own_blake3


def canonical(value):
    """JSON with sorted keys and no spaces, UTF-8: the only form that is ever hashed."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


# ------------------------------------------------------------------ the checks

class Faults(list):
    def add(self, seq, text):
        self.append((seq, text))


def shown(value):
    return value.hex() if isinstance(value, bytes) else value


def read(path):
    """All rows of the log at one moment. A reader that stays would keep deleted words in the journal."""
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.execute("BEGIN")
    rows = {
        "entry": db.execute(f"SELECT {','.join(COLUMNS)} FROM entry ORDER BY seq").fetchall(),
        "words": db.execute("SELECT hash,salt,value,state FROM words").fetchall(),
        "specimen": db.execute("SELECT number,seq,world_key,organism,birth_tick,digest,data FROM specimen ORDER BY number").fetchall(),
        "track": db.execute("SELECT seq,data FROM track").fetchall(),
        "standing": db.execute("SELECT number,state,living,dormant,at_tick,line_ended FROM standing").fetchall(),
    }
    db.close()
    return rows


def as_dict(text):
    """What a stored JSON object says, or nothing when it is none."""
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        value = None
    return value if isinstance(value, dict) else {}


def fits(hashed, *parts):
    """Whether a hash is that of the parts. A part of another type than it should have fits nothing."""
    try:
        return blake3(b"".join(p.encode() if isinstance(p, str) else p for p in parts)) == hashed
    except (TypeError, UnicodeEncodeError):
        return False


def check_entries(rows, faults):
    """The chain. Returns the entries by number and the newest hash."""
    entries, prev, last = {}, blake3(FIRST), 0
    for row in rows:
        e = dict(zip(COLUMNS, row))
        seq = e["seq"]
        if seq != last + 1:
            faults.add(seq, f"entries {last + 1} to {seq - 1} are missing before it" if seq > last + 1 else "its number is wrong")
        if e["prev"] != prev:
            faults.add(seq, "it does not hold the hash of the entry before it")
        hashed = {k: shown(v) for k, v in e.items() if k != "hash"}
        if not fits(e["hash"], e["prev"], canonical(hashed)):
            faults.add(seq, "its content is not what was hashed")
        e["data"] = as_dict(e["body"])
        if not e["data"] and e["body"] != "{}":
            faults.add(seq, "its body cannot be read")
        entries[seq], prev, last = e, e["hash"], seq
    return entries, prev


def check_words(rows, entries, faults):
    states, there = {}, set()
    by_hash = {e["text_hash"]: seq for seq, e in entries.items() if e["text_hash"] is not None}
    for key, salt, value, state in rows:
        there.add(key)
        states[state] = states.get(state, 0) + 1
        seq = by_hash.get(key)
        if seq is None:
            faults.add(0, f"words {str(shown(key))[:16]} belong to no entry")
        elif state == "deleted" or value is None and salt is None:
            if state != "deleted":
                faults.add(seq, f"its words are gone, but they are said to be {state}")
            elif value is not None or salt is not None:
                faults.add(seq, "its words are said to be deleted, but something of them is there")
        elif state not in ("waiting", "shown", "hidden"):
            faults.add(seq, f"its words are in no known state: {state}")
        elif not fits(key, salt, value):
            faults.add(seq, "its words are not those that were hashed")
    for key, seq in by_hash.items():
        if key not in there:
            faults.add(seq, "its words are missing without a trace")
    return states


def check_specimens(rows, entries, faults):
    kept = {seq for seq, e in entries.items() if e["kind"] == "specimen"}
    for number, seq, key, organism, birth_tick, digest, data in rows:
        e, own = entries.get(seq, {}), as_dict(data)
        named = e.get("data", {})
        if not fits(digest, data) or named.get("digest") != shown(digest) or named.get("number") != number:
            faults.add(seq, f"specimen {number} is not what was kept")
        elif [key, organism, birth_tick] != [own.get("world_key"), own.get("organism"), own.get("birth_tick")] \
                or [key, organism, own.get("tick")] != [e["world_key"], e["organism"], e["tick"]]:
            faults.add(seq, f"specimen {number} is said to be another body than the one that was kept")
        if seq not in kept:
            faults.add(seq, f"specimen {number} was kept by no entry")
        kept.discard(seq)
    for seq in kept:
        faults.add(seq, "its specimen is missing")


def check_watches(rows, entries, faults):
    """The stored way of each answered watch: points of seven whole numbers, in hundredths of a millimetre."""
    ways = dict(rows)
    for seq, e in entries.items():
        d = e["data"]
        if e["kind"] != "watch" or d.get("stage") != "answered":
            continue
        opened = entries.get(d.get("opened_seq"), {})
        if opened.get("organism") != e["organism"] or opened.get("data", {}).get("number") != d.get("number"):
            faults.add(seq, "it answers a watch of another body")
        way = ways.pop(d.get("opened_seq"), None)
        if way is None and d.get("track") is None:
            continue
        if not isinstance(way, bytes) or blake3(way).hex() != d.get("track"):
            faults.add(seq, "the stored way is not the one that was measured")
        else:
            last = struct.unpack("<7i", way[-28:])
            if [last[5] / 100, last[6] / 100, last[2] / 100] != [d.get("own_mm"), d.get("water_mm"), d.get("rose_mm")]:
                faults.add(seq, "its numbers do not follow from the stored way")
    for seq in ways:
        faults.add(seq, "a way is stored for a watch without an answer")


def check_draws(entries, faults):
    """The lot of each day. Returns how many draws fit, cannot be checked yet, lost their secret, and had none."""
    lot, open_ones, fit, lost, old = None, [], 0, 0, 0
    for seq, e in entries.items():
        d = e["data"]
        if e["kind"] == "watch" and d.get("stage") == "opened":
            if d.get("secret_seq") is None:
                old += 1
                continue
            if lot is None or d["secret_seq"] != lot["seq"]:
                faults.add(seq, "it was not drawn with the secret of its day")
            open_ones.append(e)
        if e["kind"] != "lot":
            continue
        ended = d.get("ended")
        if (lot and lot["seq"]) != (ended["seq"] if isinstance(ended, dict) else ended):
            faults.add(seq, "it does not end the day before")
        elif lot and ended.get("secret") is None:
            lost += len(open_ones)
        elif lot and not fits(bytes_of(lot["data"].get("secret_hash")), ended["secret"]):
            faults.add(seq, "this secret is not the one whose hash is in the log")
        else:
            for w in open_ones:
                value = blake3(f"{ended['secret']}|{w['seq']}|{w['tick']}".encode()).hex()[:16]
                said = w["data"]
                if [said.get("value"), said.get("index")] != [value, int(value, 16) % max(1, said.get("candidates") or 0)]:
                    faults.add(w["seq"], "its draw does not follow from the secret of the day")
                else:
                    fit += 1
        lot, open_ones = e, []
    return fit, len(open_ones), lost, old


def bytes_of(digits):
    try:
        return bytes.fromhex(digits)
    except (TypeError, ValueError):
        return None


def check_births(rows, record, faults):
    """Specimens against the family record, and what the collection says became of them."""
    db = sqlite3.connect(f"{record.resolve().as_uri()}?mode=ro", uri=True)
    db.execute("BEGIN")
    keys = dict(db.execute("SELECT key,id FROM world"))
    standing = {number: rest for number, *rest in rows["standing"]}
    n = 0
    for number, seq, key, organism, birth_tick, _, data in rows["specimen"]:
        if key not in keys:
            continue
        n += 1
        s, world = as_dict(data), keys[key]
        b = db.execute("SELECT first_parent,second_parent,tick,generation,genes FROM births WHERE world=? AND id=?",
                       (world, organism)).fetchone()
        if b is None:
            faults.add(seq, f"specimen {number} is not in the family record")
        elif (s.get("parent"), s.get("second_parent"), birth_tick, s.get("generation")) != b[:4]:
            faults.add(seq, f"specimen {number} has other parents or another birth in the family record")
        elif s.get("genome_hash") != f"{b[4] & (1 << 64) - 1:016x}" and not s.get("genes_changed_since_birth"):
            faults.add(seq, f"specimen {number} has other genes in the family record")
        if number in standing:
            said = standing[number]
            counted = descendants(db, world, organism, said[3])
            if counted is not None and [*counted, said[3], int(counted[0] == "dead" and counted[1] + counted[2] == 0)] != said:
                faults.add(seq, f"specimen {number}: the collection says {said[0]}, {said[1]} living and {said[2]} dormant at tick "
                                f"{said[3]}, the family record {counted[0]}, {counted[1]} and {counted[2]}")
    db.close()
    return n


def descendants(db, world, organism, tick):
    """State, living and dormant descendants through both parents in the copy of `tick`, if that is on record."""
    if db.execute("SELECT 1 FROM copies WHERE world=? AND tick=?", (world, tick)).fetchone() is None:
        return None
    family = {organism}
    for child, a, b in db.execute("SELECT id,first_parent,second_parent FROM births WHERE world=? AND id>? AND tick<=? ORDER BY id",
                                  (world, organism, tick)):
        if a in family or b in family:
            family.add(child)
    awake = {i for i, in db.execute("SELECT id FROM bodies WHERE world=? AND tick=?", (world, tick))}
    rests = {i for i, in db.execute("SELECT id FROM dormant WHERE world=? AND since<=? AND last_copy>=?", (world, tick, tick))} - awake
    state = "awake" if organism in awake else "dormant" if organism in rests else "dead"
    family.remove(organism)
    return state, len(family & awake), len(family & rests)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=pathlib.Path, help="people.sqlite")
    ap.add_argument("--contains", metavar="HASH", help="a hash of this log that was noted earlier")
    ap.add_argument("--record", type=pathlib.Path, help="family record of the world (*.record.sqlite)")
    a = ap.parse_args()
    if not a.log.is_file():
        raise SystemExit(f"{a.log} is not there")
    rows = read(a.log)
    faults = Faults()
    entries, newest = check_entries(rows["entry"], faults)
    states = check_words(rows["words"], entries, faults)
    check_specimens(rows["specimen"], entries, faults)
    check_watches(rows["track"], entries, faults)
    fit, waiting, lost, old = check_draws(entries, faults)
    compared = check_births(rows, a.record, faults) if a.record else None
    if a.contains and a.contains.lower() not in {shown(e["hash"]) for e in entries.values()}:
        faults.add(0, f"the hash {a.contains} is not in this log any more")

    print(f"{len(entries)} entries, {len(rows['specimen'])} specimens, words: " + (", ".join(f"{n} {s}" for s, n in sorted(states.items())) or "none"))
    more = [(waiting, "of a day that is not over cannot be checked yet"), (lost, "cannot be checked: their secret is lost"),
            (old, "are from before there were secrets")]
    if fit or any(n for n, _ in more):
        print(f"{fit} draws checked" + "".join(f", {n} {text}" for n, text in more if n))
    if compared is not None:
        print(f"{compared} specimens compared with the family record")
    print(f"newest hash {shown(newest)}")
    if not a.contains:
        print("Note this hash: only with it can --contains show later that no entry was cut off.")
    faults.sort(key=str)
    faults.sort(key=lambda f: f[0] if isinstance(f[0], int) else 0)
    for seq, text in faults[:NAMED]:
        print(f"entry {seq}: {text}" if seq else text)
    if len(faults) > NAMED:
        print(f"and {len(faults) - NAMED} more")
    print("The log does not hold." if faults else "The log holds.")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
