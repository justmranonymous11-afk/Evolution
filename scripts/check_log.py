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
- `--contains`: a hash that somebody noted earlier must still be in the log. A log that was written anew
  from the start holds in itself, but not this.
- `--record`: the family record of the world. Parents, birth and genes of the specimens must agree.

It only reads, also while the server runs. Exit code 1 when something does not fit. Only the standard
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


def check_entries(db, faults):
    """The chain. Returns the entries by number and the newest hash."""
    entries, prev, last = {}, blake3(FIRST), 0
    for row in db.execute(f"SELECT {','.join(COLUMNS)} FROM entry ORDER BY seq"):
        e = dict(zip(COLUMNS, row))
        seq = e["seq"]
        if seq != last + 1:
            faults.add(seq, f"entries {last + 1} to {seq - 1} are missing before it" if seq > last + 1 else "its number is wrong")
        if e["prev"] != prev:
            faults.add(seq, "it does not hold the hash of the entry before it")
        hashed = {k: shown(v) for k, v in e.items() if k != "hash"}
        if blake3(e["prev"] + canonical(hashed)) != e["hash"]:
            faults.add(seq, "its content is not what was hashed")
        try:
            e["data"] = json.loads(e["body"])
        except ValueError:
            e["data"] = None
        if not isinstance(e["data"], dict):
            faults.add(seq, "its body cannot be read")
            e["data"] = {}
        entries[seq], prev, last = e, e["hash"], seq
    return entries, prev


def check_words(db, entries, faults):
    states, words = {}, {}
    for key, salt, value, state in db.execute("SELECT hash,salt,value,state FROM words"):
        words[key] = state
        states[state] = states.get(state, 0) + 1
    by_hash = {e["text_hash"]: seq for seq, e in entries.items() if e["text_hash"] is not None}
    for key, salt, value, state in db.execute("SELECT hash,salt,value,state FROM words"):
        seq = by_hash.get(key)
        if seq is None:
            faults.add(0, f"words {key.hex()[:16]} belong to no entry")
        elif value is None:
            if state != "deleted":
                faults.add(seq, f"its words are gone, but they are said to be {state}")
        elif blake3(salt + value.encode()) != key:
            faults.add(seq, "its words are not those that were hashed")
    for key, seq in by_hash.items():
        if key not in words:
            faults.add(seq, "its words are missing without a trace")
    return states


def check_specimens(db, entries, faults):
    n = 0
    for number, seq, digest, data in db.execute("SELECT number,seq,digest,data FROM specimen ORDER BY number"):
        n += 1
        named = entries.get(seq, {}).get("data", {})
        if blake3(data.encode()) != digest or named.get("digest") != digest.hex() or named.get("number") != number:
            faults.add(seq, f"specimen {number} is not what was kept")
    kept = sum(e["kind"] == "specimen" for e in entries.values())
    if n != kept:
        faults.add(0, f"{kept} specimens were kept, but {n} are there")
    return n


def check_watches(db, entries, faults):
    """The stored way of each answered watch: points of seven whole numbers, in hundredths of a millimetre."""
    ways = dict(db.execute("SELECT seq,data FROM track"))
    for seq, e in entries.items():
        d = e["data"]
        if e["kind"] != "watch" or d.get("stage") != "answered":
            continue
        opened = entries.get(d.get("opened_seq"), {})
        if opened.get("organism") != e["organism"] or opened.get("data", {}).get("number") != d.get("number"):
            faults.add(seq, "it answers a watch of another body")
        way = ways.pop(d.get("opened_seq"), None)
        if (way and blake3(way).hex()) != d.get("track"):
            faults.add(seq, "the stored way is not the one that was measured")
        elif way:
            last = struct.unpack("<7i", way[-28:])
            if [last[5] / 100, last[6] / 100, last[2] / 100] != [d.get("own_mm"), d.get("water_mm"), d.get("rose_mm")]:
                faults.add(seq, "its numbers do not follow from the stored way")
    for seq in ways:
        faults.add(seq, "a way is stored for a watch without an answer")


def check_births(db, record, entries, faults):
    births = sqlite3.connect(f"{record.resolve().as_uri()}?mode=ro", uri=True)
    keys = dict(births.execute("SELECT key,id FROM world"))
    n = 0
    for number, seq, key, data in db.execute("SELECT number,seq,world_key,data FROM specimen"):
        if key not in keys:
            continue
        n += 1
        s = json.loads(data)
        b = births.execute("SELECT first_parent,second_parent,tick,generation,genes FROM births WHERE world=? AND id=?",
                           (keys[key], s["organism"])).fetchone()
        if b is None:
            faults.add(seq, f"specimen {number} is not in the family record")
        elif (s["parent"], s["second_parent"], s["birth_tick"], s["generation"]) != b[:4]:
            faults.add(seq, f"specimen {number} has other parents or another birth in the family record")
        elif s["genome_hash"] != f"{b[4] & (1 << 64) - 1:016x}" and not s["genes_changed_since_birth"]:
            faults.add(seq, f"specimen {number} has other genes in the family record")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=pathlib.Path, help="people.sqlite")
    ap.add_argument("--contains", metavar="HASH", help="a hash of this log that was noted earlier")
    ap.add_argument("--record", type=pathlib.Path, help="family record of the world (*.record.sqlite)")
    a = ap.parse_args()
    if not a.log.is_file():
        raise SystemExit(f"{a.log} is not there")
    db = sqlite3.connect(f"{a.log.resolve().as_uri()}?mode=ro", uri=True)
    db.execute("BEGIN")  # One moment of the log, while the server writes on.
    faults = Faults()
    entries, newest = check_entries(db, faults)
    states = check_words(db, entries, faults)
    specimens = check_specimens(db, entries, faults)
    check_watches(db, entries, faults)
    compared = check_births(db, a.record, entries, faults) if a.record else None
    if a.contains and a.contains.lower() not in {e["hash"].hex() for e in entries.values()}:
        faults.add(0, f"the hash {a.contains} is not in this log any more")

    print(f"{len(entries)} entries, {specimens} specimens, words: " + (", ".join(f"{n} {s}" for s, n in sorted(states.items())) or "none"))
    if compared is not None:
        print(f"{compared} specimens compared with the family record")
    print(f"newest hash {newest.hex()}")
    faults.sort()
    for seq, text in faults[:NAMED]:
        print(f"entry {seq}: {text}" if seq else text)
    if len(faults) > NAMED:
        print(f"and {len(faults) - NAMED} more")
    print("The log does not hold." if faults else "The log holds.")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
