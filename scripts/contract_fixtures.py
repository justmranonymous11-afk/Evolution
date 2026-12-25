"""Writes the example answers for docs/OBSERVATORY_API.md from real history files.

Every history file is copied to a temporary folder first, so the original is only ever read. Rows come
from the record wherever it has them. What it does not have is made by a named step and said so in
`_fixture.made`; `made: null` means that every value was read from the file named in `source`.

    python3 scripts/contract_fixtures.py --continued w.sqlite --from-zero canonical.sqlite \
        --run long/w1_control --run-changed long/w1_lip --run-from-zero long/w1_seed21 \
        --scores run/score9/score_worlds.json --scores-empty verify/sw/score_worlds.json

Needs the zstd library of the system (libzstd), which Python loads without any package.
"""
import argparse
import bisect
import ctypes
import ctypes.util
import datetime
import json
import math
import pathlib
import re
import shutil
import sqlite3
import struct
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "web-client/test/fixtures/observatory"
CELLS = 2562
SERIES_TICKS = 2048
COPY_TICKS = 8192
CAUSES = ["atp_starvation", "thermal", "hypoxia", "desiccation", "mechanical", "predation", "viral_lysis",
          "senescence", "toxin", "radiation", "autoimmune"]
ROCKS = ["Basalt", "Carbonate", "PelagicOoze", "Sandstone", "VolcanicAsh", "Diamictite", "ImpactEjecta"]
PLATES = 7


# ------------------------------------------------------------------ BLAKE3, for short inputs too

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


def blake3(data):
    """The 32-byte hash as hex. Slow, and fast enough for log entries."""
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
    return struct.pack("<8I", *compress(cv, block, counter, size, flags | ROOT_NODE)).hex()


def canonical(value):
    """JSON with sorted keys and no spaces, UTF-8: the only form that is ever hashed."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


# ------------------------------------------------------------------ reading a stored world

def zstd():
    name = ctypes.util.find_library("zstd") or "libzstd.so.1"
    try:
        lib = ctypes.CDLL(name)
    except OSError as e:
        raise SystemExit(f"This script needs the zstd library of the system ({name}): {e}") from e
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_uint64
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    return lib


def unpack(lib, blob):
    """A stored record: compressed data, for a whole world after GNSC, version, raw size and BLAKE3."""
    version = None
    if blob[:4] == b"GNSC":
        version, blob = struct.unpack_from("<I", blob, 4)[0], blob[48:]
    size = lib.ZSTD_getFrameContentSize(blob, len(blob))
    if size > 1 << 30:
        raise SystemExit("not a stored record")
    out = ctypes.create_string_buffer(size)
    if lib.ZSTD_decompress(out, size, blob, len(blob)) != size:
        raise SystemExit("a stored record does not unpack")
    return version, out.raw


class Reader:
    """Steps through the binary layout of sim-life/src/organism_wire.rs, format 15."""

    def __init__(self, raw, at):
        self.raw, self.at = raw, at

    def take(self, code):
        v = struct.unpack_from("<" + code, self.raw, self.at)
        self.at += struct.calcsize("<" + code)
        return v if len(v) > 1 else v[0]

    def has(self):
        v = self.take("B")
        if v > 1:
            raise ValueError("not an option")
        return v == 1

    def skip_list(self, size):
        n = self.take("Q")
        if n > 1 << 20:
            raise ValueError("not a list")
        self.at += n * size
        return n


def read_genome(r):
    n = r.take("Q")
    if n > 4096:
        raise ValueError("not a genome")
    loci = []
    for _ in range(n):
        innovation = r.take("I")
        loci.append({"innovation": innovation, "weights": list(r.take("8h")),
                     "neural_cis": [list(r.take("8h")), list(r.take("8h"))], "neural_flip_mask": r.take("H")})
    tags, own = r.take("3Q"), r.take("Q")
    return {"pigment_nm": r.take("H"), "plan_horizon": r.take("B"), "self_tag": f"{own:016x}",
            "surface_tags": [f"{t:016x}" for t in tags], "loci": loci}, tags, own


def read_organism(r):
    o = dict(zip(("id", "parent", "second", "birth", "generation"), r.take("4QI")))
    o["genome"], o["tags"], o["self_tag"] = read_genome(r)
    o["biomass"], o["atp_uj"], o["nodes"] = r.take("qqQ")
    o["position"], o["heading"] = r.take("3d"), r.take("d")
    o["own_ms"], o["drift_ms"], o["cell"] = r.take("ddQ")
    if r.has():
        r.at += 304
    r.at += 360 + 4384
    for size in (24, 24, 8, 8, 8, 8):
        r.skip_list(size)
    r.at += 17
    if r.has():
        r.at += 72
    if r.has():
        r.skip_list(58)
    parts = []
    for _ in range(r.take("Q")):
        rest = r.take("3d")
        r.at += 24
        parent = r.take("B") if r.has() else None
        radius = r.take("d")
        r.at += 1 + 8 + 32 + 128
        parts.append((rest, parent, radius, r.take("11d")))
        r.at += 32 + 3
    o["parts"] = parts[:o["nodes"]]
    r.skip_list(2)
    r.skip_list(3)
    o["expression"], o["simplex"] = r.take("11d"), r.take("11d")
    r.at += 99 + 4 + 3 + 40 + 16
    o["gut"] = r.take("d")
    o["anchored"] = r.take("B") == 1
    r.at += 80
    if r.has():
        r.at += 8
        if r.has():
            r.at += 64
            for size in (24, 24, 24, 24, 104):
                r.skip_list(size)
            if r.has():
                r.skip_list(24)
                r.skip_list(24)
                r.at += 2
            r.at += 8
        r.at += 360
    r.at += 98
    if r.has():
        r.at += 10
        for _ in range(6):
            r.skip_list(8)
        if r.has():
            r.at += 24
        for size in (24, 24, 8, 8, 8, 8, 8):
            r.skip_list(size)
        r.at += 48
        r.skip_list(24)
        r.skip_list(24)
        r.at += 21
        if r.has():
            r.skip_list(44)
    return o


def read_spore(r):
    o = dict(zip(("id", "parent", "birth", "generation", "cell"), r.take("3QIQ")))
    o["position"] = r.take("3d")
    o["genome"], o["tags"], o["self_tag"] = read_genome(r)
    r.at += 16
    o["since"] = r.take("Q")
    r.at += 32
    o["second"] = r.take("Q")
    r.at += 34
    return o


def positions(raw, key, start=0):
    at = raw.find(key, start)
    while at >= 0:
        yield at
        at = raw.find(key, at + 1)


def read_life(raw, seed):
    for at in positions(raw, struct.pack("<Q", seed)):
        r = Reader(raw, at + 8)
        try:
            settings = (r.has(), *r.take("5d"))
            n = r.take("Q")
            if not (all(0 <= x < 1e6 for x in settings) and n <= 8192):
                continue
            awake = [read_organism(r) for _ in range(n)]
            if r.take("Q") != 0:
                raise SystemExit("this reader does not know worlds with separate plants")
            dormant = [read_spore(r) for _ in range(r.take("Q"))]
            return awake, dormant, r.at
        except (ValueError, struct.error, IndexError):
            continue
    raise SystemExit("no organisms found in a stored copy")


def read_deaths(raw, start, head):
    """The newest deaths, at most 512, which is all the engine keeps today."""
    for want in (512, 511, 510):
        for at in positions(raw, struct.pack("<Q", want), start):
            r, found = Reader(raw, at + 8), []
            try:
                for _ in range(want):
                    tick, ident, cell, cause = r.take("3QI")
                    r.at += 16
                    fossil_tick, genes, nodes = r.take("QQB")
                    r.at += 3 + 24 + 32
                    if max(tick, fossil_tick) > head or cell >= CELLS or cause >= len(CAUSES) or ident == 0:
                        raise ValueError
                    found.append({"tick": tick, "id": ident, "cell": cell, "cause": CAUSES[cause], "genes": genes, "nodes": nodes})
                return found
            except (ValueError, struct.error):
                continue
    return []


def read_cores(raw, seed):
    """The core of every place, as `drill_core` chooses it, oldest layer first."""
    for at in positions(raw, struct.pack("<Q", seed)):
        r, best = Reader(raw, at + 8 + 64 * PLATES), {}
        try:
            n = r.take("Q")
            if not 1000 < n <= 40960:
                continue
            for _ in range(n):
                ident, _, _, _, cell, plate, kind, age, _, _, _, k = r.take("Q3dHBIIdddQ")
                if kind > 1 or k > 64 or cell >= CELLS:
                    raise ValueError
                layers = []
                for _ in range(k):
                    age_kyr, tick, thick, rock, carbon, iridium, flags = r.take("IQHIhiB")
                    fossil = None
                    if r.has():
                        f = r.take("Q8s4B6f")
                        fossil = {"tick": f[0], "genome_hash": list(f[1]), "nodes": f[2], "mineral_q": f[3], "symmetry": f[4],
                                  "soft_body_preserved": f[5] == 1, "phenotype": [round(x, 4) for x in f[6:]]}
                    layers.append({"age_kyr": age_kyr, "deposited_tick": tick, "thickness_mm": thick, "lithology": ROCKS[rock],
                                   "delta13c_x10": carbon, "ir_umol": iridium, "flags": flags, "fossil": fossil})
                key = (kind == 1, k, -ident)
                if cell not in best or key > best[cell][0]:
                    best[cell] = (key, plate, age, layers)
            r.at += 8 + 24 * 4 + 8 + 4 * CELLS + 8 + 4 * CELLS + 8 + CELLS + 8 + CELLS
            if r.take("Q") != CELLS:
                raise ValueError
            vents = [b == 1 for b in raw[r.at:r.at + CELLS]]
            return {c: {"plate": b[1], "age_kyr": b[2], "layers": b[3], "vent": vents[c]} for c, b in best.items()}
        except (ValueError, struct.error, IndexError):
            continue
    raise SystemExit("no crust found in a stored copy")


class World:
    """World 0 of one history file, read from a copy."""

    def __init__(self, lib, path, folder, commit):
        self.lib, self.path, self.commit = lib, pathlib.Path(path), commit
        copy = pathlib.Path(folder) / f"{len(list(pathlib.Path(folder).iterdir()))}.sqlite"
        shutil.copy(path, copy)
        wal = pathlib.Path(f"{path}-wal")
        if wal.exists():
            shutil.copy(wal, f"{copy}-wal")
        self.db = sqlite3.connect(copy)
        self.head, self.origin, self.name = self.db.execute("SELECT head, origin, name FROM worlds WHERE id = 0").fetchone()
        self.rows = {r[0]: r for r in self.db.execute(
            "SELECT id, parent_a, parent_b, birth_tick, generation, genome_hash FROM phylogeny WHERE world = 0 ORDER BY id")}
        self.copies = {}
        for tick, digest, body in self.db.execute("SELECT tick, digest, body FROM snapshots WHERE world = 0 ORDER BY tick"):
            version, raw = unpack(lib, body)
            _, self.seed = struct.unpack_from("<2Q", raw)
            awake, dormant, end = read_life(raw, self.seed)
            self.copies[tick] = {
                "digest": digest if isinstance(digest, str) else digest.hex(), "format": version,
                "awake": {o["id"]: o for o in awake}, "dormant": {o["id"]: o for o in dormant},
                "deaths": read_deaths(raw, end, tick)}
            newest = tick, raw
        self.cores_tick, self.cores = newest[0], read_cores(newest[1], self.seed)
        start = self.copies[self.origin]["digest"]
        self.key = blake3(f"{self.seed}|{start}|{commit}".encode())[:16]

    def head_of(self, tick):
        return {"world": 0, "world_key": self.key, "tick": tick}

    def kin(self, ident):
        """The two parents, or None where there is none or it is not known."""
        r = self.rows[ident]
        return r[1] or None, r[2] or None

    def gene(self, ident):
        g = self.rows[ident][5]
        return g if isinstance(g, str) else f"{g & (1 << 64) - 1:016x}"

    def globe(self, tick):
        body, = self.db.execute("SELECT body FROM globe_frames WHERE world = 0 AND tick = ?", (tick,)).fetchone()
        r, out = Reader(unpack(self.lib, body)[1], 0), {}
        out["tick"] = r.take("Q")
        for name, code in (("elevation_mm", "i"), ("temperature_centikelvin", "i"), ("ice_mm", "i"), ("precipitation_umol_day", "q"),
                           ("biomass_umol", "q"), ("albedo_q", "B"), ("cloud_q", "B")):
            n = r.take("Q")
            out[name] = list(r.take(f"{n}{code}"))
        out["sea_level_m"], out["dust_tau"], out["sulfate_tau"] = r.take("3d")
        return out

    def traces(self, first, last):
        out = []
        for a, body in self.db.execute("SELECT first, body FROM chunks WHERE world = 0 AND first <= ? AND last >= ? ORDER BY first", (last, first)):
            r = Reader(unpack(self.lib, body)[1], 0)
            for _ in range(r.take("Q")):
                t = dict(zip(("tick", "par", "temperature_k", "sea_level_m", "pose_count"), r.take("QdddB")))
                t["poses"] = []
                for _ in range(16):
                    p = r.take("QHB4f")
                    t["poses"].append({"id": p[0], "cell": p[1], "nodes": p[2], "pos": [round(x, 6) for x in p[3:6]], "heading": round(p[6], 5)})
                if first <= t["tick"] <= last:
                    out.append(t)
        return out


# ------------------------------------------------------------------ answers from a stored world

def body_of(o):
    """The body as it grew, in millimetres from its first part."""
    parts, origin = o["parts"], o["parts"][0][0]
    at = [[1000 * (p[0][k] - origin[k]) for k in range(3)] for p in parts]
    length = max(math.dist(a, b) + 1000 * (p[2] + q[2]) for a, p in zip(at, parts) for b, q in zip(at, parts))
    return {"length_mm": round(length, 2), "parts": [
        {"at_mm": [round(x, 2) for x in a], "radius_mm": round(1000 * p[2], 2), "parent": p[1],
         "tissue": [round(x, 3) for x in (*p[3][:6], p[3][6] + p[3][7], sum(p[3][8:]))]} for a, p in zip(at, parts)]}


def genes_from(w, ident):
    """Where the hash of the genes at birth is from. A body from before the record has them only from the first copy."""
    return "recorded" if w.origin == 0 or w.rows[ident][3] > w.origin else "first_copy"


def line_of(w, ident, tick, follow="first", from_step=0, limit=None):
    chain, at = [], ident
    while at in w.rows:
        chain.append(at)
        a, b = w.kin(at)
        at = (b or a) if follow == "second" else a
        if at is None:
            break
    steps = []
    for k, i in enumerate(chain):
        _, _, _, birth, generation, _ = w.rows[i]
        child_birth = w.rows[chain[k - 1]][3] if k else tick + 1
        copies = []
        for t in sorted(w.copies, reverse=True):
            c = w.copies[t]
            if birth <= t < child_birth and t <= tick:
                o = c["awake"].get(i) or c["dormant"].get(i)
                if o is None and k == 0:
                    continue
                awake = i in c["awake"]
                copies.append({"tick": t, "state": "awake" if awake else "dormant", "cell": o["cell"],
                               "nodes": o["nodes"] if awake else None, "portrait": True})
        a, b = w.kin(i)
        steps.append({"step": k, "id": i, "birth_tick": birth, "generation": generation, "genome_hash": w.gene(i),
                      "birth_genes": genes_from(w, i), "parent": a, "second_parent": b, "copies": copies})
    last = chain[-1]
    founder = at is None and w.rows[last][3] == 0
    page = steps[from_step:from_step + limit] if limit else steps[from_step:]
    more = from_step + len(page) < len(steps)
    two, total = w.db.execute("SELECT sum(parent_b != 0), count(*) FROM phylogeny WHERE world = 0 AND parent_a != 0").fetchone()
    return {**w.head_of(tick), "id": ident, "follow": follow, "record_from_tick": w.origin, "steps_back": len(steps) - 1,
            "generation": steps[0]["generation"], "births": {"with_two_parents": two, "total": total},
            "portraits_from_tick": min(w.copies), "steps": page, "next_step": from_step + len(page) if more else None,
            "end": None if more else {
                "kind": "founder" if founder else "record_cut", "id": last, "tick": w.rows[last][3],
                "generation": w.rows[last][4], "founders": 16 if founder else None, "missing_id": at}}


def descendants(w, ident, tick):
    """Awake and dormant descendants at a stored copy, through both parents."""
    mine = {ident}
    for i, a, b, birth, *_ in w.rows.values():
        if i > ident and birth <= tick and (a in mine or b in mine):
            mine.add(i)
    mine.discard(ident)
    c = w.copies[tick]
    return {"living": sum(i in c["awake"] for i in mine), "dormant": sum(i in c["dormant"] for i in mine), "at_tick": tick}


def fate_of(w, ident, tick):
    _, _, _, birth, generation, _ = w.rows[ident]
    a, b = w.kin(ident)
    c = w.copies[tick]
    left, state, cell, since, death = descendants(w, ident, tick), "dead", None, None, None
    if ident in c["awake"]:
        state, cell = "awake", c["awake"][ident]["cell"]
    elif ident in c["dormant"]:
        state, cell, since = "dormant", c["dormant"][ident]["cell"], c["dormant"][ident]["since"]
    else:
        d = next((d for d in c["deaths"] if d["id"] == ident), None)
        cell = d and d["cell"]
        death = {"tick": d["tick"], "cause": d["cause"]} if d else {"tick": None, "cause": "not_recorded"}
    return {**w.head_of(tick), "id": ident, "state": state, "birth_tick": birth, "generation": generation, "genome_hash": w.gene(ident),
            "birth_genes": genes_from(w, ident), "parent": a, "second_parent": b, "cell": cell, "dormant_since_tick": since, "death": death, "descendants": left,
            "line_ended": state == "dead" and left["living"] + left["dormant"] == 0}


def portrait_of(w, ident, tick):
    c = w.copies[tick]
    awake = ident in c["awake"]
    o = c["awake"].get(ident) or c["dormant"][ident]
    return {**w.head_of(tick), "id": ident, "state": "awake" if awake else "dormant", "cell": o["cell"], "generation": o["generation"],
            "genome_hash": w.gene(ident), "birth_genes": genes_from(w, ident), "pigment_nm": o["genome"]["pigment_nm"],
            "nodes": o["nodes"] if awake else None,
            "body": body_of(o) if awake else None}


def organism_of(w, ident, tick):
    o = w.copies[tick]["awake"][ident]
    return {"world": 0, "tick": tick, "id": ident, "parent": o["parent"], "second_parent": o["second"], "generation": o["generation"],
            "cell": o["cell"], "biomass": o["biomass"], "atp_uj": o["atp_uj"], "nodes": o["nodes"], "position": [round(x, 6) for x in o["position"]],
            "heading_rad": round(o["heading"], 6), "pigment_nm": o["genome"]["pigment_nm"], "surface_tags": list(o["tags"]),
            "self_tag": o["self_tag"], "plan_horizon": o["genome"]["plan_horizon"],
            "phenotype": [o["nodes"], 1.0, 0.5, 0.5, 0.3, round(o["expression"][0] - o["expression"][1] + o["expression"][2], 4)],
            "tissue_simplex": [round(x, 4) for x in o["simplex"]], "brain_mse": 0.0125, "patho": None,
            "world_key": w.key, "birth_tick": o["birth"], "genome_hash": w.gene(ident),
            "own_speed_mm_s": float(f"{1000 * o['own_ms']:.4g}"), "drift_speed_mm_s": float(f"{1000 * o['drift_ms']:.4g}"), "holds_bed": o["anchored"], "gut_fill": round(o["gut"], 6)}


def middle(values):
    v = sorted(values)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2 if v else None


def row_at(w, tick):
    """The part of the series row at or before `tick` that `/api/since` repeats. Here only stored copies can give it."""
    t = max(t for t in w.copies if t <= tick and (t % SERIES_TICKS == 0 or t == w.origin or t == 40960))
    c = w.copies[t]
    return {"row_tick": t, "living": len(c["awake"]), "dormant": len(c["dormant"]), "nodes_median": middle(o["nodes"] for o in c["awake"].values())}


def since_of(w, first, last, followed=(), woke={}):
    """What `/api/since` answers for two ticks, the later one a stored copy."""
    c = w.copies[last]
    now = {**c["awake"], **c["dormant"]}
    known = [d for d in c["deaths"] if d["tick"] > first]
    born = [i for i, r in w.rows.items() if first < r[3] <= last]
    if first in w.copies:
        then = set(w.copies[first]["awake"]) | set(w.copies[first]["dormant"])
    else:
        then = (set(now) | {d["id"] for d in known}) - set(born)
    died = len(then) + len(born) - len(now)
    causes = {}
    for d in known:
        causes[d["cause"]] = causes.get(d["cause"], 0) + 1
    if died > len(known):
        causes["not_recorded"] = died - len(known)
    # One bit for each body born since: with two parents a plain count would count some twice.
    bit, sets = {}, {}
    for i in sorted(born, reverse=True):
        mine = sets.get(i, 0) | (bit.setdefault(i, 1 << len(bit)) if i in now else 0)
        for p in w.rows[i][1:3]:
            if p:
                sets[p] = sets.get(p, 0) | mine
    lines = [{"id": i, "itself": i in now, "now": sets.get(i, 0).bit_count()} for i in then]
    left = [x for x in lines if x["itself"] or x["now"]]
    left.sort(key=lambda x: (-x["now"], x["id"]))
    return {**w.head_of(last), "from_tick": first, "born": len(born), "died": died,
            "causes": [{"cause": k, "count": n} for k, n in sorted(causes.items(), key=lambda e: (-e[1], e[0]))],
            "then": {"total": len(then), **row_at(w, first)}, "now": {"total": len(now), **row_at(w, last)},
            "survivors": {"left": len(left), "lines": left[:256]},
            "followed": [{**{k: f[k] for k in ("id", "state", "death", "descendants", "line_ended")},
                          "changed": f["state"] == "dead" and i in then or i in woke, "woke_between": woke.get(i)}
                         for i in followed for f in (fate_of(w, i, last),)]}


def roots_of(w, base, tick):
    """For every awake body its ancestor at `base`, by first parent."""
    then = set(w.copies[base]["awake"]) | set(w.copies[base]["dormant"])
    sizes = {}
    for i in w.copies[tick]["awake"]:
        while i not in then and i in w.rows and w.rows[i][1]:
            i = w.rows[i][1]
        sizes[i] = sizes.get(i, 0) + 1
    return sizes


def shares_of(w, base, ticks, extra=()):
    sizes = {t: roots_of(w, base, t) for t in ticks}
    total = {}
    rows = {t: {i: n / sum(s.values()) for i, n in s.items()} for t, s in sizes.items()}
    rows.update(extra)
    for s in rows.values():
        for i, x in s.items():
            total[i] = total.get(i, 0) + x
    top = sorted(total, key=lambda i: (-total[i], i))[:7]
    founders = base == 0
    out = []
    for t in sorted(rows):
        s = [round(rows[t].get(i, 0), 4) for i in top]
        out.append({"tick": t, "living": sum(sizes[t].values()) if t in sizes else None, "shares": s, "others": round(max(0, 1 - sum(s)), 4)})
    c = w.copies[base]
    return {**w.head_of(max(ticks)), "base_tick": base, "base_count": len(c["awake"]) + len(c["dormant"]), "base_is_founders": founders,
            "base_left": len(sizes[max(ticks)]), "families": [{"id": i, "founder_number": i if founders else None} for i in top],
            "rows": out, "next_from": None}


def family_share(w, base, tick):
    s = roots_of(w, base, tick)
    return round(max(s.values()) / sum(s.values()), 4)


def utc(seconds):
    return datetime.datetime.fromtimestamp(int(seconds), datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def lines_of(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ writing the files

class Fixtures:
    def __init__(self, out):
        self.out, self.names = out, set()
        out.mkdir(parents=True, exist_ok=True)

    def save(self, name, address, answer, source, world=None, tick=None, made=None, status=200, request=None, same_as=None):
        """One answer exactly as the server would send it, and where it came from."""
        about = {"address": address, "status": status, "source": source, "world": world, "tick": tick, "made": made}
        if request is not None:
            about["request"] = request
        if same_as is not None:
            about["same_as"] = same_as
        self.names.add(f"{name}.json")
        text = json.dumps({"_fixture": about, **({} if same_as else {"answer": answer})}, ensure_ascii=False, separators=(",", ":"))
        (self.out / f"{name}.json").write_text(text.replace('"answer":', '\n"answer":', 1) + "\n")

    def finish(self):
        for old in self.out.glob("*.json"):
            if old.name not in self.names:
                old.unlink()
        sizes = {f.name: f.stat().st_size for f in self.out.glob("*.json")}
        print(f"{len(sizes)} files, {sum(sizes.values()) / 1000:.0f} kB, largest {max(sizes, key=sizes.get)}")


NOBODY = blake3(b"another browser")
MY_KEY = "00" * 31 + "01"
ME = blake3(bytes.fromhex(MY_KEY))
NO_WORDS = {"state": "none", "name": None, "text": None, "signed": None}


class Log:
    """A people log with a chain that really holds, so its answers can be checked like real ones."""

    def __init__(self, world_key):
        self.world_key, self.rows, self.words, self.entries = world_key, [], [], []
        self.prev = self.first = blake3(b"genesis log 1")

    def add(self, kind, when, data, tick=None, cell=None, organism=None, name=None, text=None, signed=None, state=None, mine=False):
        seq = len(self.rows) + 1
        # The secret of a day belongs to no world and to nobody.
        world_key, author = (None, None) if kind == "lot" else (self.world_key, ME if mine else NOBODY)
        text_hash = None
        value = {"name": name, "signed": signed, "text": text}
        written = any(v is not None for v in value.values())
        if written:
            salt = blake3(f"salt {seq}".encode())[:32]
            text_hash = blake3(bytes.fromhex(salt) + canonical(value))
            self.words.append({"hash": text_hash, "salt": salt, "value": canonical(value).decode(), "state": state or "shown"})
        row = {"seq": seq, "utc": when, "kind": kind, "world_key": world_key, "tick": tick, "cell": cell, "organism": organism,
               "body": canonical(data).decode(), "text_hash": text_hash, "author": author, "prev": self.prev}
        row["hash"] = blake3(bytes.fromhex(self.prev) + canonical(row))
        shown = written and (state in (None, "shown") or state == "waiting" and mine)
        words = {"state": (state or "shown") if written else "none", **(value if shown else dict.fromkeys(value))}
        self.entries.append({"seq": seq, "utc": when, "kind": kind, "world_key": world_key, "tick": tick, "cell": cell,
                             "organism": organism, "mine": mine, "words": words, "text_hash": text_hash, "prev": self.prev,
                             "hash": row["hash"], "data": data})
        self.rows.append(row)
        self.prev = row["hash"]
        return self.entries[-1]


def lot(secret, seq, tick, candidates):
    """The draw of a watch: its value, and the place of the body among the candidates by rising id."""
    value = int(blake3(f"{secret}|{seq}|{tick}".encode())[:16], 16)
    return value, value % candidates


def request_id(name):
    """What a browser makes at random for one entry."""
    return blake3(name.encode())[:32]


def refusals():
    """The table of refusals, read from the contract so that there is one list."""
    code = (ROOT / "web-client/src/net/contract.ts").read_text()
    table = code[code.index("export const REFUSALS = {"):code.index("} as const satisfies Record<string, { status")]
    return {k: (int(s), c, t) for k, s, c, t in re.findall(r"^  (\w+): \{ status: (\d+), code: '(\w+)', text: '(.*)' \},$", table, re.M)}


def refusal(table, key, **values):
    status, code, text = table[key]
    for k, v in values.items():
        text = text.replace(f"{{{k}}}", f"{v:,}" if isinstance(v, int) else v)
    if "{" in text:
        raise SystemExit(f"refusal {key} misses a value: {text}")
    return status, {"error": {"code": code, "text_key": key, "text": text, "values": values}}


def rust_number(name):
    code = (ROOT / "protocol/src/lib.rs").read_text()
    m = re.search(rf"(?:pub const {name}: \w+ =|^            {name}:) ([\d_.e-]+)", code, re.M)
    v = float(m[1].replace("_", "").rstrip("."))
    return int(v) if v.is_integer() else v


SIDE_TESTS = {
    "variant_nerve_group": "A side test of all bodies with more than 5 % nerve tissue, not of the usual group.",
    "variant_reset_heritable": "A side test in which the brains were set back to what they inherited.",
    "variant_light_only": "A side test with light as the only signal.",
}


def swim_test(row, seed, tick, form, profile, commit, source, rate=None, world_key=None, this_world=False, way="own_settings"):
    """A stored score in the shape of the contract. `row` is the `swim` part of a score line."""
    now = form == 15 and profile == "v21-r2" and way == "own_settings"
    n, s = row["cohort_size"], row["world_settings"]
    gain = float(f"{1000 * s['taxis_gain']:.4g}")
    speed = float(f"{s['v_ratio']:.4g}")
    why = None
    if not now:
        gone = "The physics of this world is no longer used."
        if way in SIDE_TESTS:
            why = {"reason": "variant", "text": f"{SIDE_TESTS[way]} {gone}"}
        elif way != "own_settings":
            why = {"reason": "older_way", "text": f"Tested before 24 December 2026 with fixed settings. {gone}"}
        else:
            why = {"reason": "older_physics", "text": gone}
    turned = row.get("rotations")
    return {"id": f"{seed}-{tick}-f{form or 'x'}-{way}", "seed": seed, "tick": tick, "world_key": world_key, "this_world": this_world,
            "engine_commit": commit, "engine_format": form, "profile": profile, "mutation_rate": rate, "way": way,
            "speed_over_drift": speed if n else None, "steering_gain_mm": gain if n else None,
            "directions": {"tested": turned["count"], "positive": turned["positive_taxis_gain"]} if turned and n else None,
            "bodies": n, "group_rule": row["cohort_tier"], "reached_both": bool(n and speed > 3 and gain > 0),
            "counts_now": now, "not_counted": why, "repeat_of": None, "has_paths": False, "source": source}


def question_of(head, tests, here, gates):
    tests = sorted(tests, key=lambda t: (-t["tick"], t["seed"], t["id"]))
    counted = [t for t in tests if t["counts_now"] and t["repeat_of"] is None]
    tried = [t for t in counted if t["bodies"]]
    fastest = max(tried, key=lambda t: t["speed_over_drift"], default=None)
    return {**head, "bars": {"speed_over_drift_above": 3, "steering_gain_mm_above": 0, "drift_mm_s": 5, "unchanged_since": "2026-11-26",
                             "gates_blake3": gates, "way": "own_settings", "way_changed_on": "2026-12-24"},
            "here": here, "counted": {"worlds": len({t["seed"] for t in counted}), "passed": len({t["seed"] for t in counted if t["reached_both"]}),
                                      "fastest": fastest and fastest["id"]},
            "earlier_reached_both": len({(t["seed"], t["profile"]) for t in tests
                                         if t["reached_both"] and not t["counts_now"] and t["engine_format"] != 15}), "tests": tests}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--continued", required=True, help="history file of a world continued from a stored state")
    ap.add_argument("--from-zero", required=True, help="history file of a world from tick 0")
    ap.add_argument("--run", required=True, help="run folder of the continued world: run.json, series.jsonl, scores.jsonl")
    ap.add_argument("--run-changed", required=True, help="the same for a copy of it with a great eruption")
    ap.add_argument("--run-from-zero", required=True, help="the same for a world from tick 0")
    ap.add_argument("--scores", required=True, help="score_worlds.json with stored scores of other worlds")
    ap.add_argument("--scores-empty", required=True, help="score_worlds.json with a world in which no body could be tested")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()

    lib, fx, table = zstd(), Fixtures(a.out), refusals()
    engine = json.loads((pathlib.Path(a.run) / "run.json").read_text())["sessions"][0]["engine"]
    started = json.loads((pathlib.Path(a.run) / "run.json").read_text())["sessions"][0]["started_unix"]
    commit = engine["build_commit"]
    with tempfile.TemporaryDirectory() as folder:
        write(a, fx, table, World(lib, a.continued, folder, commit), World(lib, a.from_zero, folder, commit), engine, started)
    fx.finish()


def short(path):
    return "/".join(pathlib.Path(path).parts[-2:])


def write(a, fx, table, w, z, engine, started):
    commit = engine["build_commit"]
    now = 40960
    copy = w.copies[now]
    src, src_z, src_run, src_far = short(a.continued), short(a.from_zero), short(a.run), short(a.run_changed)
    run = {r["tick"]: r for r in lines_of(pathlib.Path(a.run) / "series.jsonl")}
    far = {r["tick"]: r for r in lines_of(pathlib.Path(a.run_changed) / "series.jsonl")}
    zero = {r["tick"]: r for r in lines_of(pathlib.Path(a.run_from_zero) / "series.jsonl")}
    frame = w.globe(now)
    day = "2026-12-25T"

    # ---- existing addresses
    fx.save("health.running", "GET /api/health", {
        "worlds": [[0, w.name, w.head, None]], "qa": None, "rss_bytes": 1843200000, "wire_version": 2, "wire_formats": ["gns2", "gns3"],
        "scale_tier": "standard"}, src, 0, w.head, "rss_bytes is an example; the file does not hold the server's own memory")
    fx.save("health.prepared", "GET /api/health", {
        "worlds": [[0, w.name, w.head, None], [1, "stopped-copy", 41216, "ledger does not close"]],
        "qa": {"world": 999, "name": "lip-eruption", "tick": 202304, "paused": True}, "rss_bytes": 2643200000, "wire_version": 2,
        "wire_formats": ["gns2", "gns3"], "scale_tier": "standard"}, src, 0, w.head,
        "world 1, the open prepared world and rss_bytes: none of these is in the file")
    index = json.loads((ROOT / "artifacts/qa_checkpoints/index.json").read_text())
    fx.save("checkpoints.list", "GET /api/qa/checkpoints", index[:3], "artifacts/qa_checkpoints/index.json, first 3 of 7")
    e = index[0]
    fx.save("activate.paused", "POST /api/qa/activate/{name}", {
        "world": 999, "name": e["name"], "tick": e["tick"], "checkpoint_tick": e["tick"], "paused": True, "state_blake3": e["state_blake3"],
        "provenance": e["provenance"], "certified": e["certified"], "format_version": 15, "load_notes": []},
        "artifacts/qa_checkpoints/index.json", made="format_version 15: the file is format 1 and today's server refuses it", request={"paused": True})

    counts, awake = [0] * CELLS, sorted(copy["awake"].values(), key=lambda o: o["id"])
    for o in awake:
        counts[o["cell"]] += 1
    fx.save("cells.running", "GET /api/cells/{world}", {"world": 0, "tick": now, "cells": CELLS, "total_organisms": len(awake),
            "total_plants": 0, "organisms": counts, "plants": [0] * CELLS}, src, 0, now)
    fx.save("cells.empty", "GET /api/cells/{world}", {"world": 0, "tick": now, "cells": CELLS, "total_organisms": 0, "total_plants": 0,
            "organisms": [0] * CELLS, "plants": [0] * CELLS}, src, 0, now, "every organism removed")
    place = max(range(CELLS), key=lambda c: (min(counts[c], 9), sum(o["nodes"] for o in awake if o["cell"] == c)))
    there = [o for o in awake if o["cell"] == place]
    fx.save("organisms.place", "GET /api/organisms/{world}", {
        "world": 0, "tick": now, "cell": place, "total": len(there), "offset": 0, "next_offset": 4 if len(there) > 4 else None,
        "organisms": [{"id": o["id"], "cell": place, "nodes": o["nodes"], "position": [round(x, 6) for x in o["position"]], "biomass": o["biomass"],
                       "generation": o["generation"], "viral_load": 0.0, "strain_epitopes": []} for o in there[:4]]}, src, 0, now,
        "viral_load and strain_epitopes: the reader does not decode the virus tables")

    unread = "phenotype after the first value, brain_mse and patho: computed by the engine, not stored in a form this script reads"
    recorded = [o for o in awake if o["id"] in w.rows]
    pushing = max(recorded, key=lambda o: o["own_ms"])
    holding = max((o for o in recorded if o["anchored"]), key=lambda o: (o["nodes"], -o["id"]))
    carried = max((o for o in recorded if not o["anchored"] and o["own_ms"] == 0 and o["nodes"] <= 16),
                  key=lambda o: (sum(x > 0.03 for x in o["simplex"]), o["drift_ms"]))
    for name, o in (("organism.pushing", pushing), ("organism.holds_bed", holding), ("organism.carried", carried)):
        fx.save(name, "GET /api/organism/{world}/{id}", organism_of(w, o["id"], now), src, 0, now, unread)
    asleep = max(i for i in copy["dormant"] if i in w.rows)
    gone = z.copies[z.head]["deaths"]
    for name, state, ident in (("dormant", "dormant", asleep), ("dead", "dead", gone[0]["id"]), ("unknown", "unknown", 999999999)):
        status, answer = refusal(table, "not_awake", id=ident)
        answer["error"]["values"]["state"] = state
        fx.save(f"organism.refused_{name}", "GET /api/organism/{world}/{id}", answer, src if name == "dormant" else src_z, 0,
                now if name == "dormant" else z.head, None if name != "unknown" else "an id nobody has", status)

    core_cell = max(w.cores, key=lambda c: (sum(x["fossil"] is not None and x["deposited_tick"] >= w.origin for x in w.cores[c]["layers"]),
                                            len(w.cores[c]["layers"]) <= 24, -c))
    for name, cell, note in (("drill.fossils", core_cell, None),
                             ("drill.no_layers", min(c for c, b in w.cores.items() if len(b["layers"]) == 1), None),
                             ("drill.impact", min(c for c, b in w.cores.items() if 3 <= len(b["layers"]) <= 5),
                              "the newest layer and its iridium: this world had no impact")):
        b = w.cores[cell]
        layers = [dict(x) for x in b["layers"]]
        if note:
            layers.append({"age_kyr": 0, "deposited_tick": now, "thickness_mm": 5, "lithology": "ImpactEjecta", "delta13c_x10": -10,
                           "ir_umol": 412, "flags": 4, "fossil": None})
        site = {"elevation_m": frame["elevation_mm"][cell] / 1000, "precipitation_umol_day": frame["precipitation_umol_day"][cell],
                "runoff_umol_day": 0, "temperature_k": frame["temperature_centikelvin"][cell] / 100, "ice_m": frame["ice_mm"][cell] / 1000,
                "plate": b["plate"], "crust_age_myr": b["age_kyr"] / 1000, "vent": b["vent"], "ir_umol": sum(x["ir_umol"] for x in layers)}
        fx.save(name, "GET /api/drill/{world}/{tick}/{cell}", {
            "world": 0, "tick": now, "cell": cell, "site": site, "layer_count": len(layers),
            "total_strata_ir_umol": sum(x["ir_umol"] for x in layers), "fossil_count": sum(x["fossil"] is not None for x in layers), "layers": layers},
            src, 0, now, "; ".join(filter(None, ("site.runoff_umol_day: not stored in the globe frame", note))))
        if name == "drill.fossils":
            fx.save("site.one", "GET /api/site/{world}/{tick}/{cell}", site, src, 0, now, "runoff_umol_day: not stored in the globe frame")
            fx.save("globe.one_place", "GET /api/globe/{world}/{tick}", {"tick": now, "sites": [site]}, src, 0, now,
                    "one of the 2,562 places, to keep the file small; runoff_umol_day as in site.one")
    fx.save("timeline.frame", "GET /api/timeline/{world}/{tick}", frame, src, 0, now)
    fx.save("phylogeny.newest", "GET /api/phylogeny/{world}", {
        "world": 0, "live_population": len(awake), "isolated_clades": run[now]["clades"], "max_generation": max(o["generation"] for o in awake),
        "rows": [{"id": i, "parent_a": r[1], "parent_b": r[2], "birth_tick": r[3], "generation": r[4], "genome_hash": w.gene(i)}
                 for i, r in sorted(w.rows.items(), reverse=True)[:12]]}, src, 0, w.head,
        f"the counts above the rows are those of tick {now}, the newest stored copy")
    trace, = w.traces(now, now)
    fx.save("slowmo.stored", "GET /api/slowmo/{world}/{tick}", {"source": "disk", "sample": trace}, src, 0, now)
    frame_scale = {k: rust_number(k) for k in ("radius_m", "adult_m", "ocean_depth_m", "relief_m", "coriolis_s", "horizontal_m", "ocean_speed_ms",
                                               "air_speed_ms", "gravity_ms2")}
    day_ticks, year_ticks = rust_number("DAY"), 32 * rust_number("DAY")
    fx.save("history.state", "GET /api/history/{world}/{tick}", {
        "tick": now, "hash": copy["digest"], "frame": frame_scale,
        "time_scales": {"division_ticks": 400, "generation_ticks": 2000, "glacial_ticks": 100 * year_ticks, "wilson_ticks": 20000 * year_ticks},
        "life": {"population": len(awake), "spore_count": len(copy["dormant"]), "births": run[now]["births"], "deaths": run[now]["deaths"],
                 "max_nodes": run[now]["max_nodes"], "max_generation": max(o["generation"] for o in awake)},
        "patho": {"active_strains": run[now]["strains_resident"], "live_infected_hosts": run[now]["infected_live"],
                  "dormant_infected_spores": run[now]["infected_dormant"], "prevalence": run[now]["infected_live"] / len(awake)},
        "pending": [[36864, 45056]], "ledger": ["1229300123456"] * 8}, f"{src} and {src_run}/series.jsonl", 0, now, "pending and ledger")
    fx.save("imagination.move", "POST /api/lab/imagination", {
        "world": 0, "tick": now, "organism_id": carried["id"], "horizon": 1, "sandboxed": True, "best_action": [0.2, 0.0, 0.0, 0.0],
        "predicted_s_hat": [round(0.4 * math.exp(-k / 5), 4) for k in range(16)]}, src, 0, now, "all numbers of the plan and the prediction",
        request={"world": 0, "organism_id": carried["id"], "action_plan": [[0.2, 0.0, 0.0, 0.0]] * 4})
    b = body_of(carried)["parts"][:4]
    fx.save("confocal.body", "POST /api/microscopy/confocal", {
        "world": 0, "tick": now, "host_id": carried["id"], "probe_a": 1, "probe_b": 2, "fluorescence_a": 0.25, "fluorescence_b": 0.0,
        "voxel_count": len(b), "packet": {"host_id": carried["id"], "voxels": [
            {"pos_local": [x / 1000 for x in p["at_mm"]], "radius_m": p["radius_mm"] / 1000, "dapi_tissue": 0.8, "cy5_immune": 0.1,
             "loads": [[3, 1, 0.25]] if k == 0 else []} for k, p in enumerate(b)]}}, src, 0, now, "everything but the places and sizes of the parts",
        request={"world": 0, "host_id": carried["id"], "probe_a": "1", "probe_b": "2"})
    genes = [blake3(b"genome a"), blake3(b"genome b")]
    fx.save("ancestry.assay", "GET /api/lab/ancestry", {
        "historical_tick": w.origin, "present_tick": now, "assay_ticks": 4000, "source_organism_ids": [16408, carried["id"]], "genome_blake3": genes,
        "cohort_order": ["historical", "contemporary"], "initial_counts": [2, 2], "end_counts": [0, 3], "descendant_births": [1, 4],
        "cohort_deaths": [3, 3], "log_population_growth": [None, 0.4055], "relative_fitness_w": None,
        "undefined_ratio_reason": "extinct cohort has undefined finite log growth"}, "written by hand in the shape of ancestry.rs", made="all of it")
    fx.save("causal.world", "GET /api/lab/causal", {
        "world": 0, "tick": now, "temperature_k": run[now]["temperature_k"], "sea_level_m": frame["sea_level_m"], "par": run[now]["par"],
        "dust_tau": frame["dust_tau"], "sulfate_tau": frame["sulfate_tau"]}, f"{src} and {src_run}/series.jsonl", 0, now)
    fx.save("forks.made", "POST /api/forks", {"world": 1}, "written by hand", made="all of it")
    fx.save("worlds.made", "POST /api/worlds", {"world": 2}, "written by hand", made="all of it")
    fx.save("probe.applied", "POST /api/probe", {"world": 0, "tick": now + 8, "cell": place, "kind": "thermal-pulse", "applied": True},
            "written by hand", made="all of it", request={"world": 0, "cell": place, "kind": "thermal-pulse", "magnitude": 1.0})
    status, answer = refusal(table, "owner_only")
    fx.save("probe.refused", "POST /api/probe", answer, "written by hand", made="all of it", status=status)

    # ---- the line
    deepest = max((i for i in z.copies[z.head]["awake"]), key=lambda i: (z.rows[i][4], -i))
    line = "GET /api/line/{world}/{id}"
    whole = line_of(z, deepest, z.head)
    fx.save("line.founder", line, whole, src_z, 0, z.head)
    fx.save("line.founder_page1", line, line_of(z, deepest, z.head, limit=8), src_z, 0, z.head)
    fx.save("line.founder_page3", line, line_of(z, deepest, z.head, from_step=16, limit=8), src_z, 0, z.head)
    vent = json.loads(json.dumps(whole))
    last = vent["steps"][-1]
    last["birth_tick"] = 6200
    last["copies"] = [c for c in last["copies"] if c["tick"] >= 6200]
    vent["end"] = {"kind": "vent_cell", "id": last["id"], "tick": 6200, "generation": 0, "founders": None, "missing_id": None}
    vent["steps"] = [s for s in vent["steps"] if s["birth_tick"] >= 6200 or s is last]
    vent["steps"][-2]["parent"] = last["id"]
    for k, s in enumerate(vent["steps"]):
        s["step"] = k
    vent["steps_back"] = len(vent["steps"]) - 1
    fx.save("line.vent_cell", line, vent, src_z, 0, z.head,
            "the founder is turned into a cell that formed at a vent at tick 6,200, and the steps before that tick are left out: no such cell is in the file")
    newest = w.head - w.head % 8
    cut = line_of(w, max(w.rows), newest)
    fx.save("line.record_cut", line, cut, src, 0, newest)
    fx.save("line.other_parent", line, line_of(w, max(w.rows), newest, "second"), src, 0, newest)
    sleeper = next(i for i in sorted(w.rows, reverse=True)
                   if any(c["state"] == "dormant" for s in line_of(w, i, newest)["steps"] for c in s["copies"]))
    fx.save("line.dormant_step", line, line_of(w, sleeper, newest), src, 0, newest)
    bare = json.loads(json.dumps(cut))
    bare["portraits_from_tick"] = None
    for s in bare["steps"]:
        for c in s["copies"]:
            c["portrait"] = False
    fx.save("line.no_portraits", line, bare, src, 0, newest, "portraits taken away, as in a history file from before bodies were stored")
    unrecorded = next(i for i in sorted(copy["awake"]) if i not in w.rows)
    status, answer = refusal(table, "not_on_record", id=unrecorded)
    fx.save("line.refused_not_on_record", line, answer, src, 0, now, None, status)
    status, answer = refusal(table, "record_offline")
    fx.save("line.refused_offline", line, answer, "written by hand", made="all of it", status=status)

    # ---- fate and portrait
    fate = "GET /api/fate/{world}/{id}"
    ended = next(d["id"] for d in reversed(gone) if fate_of(z, d["id"], z.head)["line_ended"])
    parent = max((d["id"] for d in gone), key=lambda i: (descendants(z, i, z.head)["living"], -i))
    early = next(i for i in z.rows if fate_of(z, i, z.head)["death"] == {"tick": None, "cause": "not_recorded"})
    fx.save("fate.awake", fate, fate_of(w, carried["id"], now), src, 0, now)
    fx.save("fate.dormant", fate, fate_of(w, asleep, now), src, 0, now)
    fx.save("fate.dead", fate, fate_of(z, parent, z.head), src_z, 0, z.head)
    fx.save("fate.line_ended", fate, fate_of(z, ended, z.head), src_z, 0, z.head)
    fx.save("fate.dead_not_recorded", fate, fate_of(z, early, z.head), src_z, 0, z.head)
    portrait = "GET /api/portrait/{world}/{tick}/{id}"
    fx.save("portrait.awake", portrait, portrait_of(w, carried["id"], now), src, 0, now)
    largest = max(recorded, key=lambda o: (o["nodes"], -o["id"]))
    fx.save("portrait.largest", portrait, portrait_of(w, largest["id"], now), src, 0, now)
    fx.save("portrait.single_cell", portrait, portrait_of(z, 2, 0), src_z, 0, 0)
    fx.save("portrait.dormant", portrait, portrait_of(w, asleep, now), src, 0, now)
    for key, values in (("no_copy", {"tick": 41000, "nearest_tick": now}), ("body_not_stored", {"from_tick": now})):
        status, answer = refusal(table, key, **values)
        fx.save(f"portrait.refused_{key}", portrait, answer, src, 0, 41000 if key == "no_copy" else w.origin,
                None if key == "no_copy" else "the refusal; the file itself holds bodies in both copies", status)

    # ---- status
    speed = (run[now + SERIES_TICKS]["tick"] - run[now]["tick"]) / (run[now + SERIES_TICKS]["wall_s"] - run[now]["wall_s"])
    settled = {
        **w.head_of(now), "name": w.name, "kind": "main", "state": "running", "stopped_reason": None, "seed": w.seed, "started_utc": utc(started),
        "record_from_tick": w.origin, "founders": 16, "living": len(awake), "dormant": len(copy["dormant"]), "births": run[now]["births"],
        "deaths": run[now]["deaths"], "vent_cells": 0, "caps": {"living": rust_number("FREE_CAP"), "dormant": rust_number("SPORE_CAP")},
        "ticks_per_s": round(speed, 2), "copy_every_ticks": COPY_TICKS, "newest_copy_tick": now, "next_copy_tick": now + COPY_TICKS, "log": "open",
        "record": "open"}
    if settled["founders"] + settled["births"] - settled["deaths"] != settled["living"] + settled["dormant"]:
        raise SystemExit("the counts of the two sources do not fit together")
    both = f"{src} and {src_run}/series.jsonl"
    st = "GET /api/status/{world}"
    fx.save("status.running", st, settled, both, 0, now)
    full = next(r for t, r in sorted(run.items()) if r["spores"] == 65536 and r["population"] == 8192)
    fx.save("status.limits_reached", st, {**settled, "tick": full["tick"], "living": 8192, "dormant": 65536, "births": full["births"], "deaths": full["deaths"],
            "newest_copy_tick": 49152, "next_copy_tick": 57344}, f"{src_run}/series.jsonl", 0, full["tick"])
    fx.save("status.paused", st, {**settled, "state": "paused", "ticks_per_s": 0}, both, 0, now, "state and ticks_per_s")
    fx.save("status.stopped", st, {**settled, "state": "stopped", "stopped_reason": "The carbon in the ledger did not close.", "ticks_per_s": 0,
            "next_copy_tick": None}, both, 0, now, "state, stopped_reason and ticks_per_s")
    fx.save("status.first_minute", st, {**settled, "ticks_per_s": None}, both, 0, now, "ticks_per_s")
    fx.save("status.empty", st, {**settled, "living": 0, "deaths": settled["births"] + 16 - 312, "dormant": 312}, both, 0, now,
            "nobody is awake and 312 are dormant")
    fx.save("status.nothing_alive", st, {**settled, "living": 0, "dormant": 0, "deaths": settled["births"] + 16}, both, 0, now, "everything has died")
    fx.save("status.log_offline", st, {**settled, "log": "offline"}, both, 0, now, "log")
    fx.save("status.record_offline", st, {**settled, "record": "offline"}, both, 0, now, "record")
    zc = z.copies[z.head]
    fx.save("status.restarted", st, {
        **settled, **z.head_of(z.head), "seed": z.seed, "started_utc": day + "01:12:40Z", "record_from_tick": 0, "living": len(zc["awake"]),
        "dormant": 0, "births": sum(r[3] > 0 for r in z.rows.values()), "deaths": len(z.rows) - len(zc["awake"]),
        "newest_copy_tick": z.head, "next_copy_tick": 16384}, src_z, 0, z.head, "started_utc and ticks_per_s")
    fx.save("status.prepared", st, {
        **settled, "world": 999, "world_key": blake3(b"prepared example")[:16], "tick": e["tick"], "name": e["name"], "kind": "prepared", "state": "paused",
        "seed": e["seed"], "founders": None, "record_from_tick": e["tick"], "ticks_per_s": 0, "newest_copy_tick": None, "next_copy_tick": None},
        "artifacts/qa_checkpoints/index.json", 999, e["tick"], "the counts, taken from the main world: the prepared files cannot be opened today")
    status, answer = refusal(table, "unknown_world")
    fx.save("status.refused_unknown", st, answer, "written by hand", made="all of it", status=status)

    # ---- about
    report = json.loads((ROOT / "verification/report/subsystems.json").read_text())
    standing = {"pass": "pass", "fail": "fail", "unverified": "open"}
    scales = [("radius_m", "Planet radius", "m", "Earth's is 6,371 km. The planet is small on purpose."),
              ("adult_m", "Length of a grown body", "m", "Bodies have their real size."),
              ("ocean_depth_m", "Depth of the sea", "m", "Kept between 50 and 200 body lengths."),
              ("relief_m", "Height of the land", "m", "Mountains are low because the planet is small."),
              ("gravity_ms2", "Gravity", "m/s2", "As on Earth.")]
    limits = [("living", "Bodies awake at once", "FREE_CAP", "bodies", "Set by the computer, not by the planet."),
              ("dormant", "Dormant bodies at once", "SPORE_CAP", "bodies", "Set by the computer, not by the planet."),
              ("strata", "Layers kept for one place", "STRATA_CAP", "layers", "When there are more, two old neighbours are joined.")]
    swim_check = "Active motility > 3x drift and positive taxis vs shuffled sensors"
    figures = [
        ("living", "Living", "bodies", "Bodies that are awake: they feed, move and can have offspring.",
         "Not everyone alive. Dormant bodies are counted apart. At most 8,192 can be awake because of the computer, not because of the planet.",
         "sim-life/src/lib.rs", "Life::metrics", None, "/api/status/{world}", ["living"], []),
        ("dormant", "Dormant", "bodies", "Bodies that rest without feeding or moving. Each keeps its number and may wake.",
         "Not dead, and not offspring.", "sim-life/src/lib.rs", "Life::metrics", None, "/api/status/{world}", ["dormant"], []),
        ("organism_own_speed", "Own speed", "mm/s", "How fast the body moves against the water around it by its own force, now.",
         "Not how fast it moves over the ground. The water carries most bodies much faster.", "sim-life/src/mechanics.rs", "Mechanics::step",
         "Purcell scallop Stokes vs inertial ablation", "/api/organism/{world}/{id}", [], ["adult_m"]),
        ("steering_gain", "Steering gain", "mm", "How much closer to food bodies get with their own senses than the same bodies with their senses shuffled.",
         "Not a success of one body: it is the middle of the tested group.", "sim-life/src/lib.rs", "Life::taxis_assay_world", swim_check,
         "/api/question/{world}", [], ["adult_m"])]
    fx.save("about.server", "GET /api/about", {
        "engine_commit": commit, "engine_changed": engine["build_dirty"], "program_blake3": engine["binary_blake3"], "engine_format": copy["format"],
        "physics": "v21-r2", "wire_version": 2,
        "checks": {"passed": report["passed_checks"], "failed": report["failed_checks"], "open": report["unverified_checks"],
                   "gates_blake3": report["gates_blake3"], "engine_commit": None,
                   "items": [{"gate": c["gate"], "name": c["requirement"], "standing": standing[c["status"]], "evidence": c["evidence"][:120]}
                             for c in report["checks"]]},
        "scales": [{"key": k, "label": label, "value": frame_scale[k], "unit": u, "meaning": m} for k, label, u, m in scales]
        + [{"key": "day_ticks", "label": "Length of a day", "value": day_ticks, "unit": "ticks", "meaning": "512 seconds of the world. A year has 32 days."}],
        "limits": [{"key": k, "label": label, "value": rust_number(n), "unit": u, "meaning": m} for k, label, n, u, m in limits],
        "figures": [{"key": k, "label": label, "unit": u, "counted": c, "not": n, "computed": {"file": f, "function": g}, "check": check, "source": s,
                     "limits": lim, "scales": sc} for k, label, u, c, n, f, g, check, s, lim, sc in figures]},
        f"{src_run}/run.json, verification/report/subsystems.json and protocol/src/lib.rs",
        made="the texts of scales, limits and figures: lane S writes figures.json, with one entry for every key")

    # ---- series
    def row(r, before, extra=()):
        return {"tick": r["tick"], "living": r["population"], "dormant": r["spores"], "births": before and r["births"] - before["births"],
                "deaths": before and r["deaths"] - before["deaths"], "nodes_max": r["max_nodes"], "nodes_median": None, "largest_family_share": None,
                "temperature_k": round(r["temperature_k"], 3), "sea_level_m": None, **dict(extra)}

    def rows(series, first, last):
        ticks = [t for t in sorted(series) if t % SERIES_TICKS == 0 or t == min(series)]
        return [row(series[t], series[ticks[k - 1]] if k else None) for k, t in enumerate(ticks) if first <= t <= last]
    kept = rows(run, w.origin, 98304)
    for r in kept:
        if r["tick"] in w.copies:
            r["nodes_median"] = middle(o["nodes"] for o in w.copies[r["tick"]]["awake"].values())
            r["largest_family_share"] = family_share(w, w.origin, r["tick"])
        if r["tick"] in (now, 43008, 45056, 47104):
            r["sea_level_m"] = round(w.globe(r["tick"])["sea_level_m"], 4)
    se = "GET /api/series/{world}"
    head = {**w.head_of(98304), "record_from_tick": w.origin, "every_ticks": SERIES_TICKS}
    fx.save("series.continued", se, {**head, "rows": kept, "next_from": None, "events": []}, f"{src_run}/series.jsonl", 0, 98304,
            "world_key belongs to the same start state")
    fx.save("series.page1", se, {**head, "rows": kept[:8], "next_from": kept[8]["tick"], "events": []}, f"{src_run}/series.jsonl", 0, 98304)
    seeded = short(a.run_from_zero)
    fx.save("series.from_zero", se, {
        "world": 0, "world_key": blake3(b"seed 21 example")[:16], "tick": 98304, "record_from_tick": 0, "every_ticks": SERIES_TICKS,
        "rows": rows(zero, 0, 98304), "next_from": None, "events": []}, f"{seeded}/series.jsonl", 0, 98304, "world_key")
    fx.save("series.eruption", se, {
        "world": 1, "world_key": blake3(b"eruption example")[:16], "tick": 98304, "record_from_tick": w.origin, "every_ticks": SERIES_TICKS,
        "rows": rows(far, w.origin, 98304), "next_from": None,
        "events": [{"kind": "great_eruption", "tick": w.origin + 1, "cell": 0, "by_people": True}]}, f"{src_far}/series.jsonl", 1, 98304,
        "world number and key; the place of the eruption")

    # ---- since
    si = "GET /api/since/{world}"
    ended_since = next(d["id"] for d in gone if d["id"] in z.copies[COPY_TICKS]["awake"] and d["tick"] > COPY_TICKS and fate_of(z, d["id"], z.head)["line_ended"])
    parent_since = next(d["id"] for d in gone if d["id"] in z.copies[COPY_TICKS]["awake"] and d["tick"] > COPY_TICKS
                        and fate_of(z, d["id"], z.head)["descendants"]["living"] > 0)
    still = min(i for i in z.copies[COPY_TICKS]["awake"] if i in zc["awake"])
    answer = since_of(z, COPY_TICKS, z.head, (ended_since, parent_since, still))
    fx.save("since.from_zero", si, answer, src_z, 0, z.head)
    woken = min(i for i in w.copies[w.origin]["dormant"] if i in w.copies[now]["awake"] and i in w.rows)
    answer = since_of(w, w.origin, now, (woken,), {woken: [40512, 40576]})
    answer["survivors"]["lines"] = answer["survivors"]["lines"][:64]
    fx.save("since.continued", si, answer, src, 0, now, "at most 64 lines, to keep the file small; 392 of the 904 deaths are older than the 512 the file holds; the two ticks of woke_between")
    answer = since_of(w, 40800, now, (carried["id"],))
    answer["survivors"]["lines"] = answer["survivors"]["lines"][:16]
    answer["then"]["dormant"] = round(0.97 * answer["now"]["dormant"])
    fx.save("since.little_changed", si, answer, src, 0, now, "at most 16 lines; then.dormant is set 3 % below now.dormant")
    census = answer["now"]
    fx.save("since.no_time_passed", si, {**w.head_of(now), "from_tick": now, "born": 0, "died": 0, "causes": [], "then": census, "now": census,
            "survivors": {"left": census["total"], "lines": []}, "followed": []}, src, 0, now,
            "lines left out")
    for key, values in (("world_restarted", {"date": "25 December 2026", "started_utc": day + "01:12:40Z", "world_key": z.key}),
                        ("deaths_not_recorded", {"from_tick": copy["deaths"][0]["tick"]}), ("tick_ahead", {"tick": 60000, "now": now}),
                        ("before_record", {"from_tick": w.origin})):
        status, answer = refusal(table, key, **values)
        fx.save(f"since.refused_{key}", si, answer, src, 0, now, "the date" if key == "world_restarted" else None, status)

    # ---- families
    sh = "GET /api/shares/{world}"
    first, second = roots_of(z, 0, 0), roots_of(z, 0, COPY_TICKS)
    a1, a2 = ({i: n / sum(s.values()) for i, n in s.items()} for s in (first, second))
    between = {t: {i: a1[i] * (1 - x) + a2.get(i, 0) * x for i in a1} for t in (2048, 4096, 6144) for x in ((t / COPY_TICKS) ** 0.5,)}
    answer = shares_of(z, 0, [0, COPY_TICKS], between)
    for r in answer["rows"]:
        r["living"] = r["living"] if r["living"] is not None else round(16 + (3685 - 16) * (r["tick"] / COPY_TICKS) ** 2)
    fx.save("shares.founders", sh, answer, src_z, 0, COPY_TICKS, "the rows at ticks 2,048, 4,096 and 6,144, drawn between the two stored copies")
    fx.save("shares.continued", sh, shares_of(w, w.origin, [w.origin, now]), src, 0, now)

    # ---- prepared worlds
    labels = {
        "canonical-200k": ("Main world at tick 200,000", "This is a prepared world. It is an older main world, stopped at tick 200,000."),
        "forked-twin": ("Untouched twin", "This is a prepared world. It is a copy in which nothing was changed."),
        "viral-2c": ("Viruses", "This is a prepared world. People released a virus here at tick 200,000 to see what follows."),
        "bolide-impact": ("Impact", "This is a prepared world. People let a rock fall here at tick 200,001 to see what follows."),
        "lip-eruption": ("Eruption", "This is a prepared world. People started an eruption here at tick 200,001 to see what follows."),
        "snowball-glacier": ("Frozen", "This is a prepared world. People made its sun weaker to see what follows."),
        "terrestrial-rain-river": ("Walker", "This body did not evolve. People built it to test walking on land.")}
    items = [{"name": c["name"], "label": labels[c["name"]][0], "sentence": labels[c["name"]][1], "state": "old_format",
              "missing": "The stored file has an old format. It must be made again with today's physics.", "seed": c["seed"], "tick": c["tick"],
              "certified": c["certified"]} for c in index]
    fx.save("prepared.today", "GET /api/prepared", {"items": items, "open_world": None}, "artifacts/qa_checkpoints/index.json", made="labels and sentences")
    ready = json.loads(json.dumps(items))
    ready[4].update(state="open", missing=None)
    ready[3].update(state="ready", missing=None)
    ready[5].update(state="missing", missing="This prepared world has not been made yet.", seed=None, tick=None)
    fx.save("prepared.one_open", "GET /api/prepared", {"items": ready, "open_world": 999}, "artifacts/qa_checkpoints/index.json",
            made="labels, sentences and states: no file of today's format exists")

    write_people(fx, table, w, src, carried, place, counts, awake)
    write_question(a, fx, table, w, z, src, src_z, src_run)
    write_experiments(fx, table, w, src_run, src_far, run, far)


def answer_counts(rows):
    out = dict.fromkeys(("moved_by_itself", "water_carried_it", "did_not_move", "could_not_tell", "died", "not_finished"), 0)
    for r in rows:
        out[r] += 1
    return out


def write_people(fx, table, w, src, carried, place, counts, awake):
    """The people log. Its entries are made; places, bodies and genes are real."""
    now, key, day = 40960, w.key, "2026-12-25T"
    made = "the log itself: nobody wrote this one. Bodies, places and genes are from the history file, and the chain of hashes holds"
    here = {"world": 0, "world_key": key}
    ids = [o["id"] for o in awake]
    path = {}
    for t in w.traces(now, now + 256):
        for p in t["poses"]:
            path.setdefault(p["id"], []).append((t["tick"], p["cell"], p["pos"]))
    whole = {i: v for i, v in path.items() if len(v) == 257 and len({c for _, c, _ in v}) == 1}
    # A body that moved and whose way the history file holds, and a secret of the day under which the rule draws it.
    moved = {i for i, v in whole.items() if sum(math.dist(a[2], b[2]) for a, b in zip(v, v[1:])) > 0.01}
    seq, watched = 464, min(moved)
    secret = next(t for t in (blake3(f"example secret {k}".encode()) for k in range(10 ** 6)) if ids[lot(t, seq, now, len(ids))[1]] == watched)
    o = w.copies[now]["awake"][watched]

    log = Log(key)
    first_lot = {"day_utc": day[:-1], "secret_hash": blake3(secret.encode()), "ended": None}
    blank = {"opened_seq": None, "answer": None, "from_tick": None, "to_tick": None, "own_mm": None, "water_mm": None, "rose_mm": None, "disagree": None,
             "late": None, "track": None}
    undrawn = dict.fromkeys(("candidates", "drawn_in_cell", "secret_seq", "value", "index"))

    def drawing(n, tick, among, cell=None):
        """What the entry of an opened watch says about its draw."""
        value, index = lot(secret, n, tick, len(among))
        return {"candidates": len(among), "drawn_in_cell": cell, "secret_seq": 1, "value": f"{value:016x}", "index": index}

    def draw_of(n, tick, d):
        """The same in the answer to whoever opened it."""
        return {"seq": n, "tick": tick, "value": d["value"], "candidates": d["candidates"], "index": d["index"], "cell": d["drawn_in_cell"],
                "secret_seq": d["secret_seq"], "secret_hash": first_lot["secret_hash"]}
    populated = [c for c in range(CELLS) if counts[c]]
    looked_at = {}
    for n in range(1, seq):
        minute = n * 700 // seq
        when = f"{day}{minute // 60:02d}:{minute % 60:02d}:{60 * (n * 700 % seq) // seq:02d}Z"
        if n == 1:
            log.add("lot", when, first_lot)
        elif n % 29 != 7:
            c = populated[n * n % len(populated) // 3]
            looked_at.setdefault(c, []).append(when)
            log.add("look", when, {}, now - 8 * (n % 40), c)
        else:
            tick = now - 8 * (n % 40)
            # Some visitors choose the place, and the body is drawn there.
            chosen = populated[n % len(populated)] if n % 8 == 2 else None
            among = [i for i in awake if chosen in (None, i["cell"])]
            d = drawing(n, tick, among, chosen)
            log.add("watch", when, {"number": 1 + n // 29, "stage": "opened", **blank, **d}, tick, among[d["index"]]["cell"], among[d["index"]]["id"])
    number = 1 + sum(r["kind"] == "watch" for r in log.rows)
    drawn_now = drawing(seq, now, ids)
    log.add("watch", day + "12:01:05Z", {"number": number, "stage": "opened", **blank, **drawn_now}, now, o["cell"], watched, mine=True)
    at = [p for _, _, p in whole[watched]]
    body_path = [[round(1000 * (p[k] - at[0][k]), 2) for k in range(3)] for p in at[::4]]
    own = round(8000 * o["own_ms"], 3)
    # It pushed with nothing, so its level way is that of the water; what is left is the change of height.
    water_path = [[x, y, 0.0] for x, y, _ in body_path]
    carried_mm, rose_mm = round(sum(math.dist(a, b) for a, b in zip(water_path, water_path[1:])), 1), body_path[-1][2]
    seen = {"number": number, "stage": "answered", "opened_seq": seq, "answer": "moved_by_itself", "from_tick": now, "to_tick": now + 256, "own_mm": own,
            "water_mm": carried_mm, "rose_mm": rose_mm, "disagree": own < 1, "late": False, "track": blake3(b"the stored way of the example"), **undrawn}
    answered = log.add("watch", day + "12:01:40Z", seen, now + 256, o["cell"], watched, text="It turned once, slowly.", state="waiting", mine=True)
    # The answers of two days, and of them those whose body was drawn from all that were awake.
    days = {"2026-12-24": (answer_counts(["water_carried_it"] * 50 + ["did_not_move"] * 20 + ["not_finished"] * 4),
                           answer_counts(["water_carried_it"] * 44 + ["did_not_move"] * 17 + ["not_finished"] * 3)),
            "2026-12-25": (answer_counts(["water_carried_it"] * 68 + ["did_not_move"] * 41 + ["could_not_tell"] * 20 + ["died"] * 3 + ["not_finished"] * 5),
                           answer_counts(["water_carried_it"] * 60 + ["did_not_move"] * 35 + ["could_not_tell"] * 16 + ["died"] * 3 + ["not_finished"] * 4))}
    earlier, by_lot = ({k: sum(d[part][k] for d in days.values()) for k in answer_counts([])} for part in (0, 1))

    def counted(answer):
        """The counts with one more answer of this kind."""
        return {"counts": {**earlier, answer: earlier[answer] + 1}, "counts_by_lot": {**by_lot, answer: by_lot[answer] + 1}}

    opened = {"seq": seq, "number": number, **here, "organism": watched, "cell": o["cell"], "watch_ticks": 256, "begin_by_tick": now + 1024,
              "begin_from_tick": now, "draw": draw_of(seq, now, drawn_now)}
    drawn = made + ". The body follows from log number, tick and the secret of the day by the rule in the document"
    fx.save("watch.opened", "POST /api/watches", opened, src, 0, now, drawn, 201, {"request_id": request_id("a watch"), **here, "cell": None})
    crowd = [i["id"] for i in awake if i["cell"] == place]
    d2 = drawing(seq + 9, now, crowd, place)
    in_place = {**opened, "seq": seq + 9, "number": number + 1, "organism": crowd[d2["index"]], "cell": place, "begin_from_tick": now + 24,
                "draw": draw_of(seq + 9, now, d2)}
    asked = {"request_id": request_id("a watch in one place"), **here, "cell": place}
    fx.save("watch.opened_in_place", "POST /api/watches", in_place, src, 0, now, drawn, 201, asked)
    fx.save("watch.opened_again", "POST /api/watches", in_place, src, 0, now, drawn + ". The same request a second time: status 200 and the first answer",
            200, asked)
    fx.save("watch.opened_gone", "POST /api/watches", {**opened, "begin_from_tick": None}, src, 0, now,
            drawn + ". begin_from_tick: the body died or fell dormant between the draw and the first step after it", 201,
            {"request_id": request_id("a watch of a body that is gone"), **here, "cell": None})
    for k, values in (("world_paused", {}), ("nobody_awake", {"tick": now}), ("limit_watches", {"limit": 40}), ("log_offline", {}), ("log_busy", {}),
                      ("other_origin", {}), ("try_again", {"seconds": 8}), ("not_recorded", {})):
        status, answer = refusal(table, k, **values)
        fx.save(f"watch.refused_{k}", "POST /api/watches", answer, "written by hand", made="all of it", status=status)

    answer_at = "POST /api/watch/{seq}/answer"
    result = {"seq": answered["seq"], "opened_seq": seq, "number": number, "organism": watched, "from_tick": now, "to_tick": now + 256,
              "answer": "moved_by_itself",
              "measured": {"own_mm": own, "water_mm": carried_mm, "rose_mm": rose_mm, "every_ticks": 4, "body_path_mm": body_path, "water_path_mm": water_path},
              "disagree": own < 1, "late": False, **counted("moved_by_itself")}
    said = made + ". The way of the body is the recorded one; the way of the water is its level part, because the water itself is not recorded"
    fx.save("watch.answered", answer_at, result, src, 0, now + 256, said, 201,
            {"request_id": request_id("its answer"), "answer": "moved_by_itself", "from_tick": now, "to_tick": None, "text": "It turned once, slowly."})
    calm = {**result, "answer": "water_carried_it", "disagree": False, **counted("water_carried_it")}
    fx.save("watch.answered_agree", answer_at, calm, src, 0, now + 256, said, 201,
            {"request_id": request_id("another answer"), "answer": "water_carried_it", "from_tick": now, "to_tick": None, "text": ""})
    fx.save("watch.answered_late", answer_at, {**calm, "measured": None, "disagree": None, "late": True, "counts": earlier, "counts_by_lot": by_lot},
            src, 0, now + 256, said + ". It came more than 30 minutes after the watch was opened, so its watch stays among those not finished", 201,
            {"request_id": request_id("a late answer"), "answer": "water_carried_it", "from_tick": now, "to_tick": None, "text": ""})
    died = {**result, "answer": "died", "to_tick": now + 96, "disagree": False, **counted("died"),
            "measured": {**result["measured"], "water_mm": round(carried_mm * 24 / 64, 1), "rose_mm": body_path[24][2], "body_path_mm": body_path[:25],
                         "water_path_mm": water_path[:25]}}
    fx.save("watch.died", answer_at, died, src, 0, now + 96, said + "; the death", 201,
            {"request_id": request_id("it died"), "answer": "died", "from_tick": now, "to_tick": now + 96, "text": ""})
    fx.save("watch.not_finished", answer_at, {**result, "answer": "not_finished", "to_tick": now + 40, "measured": None, "disagree": None,
            **counted("not_finished")}, src, 0, now + 40, said, 201,
            {"request_id": request_id("a watch that is left"), "answer": "not_finished", "from_tick": now, "to_tick": now + 40, "text": ""})
    for k in ("already_answered", "not_your_watch"):
        status, answer = refusal(table, k)
        fx.save(f"watch.refused_{k}", answer_at, answer, "written by hand", made="all of it", status=status)
    status, answer = refusal(table, "unknown_address")
    fx.save("unknown_address", None, answer, "written by hand", made="all of it", status=status)
    fx.save("watches.none_moved", "GET /api/watches/{world}", {**w.head_of(now), "counts": earlier, "counts_by_lot": by_lot, "days": [
        {"day_utc": d, "counts": all_, "counts_by_lot": lot_} for d, (all_, lot_) in days.items()]}, src, 0, now, made)
    fx.save("watches.empty", "GET /api/watches/{world}", {**w.head_of(now), "counts": answer_counts([]), "counts_by_lot": answer_counts([]), "days": []},
            src, 0, now, made)

    # ---- looks
    began = log.rows[0]["utc"]
    visits = [len(looked_at.get(c, ())) for c in range(CELLS)]
    seen_place = max(looked_at, key=lambda c: len(looked_at[c]))
    unseen = next(c for c in sorted(range(CELLS), key=lambda c: -counts[c]) if not visits[c])
    fx.save("looks.all", "GET /api/looks/{world}", {**w.head_of(now), "log_began_utc": began, "visits": visits}, src, 0, now, made)
    for name, c in (("looks.place_seen", seen_place), ("looks.place_unseen", unseen)):
        fx.save(name, "GET /api/looks/{world}/{cell}", {**w.head_of(now), "log_began_utc": began, "cell": c, "visits": visits[c],
                "last_utc": max(looked_at[c]) if c in looked_at else None}, src, 0, now, made)
    look = {**here, "visit": "5b1f0c7e2a9d4438", "cell": seen_place}
    fx.save("look.stored", "POST /api/looks", {"world_key": key, "cell": seen_place, "stored": True, "visits": visits[seen_place] + 1}, src, 0, now, made,
            201, look)
    fx.save("look.already", "POST /api/looks", {"world_key": key, "cell": seen_place, "stored": False, "visits": visits[seen_place] + 1}, src, 0, now, made,
            200, look)

    # ---- keep and the collection
    def download(o, number, seq, when, words):
        data = {"format": "genesis specimen 1", "world_key": key, "seed": w.seed, "engine_commit": w.commit, "engine_format": 15, "tick": now,
                "organism": o["id"], "parent": o["parent"] or None, "second_parent": o["second"] or None, "birth_tick": o["birth"],
                "generation": o["generation"], "cell": o["cell"], "state": "awake", "genome_hash": w.gene(o["id"]), "genes_changed_since_birth": False,
                "genome": o["genome"], "body": body_of(o)}
        return {**data, "number": number, "seq": seq, "utc": when, "digest": blake3(canonical(data)), "words": words}
    kept_at = len(log.rows) + 1
    words = {"state": "waiting", "name": "Grey fan", "text": f"{carried['nodes']} parts. The water carried it the whole time I looked.", "signed": "J."}
    full = download(carried, 1, kept_at, day + "12:03:00Z", words)
    log.add("specimen", full["utc"], {"number": 1, "genome_hash": full["genome_hash"], "digest": full["digest"]}, now, carried["cell"], carried["id"],
            words["name"], words["text"], words["signed"], "waiting", True)
    dead = next(d for d in w.copies[now]["deaths"] if d["id"] in w.copies[w.origin]["awake"] and d["id"] in w.rows
                and fate_of(w, d["id"], now)["line_ended"] and w.copies[w.origin]["awake"][d["id"]]["nodes"] <= 9)
    lost = w.copies[w.origin]["awake"][dead["id"]]
    second = {**download(lost, 2, kept_at + 1, day + "12:05:00Z", NO_WORDS), "tick": w.origin}
    log.add("specimen", second["utc"], {"number": 2, "genome_hash": second["genome_hash"], "digest": second["digest"]}, w.origin, lost["cell"], lost["id"])
    kept = {"seq": kept_at, "number": 1, "world_key": key, "organism": carried["id"], "tick": now, "state": "awake", "genome_hash": full["genome_hash"],
            "digest": full["digest"], "genes_match": True, "genes_changed_since_birth": False, "birth_genes": genes_from(w, carried["id"]), "words": words}
    keeping = {"request_id": request_id("a specimen"), **here, "organism": carried["id"], "name": "Grey fan", "text": words["text"], "signed": "J."}
    fx.save("keep.kept", "POST /api/specimens", kept, src, 0, now, made, 201, keeping)
    fx.save("keep.genes_changed", "POST /api/specimens", {**kept, "genes_match": False, "genes_changed_since_birth": True}, src, 0, now,
            made + ". A virus changed its genes after its birth, which the record has: made", 201, keeping)
    fx.save("keep.genes_unknown", "POST /api/specimens", {**kept, "genes_match": None, "genes_changed_since_birth": True, "birth_genes": "unknown"}, src,
            0, now, made + ". A virus changed its genes before the first copy of this world: made", 201, keeping)
    unknown = fate_of(w, carried["id"], now)
    fx.save("fate.genes_unknown", "GET /api/fate/{world}/{id}", {**unknown, "genome_hash": None, "birth_genes": "unknown"}, src, 0, now,
            "genome_hash and birth_genes, as for a body whose genes a virus changed before the first copy of this world")
    for k, values in (("died_before_keep", {"tick": dead["tick"]}), ("genes_do_not_match", {}), ("already_kept", {"id": carried["id"], "number": 1}),
                      ("limit_specimens", {"limit": 20}), ("deaths_not_recorded", {"from_tick": w.origin}), ("too_large", {"bytes": 4096}), ("world_restarted", {"date": "25 December 2026"}),
                      ("bad_parameter", {"name": "name", "why": "at most 40 characters"})):
        status, answer = refusal(table, k, **values)
        fx.save(f"keep.refused_{k}", "POST /api/specimens", answer, src if k == "died_before_keep" else "written by hand", made="all of it", status=status)

    def card(d, words, status):
        return {**{k: d[k] for k in ("number", "seq", "utc", "world_key", "tick", "organism", "cell", "generation", "genome_hash", "digest", "body")},
                "world_runs": True, "pigment_nm": d["genome"]["pigment_nm"], "words": words, "status": status}

    def standing(ident):
        f = fate_of(w, ident, now)
        return {"state": f["state"], "living": f["descendants"]["living"], "dormant": f["descendants"]["dormant"], "at_tick": now, "line_ended": f["line_ended"]}
    cards = [card(second, NO_WORDS, standing(lost["id"])), card(full, words, None)]
    fx.save("collection.two", "GET /api/specimens", {"total": 2, "items": cards, "next_before": None}, src, 0, now, made)
    fx.save("collection.line_ended", "GET /api/specimens", {"total": 1, "items": cards[:1], "next_before": None}, src, 0, now, made)
    fx.save("collection.others_see", "GET /api/specimens", {"total": 2, "items": [cards[0], {**cards[1], "words": {**NO_WORDS, "state": "waiting"}}],
            "next_before": None}, src, 0, now, made)
    fx.save("collection.empty", "GET /api/specimens", {"total": 0, "items": [], "next_before": None}, "written by hand", made="all of it")
    fx.save("specimen.download", "GET /api/specimen/{number}", full, src, 0, now, made)
    status, answer = refusal(table, "no_such_specimen", number=3)
    fx.save("specimen.refused_unknown", "GET /api/specimen/{number}", answer, "written by hand", made="all of it", status=status)

    # ---- the rest of the log, one entry of every kind
    waiting = log.add("note", day + "12:07:00Z", {"about_seq": None}, now, place, text="Many of them hold on to the same stone.", state="waiting", mine=True)
    log.add("note", day + "12:09:00Z", {"about_seq": waiting["seq"]}, now, place, text="I counted eleven.", signed="Mira", state="shown")
    log.add("note", day + "12:10:00Z", {"about_seq": None}, now, None, text="removed", state="hidden")
    log.add("prediction", day + "12:12:00Z", {"measure": "living", "base_tick": 81920, "base_value": 5569, "at_tick": 90112, "direction": "fewer"}, 82500)
    log.add("outcome", day + "14:50:00Z", {"measure": "living", "base_tick": 81920, "base_value": 5569, "at_tick": 90112, "value": 4702, "happened": "fewer",
                                           "expected_it": 7, "predictions": 13, "stopped_tick": None}, 90112)
    log.add("outcome", day + "14:51:00Z", {"measure": "swim_speed", "base_tick": 81920, "base_value": 0.02, "at_tick": 98304, "value": None, "happened": None,
                                           "expected_it": 0, "predictions": 2, "stopped_tick": 96256}, 96256)
    planned = log.add("plan", day + "15:00:00Z", {"change": "great_eruption", "from_tick": w.origin, "run_ticks": 16384, "measure": "living",
                                                  "direction": "fewer", "dice_runs": 3}, 98304, mine=True)
    log.add("result", day + "18:20:00Z", {"plan_seq": planned["seq"], "verdict": "hint", "stopped_tick": None, "stopped_reason": None}, 98304)
    log.add("test", day + "18:30:00Z", {"test": f"{w.seed}-98304-f15-own_settings", "speed_over_drift": 0.297, "steering_gain_mm": -0.185, "bodies": 25,
                                        "group_rule": 1, "reached_both": False}, 98304)
    log.add("correction", day + "18:40:00Z", {"about_seq": waiting["seq"] + 1, "text": "The place of this note was wrong. It is the next one to the north."}, 98304)
    newest = log.entries[::-1]
    shown = [x for x in newest if x["kind"] != "look"]
    ld = [{"day_utc": "2026-12-25", "looks": sum(r["kind"] == "look" for r in log.rows), "places": len(looked_at)}]
    lg = "GET /api/log"
    page = shown[:16]
    fx.save("log.newest", lg, {"log_began_utc": began, "total": len(log.rows), "entries": page, "look_days": ld, "next_before": page[-1]["seq"]}, src, 0,
            98304, made)
    fx.save("log.looks", lg, {"log_began_utc": began, "total": len(log.rows), "entries": [x for x in newest if x["kind"] == "look"][:5], "look_days": ld,
            "next_before": next(x["seq"] for x in newest[::-1] if x["kind"] == "look") + 1}, src, 0, 98304, made)
    fx.save("log.empty", lg, {"log_began_utc": began, "total": 0, "entries": [], "look_days": [], "next_before": None}, "written by hand", made="all of it")
    status, answer = refusal(table, "log_offline")
    fx.save("log.refused_offline", lg, answer, "written by hand", made="all of it", status=status)
    fx.save("entry.one", "GET /api/entry/{seq}", {"entry": waiting}, src, 0, now, made)
    status, answer = refusal(table, "no_such_entry", seq=99999)
    fx.save("entry.refused_unknown", "GET /api/entry/{seq}", answer, "written by hand", made="all of it", status=status)
    draws = sum(r["kind"] == "watch" and x["data"]["stage"] == "opened" for r, x in zip(log.rows, log.entries))
    check = {"entries": len(log.rows), "checked_utc": day + "18:41:00Z", "holds": True, "first_bad_seq": None, "newest_hash": log.prev,
             "draws": {"checked": 0, "waiting": draws, "lost": 0}}
    fx.save("log_check.holds", "GET /api/log/check", check, src, 0, 98304, made)
    fx.save("log_check.broken", "GET /api/log/check", {**check, "holds": False, "first_bad_seq": seq}, src, 0, 98304, made + ". The fault is made")
    fx.save("log_rows.vector", None, {"first_prev": log.first, "author_key": MY_KEY, "rows": log.rows[:2] + [
        r for r in log.rows if r["seq"] in (waiting["seq"], waiting["seq"] + 1)],
        "words": [x for x in log.words if x["hash"] in (waiting["text_hash"], log.rows[waiting["seq"]]["text_hash"])]},
        "rows as people.sqlite stores them, to test a reader of the chain", 0, now, made)

    noted = {"seq": waiting["seq"], "utc": waiting["utc"], "words": waiting["words"]}
    fx.save("note.waiting", "POST /api/notes", noted, src, 0, now, made, 201, {
        "request_id": request_id("a note"), **here, "tick": now, "cell": place, "organism": None, "about_seq": None, "text": waiting["words"]["text"], "signed": ""})
    status, answer = refusal(table, "limit_notes", limit=20)
    fx.save("note.refused_limit", "POST /api/notes", answer, "written by hand", made="all of it", status=status)
    fx.save("mine.export", "GET /api/mine", {"exported_utc": day + "19:00:00Z", "entries": [x for x in log.entries if x["mine"]]}, src, 0, now, made)
    fx.save("mine.deleted_words", "POST /api/mine/delete_words", {"deleted": 3, "cleared": True}, "written by hand", made="all of it")
    fx.save("mine.deleted_words_later", "POST /api/mine/delete_words", {"deleted": 3, "cleared": False}, "written by hand", made="all of it")
    fx.save("owner.waiting", "GET /api/owner/waiting", {"total": 3, "items": [
        {"seq": x["seq"], "utc": x["utc"], "kind": x["kind"], "words": x["words"]} for x in newest if x["words"]["state"] == "waiting"], "next_before": None,
        "log": {"entries": len(log.rows), "newest_hash": log.prev}}, src, 0, now, made)
    for state, action, cleared in (("shown", "show", None), ("deleted", "delete", True)):
        fx.save(f"owner.{state}", "POST /api/owner/words", {"seq": waiting["seq"], "state": state, "cleared": cleared}, "written by hand", made="all of it",
                request={"seq": waiting["seq"], "action": action})
    status, answer = refusal(table, "owner_only")
    fx.save("owner.refused", "POST /api/owner/words", answer, "written by hand", made="all of it", status=status)

    # ---- the next day: the secret of the first one is out
    log.add("lot", "2026-12-26T00:00:07Z", {"day_utc": "2026-12-26", "secret_hash": blake3(blake3(b"the secret of the next day").encode()),
                                            "ended": {"seq": 1, "day_utc": day[:-1], "secret": secret}})
    fx.save("log.lots", lg, {"log_began_utc": began, "total": len(log.rows), "entries": [x for x in log.entries[::-1] if x["kind"] == "lot"], "look_days": ld,
            "next_before": None}, src, 0, 98304, made)
    fx.save("log_check.next_day", "GET /api/log/check", {**check, "entries": len(log.rows), "checked_utc": "2026-12-26T00:01:00Z", "newest_hash": log.prev,
            "draws": {"checked": draws, "waiting": 0, "lost": 0}}, src, 0, 98304, made)


def write_question(a, fx, table, w, z, src, src_z, src_run):
    gates = blake3((ROOT / "verification/gates.toml").read_bytes())
    other_key = blake3(b"seed 21 example")[:16]

    def of_run(path, key, this_world, until):
        """The tests up to a fixed tick, so that a run that goes on does not change the examples."""
        run = json.loads((pathlib.Path(path) / "run.json").read_text())
        return [swim_test(r, run["identity"]["seed"], r["tick"], (run["source"] or {}).get("format_version", 15), run["start_physics"]["profile"],
                          run["sessions"][0]["engine"]["build_commit"], f"{pathlib.Path(path).name}/scores.jsonl",
                          run["start_physics"]["switches"]["mutation_rate"], key, this_world)
                for r in lines_of(pathlib.Path(path) / "scores.jsonl") if r["tick"] <= until]
    tests = of_run(a.run, w.key, True, 100000) + of_run(a.run_from_zero, other_key, False, 120000)
    for r in json.loads(pathlib.Path(a.scores).read_text())["worlds"]:
        tests.append(swim_test(r["swim"], r["seed"], r["tick"], r["format_version"], r["physics"]["profile"], None,
                               f"{'/'.join(pathlib.Path(a.scores).parts[-2:])}, {r['file']}", r["physics"]["switches"].get("mutation_rate")))
    # Four older worlds in which a side test, and never the main one, reached both numbers.
    for step, seed in (("1m", 20261126), ("1m", 20261128), ("1n", 20261127), ("1o", 20261126)):
        pilot = json.loads((ROOT / f"scratch/ckpts_step{step}/pilot_{seed}_200000.json").read_text())
        for way, row in (("fixed_settings", pilot["top32"]), ("variant_nerve_group", pilot["neural_gt05_sub"]),
                         ("variant_reset_heritable", pilot["reset_heritable_top32"]), ("variant_light_only", pilot["cues"]["light_only"])):
            if way in SIDE_TESTS and not (row["v_ratio"] > 3 and row["taxis_gain"] > 0):
                continue
            tests.append(swim_test({"cohort_size": row.get("count", pilot["top32"]["n_tested"]), "cohort_tier": None, "world_settings": row}, seed,
                                   200000, None, f"development step {step}", None, f"scratch/ckpts_step{step}/pilot_{seed}_200000.json", way=way))
    # A world whose genes change faster: the present settings but one, so a variant and no counted world.
    collected = lines_of(ROOT / "artifacts/swim_scores.jsonl")
    tests += [{**t, "this_world": False, "reached_both": False, "counts_now": False} for t in collected if t["way"] == "variant_mutation_rate" and t["tick"] in (80000, 160000)]
    seen, unique = set(), []
    for t in tests:
        if t["id"] in seen:
            t["id"] += f"-{t['profile'].split()[-1]}"
        seen.add(t["id"])
        unique.append(t)
    qu = "GET /api/question/{world}"
    source = f"{src_run}/scores.jsonl, {short(a.run_from_zero)}/scores.jsonl, {short(a.scores)}, scratch/ckpts_step1m, 1n and 1o, artifacts/swim_scores.jsonl"
    old = "next_test_tick and every_ticks. For the rows of scratch/ckpts_*, whose files name neither: the words in profile and way"
    newest = max((t for t in tests if t["this_world"]), key=lambda t: t["tick"])
    tested = question_of(w.head_of(100352), unique, {"state": "tested", "newest_test": newest["id"], "next_test_tick": 114688, "every_ticks": 16384}, gates)
    fx.save("question.tested", qu, tested, source, 0, 100352, old)
    others = [{**t, "this_world": False} for t in unique if t["world_key"] != w.key]
    fx.save("question.not_tested_yet", qu, question_of(z.head_of(z.head), others, {
        "state": "not_tested_yet", "newest_test": None, "next_test_tick": 16384, "every_ticks": 16384}, gates), source, 0, z.head, old)
    empty = next(r for r in json.loads(pathlib.Path(a.scores_empty).read_text())["worlds"] if r.get("swim", {}).get("cohort_size") == 0)
    nobody = swim_test(empty["swim"], empty["seed"], empty["tick"], empty["format_version"], "v21-r2", None,
                       f"{'/'.join(pathlib.Path(a.scores_empty).parts[-2:])}, {empty['file']}", empty["physics"]["switches"].get("mutation_rate"), z.key, True)
    fx.save("question.nobody_fits", qu, question_of(z.head_of(z.head), [nobody], {
        "state": "nobody_fits", "newest_test": nobody["id"], "next_test_tick": 16384, "every_ticks": 16384}, gates), short(a.scores_empty), empty["seed"],
        empty["tick"], "world_key, this_world and the profile name")
    fx.save("question.no_tests", qu, question_of(z.head_of(z.head), [], {
        "state": "not_tested_yet", "newest_test": None, "next_test_tick": 16384, "every_ticks": 16384}, gates), "written by hand", made="all of it")
    fx.save("question.no_tests_here", qu, question_of(z.head_of(z.head), [t for t in others if t["counts_now"]], {
        "state": "not_tested_yet", "newest_test": None, "next_test_tick": None, "every_ticks": None}, gates), source, 0, z.head,
        old + ". The server does not test its own world")
    fx.save("question.prepared", qu, question_of({"world": 999, "world_key": blake3(b"prepared example")[:16], "tick": 200000},
            [{**t, "this_world": False} for t in unique if t["counts_now"]], {
        "state": "not_testable", "newest_test": None, "next_test_tick": None, "every_ticks": None}, gates), source, 999, 200000, "world_key")
    status, answer = refusal(table, "unknown_world")
    fx.save("question.refused_unknown_world", qu, answer, "written by hand", made="all of it", status=status)
    passed = [t for t in unique if t["counts_now"]]
    won = {**newest, "id": f"{w.seed}-114688-f15-own_settings", "tick": 114688, "speed_over_drift": 3.41, "steering_gain_mm": 1.9,
           "directions": {"tested": 8, "positive": 8}, "bodies": 32, "group_rule": 1, "reached_both": True, "has_paths": True}
    again = [{**won, "id": f"{won['id']}-repeat{k}", "speed_over_drift": v, "steering_gain_mm": g, "directions": {"tested": 8, "positive": p},
              "reached_both": g > 0, "repeat_of": won["id"]} for k, (v, g, p) in enumerate(((3.38, 1.7, 8), (3.44, -0.2, 3), (3.4, 2.2, 7)), 1)]
    fx.save("question.passed", qu, question_of(w.head_of(114688), passed + [won] + again, {
        "state": "tested", "newest_test": won["id"], "next_test_tick": 131072, "every_ticks": 16384}, gates), source, 0, 114688,
        "the passing test and its repeats: no counted world has passed")
    paths = {"id": won["id"], "seed": w.seed, "tick": 114688, "organism": 112842, "every_ticks": 16, "food_mm": [120.0, 40.0]}
    way = [[round(3.0 * k, 1), round(1.0 * k + 2 * math.sin(k / 3), 1)] for k in range(33)]
    off = [[round(2.6 * k * math.cos(k / 9), 1), round(-1.8 * k * math.sin(k / 7), 1)] for k in range(33)]
    closer = [round(math.dist((0, 0), paths["food_mm"]) - math.dist(p[-1], paths["food_mm"]), 1) for p in (way, off)]
    fx.save("test.paths", "GET /api/test/{id}", {**paths, "own_senses": {"path_mm": way, "closer_mm": closer[0]},
            "shuffled": {"path_mm": off, "closer_mm": closer[1]}}, "written by hand", made="all of it: the test does not store its paths yet")
    for k in ("paths_not_stored", "no_such_test"):
        status, answer = refusal(table, k)
        fx.save(f"test.refused_{k}", "GET /api/test/{id}", answer, "written by hand", made="all of it", status=status)

    # ---- predictions
    run = {r["tick"]: r for r in lines_of(pathlib.Path(a.run) / "series.jsonl")}
    base, at, now = 98304, 106496, 100352
    b = run[base]
    values = {"living": b["population"], "dormant": b["spores"], "births": b["births"] - run[base - SERIES_TICKS]["births"], "nodes_max": b["max_nodes"],
              "largest_family_share": None, "swim_speed": None}
    choices = [{"measure": m, "base_tick": None if v is None else base, "base_value": v, "at_tick": at if m != "swim_speed" else 114688,
                "closes_at_tick": (at if m != "swim_speed" else 114688) - 1024, "open": v is not None} for m, v in values.items()]
    guesses = {"more": 4, "fewer": 7, "about_as_many": 2}
    done = {"state": "answered", "seq": 734, "value": run[90112]["population"], "happened": "fewer", "stopped_tick": None, "expected_it": 7, "predictions": 13}
    close = {"state": "answered", "seq": 790, "value": run[98304]["population"], "happened": "about_as_many", "stopped_tick": None, "expected_it": 1, "predictions": 5}
    never = {"state": "cannot_be_answered", "seq": 795, "value": None, "happened": None, "stopped_tick": 96256, "expected_it": 0, "predictions": 2}
    sealed = [
        {"seq": 801, "measure": "living", "base_tick": base, "base_value": b["population"], "at_tick": at, "mine": True, "direction": "fewer", "others": guesses, "outcome": None},
        {"seq": 799, "measure": "dormant", "base_tick": base, "base_value": b["spores"], "at_tick": at, "mine": False, "direction": None, "others": None, "outcome": None},
        {"seq": 788, "measure": "living", "base_tick": 90112, "base_value": run[90112]["population"], "at_tick": 98304, "mine": False, "direction": "more",
         "others": {"more": 3, "fewer": 1, "about_as_many": 1}, "outcome": close},
        {"seq": 733, "measure": "living", "base_tick": 81920, "base_value": run[81920]["population"], "at_tick": 90112, "mine": True, "direction": "fewer",
         "others": guesses, "outcome": done},
        {"seq": 730, "measure": "swim_speed", "base_tick": 81920, "base_value": 0.02, "at_tick": 98304, "mine": False, "direction": "more",
         "others": {"more": 2, "fewer": 0, "about_as_many": 0}, "outcome": never}]
    people = "who expected what, and the outcome that cannot be answered. The values of the world are real"
    pr = "GET /api/predictions/{world}"
    fx.save("predictions.open", pr, {**w.head_of(now), "choices": choices, "sealed": sealed, "next_before": None}, f"{src_run}/series.jsonl", 0, now, people)
    fx.save("predictions.closed", pr, {**w.head_of(at - 512), "choices": [{**c, "open": False} for c in choices], "sealed": [], "next_before": None},
            f"{src_run}/series.jsonl", 0, at - 512, people)
    fx.save("prediction.sealed", "POST /api/predictions", {
        "seq": 801, "utc": "2026-12-25T16:00:00Z", "measure": "living", "base_tick": base, "base_value": b["population"], "at_tick": at, "direction": "fewer",
        "others": guesses}, f"{src_run}/series.jsonl", 0, now, people, 201,
        {"request_id": request_id("a prediction"), "world": 0, "world_key": w.key, "measure": "living", "at_tick": at, "direction": "fewer",
         "text": "They have been going down.", "signed": ""})
    for k, v in (("already_sealed", {}), ("sealing_closed", {"at_tick": at}), ("limit_predictions", {"limit": 10})):
        status, answer = refusal(table, k, **v)
        fx.save(f"prediction.refused_{k}", "POST /api/predictions", answer, "written by hand", made="all of it", status=status)


def write_experiments(fx, table, w, src_run, src_far, run, far):
    now, start, ticks = 98304, w.origin, [t for t in sorted(run) if w.origin <= t <= w.origin + 16384 and (t % SERIES_TICKS == 0 or t == w.origin)]
    source = f"{src_run}/series.jsonl (untouched) and {src_far}/series.jsonl (great eruption), same start state"
    dice_note = "the runs with other dice, made from the untouched run: no such run exists yet"
    fx.save("plan_choices.open", "GET /api/plan_choices/{world}", {
        **w.head_of(now), "copies": [{"tick": t, "touched_tick": None} for t in (now, 90112, 81920)] + [{"tick": start, "touched_tick": 41216}],
        "changes": [{"change": "less_light", "text": "the sun gives a quarter less light", "at_start": True},
                    {"change": "impact", "text": "a rock falls from space", "at_start": True},
                    {"change": "great_eruption", "text": "a great eruption begins", "at_start": True},
                    {"change": "virus", "text": "a virus is released", "at_start": True}],
        "measures": ["living", "dormant", "births", "nodes_max", "largest_family_share"], "run_ticks": [8192, 16384, 32768], "dice_runs": [3, 18],
        "ticks_per_s": 7.6, "plans_waiting": 1, "queue_limit": 8, "held": None}, src_run, 0, now, "all but the ticks of the first three copies")
    plan = {"seq": 812, "utc": "2026-12-25T16:10:00Z", "mine": True, "world_key": w.key, "change": "great_eruption", "from_tick": start, "run_ticks": 16384,
            "measure": "living", "direction": "fewer", "dice_runs": 3, "runs_needed": 4, "state": "waiting", "held": None, "before": 1, "ticks_done": 0,
            "ticks_total": 65536, "estimate_s": 8600, "result_seq": None}
    states = [{**plan, "seq": 815, "mine": False, "state": "held", "held": "worlds_full", "before": 2},
              {**plan, "seq": 814, "state": "held", "held": "main_world_slow", "before": 0, "ticks_done": 12288, "estimate_s": None},
              {**plan, "seq": 813, "state": "held", "held": "main_world_behind", "before": 0, "change": "less_light"}, plan,
              {**plan, "seq": 811, "state": "running", "before": None, "ticks_done": 20480, "estimate_s": 5900, "change": "impact"},
              {**plan, "seq": 700, "state": "done", "before": None, "ticks_done": 65536, "estimate_s": 0, "result_seq": 720},
              {**plan, "seq": 640, "state": "stopped", "before": None, "ticks_done": 30000, "estimate_s": None, "result_seq": 655, "change": "virus"}]
    hand = "written by hand"
    fx.save("plans.all_states", "GET /api/plans/{world}", {"total": 9, "items": states, "next_before": 640}, hand, 0, now, "all of it")
    fx.save("plans.empty", "GET /api/plans/{world}", {"total": 0, "items": [], "next_before": None}, hand, 0, now, "all of it")
    fx.save("plan.queued", "POST /api/plans", {"plan": plan}, hand, 0, now, "all of it", 201, {
        "request_id": request_id("a plan"), "world": 0, "world_key": w.key, "change": "great_eruption", "from_tick": start, "run_ticks": 16384, "measure": "living", "direction": "fewer", "dice_runs": 3})
    fx.save("plan.running", "GET /api/plan/{seq}", {"plan": states[4]}, hand, 0, now, "all of it")
    for k, v in (("main_world_touched", {"tick": 41216}), ("queue_full", {"limit": 8}), ("limit_plans", {"limit": 2})):
        status, answer = refusal(table, k, **v)
        fx.save(f"plan.refused_{k}", "POST /api/plans", answer, hand, made="all of it", status=status)
    status, answer = refusal(table, "plan_locked")
    fx.save("plan.refused_plan_locked", "GET /api/plan/{seq}", answer, hand, made="all of it; this is the answer to any other method", status=status)

    def values(series, key):
        return [series[t][key] for t in ticks]

    def result(measure, key, runs, expected, change="great_eruption"):
        base, other = values(run, key), values(far, key)
        dice = [[round(v * (1 + 0.012 * math.sin(3.7 * r + k) * min(1, k / 3))) for k, v in enumerate(base)] for r in range(1, runs + 1)]
        ends = [base[-1], *(d[-1] for d in dice)]
        low, high, k = min(ends), max(ends), len(ends)
        outside = not low <= other[-1] <= high
        gap = other[-1] - base[-1]
        return {"seq": 720, "plan_seq": 700, "utc": "2026-12-25T18:20:00Z", "world_key": w.key, "state": "complete", "measure": measure, "change": change,
                "from_tick": start, "ticks": ticks, "untouched": base, "changed": other, "dice": dice,
                "compare": {"at_tick": ticks[-1], "untouched": base[-1], "changed": other[-1], "low": low, "high": high, "k": k, "outside": outside,
                            "verdict": "no_effect_seen" if not outside else "clear_difference" if k >= 19 else "hint", "expected": expected,
                            "happened": "about_as_many" if abs(gap) <= 0.05 * base[-1] else "more" if gap > 0 else "fewer"},
                "afterwards": [{"measure": m, "untouched": run[ticks[-1]][x], "changed": far[ticks[-1]][x], "low": round(0.99 * run[ticks[-1]][x]),
                                "high": round(1.01 * run[ticks[-1]][x])} for m, x in (("dormant", "spores"), ("nodes_max", "max_nodes")) if x != key],
                "globe_ticks": [t for t in ticks if t % SERIES_TICKS == 0], "stopped": None}
    re_ = "GET /api/result/{seq}"
    hint = result("living", "population", 3, "fewer")
    fx.save("result.hint", re_, hint, source, 0, ticks[-1], dice_note)
    fx.save("result.clear", re_, result("living", "population", 18, "fewer"), source, 0, ticks[-1], dice_note)
    fx.save("result.no_effect", re_, result("nodes_max", "max_nodes", 3, "fewer"), source, 0, ticks[-1], dice_note)
    cut = 5
    fx.save("result.stopped", re_, {
        **hint, "state": "stopped", "changed": hint["changed"][:cut] + [None] * (len(ticks) - cut), "dice": [], "compare": None, "afterwards": [],
        "stopped": {"run": "changed", "tick": ticks[cut - 1] + 512, "reason": "The carbon in the ledger did not close."}}, source, 0, ticks[-1], "the fault")
    status, answer = refusal(table, "no_result_yet", seq=812)
    fx.save("result.refused_no_result_yet", re_, answer, hand, made="all of it", status=status)
    fx.save("result_timeline.frame", "GET /api/result/{seq}/timeline/{tick}", None, "timeline.frame.json", 0, 40960,
            "the untouched planet; a copy's own frame has the same shape", same_as="timeline.frame.json")


if __name__ == "__main__":
    main()
