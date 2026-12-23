"""Read-only Genesis Engine v2.1 audit of 02a256c + R2-fl050, seed 20261199.

Run with Python 3.14 and NumPy
    python -B scratch/review_r2_20261199.py PATH_TO_step1_r2_prepilot

No engine writes, builds, or world steps. This is a fixed-input cross-check.
It validates the single inspected v8 checkpoint by SHA-256. The production
reader independently verifies BLAKE3 (world-server/src/history.rs:177-204).
Offsets below are specific to that file, the current DTOs and fixed-int bincode.
The extra 32-draw calculation tests expression and inherited drive only.
It omits ecology, crossover, growth and selection. No pilot results are inferred.
"""
import argparse
import collections
import hashlib
import json
import math
import re
import struct
from compression import zstd
from pathlib import Path

import numpy as np


def check_drift(sample):
    assert list(map(int, sample["atomic_drift"])) == [0] * 8


def check_probes(one, exp, fresh):
    check_drift(one)
    check_drift(fresh)
    start = one["warmup_ticks"]
    a, b, c = [one[k] for k in (
        "first_field_mass_tick", "first_secondary_host_tick", "first_burst_tick")]
    assert start < a < b < c and one["total_excisions"] == 0
    print("1  First field / second ID / first completion after warmup", a-start, b-start, c-start)
    print("   Field to second ID / second ID to completion", b-a, c-b)
    print("   End prevalence", one["final_infected_hosts"] / one["final_population"])
    available = one["founder_biomass_umol"] - max(4, one["founder_structural_biomass_umol"] + 2)
    sat = available / (available + 0.65 * 3)
    print("   Initial-state example at full energy", available, sat, 3 * coeff(0.11) * sat)

    keys = ("motor_on_intact_patchy", "motor_on_blind_patchy", "motor_on_uniform",
            "motor_on_blind_uniform", "motor_off_patchy", "motor_off_uniform",
            "motor_on_reversed_patchy")
    axes = ("clade_alive", "descendants_ever", "total_ingested_clade")
    print("2  Arm order", keys)
    for seed in (20261126, 20261130):
        eq = exp["equilibration_2k"][f"seed_{seed}"]
        check_drift(eq)
        print("  ", seed, "post-equilibration", eq["post_eq_infected"] / eq["post_eq_population"])
        for mode in ("within_body", "virus_free"):
            suite = exp[f"exp4_raw_{seed}"][f"exp4_{mode}_crossover"]
            arms = [suite[k] for k in keys]
            for r in arms:
                assert r["audit_all_ok"] and r["ticks_completed"] == 4000 and r["seeded"] == 16
                assert r["clade_spores"] == 0 and r["death_causes"].get("ViralLysis", 0) == 0
                assert r["clade_alive"] + r["death_count"] == 16 + r["descendants_ever"]
                # verification/src/main.rs:6024-6041
                inflow = (r["seeded_biomass"] + r["total_fixed_clade"] + r["total_ingested_clade"]
                          + r["clade_viral_salvaged_umol"] + r["clade_external_mate_inflow_umol"])
                outflow = (r["live_clade_biomass"] + r["spore_clade_biomass"] + r["death_biomass_sum"]
                           + r["total_oxidized_clade"] + 2 * r["total_fermented_clade"]
                           + r["clade_bite_loss_umol"] + r["clade_patho_stats"]["excised_umol"]
                           + r["clade_viral_hijacked_umol"] + r["clade_viral_rupture_loss_umol"]
                           + r["clade_viral_autoimmune_loss_umol"])
                assert inflow - outflow == r["organic_budget_residual"] == 0
            x = np.array([[r[k] for k in axes] for r in arms])
            patch, uniform = x[0] - x[1], x[2] - x[3]
            motor = (x[0] - x[4]) - (x[2] - x[5])
            for field, value in (("patch_specific_taxis_did", patch - uniform),
                                 ("patchy_minus_uniform_motor_effect", motor)):
                assert value.tolist() == [suite[field][k] for k in axes]
            print("  ", mode, x.tolist(), "extinctions", int((x[:, 0] == 0).sum()))
            print("   patch / uniform / taxis DiD / motor DiD", patch, uniform, patch - uniform, motor)
            print("   patch intact resource_transfer / deaths",
                  arms[0]["clade_viral_hijacked_umol"], arms[0]["death_causes"])

    print("3  Prevalence", fresh["live_infected"] / fresh["population"])
    f = fresh["funnel"]
    s1 = f["stage1_birth_motile_graph3_mus008"]
    s2 = f["stage2_matured_nodes3_unanchored"]
    outcomes = f["stage2_outcomes"]
    cost = outcomes["viral_burden"]
    assert s2 == outcomes["alive_40k"] + sum(outcomes["death_causes"].values())
    print("   Birth / maturity / lifetime involvement fractions",
          s1 / f["births_post_t0"], s2 / s1, cost["ever_virally_involved_count"] / s2)
    assert cost["replication_atp_uj"] == cost["hijacked_umol"] * 250
    assert cost["replication_atp_uj"] + cost["immune_atp_uj"] == cost["total_patho_atp_uj"]
    print("   Stage-2 IDs, lifetime costs", cost)
    print("   Birth-locus proxy / sampled parent IDs", f["duplications_observed_s2"],
          f["distinct_stage2_parents"])
    print("   Paid records / bite predicate", f["stage4_paid_records"], f["pred_gate_org_samples"])
    for label in ("top32", "raw_live_top32", "reset_heritable_top32"):
        v = fresh[label]
        assert v["dx_real"] == v["dx_shuf"] and v["taxis_gain"] == 0
        print("  ", label, "v_ratio / mean speed / gain", v["v_ratio"], 0.005 * v["v_ratio"], v["taxis_gain"])
    print("   Tip displacement maximum (mm)", fresh["modal_sway"]["peak_tip_disp_m"] * 1000)


def check_twins(twins):
    # scripts/assess.py:491-535. This recreates the quoted smoothed
    # unweighted bootstrap, which differs from the weighted point estimate.
    rng = np.random.default_rng(20261126)
    boot, omega = [], []
    for key in ("immune_on", "immune_off"):
        d = twins[key]
        check_drift(d)
        assert d["start_tick"] == 40000 and d["end_tick"] == 100000
        assert d["viral_persistence_episodes"] == [[1, 60000, 60000]]
        s = np.array(d["lineage_substitutions"], dtype=np.int64)
        k, n = s.sum(axis=0)
        o = d["omega_summary"]
        assert (k, n) == (o["total_key_subs"], o["total_neutral_subs"])
        assert np.count_nonzero(s[:, 1] == 0) == d["zero_denom_tip_count"]
        smoothed = np.mean((s[:, 0] + 0.5) / (s[:, 1] + 0.5))
        assert math.isclose(smoothed, d["unweighted_mean_omega_smoothed"], abs_tol=1e-12)
        print("4 ", key, "extant / cap fraction / sampled peak", o["extant_count"],
              o["extant_count"] / 4096, d["peak_extant_viral_strains"])
        print("   K / N / included / N=0 / pooled / smoothed mean / supplied weighted",
              k, n, len(s), d["zero_denom_tip_count"], k / n, smoothed, o["weighted_omega"])
        founders = d["post_fork_founder_summary"]["top_founders_by_subs"]
        print("   Tips from founders 1, 2, 2296",
              sum(a["tips"] for a in founders if a["founder_sid"] in (1, 2, 2296)) / o["extant_count"])
        omega.append(o["weighted_omega"])
        # Same generator order as a single (4000, n) array, in small batches.
        batches = []
        for _ in range(40):
            draw_ids = rng.integers(0, len(s), size=(100, len(s)))
            sk, sn = s[draw_ids].sum(axis=1).T
            batches.append((sk + 0.5) / (sn + 0.5))
        boot.append(np.concatenate(batches))
    print("   Weighted ratio / unweighted tail count of 4000",
          omega[0] / omega[1], np.count_nonzero(boot[0] <= boot[1]))
    print("   Rehearsal origin 40000 is below the canonical 200000 required by assess.py.")


def read_checkpoint(directory, fresh):
    data = (directory / "rehearsal_20261199_40k.gnsz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "34925fa030b44e396b6892d2524ee9438e31720b1181b194ca15d51335fe8198"
    magic, version, size = struct.unpack_from("<4sIQ", data)
    assert (magic, version) == (b"GNSC", 8) and data[16:48].hex() == fresh["checkpoint_hash"]
    buf = zstd.decompress(data[48:])
    assert len(buf) == size
    return buf


def check_arena(buf, fresh):
    # sim-patho/src/strain.rs:84-110,140-170. Locate founder 1 by BTreeMap
    # key, ID, parent, born_tick. A 54-byte optional locus has a one-byte tag.
    pos = buf.index(struct.pack("<IIIQ", 1, 1, 0, 12848), 64000000)
    size, = struct.unpack_from("<Q", buf, pos-8)
    arena = {}
    for _ in range(size):
        key, sid, parent, born = struct.unpack_from("<IIIQ", buf, pos)
        assert key == sid and sid not in arena
        pos += 60
        for _ in range(2):
            assert buf[pos] in (0, 1)
            pos += 1 + 54 * buf[pos]
        hosts, mass, k, n = struct.unpack_from("<IqII", buf, pos)
        pos += 20
        arena[sid] = (born, hosts, mass, k, n)
    count, = struct.unpack_from("<Q", buf, pos)
    archive = [struct.unpack_from("<IIQQQIIB", buf, pos+8+41*j) for j in range(count)]
    next_id, created, removed = struct.unpack_from("<IQQ", buf, pos+8+41*count)
    assert created - removed == size and max(arena) == next_id - 1
    live = [v for v in arena.values() if v[1] > 0 or v[2] > 0]
    assert len(live) == fresh["extant_viral_strains"]
    assert sum(v[2] for v in live) == fresh["field_mass_umol"]
    print("   Created / pruned / occupied / extant", created, removed, size, len(live))
    print("   Post-step observed creations", sum(x["strains_created"] for x in fresh["founder_turnover"]["top_founders"]))
    # Undo all removals on each tick BEFORE undoing admissions for a conservative
    # upper bound on instantaneous occupancy. Skip the oldest, incomplete tick.
    added = collections.Counter([x[0] for x in arena.values()] + [x[2] for x in archive])
    pruned = collections.Counter(a[3] for a in archive)
    assert all(x[3] <= y[3] for x, y in zip(archive, archive[1:]))
    occupied, bounds = size, []
    for tick in sorted(set(added) | set(pruned), reverse=True):
        if tick <= archive[0][3]:
            break
        bounds.append((occupied + pruned[tick], tick, occupied, pruned[tick]))
        occupied += pruned[tick] - added[tick]
    print("   After tick", archive[0][3], "maximum bound / tick / end / pruned", max(bounds))
    wk = sum(max(1, h + 0.05*m) * k for _, h, m, k, n in live)
    wn = sum(max(1, h + 0.05*m) * n for _, h, m, k, n in live)
    print("   Shared 40k starting weighted omega", wk, wn, wk/wn)


def read_organisms(buf, fresh):
    # sim-life/src/organism_wire.rs:477-523, sim-life/src/brain.rs:1868-1898,
    # protocol/src/lib.rs:220-255,283-297. Identify the two basal innovation
    # IDs, validate the record prefix, and recover the duplicated simplex.
    def unpack(fmt, pos):
        return struct.unpack_from("<" + fmt, buf, pos)

    starts = []
    for match in re.finditer(rb'[\x02-\x10]\x00{11}.{50}\x01\x00{3}', buf, flags=re.S):
        pos = match.start() - 36
        oid, pa, pb, tick, gen, count = unpack("QQQQIQ", pos)
        tags = pos + 44 + 54*count
        pigment, plan, mass, energy, nodes = unpack("HBqqQ", tags+32)
        if (0 < oid < 60000 and pa < oid and pb < oid and tick <= 40000 and gen < 1000
                and 380 <= pigment <= 950 and 0 < nodes <= 32 and mass > 0):
            starts.append((pos, oid, tags, nodes, energy))
    assert len(starts) == fresh["population"] == unpack("Q", starts[0][0]-8)[0] == 8192
    records = []
    for idx, (pos, oid, tags, nodes, energy) in enumerate(starts):
        limit = starts[idx+1][0] if idx+1 < len(starts) else pos+34000
        loci = tuple(unpack("I24hH", p) for p in range(pos+44, tags, 54))
        assert buf[tags+115] == 0  # no land state in this checkpoint
        brain = tags + 35 + 80 + 1 + 360
        actions = unpack("4d", brain+104)
        reflex = unpack("32f", brain+176)
        latent = unpack("96f", brain+176+3288)
        search = tags + 4700
        while True:
            end = buf.find(buf[tags+32:tags+35], search, limit)
            assert end >= 0
            p = end - 34*8
            if buf[p:p+88] == buf[p+88:p+176] and abs(sum(unpack("11d", p))-1) < 1e-12:
                break
            search = end + 1
        tissues = unpack("11d", p)
        anchor = buf[end+3+71]
        modal = buf[end+3+71+1+80]
        assert anchor in (0, 1) and modal in (0, 1) and modal <= anchor
        if not modal and idx+1 < len(starts):
            assert limit == end+3+71+1+80+1+40+2+8+1
        area = 0.0
        if anchor:
            assert idx+1 < len(starts)
            area, legacy = unpack("dB", limit-9)
            assert math.isfinite(area) and area > 0 and not legacy
        records.append(dict(id=oid, nodes=nodes, anchor=anchor, modal=modal, area=area,
                            expr=tissues, mus=tissues[3], neu=tissues[4], gut=tissues[2],
                            loci=loci, ref=reflex, act=latent, actions=actions, energy=energy,
                            genome=buf[pos+36:tags+35]))
    return records


def check_census(records, fresh):
    def drive(r):
        return max(map(abs, r["ref"][:8] + r["act"][:24]))

    by_id = {r["id"]: r for r in records}
    assert len(by_id) == 8192
    anchored = [r for r in records if r["anchor"]]
    areas = [r["area"] for r in anchored]
    print("   Anchored by node count capped at 3 / modal / area range",
          collections.Counter(min(3, r["nodes"]) for r in anchored),
          sum(r["modal"] for r in records), min(areas), max(areas))
    free = sorted((r for r in records if r["nodes"] >= 3 and not r["anchor"]),
                  key=lambda r: (-r["nodes"], r["id"]))
    s2 = [r for r in free if r["mus"] >= 0.08]
    tier3 = [r for r in free if r["mus"] > 0.03 and r["neu"] > 0]
    assert len(s2) == fresh["stage2_count"]
    print("   Loci >=3 / any live reflex >1e-4",
          sum(len(r["loci"]) >= 3 for r in records),
          sum(max(map(abs, r["ref"])) > 1e-4 for r in records))
    print("   Stage 2 at endpoint / distinct genomes / loci distribution",
          len(s2), len({r["genome"] for r in s2}), collections.Counter(len(r["loci"]) for r in s2))
    print("   Stage 2 neural=0 / positive / max / modal (weight 3,4) pair",
          sum(r["neu"] == 0 for r in s2), [r["id"] for r in s2 if r["neu"] > 0],
          max(r["neu"] for r in s2), collections.Counter(r["loci"][0][4:6] for r in s2).most_common(1))
    print("   Stage 2 drive / drive with positive neural",
          sum(drive(r) > 1e-6 for r in s2), sum(drive(r) > 1e-6 and r["neu"] > 0 for r in s2))
    print("   Neural >0.02 / >0.05 / joint in full census",
          sum(r["neu"] > 0.02 for r in records), sum(r["neu"] > 0.05 for r in records),
          sum(r["neu"] > 0.02 and r["mus"] >= 0.08 for r in records))
    print("   Max muscle for all neural >0.02", max(r["mus"] for r in records if r["neu"] > 0.02))
    print("   Inspect-world top 12 node counts", [r["nodes"] for r in s2[:12]])
    cohort = tier3[:32]
    for r, q in zip(cohort, fresh["ablation_audit"]["cohort_head"], strict=True):
        assert r["id"] == q["id"] and r["nodes"] == q["nodes"]
        assert max(map(abs, r["ref"][8:16])) == q["max_w_ref1"]
        assert max(map(abs, r["act"][24:48])) == q["max_w_act1"]
    assert all(r["actions"][0] == 0 for r in cohort)
    assert all(max(range(8), key=lambda k: abs(r["ref"][8+k])) == 6 for r in cohort)
    print("   Tier 3 count / with drive >1e-6 / max drive in top 32", len(tier3),
          sum(drive(r) > 1e-6 for r in tier3), max(map(drive, cohort)))
    print("   Cohort (photo, gut, muscle, neural)",
          collections.Counter(tuple(round(r["expr"][j], 3) for j in (0, 2, 3, 4)) for r in cohort))
    print("   Inherited turn lane 6",
          collections.Counter(r["loci"][0][9+8+6] * 0.65 / 16384 for r in cohort))
    eligible = [r for r in records if r["gut"] >= 0.06 and r["mus"] >= 0.04
                and r["neu"] > 1e-4 and r["energy"] >= 8000]
    print("   Bite-ready except action / max action / IDs over 0.02 in whole census", len(eligible),
          max(r["actions"][2] for r in eligible),
          [(r["id"], r["gut"], r["mus"]) for r in records if r["actions"][2] > 0.02])
    cache = {}
    for r in records:
        if r["loci"] not in cache:
            cache[r["loci"]] = expression(r["loci"])[0]
    difference = max(abs(x-y) for r in records for x, y in zip(r["expr"], cache[r["loci"]]))
    assert difference < 1e-12
    print("   Maximum expression reconstruction error", difference)
    for oid in (46937, 47780, 52283):
        g = by_id[oid]["loci"]
        expr, raw = expression(g)
        print("  ", oid, "weights / raw / sum / M,N", g[0][1:9], raw, sum(raw), expr[3:5])


def expression(loci):
    # Root expression only, sim-life/src/development.rs:140-201,232-259,272-285.
    bias, light = [0.0]*16, [0.0]*16
    light[6] = 0.05
    tf = [[0.0]*16 for _ in range(16)]
    tf[6][4], tf[6][8] = 0.14, 0.12
    for locus in loci:
        inn = locus[0]
        f = [x/16384 for x in locus[1:9]]
        if inn < 2:
            for j in range(8):
                bias[8*inn+j] += f[j]
            if inn == 0:
                light[0] += 0.10 * max(f[0], 0)
        else:
            k, s1, s2 = inn % 16, (5*inn+3) % 16, (7*inn+11) % 16
            bias[k] += 0.75*f[0]
            bias[s1] += 0.35*f[1]
            light[k] += 0.45*f[4]
            tf[k][s1] += 0.85*f[6]
            tf[k][s2] += 0.65*f[7]
    z = [0.0]*16
    for _ in range(4):
        old = z[:]
        for k in range(16):
            acc = bias[k] + light[k]*0.5
            for j in range(16):
                acc += tf[k][j]*old[j]
            z[k] = 0.35*old[k] + 0.65*math.tanh(acc)
    raw = [max(0, x) for x in z[:6] + [
        -0.55*z[12]+0.50*z[10]+0.45*z[11]-0.35,
        0.45*z[15]+0.25*z[6]+0.20*z[5]-0.20,
        -0.65*z[12]+0.45*z[10]-0.55, z[14]-0.05, z[13]-0.10]]
    return [v/sum(raw) for v in raw], raw


MASK = 2**64 - 1


def mix(x):
    x ^= x >> 30
    x = (x * 0xbf58476d1ce4e5b9) & MASK
    x ^= x >> 27
    x = (x * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def draw(seed, tick, oid, sub):
    # protocol/src/lib.rs:632-640
    return mix(mix(mix(mix((seed + 0x9e3779b97f4a7c15) & MASK) ^ tick) ^ oid) ^ sub)


def signed16(x):
    return (x + 32768) % 65536 - 32768


def add(x, y):
    return max(-32768, min(32767, x+y))


def change(loci, d):
    # Project mutate() onto root-expression changes only. The draws which
    # only change cis, tags, pigment or planning cannot create joint expression.
    g = [list(locus) for locus in loci]
    r, kind = d(2), d(3) & 255
    lane, which = (r >> 24) % 8, r % len(g)
    delta = int(signed16(r >> 40)/3)
    if kind <= 104:
        second = (lane + 1 + ((r >> 12) % 7)) % 8
        g[which][lane+1] = add(g[which][lane+1], delta)
        g[which][second+1] = add(g[which][second+1], int(delta/4))
        return g, "point"
    if kind <= 149:
        return loci, "cis"
    if kind <= 184:
        assert len(g) < 16
        locus = g[which][:]
        inn = (d(4) & 0x3fff_fffc) | ((r >> 6) & 3)
        if inn < 16:
            inn += 16
        while inn in [x[0] for x in g]:
            inn += 4
        a, b = (r >> 16) % 8, (r >> 24) % 8
        if locus[0] < 2:
            locus = [0]*26
            rb = d(5)
            q1 = ((rb & 4095) + 256) * (-1 if (rb >> 12) & 1 else 1)
            q2 = (((rb >> 16) & 2047) + 128) * (-1 if (rb >> 28) & 1 else 1)
            address = 9 + ((rb >> 29) & 1)*8 + ((rb >> 32) % 8)
            locus[address] = (((rb >> 40) & 4095) + 256) * (-1 if (rb >> 56) & 1 else 1)
        else:
            q1, q2 = int(signed16(r >> 32)/2), int(signed16(r >> 48)/3)
        locus[0] = inn
        locus[1+a] = add(locus[1+a], q1)
        locus[1+b] = add(locus[1+b], q2)
        return g + [locus], "duplication"
    if kind <= 204:
        if len(g) > 2:
            g.pop(2 + r % (len(g)-2))
            return g, "prune"
        g[which][lane+1] = add(g[which][lane+1], delta)
        return g, "fine"
    return loci, "other"


def inherited_drive(g):
    # All expression hits here have just the two basal loci or one duplicate.
    # For a single duplicate, any nonzero routed effective weight puts a
    # nonzero entry in latent row 0, independent of cis in the basal row.
    assert len(g) in (2, 3) and g[0][0] == 0 and g[1][0] == 1
    if any(g[0][9:17]):
        return True
    if len(g) == 3:
        locus = g[2]
        inn = locus[0]
        a0 = (inn >> 4) % 4
        step = 1 + ((((inn >> 6) & 65535)*3) >> 16)
        for slot, row in enumerate((a0, (a0+step) % 4)):
            if row == 0:
                for k in range(8):
                    bit = slot*8 + k
                    sign = -1 if locus[25] & (1 << bit) else 1
                    if sign*locus[1 + (k+slot*4) % 8] + locus[9+bit]:
                        return True
    return False


def check_accessibility(records):
    # Reproduce the draw coordinates in verification/src/main.rs:8741-8779.
    # These values concern the threshold conjunction before development.
    rate = 0.05
    seed = 20261199 ^ 0xC132_D4A8 ^ struct.unpack("<Q", struct.pack("<d", rate))[0]
    attempts, changes, joints = 0, collections.Counter(), collections.Counter()
    drive_hits = []
    for idx, o in enumerate(records):
        if o["nodes"] < 3 or o["anchor"] or o["mus"] < 0.08:
            continue
        assert o["neu"] <= 0.02 and len(o["loci"]) >= 2
        for m in range(32):
            tick, child = 40001 + m, o["id"]*10000 + idx*32 + m

            def d(sub):
                return draw(seed, tick, child, sub)

            attempts += 1
            if (d(1) >> 11) / 2**53 >= rate:
                continue
            g, kind = change(o["loci"], d)
            changes[kind] += 1
            if kind in ("cis", "other"):
                continue
            expr, _ = expression(g)
            if expr[3] >= 0.08 and expr[4] > 0.02:
                joints[kind] += 1
                if inherited_drive(g):
                    drive_hits.append((o["id"], idx, m, child, tick, expr[3:5]))
    print("   Synthetic draws / passed mutation draw / joint expression / rate",
          attempts, changes, joints, sum(joints.values()) / attempts)
    print("   Drive hits (parent, index, draw, child, tick, M/N)", drive_hits)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def coeff(rate):
    h2 = f32(rate)**2
    return 0.40*h2 / (h2+0.11**2)


def rounded(value, uniform):
    return math.floor(value) + int(uniform < value - math.floor(value))


def repeat_case(i, enabled):
    # Fixed high-budget fixture only, sim-patho/src/lib.rs:2060-2202.
    # At every step energy stays above the 10000 and 5000 uJ saturation levels.
    # Default has empty cargo, no competing entries, no self-tag match.
    inv, rem, mass = f32(0.7), 0, 400
    times = []
    distance = 0
    for repeat in (0, 1):
        mass, load, spent = max(400, mass), 16, 0
        for step in range(1, 301):
            tick = repeat*500 + step

            def u(sub):
                return (draw(1000+i, tick, i+1, sub) >> 11)/2**53

            if enabled:
                spent += inv*20
            available = mass-4
            delta = rounded(load*coeff(0.045)*(available/(available+0.65*load)), u(0x2000))
            load += delta
            mass -= delta
            spent += delta*250
            assert load < 200 and 500000-spent > 10000
            ramp = min(step/28, 1)
            extra = floor = 0.0
            if enabled and not repeat:
                extra = floor = 0.03*(min(step, 30)/30)*inv
                spent += 5000*inv*min(step, 30)*load/20000
            if enabled and repeat:
                eff = math.exp(-distance**2/(2*3.2**2))*f32(0.99995)
                extra = 0.34*eff*(0.4+0.6*inv)
                floor = 0.65*extra
                spent += 5000*eff*(2+3*inv)*119*load/25000 + inv*450
            clear = min(load, rounded(load*(0.012+0.048*ramp+extra)+0.05*ramp+floor, u(0x2800)))
            mass += (clear+rem)//2
            rem = (rem+clear) % 2
            load -= clear
            if load == 0:
                distance = int(u(0x4e01) < 0.35)
                times.append(step)
                break
            if load >= 3:
                load -= min(load-1, rounded(0.03*load, u(0x3800)))
        assert load == 0 and 500000-spent > 10000
    return times


def check_fixtures():
    for enabled in (False, True):
        times = [repeat_case(i, enabled) for i in range(64)]
        first, second = map(sum, zip(*times))
        print("   Pattern-memory enabled / first sum / repeat sum / repeat ratio",
              enabled, first, second, second/first)
    amount = 2**55 + 3
    print("   Integer cap / payment", amount, 250*amount)
    gross, net = [0]*4, [0]*4
    raw = 8*coeff(0.11)*(24/(24+0.65*8))
    for tick in range(1, 1001):
        def u(sub):
            return (draw(777, tick, 1, sub) >> 11)/2**53
        rank = sorted(range(4), key=lambda k: draw(777, tick, 1, 0x2400 ^ (k+1)), reverse=True)
        for k in rank[:rounded(raw, u(0x2000))]:
            gross[k] += 1
            if u(0x2800+19*k) >= 3*(0.012+0.048/28)+0.05/28 and u(0x3800+29*k) >= 0.09:
                net[k] += 1
    print("   Tie check, raw / gross / net / net shares", raw, gross, net, [v/sum(net) for v in net])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory

    def read(name):
        return json.loads((directory / (name+".json")).read_text(encoding="utf-8-sig"))

    fresh = read("fresh_40k_20261199")
    check_probes(read("one_founder_turnover"), read("exp4_r2"), fresh)
    check_twins(read("viral_2c_fresh_20261199"))
    buf = read_checkpoint(directory, fresh)
    check_arena(buf, fresh)
    records = read_organisms(buf, fresh)
    check_census(records, fresh)
    check_accessibility(records)
    check_fixtures()


if __name__ == "__main__":
    main()
