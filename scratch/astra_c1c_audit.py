"""Read-only audit of the existing Genesis C1c persistence and repaired C1 factorial JSON.
Run with python -B scratch/astra_c1c_audit.py [path to stage_c1c_persistence].
Hashes are compared as recorded. The script never imports or runs the simulation or runner.
"""
from ast import Assign, Name, literal_eval, parse
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\stage_c1c_persistence"
)
factorial = base.parent / "stage_c1_repaired_2x2"
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def check(ok, label):
    if not ok:
        raise ValueError(label)

summary = load(base / "stage_c1c_persistence_summary.json")
runs = {}
for path in sorted(base.glob("*/*.json")):
    key = path.parent.name + "_" + path.stem[0]
    check(key not in runs, ("duplicate", key))
    runs[key] = load(path)
check(set(runs) == {"C1_26_A", "C1_27_A", *("C2_28_" + k for k in "ABCD")}, "missing arm")
nodes = parse((base / "run_stage_c1c_persistence.py").read_text(encoding="utf-8-sig")).body
refs = {n.targets[0].id: literal_eval(n.value) for n in nodes
        if isinstance(n, Assign) and isinstance(n.targets[0], Name)
        and n.targets[0].id in ("REF_START_HASHES", "REF_8192_HASHES")}
mid = {"4096": load(base / "ref_44096_hashes.json"), "8192": refs["REF_8192_HASHES"]}
check(mid["4096"] == summary["ref_44096_hashes"], "44k references")
check([len(v) for v in mid.values()] == [4, 5], "reference counts")
for off, expected in mid.items():
    for key, h in expected.items():
        check(runs[key]["intermediate_hashes"][off] == h, (key, off))
ticks = samples = traces = probe_pairs = 0
for key, r in runs.items():
    group = key[:-2]
    check(r["start_blake3_hash"] == refs["REF_START_HASHES"][group], (key, "start"))
    check(r["end_tick"] == 56384 and r["start_tick"] == (48192 if group == "C1_27" else 40000), key)
    check(r["use_age_expenditure_senescence"] == group.startswith("C1"), key)
    check(r["use_stock_dependent_sediment"] == group.startswith("C2"), key)
    check(r["use_swept_contact_predation"] and r["use_non_interpenetrating_birth"], key)
    check(not r["effective_enable_intralocus_recomb"] and r["mutation_rate"] == .05, key)
    trace = r["observed_family_trace"] if group == "C1_27" else r["causal_fork_trace"]
    check(trace and all(t["zero_drift"] for t in r["samples"] + trace), key)
    check([z["tick"] for z in r["samples"]] == list(range(r["start_tick"], 56385, 4096)), key)
    for pair in r.get("matched_1step_probes", []):
        check(pair["zero_drift_on"] and pair["zero_drift_off"], key)
        probe_pairs += 1
    check([r["delta_substep_clamp_count"], r["delta_substep_nonfinite_recoveries"],
           r["node_bucket_hazards"]["unattributed_deaths"],
           r["stage_c1c_world_diag"]["suppressed_id_paid_strokes"]] == [0]*4, key)
    if group == "C1_27":
        check(r["observed_family_initial"]["initial_dormant_ids"] == [78372,84733,84799], key)
    else:
        ids = runs[group+"_A"]["causal_fork_trace"][0]["swimmer"]["founder_ids"]
        check(len(set(ids)) == (5 if group == "C1_26" else 51), key)
        check(all(t["swimmer"]["founder_ids"] == ids for t in trace), key)
    ticks += r["end_tick"] - r["start_tick"]
    samples += len(r["samples"])
    traces += len(trace)
check(ticks == summary["total_world_ticks"] == 90112, "ticks")
print("ticks, samples, trace rows, probe pairs", ticks, samples, traces, probe_pairs)
print("recorded hash matches at start, +4096, +8192", len(runs), *(len(v) for v in mid.values()))
for off in (8192,12288,16384):
    cols = [next(t for t in runs["C2_28_"+k]["causal_fork_trace"]
                 if t["offset"] == off)["swimmer"] for k in "ABCD"]
    a,b,c,d = [row["living_descendants"] for row in cols]
    print(off+40000, "living", a,b,c,d, "dormant", *[row["dormant_descendants"] for row in cols],
          "A-C, B-D, interaction", a-c,b-d,(a-c)-(b-d))
for key in ("C1_26_A","C1_27_A","C2_28_A"):
    r = runs[key]
    es = r["observed_family_wake_ledger" if key == "C1_27_A" else "focal_wake_ledger"]["episodes"]
    print(key, "episodes, IDs, fates",len(es),len({e["org_id"] for e in es}),dict(Counter(e["end_fate"] for e in es)))
    print("total paid uJ, parent credits, cap denials",*[sum(e[k] for e in es) for k in
          ("post_wake_paid_uj","post_wake_births","post_wake_cap_denials")])
    if key == "C1_26_A":
        dead = [e for e in es if e["end_fate"]=="Dead(AtpStarvation)"]
        print("starved medians for B0, max nodes, active ticks, stroke uJ",
              *[median(e[k] for e in dead) for k in ("biomass_at_wake","max_nodes_after_wake","active_ticks","post_wake_paid_uj")])
        print("starved without new recorded fixation",sum(not e["post_wake_fixed_delta"] for e in dead))
        print("reached mass, episodes with births, false negatives",sum(e["reached_repro_mass"] for e in es),
              sum(e["post_wake_births"]>0 for e in es),
              [e["org_id"] for e in es if e["post_wake_births"] and not e["reached_repro_mass"]])
        c = median(e["expr_chemo"] for e in es)
        print("median chemo, n carrying it, upper bounds in uJ per L1", c, sum(e["expr_chemo"]==c for e in es), c*3.6*1.5*54000,c*3.6*.45*54000)
        print("living ever-payer parents (ID, nodes, B, active speed)",
              [(t["id"],t["nodes"],t["biomass"],t["active_speed_ms"]) for t in r["causal_fork_trace"][-1]["swimmer"]["living_descendants_detail"] if t["is_reproductive_parent"] and t["ever_paid_stroke"]])
    if key == "C1_27_A":
        print("ID, fixed before, new fixed, new ingested, peak nodes, elapsed ticks",
              [(e["org_id"],e["fixed_at_wake"],e["post_wake_fixed_delta"],e["post_wake_ingested_delta"],
                e["max_nodes_after_wake"],e["end_tick"]-e["wake_tick"]) for e in es])
    if key == "C2_28_A":
        mis = [e for e in es if not e["trophic_matched_at_wake"]]
        print("mismatch N, gains, birth credits at/above and below initial mass threshold, no fixation",
              len(mis), sum(e["post_wake_fixed_delta"]>0 for e in mis),
              *[sum(e["post_wake_births"] for e in mis if test(e)) for test in
                (lambda e:e["biomass_at_wake"]>=e["min_repro_mass_at_wake"],
                 lambda e:e["biomass_at_wake"]<e["min_repro_mass_at_wake"],lambda e: not e["post_wake_fixed_delta"])])
        print("other birth credits (ID, credits, paid strokes)",
              [(e["org_id"],e["post_wake_births"],e["post_wake_paid_strokes"]) for e in es
               if e["trophic_matched_at_wake"] and e["post_wake_births"]])
pooled = Counter()
print("arm seed samples eligible attempts contacts bites kills S3 both-inherited S3-snapshots gut>=.06 of-which-both-weight-arrays-zero")
for arm in ("C0","C1","C2","C3"):
    for seed in range(20261126,20261131):
        x = load(factorial/arm/"ckpts"/f"pilot_{seed}_40000.json")
        check(x["seed"]==seed and x["ticks"]==40000 and x["zero_drift"], (arm,seed))
        check((x["use_age_expenditure_senescence"],x["use_stock_dependent_sediment"]) ==
              (arm in ("C1","C3"),arm in ("C2","C3")), arm)
        f = x["d5b_funnel"]
        g, pred = f["pred_gate_org_samples"], x["pred_funnel"]
        snap = f["stage3_entry_snapshots"]
        gut = [z for z in snap if z["gut"]>=.06]
        both = f["stage3_weight_splits"]["genome_derived"]["both"]
        print(arm,seed,g["total_samples"],g["bite_eligible"],
              *[pred[k] for k in ("attempts","contacts","bites","deaths")],
              f["stage3_neuromuscular_neural002"],both,len(snap),len(gut),
              sum(z["w_act_nnz"]==z["w_reflex_nnz"]==0 for z in gut))
        if arm in ("C1","C2"):
            pooled.update(g)
            pooled.update({k:x[k] for k in ("bed_detritus_ingested","pelagic_detritus_ingested")})
            pooled.update({"s3":f["stage3_neuromuscular_neural002"],"both":both})
print("C1+C2 descriptive totals",dict(pooled))

