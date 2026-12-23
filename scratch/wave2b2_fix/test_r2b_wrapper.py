import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
sys.path.insert(0, str(ROOT / "scripts"))

import bench_ac
import bench_ac_r2b


def build_passing_timing_template() -> dict:
    ctrl = json.loads((ROOT / "artifacts" / "performance.json").read_text(encoding="utf-8"))
    r2b = json.loads((ROOT / "scratch" / "wave2b2_fix" / "performance_r2b.json").read_text(encoding="utf-8"))
    xpbd_ms = [p["measured_core_ms_per_tick"] for p in ctrl["phases"] if p["phase"] == "xpbd"][0]
    payload = dict(ctrl)
    payload["r2b_enabled_mode"] = True
    payload["post_warmup_free_organisms"] = r2b["post_warmup_free_organisms"]
    payload["effective_flags"] = dict(r2b["effective_flags"])
    payload["xpbd_core_ms"] = xpbd_ms
    payload["xpbd_r2b_pass"] = True
    payload["r2b_work_diagnostics"] = dict(r2b["r2b_work_diagnostics"])
    assert xpbd_ms <= 10.12, f"Expected passing xpbd <= 10.12 ms, got {xpbd_ms}"
    assert payload["measured_8thread_saturated_tps"] >= 400.0
    assert payload["cpu_budget_pass"] is True
    assert payload["measured_8thread_tps_pass"] is True
    return payload


def run_case(
    name: str,
    payload: dict | None,
    *,
    child_rc: int = 0,
    write_payload: bool = True,
) -> tuple[int, Path, Path]:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"test_r2b_{name}_", dir=str(ROOT / "scratch" / "wave2b2_fix")))
    out_path = tmp_dir / "performance_r2b.json"
    telem_path = tmp_dir / "performance_r2b.json.telemetry.json"
    fake_exe = ROOT / "target" / "release" / "verification.exe"

    class FakeProc:
        def __init__(self, cmd, cwd=None, stdout=None):
            child_dir = Path(cmd[cmd.index("--out") + 1])
            if write_payload and payload is not None:
                (child_dir / "performance.json").write_text(json.dumps(payload), encoding="utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def wait(self, timeout=None):
            return child_rc

    clean_windows = [
        {"rel_start": 1.0, "rel_end": 2.0, "utc_start": "t0", "utc_end": "t1", "def": 0.0, "util": 1.0, "perf": 120.0, "freq": 2900.0},
        {"rel_start": 2.0, "rel_end": 3.0, "utc_start": "t1", "utc_end": "t2", "def": 0.0, "util": 1.0, "perf": 120.0, "freq": 2900.0},
    ]

    argv = [
        "bench_ac_r2b.py",
        "--exe", str(fake_exe),
        "--out", str(out_path),
        "--settle", "0",
        "--retries", "0",
        "--no-warm",
    ]
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(bench_ac, "_ensure_win32", return_value=False),
        mock.patch.object(bench_ac, "wait_for_quiet_ac", return_value=(1, 0.0, 1.0, 100.0, 2900.0, 0)),
        mock.patch.object(bench_ac, "sample_post_telemetry_settled", return_value=(1, clean_windows)),
        mock.patch.object(bench_ac_r2b.subprocess, "Popen", side_effect=FakeProc),
    ):
        rc = bench_ac_r2b.main()
    return rc, out_path, telem_path


def main() -> int:
    # Case A: Sol R3 repro (timing passes, work_closure_violations=1) -> must save payload + sidecar and return 5!
    p_a = build_passing_timing_template()
    p_a["r2b_work_diagnostics"]["work_closure_violations"] = 1
    p_a["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_a["xpbd_r2b_pass"] = False
    p_a["passed"] = False
    rc_a, out_a, tel_a = run_case("case_a_work_fail", p_a)
    assert rc_a == 5, f"Case A expected rc=5, got {rc_a}"
    assert out_a.is_file() and tel_a.is_file(), "Case A must save both payload and telemetry sidecar"
    t_a = json.loads(tel_a.read_text(encoding="utf-8"))
    assert t_a["final_verdict"] == "BENCH_GATE_FAILED"
    assert t_a["exit_code"] == 5
    assert t_a["payload_sha256"] == bench_ac.sha256_file(out_a)
    assert t_a["attempts"][-1]["summary"]["passed"] is False
    print("CASE_A_OK: timing=pass, work_closure_violations=1 -> rc=5, BENCH_GATE_FAILED, evidence saved")

    # Case A2: Genuine closure failure with real aggregate excess -> must save payload + sidecar and return 5
    p_a2 = build_passing_timing_template()
    p_a2["r2b_work_diagnostics"]["work_closure_violations"] = 1
    p_a2["r2b_work_diagnostics"]["work_max_excess_j"] = 0.05
    p_a2["r2b_work_diagnostics"]["work_pos_j_sum"] = 41.0
    p_a2["r2b_work_diagnostics"]["work_debited_j_sum"] = 40.1338958
    p_a2["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_a2["xpbd_r2b_pass"] = False
    p_a2["passed"] = False
    rc_a2, out_a2, tel_a2 = run_case("case_a2_real_excess_fail", p_a2)
    assert rc_a2 == 5, f"Case A2 expected rc=5, got {rc_a2}"
    assert out_a2.is_file() and tel_a2.is_file()
    assert json.loads(tel_a2.read_text(encoding="utf-8"))["final_verdict"] == "BENCH_GATE_FAILED"
    print("CASE_A2_OK: genuine closure failure with excess=0.05, 41J > 40.134J -> rc=5, BENCH_GATE_FAILED, evidence saved")

    # Case B: Tampered work_closure_ok=True despite violations=1 -> must reject as INVALID_JSON (rc=1)
    p_b = build_passing_timing_template()
    p_b["r2b_work_diagnostics"]["work_closure_violations"] = 1
    p_b["r2b_work_diagnostics"]["work_closure_ok"] = True
    p_b["xpbd_r2b_pass"] = True
    p_b["passed"] = True
    rc_b, out_b, tel_b = run_case("case_b_tamper_work_ok", p_b)
    assert rc_b == 1, f"Case B expected rc=1, got {rc_b}"
    assert not out_b.exists(), "Case B must not promote invalid payload"
    t_b = json.loads(tel_b.read_text(encoding="utf-8"))
    assert t_b["final_verdict"] == "INVALID_JSON"
    print("CASE_B_OK: tampered work_closure_ok=True with violations=1 -> rc=1, INVALID_JSON")

    # Case C: Tampered passed=True despite work_closure_ok=False -> must reject as INVALID_JSON (rc=1)
    p_c = build_passing_timing_template()
    p_c["r2b_work_diagnostics"]["work_closure_violations"] = 1
    p_c["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_c["xpbd_r2b_pass"] = False
    p_c["passed"] = True
    rc_c, out_c, tel_c = run_case("case_c_tamper_passed", p_c)
    assert rc_c == 1, f"Case C expected rc=1, got {rc_c}"
    assert not out_c.exists(), "Case C must not promote invalid payload"
    t_c = json.loads(tel_c.read_text(encoding="utf-8"))
    assert t_c["final_verdict"] == "INVALID_JSON"
    print("CASE_C_OK: tampered passed=True with work_closure_ok=False -> rc=1, INVALID_JSON")

    # Case D: Clean pass (timing passes and work_closure_ok=True) -> must return 0, CLEAN_OK
    p_d = build_passing_timing_template()
    rc_d, out_d, tel_d = run_case("case_d_clean_pass", p_d)
    assert rc_d == 0, f"Case D expected rc=0, got {rc_d}"
    assert out_d.is_file() and tel_d.is_file()
    t_d = json.loads(tel_d.read_text(encoding="utf-8"))
    assert t_d["final_verdict"] == "CLEAN_OK"
    assert t_d["exit_code"] == 0
    assert t_d["payload_sha256"] == bench_ac.sha256_file(out_d)
    print("CASE_D_OK: timing=pass, work_closure_ok=True -> rc=0, CLEAN_OK, evidence saved")

    # Case E: work_audit_active=False with effective_flags.use_funded_target_slew=False -> INVALID_JSON (rc=1)
    p_e = build_passing_timing_template()
    p_e["r2b_work_diagnostics"]["work_audit_active"] = False
    p_e["effective_flags"]["use_funded_target_slew"] = False
    rc_e, out_e, tel_e = run_case("case_e_inactive_audit_false", p_e)
    assert rc_e == 1 and not out_e.exists()
    assert json.loads(tel_e.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_E_OK: work_audit_active=False + use_funded_target_slew=False -> rc=1, INVALID_JSON")

    # Case F: work_audit_active=False with effective_flags.use_funded_target_slew=None -> INVALID_JSON (rc=1)
    p_f = build_passing_timing_template()
    p_f["r2b_work_diagnostics"]["work_audit_active"] = False
    p_f["effective_flags"]["use_funded_target_slew"] = None
    rc_f, out_f, tel_f = run_case("case_f_inactive_audit_null", p_f)
    assert rc_f == 1 and not out_f.exists()
    assert json.loads(tel_f.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_F_OK: work_audit_active=False + use_funded_target_slew=None -> rc=1, INVALID_JSON")

    # Case G: missing work_pos_j_sum -> INVALID_JSON (rc=1)
    p_g = build_passing_timing_template()
    del p_g["r2b_work_diagnostics"]["work_pos_j_sum"]
    rc_g, out_g, tel_g = run_case("case_g_missing_pos_sum", p_g)
    assert rc_g == 1 and not out_g.exists()
    assert json.loads(tel_g.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_G_OK: missing work_pos_j_sum -> rc=1, INVALID_JSON")

    # Case H: work_debited_j_sum=True -> INVALID_JSON (rc=1)
    p_h = build_passing_timing_template()
    p_h["r2b_work_diagnostics"]["work_debited_j_sum"] = True
    rc_h, out_h, tel_h = run_case("case_h_bool_debited", p_h)
    assert rc_h == 1 and not out_h.exists()
    assert json.loads(tel_h.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_H_OK: work_debited_j_sum=True -> rc=1, INVALID_JSON")

    # Case I: work_funded_audited_ticks > work_audited_ticks -> INVALID_JSON (rc=1)
    p_i = build_passing_timing_template()
    p_i["r2b_work_diagnostics"]["work_funded_audited_ticks"] = p_i["r2b_work_diagnostics"]["work_audited_ticks"] + 1
    rc_i, out_i, tel_i = run_case("case_i_funded_gt_audited", p_i)
    assert rc_i == 1 and not out_i.exists()
    assert json.loads(tel_i.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_I_OK: work_funded_audited_ticks > work_audited_ticks -> rc=1, INVALID_JSON")

    # Case J: JSON integer 10**400 in work_max_excess_j -> INVALID_JSON (rc=1) with sidecar saved
    p_j = build_passing_timing_template()
    p_j["r2b_work_diagnostics"]["work_max_excess_j"] = 10**400
    rc_j, out_j, tel_j = run_case("case_j_overflow", p_j)
    assert rc_j == 1 and not out_j.exists() and tel_j.is_file()
    assert json.loads(tel_j.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_J_OK: 10**400 overflow in work_max_excess_j -> rc=1, INVALID_JSON, sidecar saved")

    # Case K (Astra R2 #1): 41 J positive work vs 40.1338958 J debited (violations=0, max_excess=0) -> INVALID_JSON (rc=1)
    p_k = build_passing_timing_template()
    p_k["r2b_work_diagnostics"]["work_pos_j_sum"] = 41.0
    p_k["r2b_work_diagnostics"]["work_debited_j_sum"] = 40.1338958
    rc_k, out_k, tel_k = run_case("case_k_pos_gt_debit", p_k)
    assert rc_k == 1 and not out_k.exists() and tel_k.is_file()
    assert json.loads(tel_k.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_K_OK: 41J pos work vs 40.1338958J debited -> rc=1, INVALID_JSON")

    # Case L (Astra R2 #2): 2.1077457 J positive work vs 0.0 J debited -> INVALID_JSON (rc=1)
    p_l = build_passing_timing_template()
    p_l["r2b_work_diagnostics"]["work_pos_j_sum"] = 2.1077457
    p_l["r2b_work_diagnostics"]["work_debited_j_sum"] = 0.0
    rc_l, out_l, tel_l = run_case("case_l_pos_zero_debit", p_l)
    assert rc_l == 1 and not out_l.exists() and tel_l.is_file()
    assert json.loads(tel_l.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_L_OK: 2.1077457J pos work vs 0J debited -> rc=1, INVALID_JSON")

    # Case M (Astra R2 #3): Zero funded_audited_ticks with 2.1077457 J pos work & 40.1338958 J debited -> INVALID_JSON (rc=1)
    p_m = build_passing_timing_template()
    p_m["r2b_work_diagnostics"]["work_funded_audited_ticks"] = 0
    p_m["r2b_work_diagnostics"]["work_pos_j_sum"] = 2.1077457
    p_m["r2b_work_diagnostics"]["work_debited_j_sum"] = 40.1338958
    rc_m, out_m, tel_m = run_case("case_m_zero_funded_aud", p_m)
    assert rc_m == 1 and not out_m.exists() and tel_m.is_file()
    assert json.loads(tel_m.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_M_OK: zero work_funded_audited_ticks with 2.1077457J pos work -> rc=1, INVALID_JSON")

    # Case M2: Zero funded_audited + zero funded/peel counters with 2.1077457 J pos work vs 0 J debited -> INVALID_JSON (rc=1)
    p_m2 = build_passing_timing_template()
    p_m2["r2b_work_diagnostics"]["work_funded_ticks"] = 0
    p_m2["r2b_work_diagnostics"]["work_fresh_paid_ticks"] = 0
    p_m2["r2b_work_diagnostics"]["work_fresh_paid_uj"] = 0
    p_m2["r2b_work_diagnostics"]["work_escrow_only_ticks"] = 0
    p_m2["r2b_work_diagnostics"]["work_funded_audited_ticks"] = 0
    p_m2["r2b_work_diagnostics"]["work_peel_only_ticks"] = 0
    p_m2["r2b_work_diagnostics"]["work_pos_j_sum"] = 2.1077457
    p_m2["r2b_work_diagnostics"]["work_debited_j_sum"] = 0.0
    rc_m2, out_m2, tel_m2 = run_case("case_m2_all_zero_funded", p_m2)
    assert rc_m2 == 1 and not out_m2.exists() and tel_m2.is_file()
    assert json.loads(tel_m2.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_M2_OK: all-zero funded counters with 2.1077457J pos work -> rc=1, INVALID_JSON")

    # Case N1: Tampered funded-event identity (funded_audited + peel_only != funded_ticks with work_closure_ok=True) -> INVALID_JSON (rc=1)
    p_n1 = build_passing_timing_template()
    p_n1["r2b_work_diagnostics"]["work_funded_ticks"] += 1
    p_n1["r2b_work_diagnostics"]["work_fresh_paid_ticks"] += 1
    p_n1["r2b_work_diagnostics"]["work_fresh_paid_uj"] += 1
    rc_n1, out_n1, tel_n1 = run_case("case_n1_funded_id_tamper", p_n1)
    assert rc_n1 == 1 and not out_n1.exists() and tel_n1.is_file()
    assert json.loads(tel_n1.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_N1_OK: funded_audited + peel_only != funded_ticks with work_closure_ok=True -> rc=1, INVALID_JSON")

    # Case N2: Untampered funded-event identity mismatch (work_closure_ok=False) -> BENCH_GATE_FAILED (rc=5)
    p_n2 = build_passing_timing_template()
    p_n2["r2b_work_diagnostics"]["work_funded_ticks"] += 1
    p_n2["r2b_work_diagnostics"]["work_fresh_paid_ticks"] += 1
    p_n2["r2b_work_diagnostics"]["work_fresh_paid_uj"] += 1
    p_n2["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_n2["xpbd_r2b_pass"] = False
    p_n2["passed"] = False
    rc_n2, out_n2, tel_n2 = run_case("case_n2_funded_id_fail", p_n2)
    assert rc_n2 == 5 and out_n2.is_file() and tel_n2.is_file()
    assert json.loads(tel_n2.read_text(encoding="utf-8"))["final_verdict"] == "BENCH_GATE_FAILED"
    print("CASE_N2_OK: funded_audited + peel_only != funded_ticks with work_closure_ok=False -> rc=5, BENCH_GATE_FAILED")

    # Case O: Fresh+escrow != funded_ticks -> INVALID_JSON (rc=1)
    p_o = build_passing_timing_template()
    p_o["r2b_work_diagnostics"]["work_fresh_paid_ticks"] += 1
    p_o["r2b_work_diagnostics"]["work_fresh_paid_uj"] += 1
    rc_o, out_o, tel_o = run_case("case_o_fresh_escrow_mismatch", p_o)
    assert rc_o == 1 and not out_o.exists() and tel_o.is_file()
    assert json.loads(tel_o.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_O_OK: fresh_paid + escrow_only != funded_ticks -> rc=1, INVALID_JSON")

    # Case P: Zero funded/debit + zero max_excess with small positive pos_j_sum (2e-7 J) & work_closure_ok=True -> INVALID_JSON (rc=1)
    p_p = build_passing_timing_template()
    p_p["r2b_work_diagnostics"]["work_funded_ticks"] = 0
    p_p["r2b_work_diagnostics"]["work_fresh_paid_ticks"] = 0
    p_p["r2b_work_diagnostics"]["work_fresh_paid_uj"] = 0
    p_p["r2b_work_diagnostics"]["work_escrow_only_ticks"] = 0
    p_p["r2b_work_diagnostics"]["work_funded_audited_ticks"] = 0
    p_p["r2b_work_diagnostics"]["work_peel_only_ticks"] = 0
    p_p["r2b_work_diagnostics"]["work_debited_j_sum"] = 0.0
    p_p["r2b_work_diagnostics"]["work_max_excess_j"] = 0.0
    p_p["r2b_work_diagnostics"]["work_pos_j_sum"] = 2.0e-7
    rc_p, out_p, tel_p = run_case("case_p_zero_debit_tiny_pos", p_p)
    assert rc_p == 1 and not out_p.exists() and tel_p.is_file()
    assert json.loads(tel_p.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_P_OK: zero funded/debit + 2e-7 J pos work with max_excess=0 -> rc=1, INVALID_JSON")

    # Case Q (Astra R3 20 nJ counterexample): work_pos_j_sum exceeds debited by 2e-8 J with max_excess=0 -> INVALID_JSON (rc=1)
    p_q = build_passing_timing_template()
    p_q["r2b_work_diagnostics"]["work_pos_j_sum"] = 40.13389578579293
    p_q["r2b_work_diagnostics"]["work_debited_j_sum"] = 40.13389576579293
    rc_q, out_q, tel_q = run_case("case_q_excess_2e8", p_q)
    assert rc_q == 1 and not out_q.exists() and tel_q.is_file()
    assert json.loads(tel_q.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_Q_OK: 2e-8 J excess (40.13389578579293 > 40.13389576579293) with max_excess=0 -> rc=1, INVALID_JSON")

    # Case R: 1-ULP aggregate excess over debited with max_excess=0 -> INVALID_JSON (rc=1)
    p_r = build_passing_timing_template()
    p_r["r2b_work_diagnostics"]["work_pos_j_sum"] = math.nextafter(40.13389576579293, math.inf)
    p_r["r2b_work_diagnostics"]["work_debited_j_sum"] = 40.13389576579293
    rc_r, out_r, tel_r = run_case("case_r_excess_1ulp", p_r)
    assert rc_r == 1 and not out_r.exists() and tel_r.is_file()
    assert json.loads(tel_r.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_R_OK: 1-ULP excess with max_excess=0 -> rc=1, INVALID_JSON")

    # Case S: Exact boundary equality work_pos_j_sum == work_debited_j_sum -> CLEAN_OK (rc=0)
    p_s = build_passing_timing_template()
    deb_s = p_s["r2b_work_diagnostics"]["work_debited_j_sum"]
    p_s["r2b_work_diagnostics"]["work_pos_j_sum"] = deb_s
    rc_s, out_s, tel_s = run_case("case_s_exact_eq", p_s)
    assert rc_s == 0 and out_s.is_file() and tel_s.is_file()
    assert json.loads(tel_s.read_text(encoding="utf-8"))["final_verdict"] == "CLEAN_OK"
    print("CASE_S_OK: exact work_pos_j_sum == work_debited_j_sum -> rc=0, CLEAN_OK")

    # Case T (Astra R4 Counterexample A): escrow-only without fresh payments cannot fund 40.134 J debit -> INVALID_JSON (rc=1)
    p_t = build_passing_timing_template()
    p_t["r2b_work_diagnostics"]["work_fresh_paid_ticks"] = 0
    p_t["r2b_work_diagnostics"]["work_fresh_paid_uj"] = 0
    p_t["r2b_work_diagnostics"]["work_escrow_only_ticks"] = p_t["r2b_work_diagnostics"]["work_funded_ticks"]
    rc_t, out_t, tel_t = run_case("case_t_escrow_without_payments", p_t)
    assert rc_t == 1 and not out_t.exists() and tel_t.is_file()
    assert json.loads(tel_t.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_T_OK: escrow-only without payments -> rc=1, INVALID_JSON")

    # Case T2: fresh_paid=0 with stale work_fresh_paid_uj -> INVALID_JSON (rc=1)
    p_t2 = build_passing_timing_template()
    p_t2["r2b_work_diagnostics"]["work_fresh_paid_ticks"] = 0
    p_t2["r2b_work_diagnostics"]["work_escrow_only_ticks"] = p_t2["r2b_work_diagnostics"]["work_funded_ticks"]
    rc_t2, out_t2, tel_t2 = run_case("case_t2_stale_fresh_uj", p_t2)
    assert rc_t2 == 1 and not out_t2.exists() and tel_t2.is_file()
    assert json.loads(tel_t2.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_T2_OK: fresh_paid=0 with nonzero work_fresh_paid_uj -> rc=1, INVALID_JSON")

    # Case T3: fresh_paid_ticks > 0 with underfunded fresh_paid_uj -> INVALID_JSON (rc=1)
    p_t3 = build_passing_timing_template()
    p_t3["r2b_work_diagnostics"]["work_fresh_paid_uj"] = p_t3["r2b_work_diagnostics"]["work_fresh_paid_ticks"]
    rc_t3, out_t3, tel_t3 = run_case("case_t3_underfunded_fresh_uj", p_t3)
    assert rc_t3 == 1 and not out_t3.exists() and tel_t3.is_file()
    assert json.loads(tel_t3.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_T3_OK: fresh_paid_uj insufficient for debited energy -> rc=1, INVALID_JSON")

    # Case U (Astra R4 Counterexample B): missing SIMD lane (work_audited_ticks = 215107 and min_simd_lanes - 1) -> INVALID_JSON (rc=1)
    p_u1 = build_passing_timing_template()
    d_u = p_u1["r2b_work_diagnostics"]
    min_lanes = (
        4 * (d_u["audited_quad_hits"] + d_u["audited_quad_budget_fallbacks"] + d_u["audited_quad_other_fallbacks"])
        + 8 * max(
            d_u["audited_leg_oct_hits"],
            (d_u["audited_leg_oct_hits"] + d_u["audited_leg_oct_budget_fallbacks"] + d_u["audited_leg_oct_other_fallbacks"] + 7) // 8,
        )
    )
    p_u1["r2b_work_diagnostics"]["work_audited_ticks"] = 215_107
    rc_u1, out_u1, tel_u1 = run_case("case_u1_missing_lane_215107", p_u1)
    assert rc_u1 == 1 and not out_u1.exists() and tel_u1.is_file()
    assert json.loads(tel_u1.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"

    p_u2 = build_passing_timing_template()
    p_u2["r2b_work_diagnostics"]["work_audited_ticks"] = min_lanes - 1
    rc_u2, out_u2, tel_u2 = run_case("case_u2_missing_lane_boundary", p_u2)
    assert rc_u2 == 1 and not out_u2.exists() and tel_u2.is_file()
    assert json.loads(tel_u2.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print(f"CASE_U_OK: audited_ticks=215107 and {min_lanes - 1} < min_simd_lanes={min_lanes} -> rc=1, INVALID_JSON")

    # Case V: Overcount (work_audited_ticks = funded_audited_ticks - 1) -> INVALID_JSON (rc=1)
    p_v = build_passing_timing_template()
    p_v["r2b_work_diagnostics"]["work_audited_ticks"] = p_v["r2b_work_diagnostics"]["work_funded_audited_ticks"] - 1
    rc_v, out_v, tel_v = run_case("case_v_overcount", p_v)
    assert rc_v == 1 and not out_v.exists() and tel_v.is_file()
    assert json.loads(tel_v.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_V_OK: overcount funded_audited > audited_ticks -> rc=1, INVALID_JSON")

    # Case W: Legitimate peel_only on top of full audited_ticks -> CLEAN_OK (rc=0)
    p_w = build_passing_timing_template()
    aud_w = p_w["r2b_work_diagnostics"]["work_audited_ticks"]
    p_w["r2b_work_diagnostics"]["work_funded_audited_ticks"] = aud_w
    p_w["r2b_work_diagnostics"]["work_peel_only_ticks"] = 1
    p_w["r2b_work_diagnostics"]["work_funded_ticks"] = aud_w + 1
    p_w["r2b_work_diagnostics"]["work_fresh_paid_ticks"] = aud_w + 1
    p_w["r2b_work_diagnostics"]["work_fresh_paid_uj"] = max(p_w["r2b_work_diagnostics"]["work_fresh_paid_uj"], aud_w + 1)
    p_w["r2b_work_diagnostics"]["work_escrow_only_ticks"] = 0
    rc_w, out_w, tel_w = run_case("case_w_one_peel_only", p_w)
    assert rc_w == 0 and out_w.is_file() and tel_w.is_file()
    assert json.loads(tel_w.read_text(encoding="utf-8"))["final_verdict"] == "CLEAN_OK"
    print("CASE_W_OK: legitimate peel_only treated separately -> rc=0, CLEAN_OK")

    # Case X: Timed vs diag SIMD mismatch with diag_hash_matches_timed=True -> INVALID_JSON (rc=1)
    p_x = build_passing_timing_template()
    p_x["r2b_work_diagnostics"]["timed_audited_quad_hits"] -= 1
    rc_x, out_x, tel_x = run_case("case_x_simd_mismatch", p_x)
    assert rc_x == 1 and not out_x.exists() and tel_x.is_file()
    assert json.loads(tel_x.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_X_OK: timed vs diag SIMD mismatch with diag_hash_ok=True -> rc=1, INVALID_JSON")

    # Case Y: Genuine diag_hash_matches_timed=False failure -> BENCH_GATE_FAILED (rc=5) with evidence preserved
    p_y = build_passing_timing_template()
    p_y["r2b_work_diagnostics"]["diag_hash_matches_timed"] = False
    p_y["r2b_work_diagnostics"]["timed_audited_quad_hits"] -= 1
    p_y["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_y["xpbd_r2b_pass"] = False
    p_y["passed"] = False
    rc_y, out_y, tel_y = run_case("case_y_diag_hash_fail", p_y)
    assert rc_y == 5 and out_y.is_file() and tel_y.is_file()
    assert json.loads(tel_y.read_text(encoding="utf-8"))["final_verdict"] == "BENCH_GATE_FAILED"
    print("CASE_Y_OK: genuine diag_hash_matches_timed=False failure -> rc=5, BENCH_GATE_FAILED")

    # Case Z: Genuine unaudited_ticks > 0 failure -> BENCH_GATE_FAILED (rc=5) with evidence preserved
    p_z = build_passing_timing_template()
    p_z["r2b_work_diagnostics"]["work_audited_ticks"] = min_lanes - 1
    p_z["r2b_work_diagnostics"]["work_unaudited_ticks"] = 1
    p_z["r2b_work_diagnostics"]["work_closure_violations"] = 1
    p_z["r2b_work_diagnostics"]["work_closure_ok"] = False
    p_z["xpbd_r2b_pass"] = False
    p_z["passed"] = False
    rc_z, out_z, tel_z = run_case("case_z_unaudited_fail", p_z)
    assert rc_z == 5 and out_z.is_file() and tel_z.is_file()
    assert json.loads(tel_z.read_text(encoding="utf-8"))["final_verdict"] == "BENCH_GATE_FAILED"
    print("CASE_Z_OK: genuine unaudited_ticks=1 failure -> rc=5, BENCH_GATE_FAILED")

    # Case AA (Astra R5 Counterexample A1): 111,983 legged other fallbacks requires 215,408 lanes (> 215,405) -> INVALID_JSON (rc=1); exact 215,408 -> CLEAN_OK (rc=0)
    p_aa = build_passing_timing_template()
    p_aa["r2b_work_diagnostics"]["timed_audited_leg_oct_other_fallbacks"] = 111_983
    p_aa["r2b_work_diagnostics"]["audited_leg_oct_other_fallbacks"] = 111_983
    rc_aa, out_aa, tel_aa = run_case("case_aa_oct_lane_short", p_aa)
    assert rc_aa == 1 and not out_aa.exists() and tel_aa.is_file()
    assert json.loads(tel_aa.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"

    p_aa_ok = build_passing_timing_template()
    p_aa_ok["r2b_work_diagnostics"]["timed_audited_leg_oct_other_fallbacks"] = 111_983
    p_aa_ok["r2b_work_diagnostics"]["audited_leg_oct_other_fallbacks"] = 111_983
    p_aa_ok["r2b_work_diagnostics"]["work_audited_ticks"] = 215_408
    rc_aa_ok, out_aa_ok, tel_aa_ok = run_case("case_aa_oct_lane_exact", p_aa_ok)
    assert rc_aa_ok == 0 and out_aa_ok.is_file() and tel_aa_ok.is_file()
    assert json.loads(tel_aa_ok.read_text(encoding="utf-8"))["final_verdict"] == "CLEAN_OK"
    print("CASE_AA_OK: oct_lane_short 111983 -> rc=1 INVALID_JSON; exact 215408 -> rc=0 CLEAN_OK")

    # Case AB (Astra R5 Counterexample A2): oct_short_simple (215112 vs 111690) and single_oct (84560 vs 1/8) -> INVALID_JSON (rc=1)
    p_ab1 = build_passing_timing_template()
    p_ab1["r2b_work_diagnostics"]["work_audited_ticks"] = 215_112
    p_ab1["r2b_work_diagnostics"]["timed_audited_leg_oct_other_fallbacks"] = 111_690
    p_ab1["r2b_work_diagnostics"]["audited_leg_oct_other_fallbacks"] = 111_690
    rc_ab1, out_ab1, tel_ab1 = run_case("case_ab1_oct_short_simple", p_ab1)
    assert rc_ab1 == 1 and not out_ab1.exists() and tel_ab1.is_file()
    assert json.loads(tel_ab1.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"

    p_ab2 = build_passing_timing_template()
    p_ab2["r2b_work_diagnostics"]["work_audited_ticks"] = 84_560
    p_ab2["r2b_work_diagnostics"]["timed_audited_leg_oct_hits"] = 1
    p_ab2["r2b_work_diagnostics"]["audited_leg_oct_hits"] = 1
    p_ab2["r2b_work_diagnostics"]["timed_audited_leg_oct_budget_fallbacks"] = 8
    p_ab2["r2b_work_diagnostics"]["audited_leg_oct_budget_fallbacks"] = 8
    rc_ab2, out_ab2, tel_ab2 = run_case("case_ab2_single_oct", p_ab2)
    assert rc_ab2 == 1 and not out_ab2.exists() and tel_ab2.is_file()
    assert json.loads(tel_ab2.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_AB_OK: oct_short_simple & single_oct lane shortages -> rc=1, INVALID_JSON")

    # Case AC: audited_leg_oct_hits=0 with non-multiple-of-8 fallbacks -> INVALID_JSON (rc=1)
    p_ac = build_passing_timing_template()
    p_ac["r2b_work_diagnostics"]["timed_audited_leg_oct_hits"] = 0
    p_ac["r2b_work_diagnostics"]["audited_leg_oct_hits"] = 0
    p_ac["r2b_work_diagnostics"]["timed_audited_leg_oct_budget_fallbacks"] = 0
    p_ac["r2b_work_diagnostics"]["audited_leg_oct_budget_fallbacks"] = 0
    p_ac["r2b_work_diagnostics"]["timed_audited_leg_oct_other_fallbacks"] = 1
    p_ac["r2b_work_diagnostics"]["audited_leg_oct_other_fallbacks"] = 1
    rc_ac, out_ac, tel_ac = run_case("case_ac_zero_hits_nonmult8", p_ac)
    assert rc_ac == 1 and not out_ac.exists() and tel_ac.is_file()
    assert json.loads(tel_ac.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_AC_OK: zero leg_oct_hits with non-multiple-of-8 fallbacks -> rc=1, INVALID_JSON")

    # Case AD (Astra R5 Counterexample B): audited_leg_oct_budget_fallbacks (42110) > funded_audited_ticks (42109) -> INVALID_JSON (rc=1)
    p_ad = build_passing_timing_template()
    p_ad["r2b_work_diagnostics"]["timed_audited_leg_oct_budget_fallbacks"] = 42_110
    p_ad["r2b_work_diagnostics"]["audited_leg_oct_budget_fallbacks"] = 42_110
    rc_ad, out_ad, tel_ad = run_case("case_ad_budget_fb_overfunded", p_ad)
    assert rc_ad == 1 and not out_ad.exists() and tel_ad.is_file()
    assert json.loads(tel_ad.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_AD_OK: leg_oct_budget_fallbacks > funded_audited -> rc=1, INVALID_JSON")

    # Case AE: 2**64 u64 overflow in work_audited_ticks -> INVALID_JSON (rc=1)
    p_ae = build_passing_timing_template()
    p_ae["r2b_work_diagnostics"]["work_audited_ticks"] = 2**64
    rc_ae, out_ae, tel_ae = run_case("case_ae_u64_audited", p_ae)
    assert rc_ae == 1 and not out_ae.exists() and tel_ae.is_file()
    assert json.loads(tel_ae.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_AE_OK: 2**64 in work_audited_ticks -> rc=1, INVALID_JSON")

    # Case AF: 2**64 u64 overflow in work_fresh_paid_uj -> INVALID_JSON (rc=1)
    p_af = build_passing_timing_template()
    p_af["r2b_work_diagnostics"]["work_fresh_paid_uj"] = 2**64
    rc_af, out_af, tel_af = run_case("case_af_u64_fresh_uj", p_af)
    assert rc_af == 1 and not out_af.exists() and tel_af.is_file()
    assert json.loads(tel_af.read_text(encoding="utf-8"))["final_verdict"] == "INVALID_JSON"
    print("CASE_AF_OK: 2**64 in work_fresh_paid_uj -> rc=1, INVALID_JSON")

    # Case AG (Sol R6 #3a): child exits 7 without writing payload -> rc=7, CHILD_FAILED telemetry saved
    rc_ag, out_ag, tel_ag = run_case("case_ag_missing_payload_rc7", None, child_rc=7, write_payload=False)
    assert rc_ag == 7 and not out_ag.exists() and tel_ag.is_file()
    t_ag = json.loads(tel_ag.read_text(encoding="utf-8"))
    assert t_ag["final_verdict"] == "CHILD_FAILED"
    assert t_ag["exit_code"] == 7
    assert t_ag["attempts"][-1]["outcome"] == "CHILD_FAILED"
    assert t_ag["attempts"][-1]["child_rc"] == 7
    print("CASE_AG_OK: child_rc=7 without payload -> rc=7, CHILD_FAILED telemetry saved")

    # Case AH (Sol R6 #3b): child exits 0 without writing payload -> rc=1, INVALID_JSON telemetry saved
    rc_ah, out_ah, tel_ah = run_case("case_ah_missing_payload_rc0", None, child_rc=0, write_payload=False)
    assert rc_ah == 1 and not out_ah.exists() and tel_ah.is_file()
    t_ah = json.loads(tel_ah.read_text(encoding="utf-8"))
    assert t_ah["final_verdict"] == "INVALID_JSON"
    assert t_ah["exit_code"] == 1
    assert t_ah["attempts"][-1]["outcome"] == "INVALID_JSON"
    assert "missing" in t_ah["attempts"][-1].get("error", "")
    print("CASE_AH_OK: child_rc=0 without payload -> rc=1, INVALID_JSON telemetry saved")

    # Case AI (Sol R7 #3 TOCTOU fault injection): payload disappears before stat (rc=7 and rc=0) and before read_bytes (rc=0)
    orig_stat = Path.stat
    orig_read_bytes = Path.read_bytes

    def _stat_raise_on_payload(self, *args, **kwargs):
        if self.name == "performance.json":
            raise FileNotFoundError(f"simulated TOCTOU vanish before stat: {self}")
        return orig_stat(self, *args, **kwargs)

    def _read_bytes_raise_on_payload(self, *args, **kwargs):
        if self.name == "performance.json":
            raise FileNotFoundError(f"simulated TOCTOU vanish before read_bytes: {self}")
        return orig_read_bytes(self, *args, **kwargs)

    with mock.patch.object(Path, "stat", _stat_raise_on_payload):
        rc_ai1, out_ai1, tel_ai1 = run_case("case_ai1_toctou_stat_rc7", build_passing_timing_template(), child_rc=7, write_payload=True)
        rc_ai2, out_ai2, tel_ai2 = run_case("case_ai2_toctou_stat_rc0", build_passing_timing_template(), child_rc=0, write_payload=True)
    with mock.patch.object(Path, "read_bytes", _read_bytes_raise_on_payload):
        rc_ai3, out_ai3, tel_ai3 = run_case("case_ai3_toctou_read_rc0", build_passing_timing_template(), child_rc=0, write_payload=True)

    assert rc_ai1 == 7 and not out_ai1.exists() and tel_ai1.is_file()
    t_ai1 = json.loads(tel_ai1.read_text(encoding="utf-8"))
    assert t_ai1["final_verdict"] == "CHILD_FAILED" and t_ai1["exit_code"] == 7
    assert t_ai1["attempts"][-1]["outcome"] == "CHILD_FAILED"

    assert rc_ai2 == 1 and not out_ai2.exists() and tel_ai2.is_file()
    t_ai2 = json.loads(tel_ai2.read_text(encoding="utf-8"))
    assert t_ai2["final_verdict"] == "INVALID_JSON" and t_ai2["exit_code"] == 1
    assert t_ai2["attempts"][-1]["outcome"] == "INVALID_JSON"

    assert rc_ai3 == 1 and not out_ai3.exists() and tel_ai3.is_file()
    t_ai3 = json.loads(tel_ai3.read_text(encoding="utf-8"))
    assert t_ai3["final_verdict"] == "INVALID_JSON" and t_ai3["exit_code"] == 1
    assert t_ai3["attempts"][-1]["outcome"] == "INVALID_JSON"
    print("CASE_AI_OK: TOCTOU stat/read_bytes vanish (rc=7 & rc=0) -> telemetry sidecars saved cleanly")

    # Case AJ (Sol R8 contended-move TOCTOU): payload disappears right after read_bytes on POST_CONTENDED
    def _read_bytes_then_unlink(self, *args, **kwargs):
        data = orig_read_bytes(self, *args, **kwargs)
        if self.name == "performance.json":
            self.unlink(missing_ok=True)
        return data

    contended_windows = [
        {"rel_start": 1.0, "rel_end": 2.0, "utc_start": "t0", "utc_end": "t1", "def": 50.0, "util": 1.0, "perf": 120.0, "freq": 2900.0},
        {"rel_start": 2.0, "rel_end": 3.0, "utc_start": "t1", "utc_end": "t2", "def": 50.0, "util": 1.0, "perf": 120.0, "freq": 2900.0},
    ]
    tmp_dir_aj = Path(tempfile.mkdtemp(prefix="test_r2b_case_aj_contended_unlink_", dir=str(ROOT / "scratch" / "wave2b2_fix")))
    out_aj = tmp_dir_aj / "performance_r2b.json"
    tel_aj = tmp_dir_aj / "performance_r2b.json.telemetry.json"
    p_aj = build_passing_timing_template()

    class _FakeProcAj:
        def __init__(self, cmd, cwd=None, stdout=None):
            child_dir = Path(cmd[cmd.index("--out") + 1])
            (child_dir / "performance.json").write_text(json.dumps(p_aj), encoding="utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def wait(self, timeout=None):
            return 0

    with (
        mock.patch.object(sys, "argv", [
            "bench_ac_r2b.py",
            "--exe", str(ROOT / "target" / "release" / "verification.exe"),
            "--out", str(out_aj),
            "--settle", "0",
            "--retries", "0",
            "--no-warm",
        ]),
        mock.patch.object(bench_ac, "_ensure_win32", return_value=False),
        mock.patch.object(bench_ac, "wait_for_quiet_ac", return_value=(1, 0.0, 1.0, 100.0, 2900.0, 0)),
        mock.patch.object(bench_ac, "sample_post_telemetry_settled", return_value=(1, contended_windows)),
        mock.patch.object(bench_ac_r2b.subprocess, "Popen", side_effect=_FakeProcAj),
        mock.patch.object(Path, "read_bytes", _read_bytes_then_unlink),
    ):
        rc_aj = bench_ac_r2b.main()

    assert rc_aj == 4 and not out_aj.exists() and tel_aj.is_file()
    t_aj = json.loads(tel_aj.read_text(encoding="utf-8"))
    assert t_aj["final_verdict"] == "EXHAUSTED_RETRIES_CONTENDED"
    assert t_aj["attempts"][-1]["outcome"] == "POST_CONTENDED"
    cont_path = Path(t_aj["attempts"][-1]["contended_path"])
    assert cont_path.is_file()
    assert bench_ac.sha256_file(cont_path) == t_aj["attempts"][-1]["payload_sha256"]
    print("CASE_AJ_OK: POST_CONTENDED saves validated bytes even when payload_path vanishes after read_bytes")

    # Case AK (Sol R9 exclusive-create cleanup scope): PermissionError on open("xb") must NOT delete existing destination,
    # whereas write error after open("xb") succeeds MUST remove the newly created partial file.
    tmp_dir_ak = Path(tempfile.mkdtemp(prefix="test_r2b_case_ak_excl_cleanup_", dir=str(ROOT / "scratch" / "wave2b2_fix")))
    out_ak = tmp_dir_ak / "performance_r2b.json"
    pid_ak = os.getpid()
    existing_cont = out_ak.with_name(f"{out_ak.stem}_contended_1_{pid_ak}_0{out_ak.suffix}")
    existing_cont.write_bytes(b"KEEP_ME")
    existing_prom = out_ak.with_name(f".{out_ak.name}.promote.{pid_ak}.0.tmp")
    existing_prom.write_bytes(b"KEEP_PROMOTE")

    orig_open = Path.open

    def _open_perm_err(self, mode="r", *args, **kwargs):
        if "x" in mode and self in (existing_cont, existing_prom):
            raise PermissionError(f"simulated EACCES on {self}")
        return orig_open(self, mode, *args, **kwargs)

    with mock.patch.object(Path, "open", _open_perm_err):
        try:
            bench_ac_r2b._save_unique_contended_bytes(b"NEW", out_ak, 1)
            raise AssertionError("expected PermissionError on contended open")
        except PermissionError:
            pass
        assert existing_cont.is_file() and existing_cont.read_bytes() == b"KEEP_ME"

        try:
            bench_ac_r2b._promote_bytes_inherited_acl(b"NEW", out_ak)
            raise AssertionError("expected PermissionError on promote open")
        except PermissionError:
            pass
        assert existing_prom.is_file() and existing_prom.read_bytes() == b"KEEP_PROMOTE"

    existing_cont.unlink(missing_ok=True)
    partial_target = out_ak.with_name(f"{out_ak.stem}_contended_2_{pid_ak}_0{out_ak.suffix}")

    class _FailWriteHandle:
        def __init__(self, real_fh):
            self._real_fh = real_fh

        def __enter__(self):
            self._real_fh.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._real_fh.__exit__(exc_type, exc, tb)

        def write(self, _data):
            raise OSError("simulated disk full after exclusive create")

    def _open_fail_write(self, mode="r", *args, **kwargs):
        real = orig_open(self, mode, *args, **kwargs)
        if "x" in mode and self == partial_target:
            return _FailWriteHandle(real)
        return real

    with mock.patch.object(Path, "open", _open_fail_write):
        try:
            bench_ac_r2b._save_unique_contended_bytes(b"NEW", out_ak, 2)
            raise AssertionError("expected OSError on write")
        except OSError:
            pass
    assert not partial_target.exists(), "partial file created by us must be unlinked on write failure"
    print("CASE_AK_OK: exclusive open PermissionError preserves existing file; post-open write failure unlinks partial")

    for d in (
        out_a.parent, out_a2.parent, out_b.parent, out_c.parent, out_d.parent,
        out_e.parent, out_f.parent, out_g.parent, out_h.parent, out_i.parent, out_j.parent,
        out_k.parent, out_l.parent, out_m.parent, out_m2.parent, out_n1.parent, out_n2.parent,
        out_o.parent, out_p.parent, out_q.parent, out_r.parent, out_s.parent,
        out_t.parent, out_t2.parent, out_t3.parent, out_u1.parent, out_u2.parent,
        out_v.parent, out_w.parent, out_x.parent, out_y.parent, out_z.parent,
        out_aa.parent, out_aa_ok.parent, out_ab1.parent, out_ab2.parent,
        out_ac.parent, out_ad.parent, out_ae.parent, out_af.parent,
        out_ag.parent, out_ah.parent, out_ai1.parent, out_ai2.parent, out_ai3.parent,
        out_aj.parent, tmp_dir_ak,
    ):
        shutil.rmtree(d, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
