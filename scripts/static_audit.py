#!/usr/bin/env python3
"""Static AST/regex ban audit across all simulation crates and scripts.
Enforces Section 0.1 & 0.2 Hard Disqualifiers (zero hardcoded taxa, zero omniscience,
zero fake cataclysms, zero std transcendentals, zero unbounded recursion, zero ulimit -v)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIM_CRATES = ["protocol", "sim-world", "sim-geo", "sim-life", "sim-patho"]


def strip_comments_and_tests(text: str) -> str:
    # Stop before #[cfg(test)] mod tests to avoid flagging test assertions
    idx = text.find("#[cfg(test)]")
    body = text[:idx] if idx != -1 else text
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    return body


def detect_self_recursion(body: str) -> list[str]:
    hits = []
    # Strip string literals first so braces inside strings do not confuse block matching
    clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', body)
    fn_iter = list(
        re.finditer(r"\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)", clean)
    )
    for m in fn_iter:
        name = m.group(1)
        params = m.group(2)
        is_method = "self" in params
        brace_open = clean.find("{", m.end())
        if brace_open == -1:
            continue
        depth = 0
        pos = brace_open
        while pos < len(clean):
            ch = clean[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            pos += 1
        fn_body = clean[brace_open + 1 : pos]
        if is_method:
            # A method recursing on itself calls `self.<name>(` or `Self::<name>(`
            if re.search(rf"(?:Self::|\bself\.){re.escape(name)}\s*\(", fn_body):
                hits.append(name)
        else:
            # A free/associated fn recursing on itself calls `name(` directly
            if re.search(rf"(?:^|[^a-zA-Z0-9_.:]){re.escape(name)}\s*\(", fn_body):
                hits.append(name)
    return hits


def run_audit() -> dict:
    findings: list[dict] = []

    def add(rule: str, path: Path, detail: str) -> None:
        findings.append(
            {
                "rule": rule,
                "path": path.relative_to(ROOT).as_posix(),
                "detail": detail,
            }
        )

    global_rules = [
        ("banned_body_plan_enum", re.compile(r"\benum\s+(BodyPlan|Taxon|Radial|Bilateral|Medusa|Quadruped|Herbivore|Predator)\b")),
        ("banned_species_strain_shortcut", re.compile(r"\bstrain\s*==\s*species\b")),
        ("banned_controller_flags", re.compile(r"\b(is_land|is_probe|user_cue)\b")),
        ("banned_hashmap_in_sim", re.compile(r"\bHashMap\b|\bHashSet\b")),
        ("banned_thread_count_dep", re.compile(r"\bcurrent_num_threads\s*\(")),
        ("banned_magic_propulsion", re.compile(r"\bmoveTowards\b|\bfleeFrom\b|\bsend_signal\b")),
    ]
    std_transcendentals = re.compile(
        r"\.\s*(sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|exp|exp2|expm1|ln|ln_1p|log|log2|log10|sqrt|cbrt|powf)\s*\("
    )
    geo_only_rules = [
        ("banned_geo_mortality_shortcut", re.compile(r"\b(kill_fraction|cull|extinct|mortality_rate)\b")),
        ("banned_direct_sea_write", re.compile(r"\bself\.sea\s*=\s*(?!(?:s\b|SeaSolution::default\(\)))\S+")),
    ]

    for crate in SIM_CRATES:
        src_dir = ROOT / crate / "src"
        if not src_dir.exists():
            continue
        for rs in sorted(src_dir.rglob("*.rs")):
            raw = rs.read_text(encoding="utf-8")
            body = strip_comments_and_tests(raw)
            for name, pat in global_rules:
                for m in pat.finditer(body):
                    add(name, rs, m.group(0))
            for m in std_transcendentals.finditer(body):
                add("banned_std_transcendental", rs, m.group(0))
            if crate == "sim-geo":
                for name, pat in geo_only_rules:
                    for m in pat.finditer(body):
                        add(name, rs, m.group(0))
            for fn_name in detect_self_recursion(body):
                add("banned_recursion_in_sim", rs, f"fn {fn_name}")

    # Check LocalSensoryInput purity in protocol/src/lib.rs
    proto_lib = ROOT / "protocol" / "src" / "lib.rs"
    proto_body = strip_comments_and_tests(proto_lib.read_text(encoding="utf-8"))
    m = re.search(r"pub struct LocalSensoryInput\s*\{(.*?)\}", proto_body, flags=re.S)
    if not m:
        add("missing_local_sensory_input", proto_lib, "LocalSensoryInput struct not found")
    else:
        fields = m.group(1)
        for forbidden in ["global", "world", "entity_id", "emitter_id", "target_id", "species", "position", "coord"]:
            if re.search(rf"\b{forbidden}\b", fields, flags=re.I):
                add("omniscience_in_local_sensory_input", proto_lib, forbidden)

    # Check DeathCause enum variants subset
    m_dc = re.search(r"pub enum DeathCause\s*\{(.*?)\}", proto_body, flags=re.S)
    allowed_dc = {
        "AtpStarvation", "Thermal", "Hypoxia", "Desiccation", "Mechanical",
        "Predation", "ViralLysis", "Senescence", "Toxin", "Radiation", "Autoimmune",
    }
    if not m_dc:
        add("missing_death_cause", proto_lib, "DeathCause not found")
    else:
        variants = [v.strip().rstrip(",") for v in m_dc.group(1).splitlines() if v.strip()]
        for v in variants:
            if v not in allowed_dc:
                add("banned_death_cause_variant", proto_lib, v)

    # Check brain/controller files do not receive global positions or organism lists
    for rs in sorted((ROOT / "sim-life" / "src").rglob("*.rs")):
        if rs.name in ("brain.rs", "senses.rs"):
            body = strip_comments_and_tests(rs.read_text(encoding="utf-8"))
            if re.search(r"fn\s+(observe|step_brain|plan)\s*\([^)]*(World|Organism|Geo)", body):
                add("controller_omniscience_arg", rs, "brain takes World/Organism/Geo directly")

    # Check scripts do not use ulimit -v
    scripts_dir = ROOT / "scripts"
    if scripts_dir.exists():
        for sc in sorted(scripts_dir.iterdir()):
            if sc.is_file() and sc.name != "static_audit.py":
                txt = sc.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"\bulimit\s+-v\b", txt):
                    add("banned_ulimit_v", sc, "ulimit -v")

    return {
        "ok": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
        "checked_crates": SIM_CRATES,
        "checks": [
            "banned_body_plan_enum",
            "banned_species_strain_shortcut",
            "banned_controller_flags",
            "banned_hashmap_in_sim",
            "banned_thread_count_dep",
            "banned_magic_propulsion",
            "banned_std_transcendental",
            "banned_geo_mortality_shortcut",
            "banned_direct_sea_write",
            "banned_recursion_in_sim",
            "local_sensory_input_purity",
            "death_cause_subset",
            "controller_omniscience_arg",
            "banned_ulimit_v",
        ],
    }


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "static_audit.json"
    result = run_audit()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "finding_count": result["finding_count"]}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
