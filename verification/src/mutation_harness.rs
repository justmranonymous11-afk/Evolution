//! Cross-platform mutation harness testing ALL FOUR required Gate-1 domains:
//! `ledger`, `flux`, `sea_level`, and `affinity` (46 targeted production mutants).
//! Each compiled variant executes in a fresh isolated process with a pure-Rust timeout.
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy)]
enum Domain {
    Ledger,
    Flux,
    Sea,
    Affinity,
}
impl Domain {
    fn name(self) -> &'static str {
        match self {
            Self::Ledger => "ledger",
            Self::Flux => "flux",
            Self::Sea => "sea_level",
            Self::Affinity => "affinity",
        }
    }
    fn source(self) -> &'static str {
        match self {
            Self::Ledger => "protocol/src/chemistry.rs",
            Self::Flux => "sim-world/src/flux.rs",
            Self::Sea => "sim-geo/src/hydrology.rs",
            Self::Affinity => "sim-patho/src/affinity.rs",
        }
    }
    fn oracle(self) -> &'static str {
        match self {
            Self::Ledger => LEDGER_ORACLE,
            Self::Flux => FLUX_ORACLE,
            Self::Sea => SEA_ORACLE,
            Self::Affinity => AFFINITY_ORACLE,
        }
    }
}

struct Edit(Domain, &'static str, &'static str, &'static str);
use Domain::*;

const EDITS: &[Edit] = &[
    // --- Ledger (15 mutants) ---
    Edit(Ledger, "negative stock allowed", "|v|*v<0", "|v|*v < -1"),
    Edit(Ledger, "iron oxide iron multiplier", "[0,0,3,0,2,0,0,0]", "[0,0,3,0,1,0,0,0]"),
    Edit(Ledger, "acid hydrogen equivalents", "[0,1,4,1,0,0,0,0]", "[0,2,4,1,0,0,0,0]"),
    Edit(Ledger, "bound nutrient multiplier", "[1,1,1,0,0,1,0,0]", "[1,1,1,0,0,0,0,0]"),
    Edit(Ledger, "methane hydrogen equivalents", "[1,2,0,0,0,0,0,0]", "[1,1,0,0,0,0,0,0]"),
    Edit(Ledger, "calcite oxygen coefficient", "[1,0,3,0,0,0,1,0]", "[1,0,2,0,0,0,1,0]"),
    Edit(Ledger, "omit iridium tracer", "[0,0,0,0,0,0,0,1]", "[0,0,0,0,0,0,0,0]"),
    Edit(Ledger, "reverse total accumulation", "*a+=n as i128*k as i128", "*a-=n as i128*k as i128"),
    Edit(Ledger, "exclude exact depletion", "n>self.amount(from,s)", "n>=self.amount(from,s)"),
    Edit(Ledger, "allow negative unit transfer", "n<0||n>self.amount(from,s)", "n < -1 || n>self.amount(from,s)"),
    Edit(Ledger, "reverse destination addition", "self.amount(to,s).checked_add(n)", "self.amount(to,s).checked_sub(n)"),
    Edit(Ledger, "omit donor debit", "[from as usize][s as usize]-=n", "[from as usize][s as usize]-=0"),
    Edit(Ledger, "invert reaction balance predicate", "if drift!=[0;8]", "if drift==[0;8]"),
    Edit(Ledger, "exclude fully reacted stocks", "0..=i64::MAX as i128", "1..=i64::MAX as i128"),
    Edit(Ledger, "subtract accumulated reaction extent", "=(self.amount(p,s) as i128+v) as i64", "=(self.amount(p,s) as i128-v) as i64"),
    // --- Flux (10 mutants) ---
    Edit(Flux, "reverse eastward advection", "east.max(0.)", "(-east).max(0.)"),
    Edit(Flux, "diffusivity half strength", "0.0025/chord", "0.00125/chord"),
    Edit(Flux, "reduce downward transport", "fraction:SCALE/64", "fraction:SCALE/128"),
    Edit(Flux, "increase upward transport", "fraction:SCALE/128", "fraction:SCALE/64"),
    Edit(Flux, "suppress one-unit flux", "if flux>0", "if flux>1"),
    Edit(Flux, "suppress low-outflow updates", "if sent>0", "if sent>8"),
    Edit(Flux, "drop receiver deposit", "self.delta_buf[f.to]+=flux", "self.delta_buf[f.to]+=0"),
    Edit(Flux, "reverse source balance", "self.delta_buf[i]-=sent", "self.delta_buf[i]+=sent"),
    Edit(Flux, "under-count cumulative transport", "self.transported+=sent", "self.transported+=sent/2"),
    Edit(Flux, "lose new active cells", "self.mark_buf[f.to]=1", "self.mark_buf[i]=1"),
    // --- Sea-level inversion (11 mutants) ---
    Edit(Sea, "exclude zero volume", "if v<0||", "if v<=0||"),
    Edit(Sea, "permit zero-area cell", "|&a|a<=0", "|&a|a<0"),
    Edit(Sea, "substitute max for min bed", "*h.bed_um.iter().min()", "*h.bed_um.iter().max()"),
    Edit(Sea, "omit upper bound headroom", "i128::from(v)/total+1", "i128::from(v)/total"),
    Edit(Sea, "count one unit of negative depth", "i128::from(z)).max(0)", "i128::from(z)).max(-1)"),
    Edit(Sea, "strict volume boundary", "if volume(m)<=i128::from(v)", "if volume(m)<i128::from(v)"),
    Edit(Sea, "exclude just-wetted area", "i64::from(**z)<=lo", "i64::from(**z)<lo"),
    Edit(Sea, "reverse volume residual", "i128::from(v)-volume(lo)", "volume(lo)-i128::from(v)"),
    Edit(Sea, "negate hypsometric moment", "moment+=i128::from(h)*i128::from(w)", "moment-=i128::from(h)*i128::from(w)"),
    Edit(Sea, "truncate signed base height", "q.div_euclid(a)", "q / a"),
    Edit(Sea, "signed remainder for negative bed", "q.rem_euclid(a)", "(q % a)"),
    // --- Molecular Affinity (10 mutants) ---
    Edit(Affinity, "flatten catalytic sigma", "CATALYTIC_SIGMA: f64 = 12.0;", "CATALYTIC_SIGMA: f64 = 60.0;"),
    Edit(Affinity, "break 50x binding selectivity", "BINDING_SIGMA: f64 = 4.2;", "BINDING_SIGMA: f64 = 12.0;"),
    Edit(Affinity, "flatten memory specificity", "MEMORY_SIGMA: f64 = 3.2;", "MEMORY_SIGMA: f64 = 12.0;"),
    Edit(Affinity, "collapse self-reactivity threshold", "SELF_REACTIVE_HAMMING_LIMIT: u32 = 14;", "SELF_REACTIVE_HAMMING_LIMIT: u32 = 2;"),
    Edit(Affinity, "inflate exposure hazard 10x", "EXPOSURE_RATE: f64 = 0.002;", "EXPOSURE_RATE: f64 = 0.02;"),
    Edit(Affinity, "replace XOR with AND in hamming_distance", "(a ^ b).count_ones()", "(a & b).count_ones()"),
    Edit(Affinity, "drop complement NOT in complement_distance", "(a ^ !b).count_ones()", "(a ^ b).count_ones()"),
    Edit(Affinity, "invert best receptor selection", "if val > best_val", "if val < best_val"),
    Edit(Affinity, "invert infection probability survival", "(1.0 - libm::exp(-lambda)).clamp(0.0, 1.0)", "libm::exp(-lambda).clamp(0.0, 1.0)"),
    Edit(Affinity, "invert self-reactivity predicate", "complement_distance(memory_slot, self_tag) < SELF_REACTIVE_HAMMING_LIMIT", "complement_distance(memory_slot, self_tag) > SELF_REACTIVE_HAMMING_LIMIT"),
];

const LEDGER_ORACLE: &str = r#"
use Pool::*;
use Species::*;
let mut stock=[[0;SPECIES];POOLS];
for (s,n) in [(Fe2o3,2),(Acid,3),(Organic,5),(Ch4,7),(Calcite,11),(Ir,13)] {
    stock[Ocean as usize][s as usize]=n;
}
let starter=Ledger::from_stock(stock);
assert!(starter.is_ok(), "nonnegative stock rejected");
let mut l=starter.unwrap();
assert_eq!(l.totals(),[23,22,56,3,4,5,11,13], "mixed mineral and nutrient-bound organic inventory");
let initial=l.clone();
assert!(l.transfer(Ocean,Air,Ch4,-1).is_err());
assert!(l.transfer(Ocean,Air,Ch4,8).is_err());
assert_eq!(l,initial,"failed transfer changed stock");
assert!(l.transfer(Ocean,Air,Ch4,7).is_ok());
assert_eq!((l.amount(Ocean,Ch4),l.amount(Air,Ch4)),(0,7));
let before=l.clone();
assert!(l.post(&[(Air,Ch4,-7),(Air,Co2,7)]).is_err());
assert_eq!(l,before,"unbalanced posting changed stock");
assert!(l.post(&[(Air,Ch4,-9),(Ocean,Ch4,9)]).is_err());
assert_eq!(l,before,"overdrawn posting changed stock");
assert!(l.post(&[(Air,Ch4,-3),(Air,Ch4,-4),(Ice,Ch4,7)]).is_ok());
assert_eq!((l.amount(Air,Ch4),l.amount(Ice,Ch4)),(0,7));
assert_eq!(l.totals(),initial.totals());
let mut bad=stock;bad[Ocean as usize][Water as usize]=-1;
assert!(Ledger::from_stock(bad).is_err());
let mut full=stock;full[Ice as usize][Ch4 as usize]=i64::MAX;
let mut o=Ledger::from_stock(full).unwrap();let snapshot=o.clone();
assert!(o.transfer(Ocean,Ice,Ch4,1).is_err());assert_eq!(o,snapshot);
"#;

const FLUX_ORACLE: &str = r#"
use crate::mesh::{mesh,CELLS};
let mesh=mesh();let ncell=CELLS*STRATA;
for (origin,inventory) in [(CELLS+17,16384i64),(91,64),(2*CELLS+27,32),(0,1)] {
 let mut f=Field::pulse(origin,inventory);
 let mut reference=vec![0i64;ncell];reference[origin]=inventory;
 let mut transports=0;
 for _ in 0..4 {
    let mut next=reference.clone();
    for (i,&moles) in reference.iter().enumerate().filter(|(_,n)|**n>0) {
      let layer=i/CELLS;let cell=i%CELLS;let p=mesh.pos[cell];
      let mut move_to=|to:usize,quantity:i64|{
          next[i]-=quantity;next[to]+=quantity;transports+=quantity;
      };
      if layer>0 {move_to(i-CELLS,moles/128);}
      if layer+1<STRATA {move_to(i+CELLS,moles/64);}
      for &j in &mesh.neighbors[cell] {
        let q=mesh.pos[j];let delta=[q[0]-p[0],q[1]-p[1],q[2]-p[2]];
        let length=libm::sqrt(delta.iter().map(|v|v*v).sum());
        let wind=(p[0]*q[1]-p[1]*q[0])/length;
        let fraction=(0.0025/length+0.008*wind.max(0.))*1500000./mesh.weight[cell] as f64;
        let fixed=(fraction*1048576.) as i64;
        move_to(layer*CELLS+j,moles*fixed/1048576);
      }
    }
    reference=next;f.step();
    assert!(f.amounts==reference,"cell-by-cell dense versus sparse flux mismatch");
    assert_eq!(f.mass(),i128::from(inventory));assert_eq!(f.transported,transports);
 }
}
"#;

const SEA_ORACLE: &str = r#"
let z=[-9,0,3,3,7];let a=[2,7,3,1,2];
let shape=Hypsometry{bed_um:&z,umol_per_um:&a};let curve=VolumeCurve::new(&z,&a);
for v in 0..220 {
 let w=WaterLedger{ocean_umol:v};
 let volume=|h:i64|z.iter().zip(a).map(|(&b,area)|area*(h-i64::from(b)).max(0)).sum::<i64>();
 let h=(-9..=120).take_while(|&h|volume(h)<=v).last().unwrap();
 let area=z.iter().zip(a).filter(|(b,_)|i64::from(**b)<=h).map(|(_,area)|area).sum::<i64>();
 for candidate in [solve_sea_level(&w,&shape),curve.solve_sea_level(w)] {
   assert!(candidate.is_ok(),"valid closed basin rejected");let s=candidate.unwrap();
   assert_eq!((s.base_um,s.residual_umol,s.wetted_umol_per_um),(h,v-volume(h),area));
 }
}
let flat=[4];let area=[2];let flat_basin=Hypsometry{bed_um:&flat,umol_per_um:&area};
assert_eq!(solve_sea_level(&WaterLedger{ocean_umol:8},&flat_basin).unwrap().base_um,8);
let zero_area=[0,2];let bed=[0,1];
assert!(solve_sea_level(&WaterLedger{ocean_umol:0},&Hypsometry{bed_um:&bed,umol_per_um:&zero_area}).is_err());
"#;

const AFFINITY_ORACLE: &str = r#"
let opt = DEFAULT_CATALYTIC_OPTIMA[0];
assert_eq!(hamming_distance(opt, opt), 0);
assert_eq!(hamming_distance(opt, opt ^ 0x0F0F), 8);
assert_eq!(complement_distance(!opt, opt), 0);
assert_eq!(complement_distance(opt, opt), 64);

let eta_opt = catalytic_efficiency(opt, opt);
let eta_zero = catalytic_efficiency(0, opt);
assert!((eta_opt - 1.0).abs() < 1e-12);
assert!(eta_zero < 0.05, "deleted receptor must lose catalysis: {eta_zero}");

let k0 = binding_affinity(!opt, opt);
let k12 = binding_affinity(!opt ^ 0x0FFF, opt);
assert!((k0 - 1.0).abs() < 1e-12);
assert!(k0 / k12 >= 50.0, "lock-and-key binding ratio < 50x: {}", k0 / k12);

let m0 = memory_affinity(!opt, opt);
let m6 = memory_affinity(!opt ^ 0x003F, opt);
assert!((m0 - 1.0).abs() < 1e-12);
assert!(m6 < 0.25, "memory affinity too broad at d=6: {m6}");

let tags = DEFAULT_CATALYTIC_OPTIMA;
let (best_idx, best_val) = best_binding_affinity(!tags[2], &tags);
assert_eq!(best_idx, 2);
assert!((best_val - 1.0).abs() < 1e-12);

let p_match = infection_probability(!opt, opt, 50, 1.0);
let p_mis = infection_probability(!opt ^ 0x0FFF, opt, 50, 1.0);
assert!(p_match > 0.05 && p_match < 0.20, "exposure rate miscalibrated: {p_match}");
assert!(p_match / p_mis >= 50.0, "infection ratio < 50x");

let self_tag = 0xA5A5_5A5A_3C3C_C3C3u64;
assert!(is_self_reactive(!self_tag ^ 0x000F, self_tag));
assert!(!is_self_reactive(!self_tag ^ 0xFFFF, self_tag));
"#;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn substitute(src: &str, old: &str, new: &str) -> Result<String> {
    let mut bytes = Vec::new();
    let mut positions = Vec::new();
    for (pos, c) in src.bytes().enumerate() {
        if !c.is_ascii_whitespace() {
            bytes.push(c);
            positions.push(pos);
        }
    }
    let needle = old
        .bytes()
        .filter(|c| !c.is_ascii_whitespace())
        .collect::<Vec<_>>();
    let hits = bytes
        .windows(needle.len())
        .enumerate()
        .filter_map(|(n, s)| (s == needle).then_some(n))
        .collect::<Vec<_>>();
    ensure!(
        hits.len() == 1,
        "expected exactly one occurrence of {old:?}, found {}",
        hits.len()
    );
    let start = positions[hits[0]];
    let end = positions[hits[0] + needle.len() - 1] + 1;
    let mut copy = src.to_owned();
    copy.replace_range(start..end, new);
    Ok(copy)
}

fn trial_source(
    src_dir: &Path,
    driver: &mut String,
    id: &str,
    body: &str,
    domain: Domain,
) -> Result<()> {
    fs::write(src_dir.join(format!("{id}.rs")), body)?;
    driver.push_str(&format!(
        "mod {id};\nfn check_{id}() {{ use {id}::*;\n{}\n}}\n",
        domain.oracle()
    ));
    Ok(())
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let staged = path.with_extension("json.tmp");
    fs::write(&staged, serde_json::to_vec_pretty(value)?)?;
    fs::rename(staged, path)?;
    Ok(())
}

/// Cross-platform pure-Rust subprocess runner with a 12-second wall timeout.
fn trial(exe: &Path, id: &str) -> Result<Output> {
    let mut child = Command::new(exe)
        .arg(id)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let start = Instant::now();
    let limit = Duration::from_secs(12);
    loop {
        if let Some(_status) = child.try_wait()? {
            return Ok(child.wait_with_output()?);
        }
        if start.elapsed() >= limit {
            let _ = child.kill();
            return Ok(child.wait_with_output()?);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub fn run(out_dir: Option<&Path>) -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("no workspace")?;
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let minimum = contract.get_u64("gate1", "targeted_mutants_min").map_err(anyhow::Error::msg)? as usize;
    let maximum = contract.get_u64("gate1", "mutants_max").map_err(anyhow::Error::msg)? as usize;
    let pass_fraction = contract.get_f64("gate1", "mutation_kill_fraction_min").map_err(anyhow::Error::msg)?;
    ensure!(
        (minimum..=maximum).contains(&EDITS.len()),
        "mutation count {} outside frozen limits [{minimum}, {maximum}]",
        EDITS.len()
    );

    let dir = std::env::temp_dir().join(format!(
        "genesis-mutations-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let src = scratch.0.join("src");
    fs::create_dir(&src)?;
    let artifact = out_dir
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("GENESIS_EVIDENCE_DIR").map(PathBuf::from))
        .unwrap_or_else(|| root.join("artifacts"))
        .join("mutations.json");
    let started = Instant::now();
    write_json(
        &artifact,
        &json!({"status":"incomplete","planned":EDITS.len(),"all_original_domains_tested":false}),
    )?;

    fs::write(
        scratch.0.join("Cargo.toml"),
        r#"[package]
name="genesis-mutations-disposable"
edition="2021"
version="0.1.0"
[workspace]
[dependencies]
serde={version="1",features=["derive"]}
libm="0.2"
"#,
    )?;
    fs::copy(root.join("Cargo.lock"), scratch.0.join("Cargo.lock"))?;
    fs::copy(root.join("sim-geo/src/mesh.rs"), src.join("mesh.rs"))?;

    let mut driver = String::from(
        "#![allow(dead_code, unused_imports)]\nextern crate self as sim_geo;\nextern crate self as protocol;\nmod mesh;\n\
         pub const DEFAULT_SURFACE_TAGS: [u64; 3] = [0x9E37_79B9_7F4A_7C15, 0xD1B5_4A32_D192_ED03, 0x94D0_49BB_1331_11EB];\n",
    );
    let mut ids = Vec::new();
    let mut source_hashes = std::collections::BTreeMap::new();
    source_hashes.insert(
        "sim-geo/src/mesh.rs",
        blake3::hash(&fs::read(src.join("mesh.rs"))?)
            .to_hex()
            .to_string(),
    );
    for domain in [Ledger, Flux, Sea, Affinity] {
        let original = fs::read_to_string(root.join(domain.source()))?;
        source_hashes.insert(
            domain.source(),
            blake3::hash(original.as_bytes()).to_hex().to_string(),
        );
        trial_source(&src, &mut driver, domain.name(), &original, domain)?;
        ids.push(domain.name().to_string());
    }
    for (number, Edit(domain, _name, old, new)) in EDITS.iter().enumerate() {
        let original = fs::read_to_string(root.join(domain.source()))?;
        let copy =
            substitute(&original, old, new).with_context(|| format!("mutation {}", number + 1))?;
        let id = format!("mut_{:02}", number + 1);
        trial_source(&src, &mut driver, &id, &copy, *domain)?;
        ids.push(id);
    }
    driver.push_str("fn main(){ match std::env::args().nth(1).unwrap().as_str(){\n");
    for id in &ids {
        driver.push_str(&format!("{id:?}=>check_{id}(),\n"));
    }
    driver.push_str("_=>panic!(\"unknown trial\")}}");
    fs::write(src.join("main.rs"), driver)?;

    let built = Command::new("cargo")
        .current_dir(&scratch.0)
        .env("CARGO_TARGET_DIR", &target)
        .args(["build", "--offline", "-j", "2"])
        .output()?;
    ensure!(
        built.status.success(),
        "disposable crate did not compile; no kills scored: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let exe_name = format!("genesis-mutations-disposable{}", std::env::consts::EXE_SUFFIX);
    let exe = target.join("debug").join(exe_name);
    for domain in [Ledger, Flux, Sea, Affinity] {
        let out = trial(&exe, domain.name())?;
        ensure!(
            out.status.success(),
            "{} unmutated oracle failed: {}",
            domain.name(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let mut results = Vec::new();
    let mut kills = 0usize;
    let mut errors = 0usize;
    let mut per_domain = std::collections::BTreeMap::<&'static str, (usize, usize)>::new();
    for (number, Edit(domain, name, old, new)) in EDITS.iter().enumerate() {
        let id = format!("mut_{:02}", number + 1);
        let out = trial(&exe, &id)?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let entry = per_domain.entry(domain.name()).or_insert((0, 0));
        entry.0 += 1;
        let outcome = match out.status.code() {
            Some(0) => "survived",
            Some(101) if stderr.contains("panicked at") => {
                kills += 1;
                entry.1 += 1;
                "killed"
            }
            _ => {
                errors += 1;
                "infrastructure_error"
            }
        };
        results.push(json!({
            "id": id,
            "domain": domain.name(),
            "description": name,
            "from": old,
            "to": new,
            "compiled": true,
            "exit": out.status.code(),
            "outcome": outcome,
            "diagnostic": stderr.chars().take(600).collect::<String>()
        }));
    }
    let fraction = kills as f64 / EDITS.len() as f64;
    let domain_summary: serde_json::Map<String, serde_json::Value> = per_domain
        .into_iter()
        .map(|(k, (tot, kil))| (k.to_string(), json!({"executed": tot, "killed": kil, "kill_fraction": kil as f64 / tot as f64})))
        .collect();
    let passed = errors == 0 && fraction >= pass_fraction;
    write_json(
        &artifact,
        &json!({
            "status": "completed",
            "compiled": EDITS.len(),
            "executed": EDITS.len(),
            "killed": kills,
            "survived": EDITS.len() - kills - errors,
            "infrastructure_errors": errors,
            "kill_fraction": fraction,
            "domains": domain_summary,
            "observed_domains_pass": passed,
            "all_original_domains_tested": true,
            "omitted_domain": null,
            "original_gate_certified": passed,
            "wall_seconds": started.elapsed().as_secs_f64(),
            "source_blake3": source_hashes,
            "trials": results
        }),
    )?;
    println!(
        "{kills}/{} killed across all 4 domains (ledger, flux, sea_level, affinity); kill fraction {fraction:.3}",
        EDITS.len()
    );
    ensure!(passed, "mutation kill fraction {fraction:.3} < {pass_fraction}");
    Ok(())
}
