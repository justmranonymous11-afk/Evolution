//! Provenance and section-aware threshold contract for Phase A verification.
use std::collections::BTreeMap;

pub const FROZEN_GATES: &str = "b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc";

pub fn validate_gate_contract() -> bool {
    blake3::hash(include_bytes!("../gates.toml"))
        .to_hex()
        .as_str()
        == FROZEN_GATES
}

/// Section-aware reader for `verification/gates.toml` (zero extra crate dependencies).
pub struct GateContract {
    values: BTreeMap<(String, String), String>,
}

impl GateContract {
    pub fn load_frozen() -> Result<Self, &'static str> {
        if !validate_gate_contract() {
            return Err("frozen gates.toml BLAKE3 mismatch");
        }
        let text = include_str!("../gates.toml");
        let mut values = BTreeMap::new();
        let mut section = String::new();
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                values.insert((section.clone(), k.trim().to_string()), v.trim().to_string());
            }
        }
        Ok(Self { values })
    }

    pub fn get_raw(&self, section: &str, key: &str) -> Option<&str> {
        self.values
            .get(&(section.to_string(), key.to_string()))
            .map(String::as_str)
    }

    pub fn get_f64(&self, section: &str, key: &str) -> Result<f64, &'static str> {
        self.get_raw(section, key)
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or("missing or invalid f64 threshold in gates.toml")
    }

    pub fn get_u64(&self, section: &str, key: &str) -> Result<u64, &'static str> {
        self.get_raw(section, key)
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or("missing or invalid u64 threshold in gates.toml")
    }

    pub fn get_f64_vec(&self, section: &str, key: &str) -> Result<Vec<f64>, &'static str> {
        let raw = self
            .get_raw(section, key)
            .ok_or("missing array threshold in gates.toml")?;
        let inner = raw
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or("invalid array threshold in gates.toml")?;
        inner
            .split(',')
            .map(|part| part.trim().parse::<f64>().map_err(|_| "invalid float in array"))
            .collect()
    }
}

#[test]
fn gates_still_frozen() {
    assert!(validate_gate_contract());
    let c = GateContract::load_frozen().unwrap();
    assert_eq!(c.get_u64("gate2.a", "ticks").unwrap(), 200_000);
    assert_eq!(c.get_u64("gate2.c", "ticks").unwrap(), 60_000);
    assert_eq!(c.get_u64("gate1.cpu", "free").unwrap(), 4096);
    assert_eq!(c.get_u64("gate1.cpu", "sessile").unwrap(), 16384);
    assert_eq!(c.get_f64("gate1.geo", "ridge_age_rho_min").unwrap(), 0.8);
}
