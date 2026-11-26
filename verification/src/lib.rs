//! Provenance for Phase A evidence.
pub const FROZEN_GATES: &str = "b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc";
pub fn validate_gate_contract() -> bool {
    blake3::hash(include_bytes!("../gates.toml"))
        .to_hex()
        .as_str()
        == FROZEN_GATES
}
#[test]
fn gates_still_frozen() {
    assert!(validate_gate_contract())
}
