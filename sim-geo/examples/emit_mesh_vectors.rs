//! Emits the 2,562 cell centres (little-endian `f64` x, y, z) as the browser client's reference:
//! `cargo run -p sim-geo --release --example emit_mesh_vectors`.
use sim_geo::mesh::mesh;
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../web-client/test/fixtures/mesh_positions_f64le.bin");
    let m = mesh();
    let bytes: Vec<u8> = m
        .pos
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&out, &bytes).unwrap();
    println!("{} cells, {} bytes -> {}", m.pos.len(), bytes.len(), out.display());
}
