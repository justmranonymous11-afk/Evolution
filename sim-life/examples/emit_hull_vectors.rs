//! Emits reference data for the browser client: the organism tangent frames (`sphere.rs`) and
//! welded hulls (`hull.rs`) of the eight developmental fixtures.
//! `cargo run -p sim-life --release --example emit_hull_vectors`.
use sim_life::development::{develop, eight_form_fixtures};
use sim_life::hull::{triangulate, verify_manifold};
use sim_life::sphere::sphere;
use std::fmt::Write;
use std::path::PathBuf;

const RES: usize = 34;

/// FNV-1a over 32-bit words, each folded in as one unit.
fn fnv(words: impl Iterator<Item = u32>) -> u32 {
    words.fold(0x811c_9dc5u32, |h, w| (h ^ w).wrapping_mul(0x0100_0193))
}

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../web-client/test/fixtures");
    let g = sphere();
    let frames: Vec<u8> = (0..g.pos.len())
        .flat_map(|i| [g.east[i], g.north[i], g.geo_east[i], g.geo_north[i]])
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(dir.join("tangent_frames_f64le.bin"), &frames).unwrap();

    let mut json = format!("{{\"res\":{RES},\"forms\":[");
    for (i, (name, genome)) in eight_form_fixtures().iter().enumerate() {
        let graph = develop(genome, 1.0, 0.1);
        let hull = triangulate(&graph, RES).unwrap();
        let report = verify_manifold(&hull);
        let vertex_hash = fnv(hull.vertices.iter().flatten().flat_map(|v| {
            let b = v.to_bits();
            [b as u32, (b >> 32) as u32]
        }));
        let triangle_hash = fnv(hull.triangles.iter().flatten().map(|&v| v as u32));
        let nodes: Vec<String> = graph
            .nodes
            .iter()
            .map(|n| {
                format!(
                    "[{:?},{:?},{:?},{:?},{}]",
                    n.rest[0],
                    n.rest[1],
                    n.rest[2],
                    n.radius_m,
                    n.parent.map_or(255, i32::from)
                )
            })
            .collect();
        write!(
            json,
            "{}\n{{\"name\":\"{name}\",\"nodes\":[{}],\"webs\":{:?},\"vertices\":{},\"triangles\":{},\"closed\":{},\"vertexHash\":{vertex_hash},\"triangleHash\":{triangle_hash}}}",
            if i > 0 { "," } else { "" },
            nodes.join(","),
            graph.webs,
            report.vertices,
            report.triangles,
            report.is_closed_single_manifold
        )
        .unwrap();
    }
    json.push_str("\n]}\n");
    std::fs::write(dir.join("hull_forms.json"), &json).unwrap();
    println!("{} frames, {} bytes of hull forms", g.pos.len(), json.len());
}
