use crate::history::{pack, unpack_with_provenance, UnpackedWorld};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sim_world::World;
use std::{fs, path::Path};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub file: String,
    pub tick: u64,
    pub seed: u64,
    pub state_blake3: String,
    pub file_blake3: String,
    pub provenance: String,
    pub certified: bool,
}
fn component(s: &str) -> bool {
    !s.is_empty()
        && s.len() < 80
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}
pub fn write(dir: &Path, name: &str, w: &World, provenance: &str) -> Result<Entry> {
    ensure!(component(name), "invalid checkpoint name");
    fs::create_dir_all(dir)?;
    let (digest, bytes) = pack(w)?;
    let e = Entry {
        name: name.into(),
        file: format!("{name}.gnsz"),
        tick: w.tick,
        seed: w.seed,
        state_blake3: digest,
        file_blake3: blake3::hash(&bytes).to_hex().to_string(),
        provenance: provenance.into(),
        certified: false,
    };
    let temp = dir.join(format!(".{name}.tmp"));
    fs::write(&temp, bytes)?;
    fs::rename(temp, dir.join(&e.file))?;
    load(dir, &e)?;
    Ok(e)
}
pub fn load_with_provenance(dir: &Path, e: &Entry) -> Result<UnpackedWorld> {
    ensure!(
        component(&e.name) && e.file == format!("{}.gnsz", e.name),
        "invalid checkpoint filename"
    );
    let bytes = fs::read(dir.join(&e.file))?;
    ensure!(
        e.file_blake3 == blake3::hash(&bytes).to_hex().as_str(),
        "file digest mismatch"
    );
    let unpacked = unpack_with_provenance(&bytes)?;
    ensure!(
        unpacked.world.tick == e.tick
            && unpacked.world.seed == e.seed
            && unpacked.source_blake3 == e.state_blake3,
        "manifest state mismatch"
    );
    Ok(unpacked)
}
pub fn load(dir: &Path, e: &Entry) -> Result<World> {
    Ok(load_with_provenance(dir, e)?.world)
}
pub fn list(dir: &Path) -> Result<Vec<Entry>> {
    let p = dir.join("index.json");
    if !p.exists() {
        return Ok(vec![]);
    }
    Ok(serde_json::from_slice(&fs::read(p)?).context("checkpoint manifest")?)
}
