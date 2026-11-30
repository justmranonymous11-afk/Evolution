//! Run under scripts/heavy, which owns the outer build and trial lock.
#[path = "../mutation_harness.rs"]
mod mutation_harness;

fn main() -> anyhow::Result<()> {
    mutation_harness::run(None)
}
