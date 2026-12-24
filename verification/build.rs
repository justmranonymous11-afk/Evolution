//! Embeds the commit and the dirty state of the sources this binary is compiled from.
//! Without git both are left empty and reported as unknown.
use std::path::{Path, PathBuf};
use std::process::Command;

/// Everything the binary is compiled from, relative to the workspace root.
const INPUTS: [&str; 18] = [
    "Cargo.toml",
    "Cargo.lock",
    "protocol/Cargo.toml",
    "protocol/src",
    "sim-geo/Cargo.toml",
    "sim-geo/src",
    "sim-life/Cargo.toml",
    "sim-life/src",
    "sim-patho/Cargo.toml",
    "sim-patho/src",
    "sim-world/Cargo.toml",
    "sim-world/src",
    "world-server/Cargo.toml",
    "world-server/src",
    "verification/Cargo.toml",
    "verification/build.rs",
    "verification/gates.toml",
    "verification/src",
];

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim_end().to_string())
}

/// A path that does not exist would make cargo run this script on every build.
fn rerun_if_changed(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn main() {
    let crate_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = crate_dir.parent().unwrap().to_path_buf();
    // Editing a source changes the dirty state without touching any git file.
    for input in INPUTS {
        rerun_if_changed(&root.join(input));
    }
    // An unpacked copy inside some other repository must not take that repository's commit.
    let own_repo = git(&root, &["rev-parse", "--show-toplevel"])
        .and_then(|top| Path::new(&top).canonicalize().ok())
        .is_some_and(|top| root.canonicalize().is_ok_and(|r| r == top));
    let (mut commit, mut dirty) = (String::new(), String::new());
    if own_repo {
        // HEAD names a branch, whose own file moves on a commit; the log covers packed refs.
        let branch = git(&root, &["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "index", "logs/HEAD", "packed-refs"]
            .into_iter()
            .chain(branch.as_deref())
        {
            if let Some(p) = git(&root, &["rev-parse", "--git-path", name]) {
                rerun_if_changed(&root.join(p));
            }
        }
        commit = git(&root, &["rev-parse", "HEAD"]).unwrap_or_default();
        let status = [&["status", "--porcelain", "--"][..], &INPUTS[..]].concat();
        dirty = git(&root, &status).map_or(String::new(), |s| (!s.is_empty()).to_string());
    }
    println!("cargo:rustc-env=GENESIS_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=GENESIS_BUILD_DIRTY={dirty}");
}
