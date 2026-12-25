//! Embeds the commit and the dirty state of the sources the server is compiled from.
//! Without git the commit is taken from GENESIS_COMMIT, for builds from a copy of the sources; what
//! is still unknown is left empty.
use std::path::{Path, PathBuf};
use std::process::Command;

/// Everything that changes what the server computes, relative to the workspace root.
const INPUTS: [&str; 15] = [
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
    "world-server/build.rs",
    "world-server/src",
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
    for input in INPUTS {
        rerun_if_changed(&root.join(input));
    }
    // An unpacked copy inside some other repository must not take that repository's commit.
    let own_repo = git(&root, &["rev-parse", "--show-toplevel"])
        .and_then(|top| Path::new(&top).canonicalize().ok())
        .is_some_and(|top| root.canonicalize().is_ok_and(|r| r == top));
    let (mut commit, mut dirty) = (String::new(), String::new());
    if own_repo {
        let branch = git(&root, &["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "logs/HEAD", "packed-refs"]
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
    println!("cargo:rerun-if-env-changed=GENESIS_COMMIT");
    if commit.is_empty() {
        let given = std::env::var("GENESIS_COMMIT").unwrap_or_default();
        if given.len() == 40
            && given
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            commit = given;
        }
    }
    println!("cargo:rustc-env=GENESIS_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=GENESIS_BUILD_DIRTY={dirty}");
}
