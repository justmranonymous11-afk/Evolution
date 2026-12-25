//! Every shader program of `web-client`, joined by the client's own code, parsed and validated offline.
//!
//! naga reads GLSL only in its Vulkan form (`#version 450`), so `vulkan_form` first rewrites the
//! declarations that differ from GLSL ES 3.00 and leaves all other text alone, line by line. What
//! that form cannot show (GLSL ES has no implicit int-to-float conversion, for instance) is checked
//! on the unchanged text by glslangValidator when it is installed, and by a browser in
//! `web-client/scripts/compile-shaders.mjs`. `-- --include-ignored` makes glslangValidator required.
//!
//! `GENESIS_WEB_CLIENT=DIR` checks another copy of the client.
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{front, Module, ShaderStage};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Valid shaders that naga cannot read, as (file, part of its message). Each must pass
/// glslangValidator; an entry that naga accepts fails the test so that the list stays true.
const NAGA_REFUSES: &[(&str, &str)] = &[];

struct Program {
    vert: String,
    frag: String,
    from: String,
}

struct Client {
    programs: Vec<Program>,
    sources: BTreeMap<String, String>,
    unused: Vec<String>,
    wgsl: BTreeMap<String, String>,
}

fn text_map(v: &serde_json::Value) -> BTreeMap<String, String> {
    v.as_object()
        .expect("a table of texts")
        .iter()
        .map(|(k, t)| (k.clone(), t.as_str().expect("a text").to_string()))
        .collect()
}

fn load_client() -> Client {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../web-client");
    let script = own.join("scripts/shader-sources.mjs");
    let client = std::env::var_os("GENESIS_WEB_CLIENT").map_or(own, PathBuf::from);
    let out = Command::new("node")
        .arg(&script)
        .arg("--client")
        .arg(&client)
        .output()
        .expect("Node 22.13 or later is needed to join the shader sources");
    assert!(
        out.status.success(),
        "{}: {}",
        script.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON from the script");
    let text = |p: &serde_json::Value, k: &str| p[k].as_str().expect(k).to_string();
    Client {
        programs: v["programs"]
            .as_array()
            .expect("programs")
            .iter()
            .map(|p| Program {
                vert: text(p, "vert"),
                frag: text(p, "frag"),
                from: text(p, "from"),
            })
            .collect(),
        sources: text_map(&v["sources"]),
        unused: v["unused"]
            .as_array()
            .expect("unused")
            .iter()
            .map(|f| f.as_str().expect("a name").to_string())
            .collect(),
        wgsl: text_map(&v["wgsl"]),
    }
}

/// Blanks comments and keeps every line break, so that messages keep their line numbers.
fn without_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find('/') {
        let (before, tail) = rest.split_at(at);
        out.push_str(before);
        let end = if tail.starts_with("//") {
            tail.find('\n').unwrap_or(tail.len())
        } else if tail.starts_with("/*") {
            tail.find("*/").map_or(tail.len(), |e| e + 2)
        } else {
            out.push('/');
            rest = &tail[1..];
            continue;
        };
        out.extend(tail[..end].chars().filter(|&c| c == '\n'));
        rest = &tail[end..];
    }
    out + rest
}

struct VulkanForm {
    text: String,
    defines: Vec<(String, String)>,
    /// Vertex outputs or fragment inputs: name to (declaration, location).
    varyings: BTreeMap<String, (String, u32)>,
}

/// The Vulkan form of a GLSL ES 3.00 shader. `written` holds the outputs of the vertex stage.
fn vulkan_form(
    source: &str,
    stage: ShaderStage,
    written: Option<&BTreeMap<String, (String, u32)>>,
) -> Result<VulkanForm, String> {
    let Some(body) = source.strip_prefix("#version 300 es\n") else {
        return Err("`#version 300 es` must be the very first line".into());
    };
    let body = without_comments(body);
    // Vulkan counts both from the same origin as WebGL here: no draw uses a base vertex or instance.
    let mut defines = vec![
        ("gl_VertexID".to_string(), "gl_VertexIndex".to_string()),
        ("gl_InstanceID".to_string(), "gl_InstanceIndex".to_string()),
    ];
    let mut varyings = BTreeMap::new();
    let mut text = String::from("#version 450 core\n");
    // Binding 0 is the Frame block; the rest are numbered as they come.
    let mut binding = 0;
    let mut place = || {
        binding += 1;
        format!("layout(set = 0, binding = {}) ", binding - 1)
    };
    let mut colours = 0;
    for (n, line) in body.lines().enumerate() {
        let words = line.split_whitespace().collect::<Vec<_>>();
        let declared = line.trim().strip_suffix(';');
        let rewritten = match (words.first().copied(), declared) {
            // Only float and int may have a default precision there, and it means nothing.
            (Some("precision"), Some(_)) => String::new(),
            (Some("uniform"), Some(d)) => {
                let mut parts = d.trim()["uniform".len()..]
                    .trim()
                    .splitn(2, char::is_whitespace);
                let mut ty = parts.next().unwrap_or_default();
                let mut names = parts.next().unwrap_or_default().trim();
                if matches!(ty, "highp" | "mediump" | "lowp") {
                    let (t, rest) = names.split_once(char::is_whitespace).unwrap_or((names, ""));
                    (ty, names) = (t, rest);
                }
                let mut out = String::new();
                for name in names.split(',').map(str::trim) {
                    if let Some((kind, shape)) = ty.split_once("sampler") {
                        let sampler = if shape.ends_with("Shadow") {
                            "samplerShadow"
                        } else {
                            "sampler"
                        };
                        let shape = shape.trim_end_matches("Shadow");
                        out += &format!(
                            "{}uniform {kind}texture{shape} {name}_image; {}uniform {sampler} {name}_filter; ",
                            place(),
                            place()
                        );
                        defines.push((
                            name.to_string(),
                            format!("{ty}({name}_image, {name}_filter)"),
                        ));
                    } else {
                        out += &format!("{}uniform {ty} {name}; ", place());
                    }
                }
                out
            }
            (Some(w), _) if w.starts_with("layout(std140)") => {
                line.replacen("layout(std140)", &format!("layout(std140) {}", place()), 1)
            }
            // `flat` may stand before the direction; attributes and colours carry their own place.
            (Some("in" | "out" | "flat" | "smooth" | "centroid"), Some(d)) => {
                let (direction, _) = words
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(i, w)| (w, i))
                    .find(|(w, _)| matches!(*w, "in" | "out"))
                    .ok_or(format!("line {}: neither in nor out: {line}", n + 2))?;
                let name = words
                    .last()
                    .map_or("", |w| w.trim_end_matches(';'))
                    .to_string();
                let kind = d.trim().replacen(direction, "", 1);
                let kind = kind.split_whitespace().collect::<Vec<_>>().join(" ");
                let location = match (stage, direction) {
                    (ShaderStage::Vertex, "out") => {
                        let at = varyings.len() as u32;
                        varyings.insert(name, (kind, at));
                        at
                    }
                    (ShaderStage::Fragment, "in") => {
                        let at =
                            match written.map(|w| w.get(&name)) {
                                None => varyings.len() as u32,
                                Some(Some((k, at))) if *k == kind => *at,
                                Some(Some((k, _))) => return Err(format!(
                                    "line {}: reads `{kind}`, but the vertex shader writes `{k}`",
                                    n + 2
                                )),
                                Some(None) => {
                                    return Err(format!(
                                        "line {}: the vertex shader does not write `{name}`",
                                        n + 2
                                    ))
                                }
                            };
                        varyings.insert(name, (kind, at));
                        at
                    }
                    (ShaderStage::Fragment, _) => {
                        colours += 1;
                        colours - 1
                    }
                    _ => {
                        return Err(format!(
                            "line {}: attribute without a location: {line}",
                            n + 2
                        ))
                    }
                };
                format!("layout(location = {location}) {line}")
            }
            _ => line.to_string(),
        };
        text += &rewritten;
        text.push('\n');
    }
    Ok(VulkanForm {
        text,
        defines,
        varyings,
    })
}

fn validate(module: &Module) -> Result<(), String> {
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .map(|_| ())
        .map_err(|e| {
            let mut text = e.to_string();
            let mut cause = std::error::Error::source(e.as_inner());
            while let Some(c) = cause {
                text += &format!(": {c}");
                cause = c.source();
            }
            text
        })
}

fn check_glsl(form: &VulkanForm, stage: ShaderStage) -> Result<(), String> {
    let mut options = front::glsl::Options::from(stage);
    options.defines.extend(form.defines.iter().cloned());
    let module = front::glsl::Frontend::default()
        .parse(&options, &form.text)
        .map_err(|e| {
            e.errors
                .iter()
                .map(|e| {
                    let line = e.location(&form.text).map_or(0, |l| l.line_number);
                    format!("line {line}: {e}")
                })
                .collect::<Vec<_>>()
                .join("; ")
        })?;
    validate(&module)
}

fn check_wgsl(source: &str) -> Result<(), String> {
    let module = front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    validate(&module)
}

/// Both stages of one program: (file, verdict of naga).
fn check_program(
    sources: &BTreeMap<String, String>,
    vert: &str,
    frag: &str,
) -> [(String, Result<(), String>); 2] {
    let v = vulkan_form(&sources[vert], ShaderStage::Vertex, None);
    let f = match &v {
        Ok(v) => vulkan_form(&sources[frag], ShaderStage::Fragment, Some(&v.varyings)),
        Err(_) => vulkan_form(&sources[frag], ShaderStage::Fragment, None),
    };
    [
        (
            vert.to_string(),
            v.and_then(|v| check_glsl(&v, ShaderStage::Vertex)),
        ),
        (
            frag.to_string(),
            f.and_then(|f| check_glsl(&f, ShaderStage::Fragment)),
        ),
    ]
}

/// The unchanged pair compiled and linked as GLSL ES 3.00. `None` without glslangValidator.
fn glslang(vert: &str, frag: &str) -> Option<Result<(), String>> {
    static RUNS: AtomicU32 = AtomicU32::new(0);
    Command::new("glslangValidator")
        .arg("--version")
        .output()
        .ok()?;
    let dir = std::env::temp_dir().join(format!(
        "genesis-shaders-{}-{}",
        std::process::id(),
        RUNS.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("a temporary folder");
    std::fs::write(dir.join("p.vert"), vert).expect("write");
    std::fs::write(dir.join("p.frag"), frag).expect("write");
    let out = Command::new("glslangValidator")
        .args(["-l", "p.vert", "p.frag"])
        .current_dir(&dir)
        .output()
        .expect("glslangValidator");
    std::fs::remove_dir_all(&dir).expect("remove the temporary folder");
    Some(if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| l.contains("ERROR"))
            .collect::<Vec<_>>()
            .join("; "))
    })
}

#[test]
fn every_shader_program_of_the_client_is_valid() {
    let client = load_client();
    let mut faults = Vec::new();
    let mut refused = BTreeMap::new();
    let (mut naga_ok, mut linked) = (0, 0);
    for p in &client.programs {
        let label = format!("{} + {} ({})", p.vert, p.frag, p.from);
        for (file, verdict) in check_program(&client.sources, &p.vert, &p.frag) {
            match verdict {
                Ok(()) => naga_ok += 1,
                Err(e) => {
                    match NAGA_REFUSES.iter().find(|(f, _)| *f == file) {
                        Some((_, known)) if e.contains(known) => {}
                        _ => faults.push(format!("{label}: naga: {file}: {e}")),
                    }
                    refused.insert(file, e);
                }
            }
        }
        match glslang(&client.sources[&p.vert], &client.sources[&p.frag]) {
            Some(Ok(())) => linked += 1,
            Some(Err(e)) => faults.push(format!("{label}: glslangValidator: {e}")),
            None => {}
        }
    }
    for (name, source) in &client.wgsl {
        if let Err(e) = check_wgsl(source) {
            faults.push(format!("{name}: naga: {e}"));
        }
    }
    println!(
        "{} programs of {} shaders: naga accepted {naga_ok} of {} stages, glslangValidator linked {}; {} WGSL files",
        client.programs.len(),
        client.sources.len(),
        2 * client.programs.len(),
        if glslang("", "").is_some() { linked.to_string() } else { "none (not installed)".into() },
        client.wgsl.len(),
    );
    for (file, _) in NAGA_REFUSES {
        match refused.get(*file) {
            Some(e) if linked == client.programs.len() => {
                println!("{file}: valid, but naga says: {e}")
            }
            Some(e) => faults.push(format!(
                "{file}: naga says {e}, and glslangValidator did not prove it valid"
            )),
            None => faults.push(format!(
                "{file}: naga accepts it now, remove it from NAGA_REFUSES"
            )),
        }
    }
    for f in &client.unused {
        faults.push(format!("{f}: no program uses this shader"));
    }
    assert!(faults.is_empty(), "\n{}", faults.join("\n"));
}

const VERT: &str = "#version 300 es
layout(location = 0) in vec3 aPos;
layout(std140) uniform Frame { mat4 uViewProj; };
out vec2 vUv;
void main() {
  vUv = aPos.xy * float(gl_VertexID);
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
";
const FRAG: &str = "#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec2 vUv;
uniform sampler2D uSource; // a comment; with a semicolon
uniform sampler2DShadow uShadowMap;
uniform vec3 uTint[2];
out vec4 oColor;
void main() {
  float lit = textureLod(uShadowMap, vec3(vUv, 0.5), 0.0);
  oColor = vec4(texture(uSource, vUv).rgb * uTint[1] * lit, 1.0);
}
";

fn verdict(vert: &str, frag: &str) -> Result<(), String> {
    let sources = BTreeMap::from([("v".into(), vert.into()), ("f".into(), frag.into())]);
    let [(_, v), (_, f)] = check_program(&sources, "v", "f");
    v.and(f)
}

#[test]
fn broken_shaders_are_refused() {
    assert_eq!(verdict(VERT, FRAG), Ok(()));
    if let Some(v) = glslang(VERT, FRAG) {
        assert_eq!(v, Ok(()));
    }
    let broken = [
        (
            "unknown name",
            "uTint[1]",
            "uTnt[1]",
            "Unknown variable: uTnt",
        ),
        (
            "wrong type",
            "oColor = vec4(",
            "oColor = vec3(",
            "doesn't match the type",
        ),
        ("syntax", "* lit, 1.0);", "* lit, 1.0;", "line 11"),
        (
            "unknown function",
            "texture(uSource",
            "sample2(uSource",
            "sample2",
        ),
        (
            "input nobody writes",
            "in vec2 vUv",
            "in vec2 vUW",
            "does not write `vUW`",
        ),
        (
            "input of another type",
            "in vec2 vUv",
            "in vec3 vUv",
            "writes `vec2 vUv`",
        ),
        (
            "version not first",
            "#version",
            "\n#version",
            "very first line",
        ),
        (
            "index outside the array",
            "uTint[1]",
            "uTint[2]",
            "Accessing index 2 is out of",
        ),
    ];
    for (what, from, to, says) in broken {
        assert!(FRAG.contains(from), "{what}: nothing to break");
        let bad = FRAG.replacen(from, to, 1);
        let e = verdict(VERT, &bad).expect_err(what);
        assert!(e.contains(says), "{what}: {e}");
        if let Some(v) = glslang(VERT, &bad) {
            assert!(v.is_err(), "{what}: glslangValidator accepted it");
        }
    }
    // GLSL ES has no implicit conversion. The Vulkan form accepts it; glslangValidator does not.
    let gap = FRAG.replacen("float lit =", "float one = 1; float lit = one *", 1);
    assert_eq!(verdict(VERT, &gap), Ok(()));
    if let Some(v) = glslang(VERT, &gap) {
        assert!(v.is_err(), "implicit conversion accepted as GLSL ES");
    }
}

/// The check reaches the text of every real shader: one bad statement in any of them is refused.
#[test]
fn a_fault_in_any_client_shader_is_found() {
    let client = load_client();
    for p in &client.programs {
        for (stage, name) in [&p.vert, &p.frag].into_iter().enumerate() {
            let mut sources = client.sources.clone();
            let text = sources.get_mut(name).expect("a source");
            let bad = text.replacen("void main() {", "void main() { missingName = 1.0;", 1);
            assert_ne!(*text, bad, "{name}: no main to break");
            *text = bad;
            let (_, verdict) = &check_program(&sources, &p.vert, &p.frag)[stage];
            let e = verdict.as_ref().expect_err(name);
            assert!(e.contains("Unknown variable: missingName"), "{name}: {e}");
        }
    }
}

/// The other tests pass without glslangValidator. This one needs it, so a log that shows it as passed
/// proves that the tool ran.
#[test]
#[ignore = "needs glslangValidator"]
fn glslang_accepts_every_program_unchanged() {
    let client = load_client();
    // naga reads a form in which this is legal.
    let bad = |s: &str| {
        let b = s.replacen("void main() {", "void main() { float zz = 1;", 1);
        assert_ne!(s, b, "no main to break");
        b
    };
    for p in &client.programs {
        let label = format!("{} + {}", p.vert, p.frag);
        let (vert, frag) = (&client.sources[&p.vert], &client.sources[&p.frag]);
        let link = |v: &str, f: &str| glslang(v, f).expect("glslangValidator is not installed");
        assert_eq!(link(vert, frag), Ok(()), "{label}");
        assert!(
            link(&bad(vert), frag).is_err(),
            "{label}: bad vertex shader"
        );
        assert!(
            link(vert, &bad(frag)).is_err(),
            "{label}: bad fragment shader"
        );
    }
}

#[test]
fn wgsl_is_validated() {
    let good = "@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(uv, 0.0, 1.0); }";
    assert_eq!(check_wgsl(good), Ok(()));
    assert!(check_wgsl(&good.replace("uv, 0.0, 1.0", "uv, 1.0")).is_err());
    assert!(check_wgsl(&good.replace("vec4<f32>(uv, 0.0, 1.0)", "uv")).is_err());
    assert!(check_wgsl(&good.replace("return", "retrun")).is_err());
}
