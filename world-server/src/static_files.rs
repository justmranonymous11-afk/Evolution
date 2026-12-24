//! Read-only static hosting for the browser client on the API port.
use anyhow::{ensure, Context, Result};
use axum::{
    http::{header, HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::UNIX_EPOCH,
};

#[derive(Clone, Debug)]
pub struct StaticDir {
    root: PathBuf,
}

impl StaticDir {
    pub fn new(dir: &Path) -> Result<Self> {
        let root = fs::canonicalize(dir)
            .with_context(|| format!("--static-dir {} is not readable", dir.display()))?;
        ensure!(
            root.join("index.html").is_file(),
            "--static-dir {} has no index.html",
            dir.display()
        );
        Ok(Self { root })
    }

    /// Maps a raw request path to a regular file inside the root, or `None` for 404.
    pub fn resolve(&self, raw: &str) -> Option<PathBuf> {
        let path = percent_decode(raw)?;
        let rel = path.strip_prefix('/')?;
        if rel.contains(['\\', '\0']) {
            return None;
        }
        // Names are checked before the disk is touched; canonicalisation below then catches symlinks.
        if Path::new(rel)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
        {
            return None;
        }
        if rel.is_empty() {
            return self.inside("index.html");
        }
        if let Some(file) = self.inside(rel) {
            return Some(file);
        }
        let top = rel.split('/').next().unwrap_or("");
        let last = rel.trim_end_matches('/').rsplit('/').next().unwrap_or("");
        if top == "api" || top == "ws" || last.contains('.') {
            return None;
        }
        self.inside("index.html")
    }

    fn inside(&self, rel: &str) -> Option<PathBuf> {
        let file = fs::canonicalize(self.root.join(rel)).ok()?;
        (file.starts_with(&self.root) && file.is_file()).then_some(file)
    }

    /// Blocking: call it from a blocking thread.
    pub fn respond(&self, uri: &Uri, request: &HeaderMap) -> Response {
        let Some(file) = self.resolve(uri.path()) else {
            return (StatusCode::NOT_FOUND, "not found").into_response();
        };
        let Ok(meta) = fs::metadata(&file) else {
            return (StatusCode::NOT_FOUND, "not found").into_response();
        };
        let modified = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let etag = format!("W/\"{:x}-{:x}\"", meta.len(), modified);
        let cache = if content_hashed(&self.root, &file) {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };
        let fresh = request
            .get(header::IF_NONE_MATCH)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.split(',').any(|t| t.trim() == etag));
        let headers = [
            (header::CONTENT_TYPE, mime(&file).to_string()),
            (header::CACHE_CONTROL, cache.to_string()),
            (header::ETAG, etag),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
        ];
        if fresh {
            return (StatusCode::NOT_MODIFIED, headers).into_response();
        }
        match fs::read(&file) {
            Ok(body) => (headers, body).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        }
    }
}

/// Bundler output `assets/<name>-<8 character hash>.<ext>` never changes under the same name.
/// A hash without a digit or capital looks like a word, so it is revalidated instead.
fn content_hashed(root: &Path, file: &Path) -> bool {
    let in_assets = file
        .strip_prefix(root)
        .is_ok_and(|p| p.starts_with("assets"));
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.split('.').next().unwrap_or("").as_bytes();
    let split = stem.len().saturating_sub(9);
    in_assets
        && stem.len() > 9
        && stem[split] == b'-'
        && stem[split + 1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
        && stem[split + 1..]
            .iter()
            .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
}

fn percent_decode(raw: &str) -> Option<String> {
    let mut out = Vec::with_capacity(raw.len());
    let mut bytes = raw.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hi = char::from(bytes.next()?).to_digit(16)?;
            let lo = char::from(bytes.next()?).to_digit(16)?;
            out.push((hi * 16 + lo) as u8);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

pub fn mime(file: &Path) -> &'static str {
    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "wasm" => "application/wasm",
        "json" | "map" => "application/json",
        "webmanifest" => "application/manifest+json",
        "txt" | "wgsl" | "glsl" | "vert" | "frag" => "text/plain; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(tag: &str) -> Self {
            let base = std::env::temp_dir().join(format!("gns-static-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&base);
            fs::create_dir_all(base.join("dist/assets")).unwrap();
            fs::create_dir_all(base.join("dist-private")).unwrap();
            fs::write(base.join("secret.txt"), "secret").unwrap();
            fs::write(base.join("dist-private/key.txt"), "secret").unwrap();
            fs::write(base.join("dist/index.html"), "<!doctype html>").unwrap();
            fs::write(base.join("dist/two words.css"), "a{}").unwrap();
            fs::write(base.join("dist/assets/app-B1cD2eF3.js"), "1").unwrap();
            fs::write(base.join("dist/assets/planet-features.js"), "2").unwrap();
            fs::write(base.join("dist/assets/sim.wasm"), "3").unwrap();
            Self(base)
        }
        fn site(&self) -> StaticDir {
            StaticDir::new(&self.0.join("dist")).unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn static_paths_never_leave_the_root() {
        let f = Fixture::new("traversal");
        let s = f.site();
        for raw in [
            "/../secret.txt",
            "/assets/../../secret.txt",
            "/%2e%2e/secret.txt",
            "/%2e%2e%2fsecret.txt",
            "/..%2fsecret.txt",
            "/assets/%2e%2e/%2e%2e/secret.txt",
            "/../dist-private/key.txt",
            "/..\\secret.txt",
            "/%5c..%5csecret.txt",
            "/index.html%00.js",
            "//etc/passwd",
            "/%2fetc%2fpasswd",
            "/%zz",
            "/%2",
            "/%ff.js",
            "/../secret",
            "/%2e%2e",
            "secret.txt",
        ] {
            assert_eq!(s.resolve(raw), None, "{raw}");
        }
        let secret = fs::canonicalize(f.0.join("secret.txt")).unwrap();
        assert!(secret.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn static_symlinks_out_of_the_root_are_refused() {
        let f = Fixture::new("symlink");
        std::os::unix::fs::symlink(f.0.join("secret.txt"), f.0.join("dist/leak.txt")).unwrap();
        std::os::unix::fs::symlink(&f.0, f.0.join("dist/up")).unwrap();
        let s = f.site();
        assert_eq!(s.resolve("/leak.txt"), None);
        assert_eq!(s.resolve("/up/secret.txt"), None);
    }

    #[test]
    fn spa_fallback_covers_only_extensionless_page_paths() {
        let f = Fixture::new("spa");
        let s = f.site();
        let index = s.resolve("/").unwrap();
        assert!(index.ends_with("dist/index.html"));
        for raw in ["/planet", "/planet/42/", "/apiary", "/assets"] {
            assert_eq!(s.resolve(raw).as_ref(), Some(&index), "{raw}");
        }
        for raw in [
            "/api",
            "/api/",
            "/api/unknown",
            "/%61pi/unknown",
            "/ws",
            "/ws/unknown",
            "/missing.js",
            "/planet/missing.png",
        ] {
            assert_eq!(s.resolve(raw), None, "{raw}");
        }
        assert!(s.resolve("/two%20words.css").unwrap().ends_with("two words.css"));
    }

    #[test]
    fn static_responses_carry_mime_and_cache_headers() {
        let f = Fixture::new("headers");
        let s = f.site();
        let get = |path: &str, tag: Option<&str>| {
            let mut h = HeaderMap::new();
            if let Some(t) = tag {
                h.insert(header::IF_NONE_MATCH, t.parse().unwrap());
            }
            s.respond(&path.parse().unwrap(), &h)
        };
        for (path, kind, cache) in [
            ("/", "text/html; charset=utf-8", "no-cache"),
            ("/route", "text/html; charset=utf-8", "no-cache"),
            (
                "/assets/app-B1cD2eF3.js",
                "text/javascript; charset=utf-8",
                "public, max-age=31536000, immutable",
            ),
            (
                "/assets/planet-features.js",
                "text/javascript; charset=utf-8",
                "no-cache",
            ),
            ("/assets/sim.wasm", "application/wasm", "no-cache"),
            ("/two%20words.css", "text/css; charset=utf-8", "no-cache"),
        ] {
            let r = get(path, None);
            assert_eq!(r.status(), StatusCode::OK, "{path}");
            assert_eq!(r.headers()[header::CONTENT_TYPE], kind, "{path}");
            assert_eq!(r.headers()[header::CACHE_CONTROL], cache, "{path}");
            let tag = r.headers()[header::ETAG].to_str().unwrap().to_string();
            assert_eq!(get(path, Some(&tag)).status(), StatusCode::NOT_MODIFIED);
            assert_eq!(get(path, Some("W/\"0-0\"")).status(), StatusCode::OK);
        }
        assert_eq!(get("/api/unknown", None).status(), StatusCode::NOT_FOUND);
        assert_eq!(mime(Path::new("x.MJS")), "text/javascript; charset=utf-8");
    }

    #[test]
    fn static_dir_requires_an_index() {
        let f = Fixture::new("index");
        assert!(StaticDir::new(&f.0.join("absent")).is_err());
        assert!(StaticDir::new(&f.0.join("dist/assets")).is_err());
    }
}
