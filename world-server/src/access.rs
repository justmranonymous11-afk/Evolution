//! Who may change what. Reading is open to everybody who reaches the server.
use crate::refusal::{Refusal, Why};
use axum::http::HeaderMap;
use std::net::IpAddr;

/// Header with the key of the owner, and the environment variable the server compares it with.
pub const OWNER_HEADER: &str = "x-genesis-owner";
pub const OWNER_ENV: &str = "GENESIS_OWNER_KEY";

/// The rule for addresses that only the owner may use: with a key every request must carry it. Without
/// one they answer while the server listens on a loopback address, and only to this computer under one
/// of its own names.
pub struct Access {
    key: Option<blake3::Hash>,
    loopback: bool,
}

impl Access {
    pub fn new(key: Option<&str>, bind: IpAddr) -> Self {
        Self {
            key: key
                .filter(|k| !k.is_empty())
                .map(|k| blake3::hash(k.as_bytes())),
            loopback: bind.is_loopback(),
        }
    }

    pub fn owner(&self, headers: &HeaderMap) -> Result<(), Refusal> {
        let may = match self.key {
            // Hashes are compared in constant time.
            Some(key) => headers
                .get(OWNER_HEADER)
                .is_some_and(|k| blake3::hash(k.as_bytes()) == key),
            None => self.loopback && from_this_computer(headers),
        };
        may.then_some(()).ok_or(Why::owner_only.into())
    }
}

/// A proxy on this computer passes on requests from elsewhere and says so, and a page from elsewhere
/// that runs in a browser here names its own host. The name asked for counts too: a foreign name can be
/// pointed at this computer, and a page that only reads does not say where it came from.
fn from_this_computer(headers: &HeaderMap) -> bool {
    let forwarded = [
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-real-ip",
        "via",
    ];
    let asked = headers.get("host").and_then(|h| h.to_str().ok());
    let foreign_page = headers.get("sec-fetch-site").is_some_and(|s| s == "cross-site");
    !forwarded.iter().any(|&h| headers.contains_key(h))
        && !foreign_page
        && asked.is_some_and(|host| is_loopback(name(host)))
        && origin(headers).is_none_or(|o| o.is_some_and(|host| is_loopback(name(host))))
}

/// A request that changes something must come from the server's own page, or from no page at all.
pub fn own_page(headers: &HeaderMap) -> Result<(), Refusal> {
    let Some(origin) = origin(headers) else {
        return Ok(());
    };
    let host = headers
        .get("host")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    let own = origin.is_some_and(|o| {
        // Pages served from another port of this computer reach the server through its own proxy.
        o.eq_ignore_ascii_case(host) || (is_loopback(name(o)) && is_loopback(name(host)))
    });
    own.then_some(()).ok_or(Why::other_origin.into())
}

/// Host and port of the page a request comes from. `Some(None)`: a page that hides or garbles it.
fn origin(headers: &HeaderMap) -> Option<Option<&str>> {
    let origin = headers.get("origin")?;
    let text = origin.to_str().ok();
    Some(text.and_then(|o| {
        o.strip_prefix("https://")
            .or_else(|| o.strip_prefix("http://"))
    }))
}

/// `[::1]:8080` is `[::1]`, `localhost:8080` is `localhost`.
fn name(host: &str) -> &str {
    match host.rfind(':') {
        Some(at) if !host[at..].contains(']') => &host[..at],
        _ => host,
    }
}

fn is_loopback(name: &str) -> bool {
    name.eq_ignore_ascii_case("localhost")
        || name
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(list: &[(&'static str, &str)]) -> HeaderMap {
        list.iter()
            .map(|(k, v)| ((*k).parse().unwrap(), v.parse().unwrap()))
            .collect()
    }

    #[test]
    fn owner_addresses_need_the_key_or_a_loopback_server() {
        let (here, open) = (IpAddr::from([127, 0, 0, 1]), IpAddr::from([0, 0, 0, 0]));
        let asks = |key: Option<&str>, bind: IpAddr, host: Option<&str>, list: &[(&'static str, &str)]| {
            let mut all = headers(list);
            if let Some(host) = host {
                all.insert("host", host.parse().unwrap());
            }
            Access::new(key, bind).owner(&all).is_ok()
        };
        let may = |key: Option<&str>, bind: IpAddr, list: &[(&'static str, &str)]| {
            asks(key, bind, Some("127.0.0.1:8080"), list)
        };
        for bind in [here, open] {
            assert!(may(Some("k1"), bind, &[(OWNER_HEADER, "k1")]));
            assert!(!may(Some("k1"), bind, &[(OWNER_HEADER, "k2")]));
            assert!(!may(Some("k1"), bind, &[]));
        }
        // An empty variable is no key.
        assert!(may(None, here, &[]) && may(Some(""), here, &[]));
        assert!(!may(None, open, &[]) && !may(Some(""), open, &[(OWNER_HEADER, "")]));
        assert!(may(None, here, &[("origin", "http://localhost:8080")]));
        for from_elsewhere in [
            ("origin", "http://example.com:8080"),
            ("origin", "null"),
            ("x-forwarded-for", "203.0.113.7"),
            ("sec-fetch-site", "cross-site"),
        ] {
            assert!(!may(None, here, &[from_elsewhere]), "{from_elsewhere:?}");
        }
        // A foreign name that was pointed at this computer. A read from such a page has no origin.
        let page = [("sec-fetch-site", "same-origin")];
        for name in ["localhost:8080", "127.0.0.1", "127.9.9.9:80", "[::1]:8080", "LOCALHOST"] {
            assert!(asks(None, here, Some(name), &[]) && asks(None, here, Some(name), &page), "{name}");
        }
        for name in [Some("evil.example:8080"), Some("localhost.evil.example"), Some("192.0.2.4"), Some(""), None] {
            assert!(!asks(None, here, name, &[]) && !asks(None, here, name, &page), "{name:?}");
            assert!(asks(Some("k1"), here, name, &[(OWNER_HEADER, "k1")]), "a key is enough");
        }
    }

    #[test]
    fn changes_are_taken_only_from_the_own_page() {
        let own = |origin: &str, host: &str| {
            own_page(&headers(&[("origin", origin), ("host", host)])).is_ok()
        };
        assert!(own_page(&headers(&[("host", "test")])).is_ok());
        assert!(own("https://genesis.example", "genesis.example"));
        assert!(own("http://192.0.2.4:8080", "192.0.2.4:8080"));
        assert!(
            own("http://localhost:5173", "127.0.0.1:8080") && own("http://[::1]:5173", "localhost")
        );
        assert!(!own("http://192.0.2.4:9090", "192.0.2.4:8080"));
        assert!(!own("https://example.com", "genesis.example"));
        assert!(!own("https://localhost.example.com", "localhost:8080"));
        assert!(!own("null", "genesis.example") && !own("file://", ""));
        assert_eq!(
            own_page(&headers(&[("origin", "null")])).unwrap_err().why,
            Why::other_origin
        );
    }
}
