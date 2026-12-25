//! Refusals of the observatory addresses: one shape, whatever the reason.
//! The table is section 9 of docs/OBSERVATORY_API.md; a test compares the two.
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Map, Value};

macro_rules! refusals {
    ($($key:ident $status:literal $code:ident $text:literal)+) => {
        /// The `text_key` of every refusal.
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Why { $($key),+ }
        /// `text_key`, status, class and sentence, in the order of `Why`.
        const TABLE: &[(&str, u16, &str, &str)] =
            &[$((stringify!($key), $status, stringify!($code), $text)),+];
    };
}

refusals! {
    bad_parameter 400 bad_request "The server does not accept {name}: {why}."
    tick_ahead 400 bad_request "This world has not reached tick {tick} yet. It is at tick {now}."
    owner_only 401 owner_only "Only the owner of this server can do that."
    other_origin 403 forbidden "The log takes entries only from its own page."
    not_your_watch 403 forbidden "This watch was opened by another browser."
    unknown_address 404 not_found "There is nothing at this address."
    unknown_world 404 not_found "This server has no such world."
    not_awake 404 not_found "Organism {id} is not awake."
    not_on_record 404 not_found "Organism {id} is not in the record of this world."
    not_recorded 404 not_found "This world keeps no record of that."
    before_record 404 not_found "The record of this world starts at tick {from_tick}."
    deaths_not_recorded 404 not_found "Deaths are on record only from tick {from_tick}."
    no_copy 404 not_found "No copy of this world was stored at tick {tick}. The nearest is tick {nearest_tick}."
    body_not_stored 404 not_found "Bodies were not stored before tick {from_tick}."
    no_such_entry 404 not_found "The log has no entry {seq}."
    no_such_specimen 404 not_found "The collection has no specimen {number}."
    no_such_test 404 not_found "There is no such swim test."
    paths_not_stored 404 not_found "The paths of this test were not stored."
    no_result_yet 404 not_found "Plan {seq} has no result yet."
    world_restarted 409 conflict "The world you visited has ended. This is another one, started on {date}."
    world_paused 409 conflict "The world is paused, so there is nothing to watch."
    nobody_awake 409 conflict "Nothing is awake there at tick {tick}."
    already_answered 409 conflict "This watch already has an answer."
    died_before_keep 409 conflict "Too late: it died at tick {tick} and its genes were not stored."
    genes_do_not_match 409 conflict "Not kept: the genes do not match the birth record. This is a fault of ours and is now in the log."
    already_kept 409 conflict "Organism {id} is already in the collection, as specimen {number}."
    already_sealed 409 conflict "You have already sealed what you expect for this."
    sealing_closed 409 conflict "Sealing for tick {at_tick} is closed. It opens again when that tick is reached."
    plan_locked 409 conflict "A locked plan cannot be changed."
    main_world_touched 409 conflict "The main world was touched at tick {tick}, so it cannot serve as the untouched run."
    too_large 413 too_large "This is more than {bytes} bytes. It was not stored."
    limit_watches 429 limit_reached "The log takes {limit} watches a day from one browser. This one was not stored."
    limit_specimens 429 limit_reached "The log takes {limit} specimens a day from one browser. This one was not stored."
    limit_notes 429 limit_reached "The log takes {limit} notes a day from one browser. This one was not stored."
    limit_predictions 429 limit_reached "The log takes {limit} predictions a day from one browser. This one was not stored."
    limit_plans 429 limit_reached "The log takes {limit} plans a day from one browser. This one was not stored."
    queue_full 429 limit_reached "{limit} plans are waiting already. This one was not stored."
    log_busy 429 limit_reached "Too many entries arrived in the last minute. This one was not stored."
    try_again 429 limit_reached "The server is busy with a request of this kind. Try again in {seconds} s."
    log_offline 503 offline "The log does not answer. Nothing was stored."
    record_offline 503 offline "The family record does not answer."
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub why: Why,
    values: Map<String, Value>,
}

impl Refusal {
    pub fn new(why: Why) -> Self {
        Self {
            why,
            values: Map::new(),
        }
    }

    /// Fills in one word of the sentence, or adds a value that only the answer carries.
    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.values.insert(name.into(), value.into());
        self
    }

    /// A part of the request that cannot be used.
    pub fn parameter(name: &str, why: impl Into<String>) -> Self {
        Self::new(Why::bad_parameter)
            .with("name", name)
            .with("why", why.into())
    }

    pub fn status(&self) -> StatusCode {
        StatusCode::from_u16(TABLE[self.why as usize].1).expect("a status of the table")
    }

    /// The sentence, ready to show. Numbers get thousands separators, as in the page.
    pub fn text(&self) -> String {
        let mut text = TABLE[self.why as usize].3.to_string();
        for (name, value) in &self.values {
            let shown = match value {
                Value::Number(n) => thousands(&n.to_string()),
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            text = text.replace(&format!("{{{name}}}"), &shown);
        }
        text
    }

    pub fn json(&self) -> Value {
        let (key, _, code, _) = TABLE[self.why as usize];
        json!({"error": {"code": code, "text_key": key, "text": self.text(), "values": self.values}})
    }
}

impl From<Why> for Refusal {
    fn from(why: Why) -> Self {
        Self::new(why)
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        (self.status(), Json(self.json())).into_response()
    }
}

fn thousands(digits: &str) -> String {
    let (sign, digits) = digits.strip_prefix('-').map_or(("", digits), |d| ("-", d));
    let mut out = String::from(sign);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_that_of_the_contract() {
        let doc = include_str!("../../docs/OBSERVATORY_API.md");
        let section = doc
            .split("\n## 9. ")
            .nth(1)
            .unwrap()
            .split("\n## 10. ")
            .next()
            .unwrap();
        // The first row is the head of the table.
        let rows: Vec<Vec<&str>> = section
            .lines()
            .filter(|l| l.starts_with("| `"))
            .skip(1)
            .map(|l| {
                l.trim_matches('|')
                    .split('|')
                    .map(|c| c.trim().trim_matches('`'))
                    .collect()
            })
            .collect();
        assert_eq!(rows.len(), TABLE.len());
        for (row, (key, status, code, text)) in rows.iter().zip(TABLE) {
            assert_eq!(row, &[*key, &status.to_string(), *code, *text]);
        }
    }

    #[test]
    fn a_sentence_is_filled_in_as_the_page_does_it() {
        let r = Refusal::new(Why::no_copy)
            .with("tick", 41_000)
            .with("nearest_tick", 40_960);
        assert_eq!(
            r.json(),
            json!({"error": {"code": "not_found", "text_key": "no_copy",
                "text": "No copy of this world was stored at tick 41,000. The nearest is tick 40,960.",
                "values": {"tick": 41_000, "nearest_tick": 40_960}}})
        );
        assert_eq!(r.status(), 404);
        let shown = [0, 999, 1_000, 999_999_999, -12_345].map(|n: i64| thousands(&n.to_string()));
        assert_eq!(shown, ["0", "999", "1,000", "999,999,999", "-12,345"]);
        assert_eq!(
            Refusal::parameter("limit", "it runs from 1 to 512").text(),
            "The server does not accept limit: it runs from 1 to 512."
        );
    }
}
