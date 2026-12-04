use serde_json::{Value, json};

use crate::index::parse_datetime;

pub(crate) struct MatchedDoc {
    pub index_name: String,
    pub doc_id: String,
    pub score: f32,
    pub source: Value,
}

pub(crate) fn get_nested_value<'a>(source: &'a Value, path: &str) -> Option<&'a Value> {
    if let Some(v) = source.get(path) {
        return Some(v);
    }
    let mut cur = source;
    for part in path.split('.') {
        cur = cur.get(part)?;
    }
    Some(cur)
}

pub(crate) fn value_as_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|n| n as f64))
        .or_else(|| v.as_str()?.parse().ok())
}

pub(crate) fn parse_sort_specs(sort_val: Option<&Value>) -> Vec<(String, bool)> {
    let Some(val) = sort_val else {
        return Vec::new();
    };
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        other => vec![other],
    };
    let mut specs = Vec::new();
    for item in items {
        match item {
            Value::String(s) => {
                if s != "_doc" {
                    specs.push((s.clone(), s == "_score"));
                }
            }
            Value::Object(map) => {
                if let Some((field, cfg)) = map.iter().next() {
                    if field == "_doc" {
                        continue;
                    }
                    let desc = match cfg {
                        Value::String(dir) => dir.eq_ignore_ascii_case("desc"),
                        Value::Object(m) => m
                            .get("order")
                            .and_then(|v| v.as_str())
                            .is_some_and(|dir| dir.eq_ignore_ascii_case("desc")),
                        _ => false,
                    };
                    specs.push((field.clone(), desc));
                }
            }
            _ => {}
        }
    }
    specs
}

pub(crate) fn compare_docs_by_sort(
    a: &MatchedDoc,
    b: &MatchedDoc,
    specs: &[(String, bool)],
) -> std::cmp::Ordering {
    for (field, desc) in specs {
        let ord = if field == "_score" {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        } else {
            compare_json_field(
                get_nested_value(&a.source, field),
                get_nested_value(&b.source, field),
            )
        };
        let ord = if *desc { ord.reverse() } else { ord };
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    std::cmp::Ordering::Equal
}

fn compare_json_field(a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
    match (a, b) {
        (None, None) => std::cmp::Ordering::Equal,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(va), Some(vb)) => {
            if let (Ok(da), Ok(db)) = (parse_datetime(va), parse_datetime(vb)) {
                return da.into_timestamp_millis().cmp(&db.into_timestamp_millis());
            }
            if let (Some(na), Some(nb)) = (va.as_f64(), vb.as_f64()) {
                return na.partial_cmp(&nb).unwrap_or(std::cmp::Ordering::Equal);
            }
            let sa = va
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| va.to_string());
            let sb = vb
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| vb.to_string());
            sa.cmp(&sb)
        }
    }
}

pub(crate) fn extract_sort_json_value(source: &Value, field: &str, score: f32) -> Value {
    if field == "_score" {
        return json!(score);
    }
    let Some(val) = get_nested_value(source, field) else {
        return Value::Null;
    };
    if let Ok(dt) = parse_datetime(val) {
        return json!(dt.into_timestamp_millis());
    }
    val.clone()
}

pub(crate) fn parse_docvalue_specs(dv: Option<&[Value]>) -> Vec<(String, bool)> {
    let Some(arr) = dv else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        match item {
            Value::String(s) => out.push((s.clone(), false)),
            Value::Object(map) => {
                if let Some(f) = map.get("field").and_then(|v| v.as_str()) {
                    let is_epoch = map
                        .get("format")
                        .and_then(|v| v.as_str())
                        .is_some_and(|fmt| fmt == "epoch_millis");
                    out.push((f.to_string(), is_epoch));
                }
            }
            _ => {}
        }
    }
    out
}
