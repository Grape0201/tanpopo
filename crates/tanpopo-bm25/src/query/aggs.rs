use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value, json};

use super::sort::{get_nested_value, value_as_f64};
use crate::index::{AppError, FieldKind, ManagedIndex, parse_datetime};

pub(crate) fn compute_aggregations(
    docs: &[&Value],
    indices: &[&ManagedIndex],
    aggs_map: &Map<String, Value>,
) -> Result<Value, AppError> {
    let mut result = Map::new();
    for (agg_name, agg_spec) in aggs_map {
        let Some(spec_obj) = agg_spec.as_object() else {
            continue;
        };
        let sub_aggs = spec_obj
            .get("aggs")
            .or_else(|| spec_obj.get("aggregations"))
            .and_then(|v| v.as_object());

        let agg_val = if let Some(dh) = spec_obj.get("date_histogram") {
            compute_date_histogram(docs, indices, dh, sub_aggs)?
        } else if let Some(h) = spec_obj.get("histogram") {
            compute_histogram(docs, indices, h, sub_aggs)?
        } else if let Some(t) = spec_obj.get("terms") {
            compute_terms_agg(docs, indices, t, sub_aggs)?
        } else if let Some(f) = spec_obj.get("filters") {
            compute_filters_agg(docs, indices, f, sub_aggs)?
        } else if spec_obj.contains_key("geohash_grid") || spec_obj.contains_key("nested") {
            json!({ "buckets": [] })
        } else {
            compute_metric_agg(docs, spec_obj)
        };
        result.insert(agg_name.clone(), agg_val);
    }
    Ok(Value::Object(result))
}

fn resolve_date_value<'a>(
    source: &'a Value,
    field: &str,
    indices: &[&ManagedIndex],
) -> Option<&'a Value> {
    if let Some(v) = get_nested_value(source, field) {
        return Some(v);
    }
    if field == "@timestamp" {
        for idx in indices {
            for (name, prop) in &idx.meta.mappings.properties {
                if prop.kind == FieldKind::Date
                    && let Some(v) = get_nested_value(source, name)
                {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn compute_date_histogram(
    docs: &[&Value],
    indices: &[&ManagedIndex],
    dh: &Value,
    sub_aggs: Option<&Map<String, Value>>,
) -> Result<Value, AppError> {
    let field = dh
        .get("field")
        .and_then(|v| v.as_str())
        .unwrap_or("@timestamp");
    let interval_str = dh
        .get("fixed_interval")
        .or_else(|| dh.get("calendar_interval"))
        .or_else(|| dh.get("interval"))
        .and_then(|v| v.as_str())
        .unwrap_or("1d");
    let interval_ms = parse_interval_ms(interval_str).max(1);
    let min_doc_count = dh
        .get("min_doc_count")
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(0) as usize;

    let mut groups: BTreeMap<i64, Vec<&Value>> = BTreeMap::new();
    for doc in docs {
        let Some(val) = resolve_date_value(doc, field, indices) else {
            continue;
        };
        let Ok(dt) = parse_datetime(val) else {
            continue;
        };
        let ts = dt.into_timestamp_millis();
        let bucket_key = ts.div_euclid(interval_ms) * interval_ms;
        groups.entry(bucket_key).or_default().push(*doc);
    }

    let mut buckets = Vec::new();
    for (key, bucket_docs) in groups {
        if bucket_docs.len() < min_doc_count {
            continue;
        }
        let mut bucket_obj = Map::new();
        bucket_obj.insert("key_as_string".into(), Value::String(key.to_string()));
        bucket_obj.insert("key".into(), json!(key));
        bucket_obj.insert("doc_count".into(), json!(bucket_docs.len()));
        if let Some(subs) = sub_aggs
            && let Value::Object(sub_res) = compute_aggregations(&bucket_docs, indices, subs)?
        {
            for (k, v) in sub_res {
                bucket_obj.insert(k, v);
            }
        }
        buckets.push(Value::Object(bucket_obj));
    }

    Ok(json!({ "buckets": buckets }))
}

fn compute_histogram(
    docs: &[&Value],
    indices: &[&ManagedIndex],
    h: &Value,
    sub_aggs: Option<&Map<String, Value>>,
) -> Result<Value, AppError> {
    let field = h.get("field").and_then(|v| v.as_str()).unwrap_or_default();
    let interval = h
        .get("interval")
        .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(10.0)
        .max(f64::EPSILON);
    let min_doc_count = h
        .get("min_doc_count")
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(0) as usize;

    let mut groups: BTreeMap<i64, Vec<&Value>> = BTreeMap::new();
    for doc in docs {
        let Some(val) = get_nested_value(doc, field).and_then(value_as_f64) else {
            continue;
        };
        let slot = (val / interval).floor() as i64;
        groups.entry(slot).or_default().push(*doc);
    }

    let mut buckets = Vec::new();
    for (slot, bucket_docs) in groups {
        if bucket_docs.len() < min_doc_count {
            continue;
        }
        let key = (slot as f64) * interval;
        let mut bucket_obj = Map::new();
        bucket_obj.insert("key".into(), json!(key));
        bucket_obj.insert("doc_count".into(), json!(bucket_docs.len()));
        if let Some(subs) = sub_aggs
            && let Value::Object(sub_res) = compute_aggregations(&bucket_docs, indices, subs)?
        {
            for (k, v) in sub_res {
                bucket_obj.insert(k, v);
            }
        }
        buckets.push(Value::Object(bucket_obj));
    }

    Ok(json!({ "buckets": buckets }))
}

fn compute_terms_agg(
    docs: &[&Value],
    indices: &[&ManagedIndex],
    t: &Value,
    sub_aggs: Option<&Map<String, Value>>,
) -> Result<Value, AppError> {
    let field = t.get("field").and_then(|v| v.as_str()).unwrap_or_default();
    let size = t
        .get("size")
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(10) as usize;
    let size = if size == 0 { 500 } else { size };
    let min_doc_count = t
        .get("min_doc_count")
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(1) as usize;
    let missing_val = t.get("missing");

    let mut groups: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for doc in docs {
        match get_nested_value(doc, field) {
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(s) = scalar_to_string(item) {
                        groups.entry(s).or_default().push(*doc);
                    }
                }
            }
            Some(v) if !v.is_null() => {
                if let Some(s) = scalar_to_string(v) {
                    groups.entry(s).or_default().push(*doc);
                }
            }
            _ => {
                if let Some(mv) = missing_val.and_then(scalar_to_string) {
                    groups.entry(mv).or_default().push(*doc);
                }
            }
        }
    }

    let mut entries: Vec<(String, Vec<&Value>)> = groups
        .into_iter()
        .filter(|(_, ds)| ds.len() >= min_doc_count)
        .collect();

    let (order_by_key, order_asc) = t
        .get("order")
        .and_then(|v| v.as_object())
        .and_then(|m| m.iter().next())
        .map(|(k, v)| {
            let asc = v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("asc"));
            (k == "_key" || k == "_term", asc)
        })
        .unwrap_or((false, false));

    entries.sort_by(|(ka, da), (kb, db)| {
        let ord = if order_by_key {
            ka.cmp(kb)
        } else {
            da.len().cmp(&db.len()).then_with(|| kb.cmp(ka))
        };
        if order_asc { ord } else { ord.reverse() }
    });
    entries.truncate(size);

    let mut buckets = Vec::with_capacity(entries.len());
    for (key, bucket_docs) in entries {
        let mut bucket_obj = Map::new();
        bucket_obj.insert("key".into(), Value::String(key));
        bucket_obj.insert("doc_count".into(), json!(bucket_docs.len()));
        if let Some(subs) = sub_aggs
            && let Value::Object(sub_res) = compute_aggregations(&bucket_docs, indices, subs)?
        {
            for (k, v) in sub_res {
                bucket_obj.insert(k, v);
            }
        }
        buckets.push(Value::Object(bucket_obj));
    }

    Ok(json!({
        "doc_count_error_upper_bound": 0,
        "sum_other_doc_count": 0,
        "buckets": buckets
    }))
}

fn compute_filters_agg(
    docs: &[&Value],
    indices: &[&ManagedIndex],
    f: &Value,
    sub_aggs: Option<&Map<String, Value>>,
) -> Result<Value, AppError> {
    let mut buckets = Map::new();
    if let Some(filters_obj) = f.get("filters").and_then(|v| v.as_object()) {
        for (label, filter_dsl) in filters_obj {
            let q_str = filter_dsl
                .get("query_string")
                .and_then(|qs| qs.get("query"))
                .and_then(|v| v.as_str())
                .unwrap_or("*");
            let matched: Vec<&Value> = if q_str == "*" || q_str.trim().is_empty() {
                docs.to_vec()
            } else {
                docs.iter()
                    .copied()
                    .filter(|d| d.to_string().contains(q_str))
                    .collect()
            };
            let mut bucket_obj = Map::new();
            bucket_obj.insert("doc_count".into(), json!(matched.len()));
            if let Some(subs) = sub_aggs
                && let Value::Object(sub_res) = compute_aggregations(&matched, indices, subs)?
            {
                for (k, v) in sub_res {
                    bucket_obj.insert(k, v);
                }
            }
            buckets.insert(label.clone(), Value::Object(bucket_obj));
        }
    }
    Ok(json!({ "buckets": buckets }))
}

fn compute_metric_agg(docs: &[&Value], spec_obj: &Map<String, Value>) -> Value {
    let Some((agg_type, cfg)) = spec_obj
        .iter()
        .find(|(k, _)| *k != "aggs" && *k != "aggregations" && *k != "meta")
    else {
        return json!({ "value": null });
    };
    let field = cfg
        .get("field")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    match agg_type.as_str() {
        "value_count" => {
            let count = docs
                .iter()
                .filter(|d| get_nested_value(d, field).is_some_and(|v| !v.is_null()))
                .count();
            json!({ "value": count })
        }
        "cardinality" => {
            let mut set = HashSet::new();
            for d in docs {
                if let Some(v) = get_nested_value(d, field).and_then(scalar_to_string) {
                    set.insert(v);
                }
            }
            json!({ "value": set.len() })
        }
        "avg" | "sum" | "min" | "max" | "stats" | "extended_stats" | "percentiles" => {
            let mut nums: Vec<f64> = docs
                .iter()
                .filter_map(|d| get_nested_value(d, field).and_then(value_as_f64))
                .collect();
            let count = nums.len();
            let sum: f64 = nums.iter().sum();
            let min = nums.iter().copied().reduce(f64::min);
            let max = nums.iter().copied().reduce(f64::max);
            let avg = if count > 0 {
                Some(sum / count as f64)
            } else {
                None
            };
            match agg_type.as_str() {
                "sum" => json!({ "value": sum }),
                "avg" => json!({ "value": avg }),
                "min" => json!({ "value": min }),
                "max" => json!({ "value": max }),
                "percentiles" => {
                    nums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let percents: Vec<f64> = cfg
                        .get("percents")
                        .and_then(|v| v.as_array())
                        .map(|arr| arr.iter().filter_map(value_as_f64).collect())
                        .unwrap_or_else(|| vec![1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0]);
                    let mut values = Map::new();
                    for p in percents {
                        let v = if nums.is_empty() {
                            Value::Null
                        } else {
                            let idx = ((p / 100.0) * (nums.len() - 1) as f64).round() as usize;
                            json!(nums[idx.min(nums.len() - 1)])
                        };
                        values.insert(format!("{p:.1}"), v);
                    }
                    json!({ "values": values })
                }
                _ => {
                    let avg_v = avg.unwrap_or(0.0);
                    let variance = if count > 0 {
                        nums.iter().map(|x| (x - avg_v).powi(2)).sum::<f64>() / count as f64
                    } else {
                        0.0
                    };
                    let std_dev = variance.sqrt();
                    json!({
                        "count": count,
                        "min": min,
                        "max": max,
                        "avg": avg,
                        "sum": sum,
                        "sum_of_squares": nums.iter().map(|x| x * x).sum::<f64>(),
                        "variance": variance,
                        "std_deviation": std_dev,
                        "std_deviation_bounds": {
                            "upper": avg.map(|a| a + 2.0 * std_dev),
                            "lower": avg.map(|a| a - 2.0 * std_dev),
                        }
                    })
                }
            }
        }
        _ => json!({ "value": null }),
    }
}

fn parse_interval_ms(s: &str) -> i64 {
    let s = s.trim();
    if let Some(ms) = s.strip_suffix("ms") {
        return ms.parse().unwrap_or(60_000);
    }
    let (num_part, unit) = s.split_at(
        s.find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(s.len()),
    );
    let n: f64 = if num_part.is_empty() {
        1.0
    } else {
        num_part.parse().unwrap_or(1.0)
    };
    let mult: f64 = match unit {
        "s" | "second" => 1_000.0,
        "m" | "minute" => 60_000.0,
        "h" | "hour" => 3_600_000.0,
        "d" | "day" => 86_400_000.0,
        "w" | "week" => 7.0 * 86_400_000.0,
        "M" | "month" => 30.0 * 86_400_000.0,
        "q" | "quarter" => 90.0 * 86_400_000.0,
        "y" | "year" => 365.0 * 86_400_000.0,
        _ => 1.0,
    };
    (n * mult) as i64
}

fn scalar_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}
