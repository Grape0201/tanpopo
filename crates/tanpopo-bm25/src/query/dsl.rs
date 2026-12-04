use std::collections::HashSet;
use std::ops::Bound;

use serde_json::Value;
use tantivy::collector::DocSetCollector;
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, EmptyQuery, Occur, PhraseQuery, Query, QueryParser,
    RangeQuery, TermQuery,
};
use tantivy::schema::{Field, IndexRecordOption, TantivyDocument, Term, Value as TValue};
use tantivy::tokenizer::Token;

use super::sort::value_as_f64;
use crate::index::{AppError, FIELD_ALL, FIELD_ID, FieldKind, ManagedIndex, parse_datetime};

pub(crate) fn build_index_query(
    managed: &ManagedIndex,
    query_val: Option<&Value>,
    q_param: Option<&str>,
    top_min_should_match: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    if let Some(q_str) = q_param.filter(|s| !s.trim().is_empty()) {
        build_query_string(managed, q_str, None, top_min_should_match)
    } else if let Some(qv) = query_val {
        build_query_from_dsl_with_msm(managed, qv, top_min_should_match)
    } else {
        Ok(Box::new(AllQuery))
    }
}

pub fn build_query_from_dsl(
    managed: &ManagedIndex,
    dsl: &Value,
) -> Result<Box<dyn Query>, AppError> {
    build_query_from_dsl_with_msm(managed, dsl, None)
}

fn build_query_from_dsl_with_msm(
    managed: &ManagedIndex,
    dsl: &Value,
    default_msm: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let obj = dsl
        .as_object()
        .ok_or_else(|| AppError::BadRequest("query must be a JSON object".into()))?;

    if obj.is_empty() || obj.contains_key("match_all") {
        return Ok(Box::new(AllQuery));
    }
    if let Some(m) = obj.get("match") {
        return build_match_query(managed, m, false, default_msm);
    }
    if let Some(mp) = obj.get("match_phrase") {
        return build_match_query(managed, mp, true, default_msm);
    }
    if let Some(mm) = obj.get("multi_match") {
        return build_multi_match_query(managed, mm, default_msm);
    }
    if let Some(t) = obj.get("term") {
        return build_term_query(managed, t);
    }
    if let Some(ts) = obj.get("terms") {
        return build_terms_query(managed, ts);
    }
    if let Some(w) = obj.get("wildcard") {
        return build_wildcard_query(managed, w);
    }
    if let Some(r) = obj.get("range") {
        return build_range_query(managed, r);
    }
    if let Some(b) = obj.get("bool") {
        return build_bool_query(managed, b, default_msm);
    }
    if let Some(qs) = obj.get("query_string") {
        let q = qs
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AppError::BadRequest("query_string requires 'query' string".into()))?;
        let df = qs.get("default_field").and_then(|v| v.as_str());
        let msm = qs.get("minimum_should_match").or(default_msm);
        return build_query_string(managed, q, df, msm);
    }

    Err(AppError::BadRequest(format!(
        "unsupported query clause in {obj:?}"
    )))
}

fn parse_field_and_boost(raw_field: &str) -> (&str, Option<f32>) {
    if let Some((f, b_str)) = raw_field.rsplit_once('^')
        && let Ok(b) = b_str.parse::<f32>()
    {
        return (f, Some(b));
    }
    (raw_field, None)
}

fn wrap_boost(query: Box<dyn Query>, boost: Option<f32>) -> Box<dyn Query> {
    match boost {
        Some(b) if (b - 1.0).abs() > f32::EPSILON => Box::new(BoostQuery::new(query, b)),
        _ => query,
    }
}

fn resolve_minimum_should_match(spec: &Value, total_clauses: usize) -> Option<usize> {
    if total_clauses == 0 {
        return None;
    }
    let raw_str = match spec {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let resolved = if i < 0 {
                    (total_clauses as i64 + i).max(1) as usize
                } else {
                    i as usize
                };
                return Some(resolved.clamp(1, total_clauses));
            }
            return None;
        }
        Value::String(s) => s.trim(),
        _ => return None,
    };

    if let Some(pct_str) = raw_str.strip_suffix('%') {
        if let Ok(pct) = pct_str.trim().parse::<f64>() {
            let resolved = if pct < 0.0 {
                let drop = ((total_clauses as f64) * (-pct / 100.0)).floor() as isize;
                (total_clauses as isize - drop).max(1) as usize
            } else {
                ((total_clauses as f64) * (pct / 100.0)).floor() as usize
            };
            return Some(resolved.clamp(1, total_clauses));
        }
    } else if let Ok(i) = raw_str.parse::<i64>() {
        let resolved = if i < 0 {
            (total_clauses as i64 + i).max(1) as usize
        } else {
            i as usize
        };
        return Some(resolved.clamp(1, total_clauses));
    }
    None
}

fn build_match_query(
    managed: &ManagedIndex,
    val: &Value,
    is_phrase: bool,
    default_msm: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("match clause must be an object".into()))?;
    let (raw_field_name, spec) = obj
        .iter()
        .next()
        .ok_or_else(|| AppError::BadRequest("match clause is empty".into()))?;
    let (field_name, field_boost) = parse_field_and_boost(raw_field_name);

    let mut operator_and = false;
    let mut analyzer_override: Option<&str> = None;
    let mut slop: u32 = 0;
    let mut boost = field_boost;
    let mut msm_spec: Option<&Value> = default_msm;

    let query_text = match spec {
        Value::String(s) => s.as_str(),
        Value::Object(map) => {
            if let Some(op) = map.get("operator").and_then(|v| v.as_str()) {
                operator_and = op.eq_ignore_ascii_case("and");
            }
            analyzer_override = map.get("analyzer").and_then(|v| v.as_str());
            if let Some(s) = map.get("slop").and_then(|v| v.as_u64()) {
                slop = s as u32;
            }
            if let Some(b) = map.get("boost").and_then(value_as_f64) {
                boost = Some(b as f32);
            }
            if let Some(msm) = map.get("minimum_should_match") {
                msm_spec = Some(msm);
            }
            map.get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AppError::BadRequest("match object missing 'query' string".into()))?
        }
        _ => {
            return Err(AppError::BadRequest(
                "match field value must be a string or object".into(),
            ));
        }
    };

    let q = build_tokenized_field_query_with_msm(
        managed,
        field_name,
        query_text,
        operator_and,
        is_phrase.then_some(slop),
        analyzer_override,
        msm_spec,
    )?;
    Ok(wrap_boost(q, boost))
}

fn build_multi_match_query(
    managed: &ManagedIndex,
    val: &Value,
    default_msm: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("multi_match must be an object".into()))?;
    let query_text = obj
        .get("query")
        .and_then(|v| v.as_str())
        .ok_or_else(|| AppError::BadRequest("multi_match requires 'query'".into()))?;
    let operator_and = obj
        .get("operator")
        .and_then(|v| v.as_str())
        .is_some_and(|op| op.eq_ignore_ascii_case("and"));
    let msm_spec = obj.get("minimum_should_match").or(default_msm);
    let top_boost = obj.get("boost").and_then(value_as_f64).map(|b| b as f32);

    let fields: Vec<String> = obj
        .get("fields")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    if fields.is_empty() {
        let q = build_tokenized_field_query_with_msm(
            managed,
            FIELD_ALL,
            query_text,
            operator_and,
            None,
            None,
            msm_spec,
        )?;
        return Ok(wrap_boost(q, top_boost));
    }

    let mut subqueries: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(fields.len());
    for raw_f in &fields {
        let (f, field_boost) = parse_field_and_boost(raw_f);
        let q = build_tokenized_field_query_with_msm(
            managed,
            f,
            query_text,
            operator_and,
            None,
            None,
            msm_spec,
        )?;
        subqueries.push((Occur::Should, wrap_boost(q, field_boost)));
    }
    Ok(wrap_boost(
        Box::new(BooleanQuery::new(subqueries)),
        top_boost,
    ))
}

fn build_tokenized_field_query_with_msm(
    managed: &ManagedIndex,
    field_name: &str,
    query_text: &str,
    operator_and: bool,
    phrase_slop: Option<u32>,
    analyzer_override: Option<&str>,
    msm_spec: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let schema = managed.index.schema();
    let (field, analyzer_name) = if let Ok(f) = schema.get_field(field_name) {
        let an = analyzer_override.unwrap_or_else(|| {
            managed
                .meta
                .mappings
                .properties
                .get(field_name)
                .map(|m| m.effective_search_analyzer())
                .unwrap_or("sudachi")
        });
        (f, an)
    } else {
        (managed.all_field(), analyzer_override.unwrap_or("sudachi"))
    };

    let mut analyzer = managed
        .index
        .tokenizers()
        .get(analyzer_name)
        .or_else(|| managed.index.tokenizers().get("sudachi"))
        .ok_or_else(|| AppError::BadRequest(format!("unknown analyzer [{analyzer_name}]")))?;

    let mut tokens: Vec<Token> = Vec::new();
    let mut stream = analyzer.token_stream(query_text);
    stream.process(&mut |tok| tokens.push(tok.clone()));

    if tokens.is_empty() {
        return Ok(Box::new(EmptyQuery));
    }

    if tokens.len() == 1 {
        let term = Term::from_field_text(field, &tokens[0].text);
        return Ok(Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)));
    }

    if let Some(slop) = phrase_slop {
        let terms: Vec<(usize, Term)> = tokens
            .into_iter()
            .map(|t| (t.position, Term::from_field_text(field, &t.text)))
            .collect();
        let mut pq = PhraseQuery::new_with_offset(terms);
        pq.set_slop(slop);
        return Ok(Box::new(pq));
    }

    let occur = if operator_and {
        Occur::Must
    } else {
        Occur::Should
    };
    let num_tokens = tokens.len();
    let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
        .into_iter()
        .map(|t| {
            let term = Term::from_field_text(field, &t.text);
            let q: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
            (occur, q)
        })
        .collect();

    if !operator_and
        && let Some(msm) = msm_spec.and_then(|s| resolve_minimum_should_match(s, num_tokens))
        && msm > 1
    {
        return Ok(Box::new(BooleanQuery::with_minimum_required_clauses(
            clauses, msm,
        )));
    }
    Ok(Box::new(BooleanQuery::new(clauses)))
}

fn build_term_query(managed: &ManagedIndex, val: &Value) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("term clause must be an object".into()))?;
    let (raw_field_name, raw_spec) = obj
        .iter()
        .next()
        .ok_or_else(|| AppError::BadRequest("term clause is empty".into()))?;
    let (field_name, field_boost) = parse_field_and_boost(raw_field_name);

    if managed.index.schema().get_field(field_name).is_err() {
        return Ok(Box::new(EmptyQuery));
    }

    let mut boost = field_boost;
    let target_val = if let Some(map) = raw_spec.as_object() {
        if let Some(b) = map.get("boost").and_then(value_as_f64) {
            boost = Some(b as f32);
        }
        map.get("value").unwrap_or(raw_spec)
    } else {
        raw_spec
    };

    let term = make_term_for_field(managed, field_name, target_val)?;
    let q: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::Basic));
    Ok(wrap_boost(q, boost))
}

fn build_terms_query(managed: &ManagedIndex, val: &Value) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("terms clause must be an object".into()))?;
    let (field_name, arr_val) = obj
        .iter()
        .next()
        .ok_or_else(|| AppError::BadRequest("terms clause is empty".into()))?;
    let arr = arr_val
        .as_array()
        .ok_or_else(|| AppError::BadRequest("terms field value must be an array".into()))?;

    if arr.is_empty() || managed.index.schema().get_field(field_name).is_err() {
        return Ok(Box::new(EmptyQuery));
    }

    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(arr.len());
    for item in arr {
        let term = make_term_for_field(managed, field_name, item)?;
        clauses.push((
            Occur::Should,
            Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
        ));
    }
    Ok(Box::new(BooleanQuery::new(clauses)))
}

fn build_wildcard_query(managed: &ManagedIndex, val: &Value) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("wildcard clause must be an object".into()))?;
    let (field_name, raw_spec) = obj
        .iter()
        .next()
        .ok_or_else(|| AppError::BadRequest("wildcard clause is empty".into()))?;
    let pat = raw_spec
        .as_str()
        .or_else(|| {
            raw_spec
                .as_object()
                .and_then(|m| m.get("value").or_else(|| m.get("wildcard")))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("*");
    let cleaned = pat.trim_matches('*');
    if cleaned.is_empty() {
        return Ok(Box::new(AllQuery));
    }
    build_tokenized_field_query_with_msm(managed, field_name, cleaned, false, None, None, None)
}

fn build_range_query(managed: &ManagedIndex, val: &Value) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("range clause must be an object".into()))?;
    let (field_name, bounds_val) = obj
        .iter()
        .next()
        .ok_or_else(|| AppError::BadRequest("range clause is empty".into()))?;
    let bounds_map = bounds_val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("range field value must be an object".into()))?;

    // shortcut: ignore range filter on unmapped fields (e.g. Grafana default @timestamp when index uses another date field), map or alias @timestamp if strict unmapped range filtering is needed
    if managed.index.schema().get_field(field_name).is_err() {
        return Ok(Box::new(AllQuery));
    }

    let include_lower = bounds_map
        .get("include_lower")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let include_upper = bounds_map
        .get("include_upper")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let lower = if let Some(v) = bounds_map.get("gte").filter(|v| !v.is_null()) {
        Bound::Included(make_term_for_field(managed, field_name, v)?)
    } else if let Some(v) = bounds_map.get("gt").filter(|v| !v.is_null()) {
        Bound::Excluded(make_term_for_field(managed, field_name, v)?)
    } else if let Some(v) = bounds_map.get("from").filter(|v| !v.is_null()) {
        let term = make_term_for_field(managed, field_name, v)?;
        if include_lower {
            Bound::Included(term)
        } else {
            Bound::Excluded(term)
        }
    } else {
        Bound::Unbounded
    };

    let upper = if let Some(v) = bounds_map.get("lte").filter(|v| !v.is_null()) {
        Bound::Included(make_term_for_field(managed, field_name, v)?)
    } else if let Some(v) = bounds_map.get("lt").filter(|v| !v.is_null()) {
        Bound::Excluded(make_term_for_field(managed, field_name, v)?)
    } else if let Some(v) = bounds_map.get("to").filter(|v| !v.is_null()) {
        let term = make_term_for_field(managed, field_name, v)?;
        if include_upper {
            Bound::Included(term)
        } else {
            Bound::Excluded(term)
        }
    } else {
        Bound::Unbounded
    };

    if matches!(lower, Bound::Unbounded) && matches!(upper, Bound::Unbounded) {
        return Err(AppError::BadRequest(
            "range query requires at least one of gte, gt, lte, lt, from, to".into(),
        ));
    }

    Ok(Box::new(RangeQuery::new(lower, upper)))
}

fn build_bool_query(
    managed: &ManagedIndex,
    val: &Value,
    default_msm: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let obj = val
        .as_object()
        .ok_or_else(|| AppError::BadRequest("bool clause must be an object".into()))?;

    let msm_spec = obj.get("minimum_should_match").or(default_msm);
    let must_clauses = parse_clause_list(managed, obj.get("must"), default_msm)?;
    let filter_clauses = parse_clause_list(managed, obj.get("filter"), default_msm)?;
    let should_clauses = parse_clause_list(managed, obj.get("should"), default_msm)?;
    let must_not_clauses = parse_clause_list(managed, obj.get("must_not"), default_msm)?;

    let mut all: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    let has_positive = !must_clauses.is_empty() || !filter_clauses.is_empty();
    let num_should = should_clauses.len();
    let resolved_msm = msm_spec.and_then(|s| resolve_minimum_should_match(s, num_should));

    for q in must_clauses {
        all.push((Occur::Must, q));
    }
    for q in filter_clauses {
        all.push((Occur::Must, q));
    }

    if let Some(min_should) = resolved_msm.filter(|&k| k > 0 && num_should > 0) {
        let should_pairs: Vec<(Occur, Box<dyn Query>)> = should_clauses
            .into_iter()
            .map(|q| (Occur::Should, q))
            .collect();
        if all.is_empty() && must_not_clauses.is_empty() {
            return Ok(Box::new(BooleanQuery::with_minimum_required_clauses(
                should_pairs,
                min_should,
            )));
        }
        all.push((
            Occur::Must,
            Box::new(BooleanQuery::with_minimum_required_clauses(
                should_pairs,
                min_should,
            )),
        ));
    } else {
        for q in should_clauses {
            all.push((Occur::Should, q));
        }
    }

    if !has_positive && all.is_empty() && !must_not_clauses.is_empty() {
        all.push((Occur::Must, Box::new(AllQuery)));
    }
    for q in must_not_clauses {
        all.push((Occur::MustNot, q));
    }

    if all.is_empty() {
        return Ok(Box::new(AllQuery));
    }
    Ok(Box::new(BooleanQuery::new(all)))
}

fn parse_clause_list(
    managed: &ManagedIndex,
    clause_val: Option<&Value>,
    default_msm: Option<&Value>,
) -> Result<Vec<Box<dyn Query>>, AppError> {
    let Some(v) = clause_val else {
        return Ok(Vec::new());
    };
    match v {
        Value::Array(arr) => arr
            .iter()
            .map(|item| build_query_from_dsl_with_msm(managed, item, default_msm))
            .collect(),
        Value::Object(_) => Ok(vec![build_query_from_dsl_with_msm(
            managed,
            v,
            default_msm,
        )?]),
        _ => Err(AppError::BadRequest(
            "bool sub-clause must be an object or array of objects".into(),
        )),
    }
}

fn has_lucene_syntax(s: &str) -> bool {
    s.contains("AND")
        || s.contains("OR")
        || s.contains("NOT")
        || s.contains(':')
        || s.contains('"')
        || s.contains('(')
        || s.contains('+')
        || s.contains('-')
}

fn build_query_string(
    managed: &ManagedIndex,
    q_str: &str,
    default_field: Option<&str>,
    msm_spec: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let trimmed = q_str.trim();
    if trimmed.is_empty() || trimmed == "*" || trimmed == "*:*" {
        return Ok(Box::new(AllQuery));
    }

    let schema = managed.index.schema();
    let mut default_fields: Vec<Field> = Vec::new();
    if let Some(df) = default_field
        && let Ok(f) = schema.get_field(df)
    {
        default_fields.push(f);
    }
    if default_fields.is_empty() {
        default_fields.push(managed.all_field());
        for (name, prop) in &managed.meta.mappings.properties {
            if matches!(prop.kind, FieldKind::Text | FieldKind::Keyword)
                && let Ok(f) = schema.get_field(name)
            {
                default_fields.push(f);
            }
        }
    }

    if msm_spec.is_some() && !has_lucene_syntax(trimmed) {
        if let Some(df) = default_field {
            return build_tokenized_field_query_with_msm(
                managed, df, trimmed, false, None, None, msm_spec,
            );
        }
        return build_multi_field_msm_query(managed, &default_fields, trimmed, msm_spec);
    }

    let parser = QueryParser::for_index(&managed.index, default_fields);
    match parser.parse_query(trimmed) {
        Ok(q) => Ok(q),
        Err(_) => build_tokenized_field_query_with_msm(
            managed,
            default_field.unwrap_or(FIELD_ALL),
            trimmed,
            false,
            None,
            None,
            msm_spec,
        ),
    }
}

fn build_multi_field_msm_query(
    managed: &ManagedIndex,
    fields: &[Field],
    query_text: &str,
    msm_spec: Option<&Value>,
) -> Result<Box<dyn Query>, AppError> {
    let analyzer_name = managed
        .meta
        .mappings
        .properties
        .values()
        .find(|m| m.kind == FieldKind::Text)
        .map(|m| m.effective_search_analyzer())
        .unwrap_or("sudachi");

    let mut analyzer = managed
        .index
        .tokenizers()
        .get(analyzer_name)
        .or_else(|| managed.index.tokenizers().get("sudachi"))
        .ok_or_else(|| AppError::BadRequest(format!("unknown analyzer [{analyzer_name}]")))?;

    let mut tokens: Vec<String> = Vec::new();
    let mut stream = analyzer.token_stream(query_text);
    stream.process(&mut |tok| {
        if !tok.text.is_empty() {
            tokens.push(tok.text.clone());
        }
    });

    if tokens.is_empty() {
        return Ok(Box::new(EmptyQuery));
    }

    let num_tokens = tokens.len();
    let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
        .into_iter()
        .map(|tok_str| {
            let field_queries: Vec<(Occur, Box<dyn Query>)> = fields
                .iter()
                .map(|&f| {
                    let term = Term::from_field_text(f, &tok_str);
                    (
                        Occur::Should,
                        Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                            as Box<dyn Query>,
                    )
                })
                .collect();
            let q: Box<dyn Query> = if field_queries.len() == 1 {
                field_queries.into_iter().next().unwrap().1
            } else {
                Box::new(BooleanQuery::new(field_queries))
            };
            (Occur::Should, q)
        })
        .collect();

    if let Some(msm) = msm_spec.and_then(|s| resolve_minimum_should_match(s, num_tokens))
        && msm > 1
    {
        return Ok(Box::new(BooleanQuery::with_minimum_required_clauses(
            clauses, msm,
        )));
    }
    Ok(Box::new(BooleanQuery::new(clauses)))
}

fn make_term_for_field(
    managed: &ManagedIndex,
    field_name: &str,
    val: &Value,
) -> Result<Term, AppError> {
    let schema = managed.index.schema();
    let field = schema
        .get_field(field_name)
        .map_err(|_| AppError::BadRequest(format!("unknown field [{field_name}]")))?;

    if field_name == FIELD_ID {
        let s = val
            .as_str()
            .ok_or_else(|| AppError::BadRequest("_id must be string".into()))?;
        return Ok(Term::from_field_text(field, s));
    }

    let kind = managed
        .meta
        .mappings
        .properties
        .get(field_name)
        .map(|m| m.kind)
        .unwrap_or(FieldKind::Text);

    match kind {
        FieldKind::Text | FieldKind::Keyword => {
            if let Some(s) = val.as_str() {
                Ok(Term::from_field_text(field, s))
            } else {
                Ok(Term::from_field_text(field, &val.to_string()))
            }
        }
        FieldKind::Long => {
            let n = val
                .as_i64()
                .or_else(|| val.as_str().and_then(|s| s.parse::<i64>().ok()))
                .ok_or_else(|| AppError::BadRequest(format!("invalid integer term {val}")))?;
            Ok(Term::from_field_i64(field, n))
        }
        FieldKind::Double => {
            let n = val
                .as_f64()
                .or_else(|| val.as_str().and_then(|s| s.parse::<f64>().ok()))
                .ok_or_else(|| AppError::BadRequest(format!("invalid float term {val}")))?;
            Ok(Term::from_field_f64(field, n))
        }
        FieldKind::Boolean => {
            let b = val
                .as_bool()
                .or_else(|| val.as_str().and_then(|s| s.parse::<bool>().ok()))
                .ok_or_else(|| AppError::BadRequest(format!("invalid bool term {val}")))?;
            Ok(Term::from_field_bool(field, b))
        }
        FieldKind::Date => {
            let dt = parse_datetime(val)?;
            Ok(Term::from_field_date(field, dt))
        }
    }
}

/// Extracts natural-language query text from `q` or an Elasticsearch Query DSL object
/// (`match`, `match_phrase`, `multi_match`, `query_string`, or `bool.must`/`bool.should`).
pub fn extract_search_text(query_val: Option<&Value>, q_param: Option<&str>) -> Option<String> {
    if let Some(q) = q_param
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "*" && *s != "*:*")
    {
        return Some(q.to_string());
    }
    let mut parts = Vec::new();
    if let Some(qv) = query_val {
        collect_dsl_search_text(qv, &mut parts);
    }
    let joined = parts.join(" ").trim().to_string();
    (!joined.is_empty()).then_some(joined)
}

fn collect_dsl_search_text(dsl: &Value, out: &mut Vec<String>) {
    let Some(obj) = dsl.as_object() else {
        return;
    };
    for key in ["match", "match_phrase"] {
        if let Some(m) = obj.get(key).and_then(|v| v.as_object()) {
            for (_, v) in m {
                if let Some(s) = v.as_str() {
                    out.push(s.to_string());
                } else if let Some(s) = v.get("query").and_then(|q| q.as_str()) {
                    out.push(s.to_string());
                }
            }
        }
    }
    if let Some(mm) = obj.get("multi_match").and_then(|v| v.as_object())
        && let Some(s) = mm.get("query").and_then(|q| q.as_str())
    {
        out.push(s.to_string());
    }
    if let Some(qs) = obj.get("query_string").and_then(|v| v.as_object())
        && let Some(s) = qs.get("query").and_then(|q| q.as_str())
        && s.trim() != "*"
        && s.trim() != "*:*"
    {
        out.push(s.to_string());
    }
    if let Some(b) = obj.get("bool").and_then(|v| v.as_object()) {
        for sub_key in ["must", "should"] {
            if let Some(sub) = b.get(sub_key) {
                match sub {
                    Value::Array(arr) => {
                        for item in arr {
                            collect_dsl_search_text(item, out);
                        }
                    }
                    Value::Object(_) => collect_dsl_search_text(sub, out),
                    _ => {}
                }
            }
        }
    }
}

/// Evaluates filter constraints (`bool.filter`, `bool.must_not`, or top-level `term`/`terms`/`range`)
/// against Tantivy and returns the set of matching `_id`s using `_id` fast fields (avoiding `_source` block reads).
pub fn evaluate_filter_doc_ids(
    managed: &ManagedIndex,
    query_val: Option<&Value>,
) -> Result<Option<HashSet<String>>, AppError> {
    let Some(obj) = query_val.and_then(|v| v.as_object()) else {
        return Ok(None);
    };

    let filter_query: Option<Box<dyn Query>> =
        if obj.contains_key("term") || obj.contains_key("terms") || obj.contains_key("range") {
            Some(build_query_from_dsl(managed, query_val.unwrap())?)
        } else if let Some(b) = obj.get("bool").and_then(|v| v.as_object()) {
            let filter_clauses = parse_clause_list(managed, b.get("filter"), None)?;
            let must_not_clauses = parse_clause_list(managed, b.get("must_not"), None)?;
            if filter_clauses.is_empty() && must_not_clauses.is_empty() {
                None
            } else {
                let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
                if filter_clauses.is_empty() {
                    clauses.push((Occur::Must, Box::new(AllQuery)));
                } else {
                    for q in filter_clauses {
                        clauses.push((Occur::Must, q));
                    }
                }
                for q in must_not_clauses {
                    clauses.push((Occur::MustNot, q));
                }
                Some(Box::new(BooleanQuery::new(clauses)))
            }
        } else {
            None
        };

    let Some(fq) = filter_query else {
        return Ok(None);
    };

    let searcher = managed.reader.searcher();
    if searcher.num_docs() == 0 {
        return Ok(Some(HashSet::new()));
    }

    let doc_addrs = searcher
        .search(&fq, &DocSetCollector)
        .map_err(|e| AppError::Internal(e.to_string()))?;

    let str_cols: Vec<_> = searcher
        .segment_readers()
        .iter()
        .map(|sr| sr.fast_fields().str(FIELD_ID).ok().flatten())
        .collect();

    let id_field = managed.id_field();
    let mut ids = HashSet::with_capacity(doc_addrs.len());
    let mut buf = String::new();

    for addr in doc_addrs {
        if let Some(Some(col)) = str_cols.get(addr.segment_ord as usize)
            && let Some(ord) = col.term_ords(addr.doc_id).next()
        {
            buf.clear();
            if col.ord_to_str(ord, &mut buf).unwrap_or(false) {
                ids.insert(buf.clone());
                continue;
            }
        }
        let doc: TantivyDocument = searcher
            .doc(addr)
            .map_err(|e| AppError::Internal(e.to_string()))?;
        if let Some(id) = doc.get_first(id_field).and_then(|v| v.as_str()) {
            ids.insert(id.to_string());
        }
    }
    Ok(Some(ids))
}
