mod aggs;
mod dsl;
mod highlight;
mod sort;

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tantivy::DocAddress;
use tantivy::collector::{Count, TopDocs};
use tantivy::query::Query;
use tantivy::schema::{Field, TantivyDocument, Term, Value as TValue};

use self::aggs::compute_aggregations;
use self::dsl::build_index_query;
use self::sort::{
    MatchedDoc, compare_docs_by_sort, extract_sort_json_value, get_nested_value,
    parse_docvalue_specs, parse_sort_specs,
};
use crate::index::{AppError, FIELD_ALL, ManagedIndex, parse_datetime};

pub use self::dsl::{build_query_from_dsl, evaluate_filter_doc_ids, extract_search_text};
pub use self::highlight::{
    HighlightConfig, build_batch_highlights, build_doc_highlights, collect_merged_match_spans,
    filter_and_truncate_source, matches_field_pattern, resolve_field_analyzer,
};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub query: Option<Value>,
    #[serde(default)]
    pub from: Option<usize>,
    #[serde(default)]
    pub size: Option<usize>,
    #[serde(default)]
    pub sort: Option<Value>,
    #[serde(default, alias = "aggregations")]
    pub aggs: Option<Map<String, Value>>,
    #[serde(default)]
    pub docvalue_fields: Option<Vec<Value>>,
    #[serde(default, rename = "_source", alias = "fields")]
    pub source: Option<Value>,
    #[serde(default)]
    pub exclude_fields: Option<Vec<String>>,
    #[serde(default)]
    pub highlight: Option<Value>,
    #[serde(default)]
    pub max_field_chars: Option<usize>,
    #[serde(default)]
    pub minimum_should_match: Option<Value>,
    #[serde(default)]
    pub explain_tokens: Option<bool>,
}

pub fn execute_search(
    managed: &ManagedIndex,
    req: SearchRequest,
    q_param: Option<&str>,
) -> Result<Value, AppError> {
    execute_search_indices(&[managed], req, q_param)
}

pub fn execute_search_arc(
    indices: &[Arc<ManagedIndex>],
    req: SearchRequest,
    q_param: Option<&str>,
) -> Result<Value, AppError> {
    let refs: Vec<&ManagedIndex> = indices.iter().map(|a| a.as_ref()).collect();
    execute_search_indices(&refs, req, q_param)
}

/// Extracts lowercased query terms across `indices` without executing search or highlighting.
/// Used by hybrid search to defer highlighting until after fusion and pagination.
pub fn collect_query_terms_for_indices(
    indices: &[Arc<ManagedIndex>],
    query_val: Option<&Value>,
    q_param: Option<&str>,
    minimum_should_match: Option<&Value>,
) -> Result<HashSet<String>, AppError> {
    let mut terms = HashSet::new();
    for managed in indices {
        let query = build_index_query(managed, query_val, q_param, minimum_should_match)?;
        query.query_terms(&mut |term, _| {
            if let Some(s) = term.value().as_str() {
                let lower = s.to_lowercase();
                if !lower.is_empty() {
                    terms.insert(lower);
                }
            }
        });
    }
    Ok(terms)
}

pub fn execute_search_indices(
    indices: &[&ManagedIndex],
    req: SearchRequest,
    q_param: Option<&str>,
) -> Result<Value, AppError> {
    let start = Instant::now();
    let from = req.from.unwrap_or(0);
    let size = req.size.unwrap_or(10);
    let has_aggs = req.aggs.as_ref().is_some_and(|m| !m.is_empty());
    let sort_specs = parse_sort_specs(req.sort.as_ref());

    if indices.is_empty() {
        let mut res = json!({
            "took": start.elapsed().as_millis() as u64,
            "timed_out": false,
            "_shards": { "total": 0, "successful": 0, "skipped": 0, "failed": 0 },
            "hits": {
                "total": { "value": 0, "relation": "eq" },
                "max_score": null,
                "hits": []
            }
        });
        if let Some(aggs_map) = &req.aggs {
            res["aggregations"] = compute_aggregations(&[], indices, aggs_map)?;
        }
        return Ok(res);
    }

    let shards_total = indices.len();

    if size == 0 && !has_aggs {
        let mut total = 0usize;
        let mut token_stats: BTreeMap<(String, String), u64> = BTreeMap::new();
        for managed in indices {
            let query = build_index_query(
                managed,
                req.query.as_ref(),
                q_param,
                req.minimum_should_match.as_ref(),
            )?;
            let searcher = managed.reader.searcher();
            collect_query_token_df(managed, &searcher, &*query, &mut token_stats);
            total += searcher
                .search(&query, &Count)
                .map_err(|e| AppError::Internal(e.to_string()))?;
        }
        let mut res = json!({
            "took": start.elapsed().as_millis() as u64,
            "timed_out": false,
            "_shards": { "total": shards_total, "successful": shards_total, "skipped": 0, "failed": 0 },
            "hits": {
                "total": { "value": total, "relation": "eq" },
                "max_score": null,
                "hits": []
            }
        });
        if (req.explain_tokens.unwrap_or(false) || total == 0) && !token_stats.is_empty() {
            res["diagnostics"] = format_token_diagnostics(&token_stats);
        }
        return Ok(res);
    }

    let mut total_hits = 0usize;
    let mut token_stats: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut index_map: BTreeMap<String, &ManagedIndex> = BTreeMap::new();
    let needs_all_sources = has_aggs || !sort_specs.is_empty();

    let (page_docs, max_score, aggs_val) = if needs_all_sources {
        let mut all_docs: Vec<MatchedDoc> = Vec::new();
        for managed in indices {
            index_map.insert(managed.name.clone(), *managed);
            let query = build_index_query(
                managed,
                req.query.as_ref(),
                q_param,
                req.minimum_should_match.as_ref(),
            )?;
            let searcher = managed.reader.searcher();
            collect_query_token_df(managed, &searcher, &*query, &mut token_stats);
            let num_docs = searcher.num_docs() as usize;
            if num_docs == 0 {
                continue;
            }
            let (top_docs, count) = searcher
                .search(
                    &query,
                    &(TopDocs::with_limit(num_docs.max(1)).order_by_score(), Count),
                )
                .map_err(|e| AppError::Internal(e.to_string()))?;
            total_hits += count;

            for (score, doc_address) in top_docs {
                all_docs.push(load_matched_doc(managed, &searcher, score, doc_address)?);
            }
        }

        let aggs_val = if let Some(aggs_map) = &req.aggs {
            let doc_refs: Vec<&Value> = all_docs.iter().map(|d| &d.source).collect();
            Some(compute_aggregations(&doc_refs, indices, aggs_map)?)
        } else {
            None
        };

        if size == 0 {
            let mut res = json!({
                "took": start.elapsed().as_millis() as u64,
                "timed_out": false,
                "_shards": { "total": shards_total, "successful": shards_total, "skipped": 0, "failed": 0 },
                "hits": {
                    "total": { "value": total_hits, "relation": "eq" },
                    "max_score": null,
                    "hits": []
                }
            });
            if let Some(aggs) = aggs_val {
                res["aggregations"] = aggs;
            }
            if (req.explain_tokens.unwrap_or(false) || total_hits == 0) && !token_stats.is_empty() {
                res["diagnostics"] = format_token_diagnostics(&token_stats);
            }
            return Ok(res);
        }

        if !sort_specs.is_empty() {
            all_docs.sort_by(|a, b| compare_docs_by_sort(a, b, &sort_specs));
        } else if indices.len() > 1 {
            all_docs.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        let max_score = if sort_specs.is_empty() {
            all_docs.first().map(|d| d.score)
        } else {
            None
        };
        let page = all_docs
            .into_iter()
            .skip(from)
            .take(size)
            .collect::<Vec<_>>();
        (page, max_score, aggs_val)
    } else {
        // Pure BM25 ranking without aggs or custom sort: collect only top (from + size) DocAddresses
        // per index, merge scores in memory, and materialize `_source` only for the final `size` hits.
        let window = (from + size).max(1);
        let mut searchers = Vec::with_capacity(indices.len());
        let mut candidates: Vec<(usize, f32, DocAddress)> = Vec::new();

        for (idx_pos, managed) in indices.iter().enumerate() {
            index_map.insert(managed.name.clone(), *managed);
            let query = build_index_query(
                managed,
                req.query.as_ref(),
                q_param,
                req.minimum_should_match.as_ref(),
            )?;
            let searcher = managed.reader.searcher();
            collect_query_token_df(managed, &searcher, &*query, &mut token_stats);
            if searcher.num_docs() > 0 {
                let (top_docs, count) = searcher
                    .search(
                        &query,
                        &(TopDocs::with_limit(window).order_by_score(), Count),
                    )
                    .map_err(|e| AppError::Internal(e.to_string()))?;
                total_hits += count;
                for (score, addr) in top_docs {
                    candidates.push((idx_pos, score, addr));
                }
            }
            searchers.push(searcher);
        }

        if indices.len() > 1 {
            candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }

        let max_score = candidates.first().map(|c| c.1);
        let mut page = Vec::with_capacity(size.min(candidates.len()));
        for (idx_pos, score, addr) in candidates.into_iter().skip(from).take(size) {
            page.push(load_matched_doc(
                indices[idx_pos],
                &searchers[idx_pos],
                score,
                addr,
            )?);
        }
        (page, max_score, None)
    };

    let highlight_cfg = HighlightConfig::from_value(req.highlight.as_ref());
    let query_terms_set: HashSet<String> = token_stats
        .keys()
        .map(|(_, tok)| tok.to_lowercase())
        .collect();

    let mut page_highlights: Vec<Option<Map<String, Value>>> = vec![None; page_docs.len()];
    if let Some(hl_cfg) = &highlight_cfg
        && !query_terms_set.is_empty()
    {
        let mut batch_indices = Vec::with_capacity(page_docs.len());
        let mut batch_items = Vec::with_capacity(page_docs.len());
        for (idx, d) in page_docs.iter().enumerate() {
            if let Some(managed) = index_map.get(&d.index_name) {
                batch_indices.push(idx);
                batch_items.push((*managed, &d.source));
            }
        }
        let batch_results = build_batch_highlights(&batch_items, &query_terms_set, hl_cfg);
        for (idx, hl_map) in batch_indices.into_iter().zip(batch_results) {
            if !hl_map.is_empty() {
                page_highlights[idx] = Some(hl_map);
            }
        }
    }

    let dv_specs = parse_docvalue_specs(req.docvalue_fields.as_deref());
    let mut hits = Vec::with_capacity(page_docs.len());
    for (d, hl_opt) in page_docs.into_iter().zip(page_highlights) {
        let raw_source = d.source;
        let mut hit = json!({
            "_index": d.index_name,
            "_id": d.doc_id,
            "_score": if sort_specs.is_empty() { json!(d.score) } else { Value::Null },
        });
        if !dv_specs.is_empty() {
            let mut fields_map = Map::new();
            for (field_name, is_epoch_ms) in &dv_specs {
                if let Some(val) = get_nested_value(&raw_source, field_name) {
                    let formatted = if *is_epoch_ms {
                        parse_datetime(val)
                            .map(|dt| json!(dt.into_timestamp_millis()))
                            .unwrap_or_else(|_| val.clone())
                    } else {
                        val.clone()
                    };
                    fields_map.insert(field_name.clone(), json!([formatted]));
                }
            }
            if !fields_map.is_empty() {
                hit["fields"] = Value::Object(fields_map);
            }
        }
        if !sort_specs.is_empty() {
            let sort_vals: Vec<Value> = sort_specs
                .iter()
                .map(|(f, _)| extract_sort_json_value(&raw_source, f, d.score))
                .collect();
            hit["sort"] = Value::Array(sort_vals);
        }
        if let Some(hl_map) = hl_opt {
            hit["highlight"] = Value::Object(hl_map);
        }
        if let Some(filtered_source) = filter_and_truncate_source(
            &raw_source,
            req.source.as_ref(),
            req.exclude_fields.as_deref(),
            req.max_field_chars,
        ) {
            hit["_source"] = filtered_source;
        }
        hits.push(hit);
    }

    let mut res = json!({
        "took": start.elapsed().as_millis() as u64,
        "timed_out": false,
        "_shards": { "total": shards_total, "successful": shards_total, "skipped": 0, "failed": 0 },
        "hits": {
            "total": { "value": total_hits, "relation": "eq" },
            "max_score": max_score,
            "hits": hits,
        }
    });
    if let Some(aggs) = aggs_val {
        res["aggregations"] = aggs;
    }
    if (req.explain_tokens.unwrap_or(false) || total_hits == 0) && !token_stats.is_empty() {
        res["diagnostics"] = format_token_diagnostics(&token_stats);
    }
    Ok(res)
}

fn load_matched_doc(
    managed: &ManagedIndex,
    searcher: &tantivy::Searcher,
    score: f32,
    doc_address: DocAddress,
) -> Result<MatchedDoc, AppError> {
    let doc: TantivyDocument = searcher
        .doc(doc_address)
        .map_err(|e| AppError::Internal(e.to_string()))?;
    let doc_id = doc
        .get_first(managed.id_field())
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let source: Value = doc
        .get_first(managed.source_field())
        .and_then(|v| v.as_str())
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or(Value::Null);
    Ok(MatchedDoc {
        index_name: managed.name.clone(),
        doc_id,
        score,
        source,
    })
}

fn collect_query_token_df(
    managed: &ManagedIndex,
    searcher: &tantivy::Searcher,
    query: &dyn Query,
    out: &mut BTreeMap<(String, String), u64>,
) {
    let schema = managed.index.schema();
    let mut visited: Vec<(Field, String, Term)> = Vec::new();
    query.query_terms(&mut |term, _| {
        if let Some(s) = term.value().as_str() {
            visited.push((term.field(), s.to_string(), term.clone()));
        }
    });

    for (field, token_str, term) in visited {
        let field_name = schema.get_field_name(field).to_string();
        let df = searcher.doc_freq(&term).unwrap_or(0);
        *out.entry((field_name, token_str)).or_insert(0) += df;
    }
}

fn format_token_diagnostics(token_stats: &BTreeMap<(String, String), u64>) -> Value {
    let has_all_for_token: HashSet<&str> = token_stats
        .keys()
        .filter(|(f, _)| f == FIELD_ALL)
        .map(|(_, t)| t.as_str())
        .collect();

    let mut items = Vec::new();
    for ((field, token), df) in token_stats {
        if field != FIELD_ALL && has_all_for_token.contains(token.as_str()) {
            continue;
        }
        items.push(json!({
            "field": field,
            "token": token,
            "doc_freq": df,
        }));
    }
    json!({ "query_tokens": items })
}
