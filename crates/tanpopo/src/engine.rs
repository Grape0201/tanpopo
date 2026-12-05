use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use serde_json::{Value, json};
use tanpopo_bm25::index::{AppError, CreateIndexRequest, IndexManager, ManagedIndex};
use tanpopo_bm25::query::{
    SearchRequest, evaluate_filter_doc_ids, execute_search_arc, extract_search_text,
    filter_and_truncate_source,
};
use tanpopo_vector::{Embedder, MmapVectorStore, VectorError, doc_representative_text};

use crate::fusion::{
    FusedCandidate, FusionStrategy, RankedCandidate, linear_combination_fusion,
    reciprocal_rank_fusion,
};

fn map_vec_err(err: VectorError) -> AppError {
    match err {
        VectorError::DimensionMismatch { .. } | VectorError::ModelMismatch { .. } => {
            AppError::BadRequest(err.to_string())
        }
        other => AppError::Internal(other.to_string()),
    }
}

/// Coordinates `tanpopo-bm25` (Sudachi + Tantivy) and per-index `MmapVectorStore` instances.
pub struct HybridManager {
    bm25: Arc<IndexManager>,
    embedder: Option<Arc<dyn Embedder>>,
    vector_stores: RwLock<BTreeMap<String, Arc<MmapVectorStore>>>,
}

impl HybridManager {
    pub fn new(
        bm25: Arc<IndexManager>,
        embedder: Option<Arc<dyn Embedder>>,
    ) -> Result<Self, AppError> {
        let mgr = Self {
            bm25,
            embedder,
            vector_stores: RwLock::new(BTreeMap::new()),
        };
        // Pre-open existing vector stores for indices that already have vector files on disk
        for idx in mgr.bm25.resolve_indices(None)? {
            let _ = mgr.get_existing_vector_store(&idx.name)?;
        }
        Ok(mgr)
    }

    pub fn bm25(&self) -> &Arc<IndexManager> {
        &self.bm25
    }

    pub fn has_embedder(&self) -> bool {
        self.embedder.is_some()
    }

    /// Opens or creates the `MmapVectorStore` for `index_name`.
    pub fn get_or_open_vector_store(
        &self,
        index_name: &str,
    ) -> Result<Arc<MmapVectorStore>, AppError> {
        if let Some(store) = self
            .vector_stores
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(index_name)
            .cloned()
        {
            return Ok(store);
        }
        let dir_path = self.bm25.data_dir().join(index_name);
        let store = Arc::new(MmapVectorStore::open(&dir_path).map_err(map_vec_err)?);
        self.vector_stores
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(index_name.to_string(), store.clone());
        Ok(store)
    }

    /// Returns the `MmapVectorStore` if already open or if `vectors.meta` exists on disk,
    /// without creating empty vector files for pure BM25 indices.
    pub fn get_existing_vector_store(
        &self,
        index_name: &str,
    ) -> Result<Option<Arc<MmapVectorStore>>, AppError> {
        if let Some(store) = self
            .vector_stores
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(index_name)
            .cloned()
        {
            return Ok(Some(store));
        }
        let dir_path = self.bm25.data_dir().join(index_name);
        if !dir_path.join("vectors.meta").exists() {
            return Ok(None);
        }
        self.get_or_open_vector_store(index_name).map(Some)
    }

    pub fn vector_stats(&self, index_name: &str) -> (usize, usize) {
        self.get_existing_vector_store(index_name)
            .ok()
            .flatten()
            .map(|s| (s.active_doc_count(), s.dim()))
            .unwrap_or((0, 0))
    }

    pub fn vector_model(&self, index_name: &str) -> Option<String> {
        self.get_existing_vector_store(index_name)
            .ok()
            .flatten()
            .and_then(|s| s.model())
    }

    /// Probes the configured embedding endpoint (`/v1/models` + `/v1/embeddings`)
    /// and verifies that all existing non-empty vector indices match the configured model and dimension.
    pub async fn verify_embedder_consistency(&self) -> Result<(), AppError> {
        let Some(ref embedder) = self.embedder else {
            return Ok(());
        };
        let info = embedder
            .probe_info()
            .await
            .map_err(|e| AppError::Internal(format!("embedding server startup check failed: {e}")))?;

        tracing::info!(
            "Embedding server verified: model={} dim={} available_models={:?}",
            info.model,
            info.dim,
            info.available_models
        );

        let indices = self.bm25.resolve_indices(None)?;
        for idx in indices {
            let Some(store) = self.get_existing_vector_store(&idx.name)? else {
                continue;
            };
            let stored_dim = store.dim();
            if stored_dim == 0 {
                continue;
            }
            let stored_model = store.model();
            if stored_model.as_deref() != Some(info.model.as_str()) || stored_dim != info.dim {
                return Err(AppError::Internal(format!(
                    "index [{}] vector store mismatch: stored model={:?} dim={}, configured model='{}' dim={}. Re-index or switch back to the matching embedding model.",
                    idx.name, stored_model, stored_dim, info.model, info.dim
                )));
            }
        }
        Ok(())
    }

    pub fn create_index(
        &self,
        name: &str,
        req: CreateIndexRequest,
    ) -> Result<Arc<ManagedIndex>, AppError> {
        let managed = self.bm25.create_index(name, req)?;
        if self.has_embedder() {
            let _ = self.get_or_open_vector_store(name)?;
        }
        Ok(managed)
    }

    pub fn delete_index(&self, name: &str) -> Result<(), AppError> {
        self.vector_stores
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
        self.bm25.delete_index(name)
    }

    pub fn refresh_index(&self, name: &str) -> Result<(), AppError> {
        let managed = self.bm25.get_index(name)?;
        managed.refresh()?;
        if let Some(store) = self.get_existing_vector_store(name)? {
            store.compact_if_needed().map_err(map_vec_err)?;
        }
        Ok(())
    }

    /// Indexes a document into `tanpopo-bm25` and, if an `Embedder` is configured,
    /// embeds the document as a single vector (title + summary / leading body) and stores it in `MmapVectorStore`.
    pub async fn index_document(
        &self,
        index_name: &str,
        id: Option<String>,
        doc_json: Value,
        refresh: bool,
    ) -> Result<(String, bool), AppError> {
        let managed = self.bm25.get_or_create_from_doc(index_name, &doc_json)?;
        let (doc_id, created) = managed.index_document(id, doc_json.clone(), refresh)?;

        if let Some(ref embedder) = self.embedder {
            let upserts = self
                .embed_docs(embedder.as_ref(), vec![(doc_id.clone(), doc_json)])
                .await?;
            if !upserts.is_empty() {
                let store = self.get_or_open_vector_store(index_name)?;
                store
                    .upsert_batch_with_model(&upserts, embedder.model_name())
                    .map_err(map_vec_err)?;
            }
        }

        Ok((doc_id, created))
    }

    pub fn delete_document(
        &self,
        index_name: &str,
        id: &str,
        refresh: bool,
    ) -> Result<bool, AppError> {
        let managed = self.bm25.get_index(index_name)?;
        let existed = managed.delete_document(id, refresh)?;
        if let Ok(Some(store)) = self.get_existing_vector_store(index_name) {
            let _ = store.delete_doc(id);
            if refresh {
                let _ = store.compact_if_needed();
            }
        }
        Ok(existed)
    }

    /// Executes an Elasticsearch-compatible `_bulk` request across both BM25 and Vector stores.
    /// Batches document embeddings per index for high throughput.
    pub async fn execute_bulk(
        &self,
        default_index: Option<&str>,
        body: &str,
        refresh: bool,
    ) -> Result<Value, AppError> {
        let start = Instant::now();
        let mut lines = body.lines().filter(|l| !l.trim().is_empty());
        let mut items = Vec::new();
        let mut has_errors = false;
        let mut touched_indices: BTreeMap<String, Arc<ManagedIndex>> = BTreeMap::new();
        let mut pending_docs_per_index: BTreeMap<String, Vec<(String, Value)>> = BTreeMap::new();

        while let Some(action_line) = lines.next() {
            let action_json: Value = serde_json::from_str(action_line)
                .map_err(|e| AppError::BadRequest(format!("invalid bulk action JSON: {e}")))?;
            let action_obj = action_json
                .as_object()
                .and_then(|o| o.iter().next())
                .ok_or_else(|| AppError::BadRequest("empty bulk action object".into()))?;

            let (op_type, meta_val) = action_obj;
            let target_index = meta_val
                .get("_index")
                .and_then(|v| v.as_str())
                .or(default_index)
                .ok_or_else(|| AppError::BadRequest("bulk operation missing _index".into()))?;
            let target_id = meta_val
                .get("_id")
                .and_then(|v| v.as_str())
                .map(String::from);

            match op_type.as_str() {
                "index" | "create" => {
                    let Some(doc_line) = lines.next() else {
                        return Err(AppError::BadRequest(
                            "unexpected end of bulk body after index/create action".into(),
                        ));
                    };
                    let doc_val: Value = serde_json::from_str(doc_line)
                        .map_err(|e| AppError::BadRequest(format!("invalid bulk doc JSON: {e}")))?;

                    let managed = if let Some(idx) = touched_indices.get(target_index) {
                        idx.clone()
                    } else {
                        let idx = self.bm25.get_or_create_from_doc(target_index, &doc_val)?;
                        touched_indices.insert(target_index.to_string(), idx.clone());
                        idx
                    };

                    match managed.index_document(target_id, doc_val.clone(), false) {
                        Ok((doc_id, created)) => {
                            if self.embedder.is_some() {
                                pending_docs_per_index
                                    .entry(target_index.to_string())
                                    .or_default()
                                    .push((doc_id.clone(), doc_val));
                            }
                            items.push(json!({
                                op_type: {
                                    "_index": target_index,
                                    "_id": doc_id,
                                    "status": if created { 201 } else { 200 },
                                    "result": if created { "created" } else { "updated" },
                                }
                            }));
                        }
                        Err(e) => {
                            has_errors = true;
                            items.push(json!({
                                op_type: {
                                    "_index": target_index,
                                    "status": 400,
                                    "error": { "type": "mapper_parsing_exception", "reason": e.to_string() }
                                }
                            }));
                        }
                    }
                }
                "delete" => {
                    let Some(doc_id) = target_id else {
                        return Err(AppError::BadRequest("bulk delete requires _id".into()));
                    };
                    let managed = if let Some(idx) = touched_indices.get(target_index) {
                        idx.clone()
                    } else {
                        let idx = self.bm25.get_index(target_index)?;
                        touched_indices.insert(target_index.to_string(), idx.clone());
                        idx
                    };
                    let _ = managed.delete_document(&doc_id, false)?;
                    if let Ok(Some(store)) = self.get_existing_vector_store(target_index) {
                        let _ = store.delete_doc(&doc_id);
                    }
                    items.push(json!({
                        "delete": {
                            "_index": target_index,
                            "_id": doc_id,
                            "status": 200,
                            "result": "deleted"
                        }
                    }));
                }
                other => {
                    return Err(AppError::BadRequest(format!(
                        "unsupported bulk action [{other}]"
                    )));
                }
            }
        }

        if let Some(ref embedder) = self.embedder {
            for (index_name, docs) in pending_docs_per_index {
                let batch_upserts = self.embed_docs(embedder.as_ref(), docs).await?;
                if !batch_upserts.is_empty() {
                    let store = self.get_or_open_vector_store(&index_name)?;
                    store
                        .upsert_batch_with_model(&batch_upserts, embedder.model_name())
                        .map_err(map_vec_err)?;
                }
            }
        }

        if refresh {
            for name in touched_indices.keys() {
                self.refresh_index(name)?;
            }
        }

        Ok(json!({
            "took": start.elapsed().as_millis() as u64,
            "errors": has_errors,
            "items": items,
        }))
    }

    /// Embeds each document as one vector. Documents without usable text are skipped.
    async fn embed_docs(
        &self,
        embedder: &dyn Embedder,
        docs: Vec<(String, Value)>,
    ) -> Result<Vec<(String, Vec<f32>)>, AppError> {
        let max_chars = embedder.doc_embed_chars();
        let mut ids = Vec::with_capacity(docs.len());
        let mut texts = Vec::with_capacity(docs.len());
        for (id, doc) in docs {
            if let Some(t) = doc_representative_text(&doc, max_chars) {
                ids.push(id);
                texts.push(t);
            }
        }
        let vectors = embedder
            .embed_documents(&texts)
            .await
            .map_err(map_vec_err)?;
        Ok(ids.into_iter().zip(vectors).collect())
    }

    /// Executes a unified hybrid search across `tanpopo-bm25` and `MmapVectorStore`.
    /// Automatically falls back to pure BM25 when no `Embedder` is configured, when no vectors exist,
    /// when a custom field `sort` is specified, or when `mode == "bm25"`.
    pub async fn search(
        &self,
        index_pattern: Option<&str>,
        req_val: Value,
        q_param: Option<&str>,
        from_param: Option<usize>,
        size_param: Option<usize>,
    ) -> Result<Value, AppError> {
        let start = Instant::now();
        let indices = self.bm25.resolve_indices(index_pattern)?;
        let strategy = FusionStrategy::from_request_json(&req_val);

        let mut bm25_req: SearchRequest = if req_val.is_null() {
            SearchRequest::default()
        } else {
            serde_json::from_value(req_val.clone())
                .map_err(|e| AppError::BadRequest(format!("invalid search request JSON: {e}")))?
        };
        if bm25_req.from.is_none() {
            bm25_req.from = from_param;
        }
        if bm25_req.size.is_none() {
            bm25_req.size = size_param;
        }

        let from = bm25_req.from.unwrap_or(0);
        let size = bm25_req.size.unwrap_or(10);
        let has_custom_sort = bm25_req
            .sort
            .as_ref()
            .is_some_and(|s| !s.is_null() && s.as_array().is_none_or(|a| !a.is_empty()));

        let search_text = extract_search_text(bm25_req.query.as_ref(), q_param);

        // Check if any target index actually has vectors
        let has_any_vectors = indices.iter().any(|idx| self.vector_stats(&idx.name).0 > 0);

        // Fast path: Pure BM25 when embedder is absent, strategy is Bm25, size == 0, custom sort, or no vectors/query text
        let Some(ref embedder) = self.embedder else {
            return execute_search_arc(&indices, bm25_req, q_param);
        };
        if strategy == FusionStrategy::Bm25
            || size == 0
            || has_custom_sort
            || !has_any_vectors
            || search_text.is_none()
        {
            return execute_search_arc(&indices, bm25_req, q_param);
        }

        let query_text = search_text.unwrap();
        let window_size = (from + size).max(50);

        // 1. Embed query text & run BM25 candidate retrieval
        let query_vec = embedder
            .embed_query(&query_text)
            .await
            .map_err(map_vec_err)?;

        let mut candidate_bm25_req = bm25_req.clone();
        candidate_bm25_req.from = Some(0);
        candidate_bm25_req.size = Some(window_size);
        let mut bm25_resp = execute_search_arc(&indices, candidate_bm25_req, q_param)?;

        let bm25_candidates: Vec<RankedCandidate> = if strategy == FusionStrategy::Vector {
            Vec::new()
        } else {
            extract_bm25_candidates(&bm25_resp)
        };

        // 2. Run Vector search across resolved indices (with Tantivy filter pushdown if present)
        let mut vector_candidates = Vec::new();
        for idx in &indices {
            let Some(store) = self.get_existing_vector_store(&idx.name)? else {
                continue;
            };
            if store.active_doc_count() == 0 {
                continue;
            }
            let filter_ids = evaluate_filter_doc_ids(idx, bm25_req.query.as_ref())?;
            let v_hits = store
                .search(&query_vec, window_size, filter_ids.as_ref())
                .map_err(map_vec_err)?;
            for vh in v_hits {
                vector_candidates.push(RankedCandidate {
                    index_name: idx.name.clone(),
                    doc_id: vh.doc_id,
                    score: vh.score,
                    bm25_hit: None,
                });
            }
        }
        if indices.len() > 1 {
            vector_candidates.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            vector_candidates.truncate(window_size);
        }

        // 3. Fuse BM25 and Vector rankings
        let fused_all: Vec<FusedCandidate> = match strategy {
            FusionStrategy::Rrf { k } => {
                reciprocal_rank_fusion(&bm25_candidates, &vector_candidates, k, from + size)
            }
            FusionStrategy::LinearCombination { alpha } => {
                linear_combination_fusion(&bm25_candidates, &vector_candidates, alpha, from + size)
            }
            FusionStrategy::Vector => vector_candidates
                .into_iter()
                .enumerate()
                .take(from + size)
                .map(|(i, c)| FusedCandidate {
                    index_name: c.index_name,
                    doc_id: c.doc_id,
                    fused_score: c.score as f64,
                    bm25_rank: None,
                    bm25_score: None,
                    vector_rank: Some(i + 1),
                    vector_score: Some(c.score),
                    bm25_hit: None,
                })
                .collect(),
            FusionStrategy::Bm25 => unreachable!(),
        };

        let max_score = fused_all.first().map(|f| f.fused_score);
        let index_map: BTreeMap<&str, &Arc<ManagedIndex>> =
            indices.iter().map(|i| (i.name.as_str(), i)).collect();
        let mut final_hits = Vec::new();
        for f in fused_all.into_iter().skip(from).take(size) {
            let mut hit_obj = if let Some(existing_hit) = f.bm25_hit {
                existing_hit
            } else {
                // Document was found via vector similarity; load _source from Tantivy
                let Some(managed) = index_map.get(f.index_name.as_str()) else {
                    continue;
                };
                let Some(raw_source) = managed.get_document(&f.doc_id)? else {
                    continue;
                };
                let mut h = json!({
                    "_index": f.index_name,
                    "_id": f.doc_id,
                });
                if let Some(filtered_source) = filter_and_truncate_source(
                    &raw_source,
                    bm25_req.source.as_ref(),
                    bm25_req.exclude_fields.as_deref(),
                    bm25_req.max_field_chars,
                ) {
                    h["_source"] = filtered_source;
                }
                h
            };

            hit_obj["_score"] = json!(f.fused_score);
            hit_obj["_hybrid"] = json!({
                "bm25_rank": f.bm25_rank,
                "bm25_score": f.bm25_score,
                "vector_rank": f.vector_rank,
                "vector_score": f.vector_score,
            });
            final_hits.push(hit_obj);
        }

        let bm25_total = bm25_resp["hits"]["total"]["value"].as_u64().unwrap_or(0) as usize;
        let total_val = bm25_total.max(final_hits.len() + from);

        bm25_resp["took"] = json!(start.elapsed().as_millis() as u64);
        bm25_resp["hits"]["total"]["value"] = json!(total_val);
        bm25_resp["hits"]["max_score"] = json!(max_score);
        bm25_resp["hits"]["hits"] = Value::Array(final_hits);

        Ok(bm25_resp)
    }
}

fn extract_bm25_candidates(resp: &Value) -> Vec<RankedCandidate> {
    let mut out = Vec::new();
    let Some(arr) = resp
        .get("hits")
        .and_then(|h| h.get("hits"))
        .and_then(|a| a.as_array())
    else {
        return out;
    };
    for hit in arr {
        let index_name = hit
            .get("_index")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let doc_id = hit
            .get("_id")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let score = hit
            .get("_score")
            .and_then(|v| v.as_f64())
            .map(|s| s as f32)
            .unwrap_or(0.0);
        out.push(RankedCandidate {
            index_name,
            doc_id,
            score,
            bm25_hit: Some(hit.clone()),
        });
    }
    out
}
