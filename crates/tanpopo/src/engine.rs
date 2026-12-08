use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use serde_json::{Value, json};
use tanpopo_bm25::index::{AppError, CreateIndexRequest, IndexManager, ManagedIndex};
use tanpopo_bm25::query::{
    HighlightConfig, SearchRequest, build_batch_highlights, collect_query_terms_for_indices,
    evaluate_filter_doc_ids, execute_search_arc, extract_search_text, filter_and_truncate_source,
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
    available_models: RwLock<Option<Vec<String>>>,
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
            available_models: RwLock::new(None),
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

    /// Resolves the embedding model to use for `index_name`:
    /// 1) stored model in `vectors.meta`, 2) `settings.embedding.model`, 3) default `TANPOPO_EMBED_MODEL`.
    pub fn resolve_index_model(&self, index_name: &str) -> String {
        if let Some(m) = self.vector_model(index_name) {
            return m;
        }
        if let Ok(managed) = self.bm25.get_index(index_name) {
            if let Some(m) = managed
                .meta
                .settings
                .embedding
                .as_ref()
                .and_then(|e| e.model.as_deref())
                .filter(|s| !s.is_empty())
            {
                return m.to_string();
            }
        }
        self.embedder
            .as_ref()
            .map(|e| e.model_name().to_string())
            .unwrap_or_default()
    }

    /// Probes the configured embedding endpoint (`/v1/models` + `/v1/embeddings`)
    /// and verifies that all existing indices match an available model and its dimension.
    pub async fn verify_embedder_consistency(&self) -> Result<(), AppError> {
        let Some(ref embedder) = self.embedder else {
            return Ok(());
        };
        let default_model = embedder.model_name();
        tracing::info!(
            "Verifying embedding server (default_model={})...",
            default_model
        );
        let available_models = embedder
            .fetch_available_models()
            .await
            .map_err(|e| AppError::Internal(format!("embedding server startup check failed: {e}")))?;
        *self
            .available_models
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(available_models.clone());

        if !default_model.is_empty() && !available_models.iter().any(|m| m == default_model) {
            return Err(AppError::Internal(format!(
                "configured default model '{default_model}' not found in /v1/models (available: {available_models:?})"
            )));
        }

        let mut probed_dims: HashMap<String, usize> = HashMap::new();
        if !default_model.is_empty() {
            let dim = embedder
                .probe_model_dim(default_model)
                .await
                .map_err(|e| AppError::Internal(format!("embedding probe failed for '{default_model}': {e}")))?;
            probed_dims.insert(default_model.to_string(), dim);
        }

        let indices = self.bm25.resolve_indices(None)?;
        for idx in indices {
            let settings_model = idx
                .meta
                .settings
                .embedding
                .as_ref()
                .and_then(|e| e.model.as_deref())
                .filter(|s| !s.is_empty());

            let store = self.get_existing_vector_store(&idx.name)?;
            let stored_dim = store.as_ref().map(|s| s.dim()).unwrap_or(0);
            let stored_model = store.as_ref().and_then(|s| s.model());

            if stored_dim > 0 {
                let Some(ref s_model) = stored_model else {
                    return Err(AppError::Internal(format!(
                        "index [{}] has vectors (dim={stored_dim}) without a recorded embedding model; please re-index",
                        idx.name
                    )));
                };
                if let Some(cfg_model) = settings_model {
                    if cfg_model != s_model {
                        return Err(AppError::Internal(format!(
                            "index [{}] settings.embedding.model='{}' conflicts with stored vector model='{}'",
                            idx.name, cfg_model, s_model
                        )));
                    }
                }
                if !available_models.iter().any(|m| m == s_model) {
                    return Err(AppError::Internal(format!(
                        "index [{}] uses model '{}' which is not available on embedding server (available: {:?})",
                        idx.name, s_model, available_models
                    )));
                }
                let expected_dim = match probed_dims.get(s_model) {
                    Some(&d) => d,
                    None => {
                        let d = embedder.probe_model_dim(s_model).await.map_err(|e| {
                            AppError::Internal(format!(
                                "embedding probe failed for index [{}] model '{}': {e}",
                                idx.name, s_model
                            ))
                        })?;
                        probed_dims.insert(s_model.clone(), d);
                        d
                    }
                };
                if stored_dim != expected_dim {
                    return Err(AppError::Internal(format!(
                        "index [{}] vector store mismatch for model '{}': stored dim={}, server dim={}",
                        idx.name, s_model, stored_dim, expected_dim
                    )));
                }
            } else if let Some(cfg_model) = settings_model {
                if !available_models.iter().any(|m| m == cfg_model) {
                    return Err(AppError::Internal(format!(
                        "index [{}] configured model '{}' is not available on embedding server (available: {:?})",
                        idx.name, cfg_model, available_models
                    )));
                }
                if !probed_dims.contains_key(cfg_model) {
                    let d = embedder.probe_model_dim(cfg_model).await.map_err(|e| {
                        AppError::Internal(format!(
                            "embedding probe failed for index [{}] model '{}': {e}",
                            idx.name, cfg_model
                        ))
                    })?;
                    probed_dims.insert(cfg_model.to_string(), d);
                }
            }
        }

        tracing::info!(
            "Embedding server verified: default_model={} probed_models={:?}",
            default_model,
            probed_dims
        );
        Ok(())
    }

    pub fn create_index(
        &self,
        name: &str,
        req: CreateIndexRequest,
    ) -> Result<Arc<ManagedIndex>, AppError> {
        if let Some(cfg_model) = req
            .settings
            .embedding
            .as_ref()
            .and_then(|e| e.model.as_deref())
            .filter(|s| !s.is_empty())
        {
            if let Some(ref models) = *self
                .available_models
                .read()
                .unwrap_or_else(|e| e.into_inner())
            {
                if !models.iter().any(|m| m == cfg_model) {
                    return Err(AppError::BadRequest(format!(
                        "embedding model '{cfg_model}' is not available on embedding server (available: {models:?})"
                    )));
                }
            }
        }
        let managed = self.bm25.create_index(name, req)?;
        if self.has_embedder() {
            let _ = self.get_or_open_vector_store(name)?;
            tracing::debug!(index = %name, "Vector store initialized for index");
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
            let model = self.resolve_index_model(index_name);
            let upserts = self
                .embed_docs(embedder.as_ref(), &model, vec![(doc_id.clone(), doc_json)])
                .await?;
            if !upserts.is_empty() {
                let store = self.get_or_open_vector_store(index_name)?;
                store
                    .upsert_batch_with_model(&upserts, &model)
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
                let model = self.resolve_index_model(&index_name);
                let batch_upserts = self.embed_docs(embedder.as_ref(), &model, docs).await?;
                if !batch_upserts.is_empty() {
                    let store = self.get_or_open_vector_store(&index_name)?;
                    store
                        .upsert_batch_with_model(&batch_upserts, &model)
                        .map_err(map_vec_err)?;
                }
            }
        }

        if refresh {
            for name in touched_indices.keys() {
                self.refresh_index(name)?;
            }
        }

        let took_ms = start.elapsed().as_millis() as u64;
        if has_errors {
            tracing::warn!(
                items = items.len(),
                took_ms,
                "Bulk request completed with errors"
            );
        } else {
            tracing::info!(items = items.len(), took_ms, "Bulk request completed");
        }

        Ok(json!({
            "took": took_ms,
            "errors": has_errors,
            "items": items,
        }))
    }

    /// Embeds each document as one vector using `model`. Documents without usable text are skipped.
    async fn embed_docs(
        &self,
        embedder: &dyn Embedder,
        model: &str,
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
            .embed_documents_with_model(model, &texts)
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
            tracing::debug!(
                ?strategy,
                size,
                has_custom_sort,
                has_any_vectors,
                has_query_text = search_text.is_some(),
                "Hybrid search falling back to pure BM25"
            );
            return execute_search_arc(&indices, bm25_req, q_param);
        }

        let query_text = search_text.unwrap();
        let window_size = (from + size).max(50);

        // 1. Embed query text once per distinct model used by active target indices & run BM25 candidate retrieval
        let mut active_stores: Vec<(&Arc<ManagedIndex>, Arc<MmapVectorStore>, String)> = Vec::new();
        let mut query_vecs: HashMap<String, Vec<f32>> = HashMap::new();
        for idx in &indices {
            let Some(store) = self.get_existing_vector_store(&idx.name)? else {
                continue;
            };
            if store.active_doc_count() == 0 {
                continue;
            }
            let model = self.resolve_index_model(&idx.name);
            if !query_vecs.contains_key(&model) {
                let qv = embedder
                    .embed_query_with_model(&model, &query_text)
                    .await
                    .map_err(map_vec_err)?;
                query_vecs.insert(model.clone(), qv);
            }
            active_stores.push((idx, store, model));
        }

        let mut candidate_bm25_req = bm25_req.clone();
        candidate_bm25_req.from = Some(0);
        candidate_bm25_req.size = if strategy == FusionStrategy::Vector {
            Some(0)
        } else {
            Some(window_size)
        };
        // Defer highlighting until after fusion & pagination so we only highlight the final `size` hits.
        candidate_bm25_req.highlight = None;
        let mut bm25_resp = execute_search_arc(&indices, candidate_bm25_req, q_param)?;

        let bm25_candidates: Vec<RankedCandidate> = if strategy == FusionStrategy::Vector {
            Vec::new()
        } else {
            extract_bm25_candidates(&bm25_resp)
        };

        // 2. Run Vector search across resolved indices (with Tantivy filter pushdown if present)
        let mut vector_candidates = Vec::new();
        for (idx, store, model) in active_stores {
            let query_vec = &query_vecs[&model];
            let filter_ids = evaluate_filter_doc_ids(idx, bm25_req.query.as_ref())?;
            let v_hits = store
                .search(query_vec, window_size, filter_ids.as_ref())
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

        let highlight_cfg = HighlightConfig::from_value(bm25_req.highlight.as_ref());
        let query_terms_set = if highlight_cfg.is_some() {
            collect_query_terms_for_indices(
                &indices,
                bm25_req.query.as_ref(),
                q_param,
                bm25_req.minimum_should_match.as_ref(),
            )?
        } else {
            std::collections::HashSet::new()
        };
        let source_unmodified = bm25_req.source.is_none()
            && bm25_req.exclude_fields.is_none()
            && bm25_req.max_field_chars.unwrap_or(0) == 0;

        let max_score = fused_all.first().map(|f| f.fused_score);
        let index_map: BTreeMap<&str, &Arc<ManagedIndex>> =
            indices.iter().map(|i| (i.name.as_str(), i)).collect();
        let need_highlight = highlight_cfg.is_some() && !query_terms_set.is_empty();
        let mut final_hits: Vec<Value> = Vec::new();
        // Optional owned raw sources for hits whose `_source` was truncated/filtered or loaded from vector path.
        let mut hl_targets: Vec<(usize, &ManagedIndex, Option<Value>)> = Vec::new();

        for f in fused_all.into_iter().skip(from).take(size) {
            let mut hit_obj = if let Some(existing_hit) = f.bm25_hit {
                if need_highlight
                    && let Some(managed) = index_map.get(f.index_name.as_str())
                {
                    let owned_raw = if source_unmodified && existing_hit.get("_source").is_some() {
                        None
                    } else {
                        managed.get_document(&f.doc_id)?
                    };
                    if owned_raw.is_some() || existing_hit.get("_source").is_some() {
                        hl_targets.push((final_hits.len(), managed.as_ref(), owned_raw));
                    }
                }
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
                if need_highlight {
                    hl_targets.push((final_hits.len(), managed.as_ref(), Some(raw_source)));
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

        if let Some(hl_cfg) = &highlight_cfg
            && !hl_targets.is_empty()
        {
            let batch_items: Vec<(&ManagedIndex, &Value)> = hl_targets
                .iter()
                .filter_map(|(hit_idx, managed, owned_raw)| {
                    let src = owned_raw
                        .as_ref()
                        .or_else(|| final_hits[*hit_idx].get("_source"))?;
                    Some((*managed, src))
                })
                .collect();
            let batch_results = build_batch_highlights(&batch_items, &query_terms_set, hl_cfg);
            for ((hit_idx, _, _), hl_map) in hl_targets.iter().zip(batch_results) {
                if !hl_map.is_empty() {
                    final_hits[*hit_idx]["highlight"] = Value::Object(hl_map);
                }
            }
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
