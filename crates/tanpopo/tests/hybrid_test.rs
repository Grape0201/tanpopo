use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use tanpopo::engine::HybridManager;
use tanpopo::index::IndexManager;
use tanpopo::server::build_router;
use tanpopo::tokenizer::build_fallback_dictionary;
use tanpopo::vector::{EmbedConfig, Embedder, HttpEmbedder};
use tempfile::TempDir;
use tower::ServiceExt;

async fn send_json(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let body_str = body.map(|v| v.to_string()).unwrap_or_default();
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body_str))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

/// Deterministic semantic mock embedding server:
/// - axis 0: aviation / airport ("空港", "関空", "伊丹", "フライト", "滑走路")
/// - axis 1: seismic / nuclear safety ("耐震", "地震", "活断層", "揺れ", "地盤")
/// - axis 2: shielding / radiation ("遮蔽", "MCNP", "放射線", "中性子")
/// - axis 3: baseline
fn semantic_vector_for_text(text: &str) -> [f32; 4] {
    let mut v = [0.01f32, 0.01, 0.01, 0.05];
    if text.contains("空港")
        || text.contains("関空")
        || text.contains("伊丹")
        || text.contains("フライト")
        || text.contains("滑走路")
    {
        v[0] += 1.0;
    }
    if text.contains("耐震")
        || text.contains("地震")
        || text.contains("活断層")
        || text.contains("揺れ")
        || text.contains("地盤")
    {
        v[1] += 1.0;
    }
    if text.contains("遮蔽")
        || text.contains("MCNP")
        || text.contains("放射線")
        || text.contains("中性子")
    {
        v[2] += 1.0;
    }
    v
}

async fn spawn_mock_embedding_server_with(models: Vec<&'static str>, dim: usize) -> String {
    use axum::routing::get;

    let models_owned: Vec<String> = models.into_iter().map(String::from).collect();
    let app = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let list = models_owned.clone();
                async move {
                    let data: Vec<Value> = list
                        .into_iter()
                        .map(|id| json!({ "id": id, "object": "model" }))
                        .collect();
                    Json(json!({ "object": "list", "data": data }))
                }
            }),
        )
        .route(
            "/v1/embeddings",
            post(move |Json(body): Json<Value>| async move {
                let arr = body["input"].as_array().unwrap();
                let mut data = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let s = item.as_str().unwrap_or("");
                    let emb = if dim == 4 {
                        semantic_vector_for_text(s).to_vec()
                    } else {
                        vec![0.5f32; dim]
                    };
                    data.push(json!({
                        "object": "embedding",
                        "index": idx,
                        "embedding": emb,
                    }));
                }
                Json(json!({
                    "object": "list",
                    "data": data,
                    "model": body["model"],
                }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}/v1/embeddings")
}

async fn spawn_mock_embedding_server() -> String {
    spawn_mock_embedding_server_with(vec!["cl-nagoya/ruri-v3-310m"], 4).await
}

#[tokio::test]
async fn test_hybrid_search_rrf_doc_embedding_filter_and_mcp() {
    let embed_url = spawn_mock_embedding_server().await;
    let tmp = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let bm25_mgr = Arc::new(IndexManager::new(tmp.path().to_path_buf(), dict, 15_000_000).unwrap());

    let embed_cfg = EmbedConfig::new(embed_url, "cl-nagoya/ruri-v3-310m");
    let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(embed_cfg));
    let hybrid_mgr = Arc::new(HybridManager::new(bm25_mgr, Some(embedder)).unwrap());
    let app = build_router(hybrid_mgr);

    // 1. Create index
    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/hearings",
        Some(json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text", "analyzer": "sudachi_search" },
                    "category": { "type": "keyword" },
                    "content": { "type": "text", "analyzer": "sudachi_search" }
                }
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // 2. Index doc1 (matches both BM25 "関西国際空港" and the seismic vector)
    let doc1_content = "\
# 第1章 施設概要
関西国際空港の連絡橋に関する点検記録です。

# 第2章 地盤と揺れの評価
活断層による激しい揺れと液状化に対する安全性を検証しました。";

    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/hearings/_doc/doc1",
        Some(json!({
            "title": "関西国際空港 点検報告",
            "category": "report",
            "content": doc1_content
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    // 3. Index doc2 (does NOT contain the word "関西国際空港" or "耐震", but mentions "地震" and "地盤" -> semantic match on seismic!)
    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/hearings/_doc/doc2",
        Some(json!({
            "title": "川内発電所 構造審査",
            "category": "hearing",
            "content": "第1行: 概要説明\n第2行: 活断層に伴う地盤安定性評価を実施。"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    // 4. Index doc3 (unrelated radiation shielding doc)
    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/hearings/_doc/doc3",
        Some(json!({
            "title": "MCNP 遮蔽計算書",
            "category": "hearing",
            "content": "中性子およびガンマ線の遮蔽解析結果。"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    // 5. Hybrid search: query = "関西国際空港の耐震"
    // - doc1 matches BM25 ("関西国際空港") AND the seismic vector
    // - doc2 has 0 BM25 overlap with "関西国際空港の耐震", but matches the seismic vector!
    let (status, res) = send_json(
        &app,
        Method::POST,
        "/hearings/_search",
        Some(json!({
            "query": {
                "match": { "content": "関西国際空港の耐震" }
            },
            "highlight": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let hits = res["hits"]["hits"].as_array().unwrap();
    assert!(hits.len() >= 2);
    // doc1 must be rank #1 because it matched BOTH BM25 and Vector (RRF boost)
    assert_eq!(hits[0]["_id"], "doc1");
    assert_eq!(hits[0]["_hybrid"]["bm25_rank"], 1);
    assert!(hits[0]["_hybrid"]["vector_rank"].is_number());

    // doc2 was found purely via dense vector similarity
    let doc2_hit = hits
        .iter()
        .find(|h| h["_id"] == "doc2")
        .expect("doc2 in hybrid hits");
    assert!(doc2_hit["_hybrid"]["bm25_rank"].is_null());
    assert!(doc2_hit["_hybrid"]["vector_rank"].is_number());

    // 6. Test Tantivy Filter Pushdown into Vector Search (`category == "hearing"`)
    let (status, filtered_res) = send_json(
        &app,
        Method::POST,
        "/hearings/_search",
        Some(json!({
            "query": {
                "bool": {
                    "must": { "match": { "content": "耐震" } },
                    "filter": { "term": { "category": "hearing" } }
                }
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let f_hits = filtered_res["hits"]["hits"].as_array().unwrap();
    // doc1 has category="report" so it must be excluded by the pre-filter!
    assert!(f_hits.iter().all(|h| h["_id"] != "doc1"));
    assert_eq!(f_hits[0]["_id"], "doc2");

    // 7. Test MCP list_indices and search tools
    let (status, mcp_list) = send_json(
        &app,
        Method::POST,
        "/mcp",
        Some(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "list_indices",
                "arguments": {}
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let list_text = mcp_list["result"]["content"][0]["text"].as_str().unwrap();
    let list_val: Value = serde_json::from_str(list_text).unwrap();
    assert_eq!(list_val[0]["docs_count"], 3);
    assert_eq!(list_val[0]["vector_docs_count"], 3);
    assert_eq!(list_val[0]["vector_dim"], 4);

    // 8. Test _bulk indexing + delete synchronization across BM25 and MmapVectorStore
    let bulk_ndjson = concat!(
        r#"{"index":{"_id":"doc4"}}"#,
        "\n",
        r#"{"title":"伊丹空港 滑走路整備","category":"report","content":"滑走路の舗装および耐震補強工事。"}"#,
        "\n",
        r#"{"delete":{"_id":"doc3"}}"#,
        "\n"
    );
    let bulk_req = Request::builder()
        .method(Method::POST)
        .uri("/hearings/_bulk")
        .header("content-type", "application/x-ndjson")
        .body(Body::from(bulk_ndjson))
        .unwrap();
    let bulk_resp = app.clone().oneshot(bulk_req).await.unwrap();
    assert_eq!(bulk_resp.status(), StatusCode::OK);

    let (status, idx_info) = send_json(&app, Method::GET, "/hearings", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(idx_info["hearings"]["docs_count"], 3); // doc1, doc2, doc4 (doc3 deleted)
    assert_eq!(idx_info["hearings"]["vector_docs_count"], 3);
}

#[tokio::test]
async fn test_hybrid_preserves_vectors_across_auto_rebuild() {
    let data_dir = TempDir::new().unwrap();
    let mock_url = spawn_mock_embedding_server().await;
    let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
        mock_url,
        "cl-nagoya/ruri-v3-310m",
    )));

    // 1. Create hybrid index & ingest a document with fingerprint v1
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(
            IndexManager::new_with_fingerprint(
                data_dir.path().to_path_buf(),
                dict,
                "fp-v1".to_string(),
                15_000_000,
            )
            .unwrap(),
        );
        let hybrid = Arc::new(HybridManager::new(bm25, Some(embedder.clone())).unwrap());
        let app = build_router(hybrid);

        let (status, _) = send_json(
            &app,
            Method::POST,
            "/hearings/_doc/doc1?refresh=true",
            Some(json!({
                "title": "関西国際空港の調査",
                "content": "騒音対策の報告書です。"
            })),
        )
        .await;
        assert!(status.is_success());
    }

    // 2. Restart with fingerprint v2 -> BM25 auto-rebuilds, vector store must remain intact
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(
            IndexManager::new_with_fingerprint(
                data_dir.path().to_path_buf(),
                dict,
                "fp-v2".to_string(),
                15_000_000,
            )
            .unwrap(),
        );
        let hybrid = Arc::new(HybridManager::new(bm25, Some(embedder)).unwrap());
        let app = build_router(hybrid);

        let (status, idx_info) = send_json(&app, Method::GET, "/hearings", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(idx_info["hearings"]["docs_count"], 1);
        assert_eq!(idx_info["hearings"]["vector_docs_count"], 1);

        let (status, res) = send_json(
            &app,
            Method::POST,
            "/hearings/_search",
            Some(json!({
                "query": { "match": { "title": "関西国際空港" } },
                "hybrid": { "enabled": true }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(res["hits"]["total"]["value"], 1);
        assert_eq!(res["hits"]["hits"][0]["_id"], "doc1");
    }
}

#[tokio::test]
async fn test_startup_embedding_consistency_checks() {
    let data_dir = TempDir::new().unwrap();
    let mock_url_4d = spawn_mock_embedding_server_with(
        vec!["cl-nagoya/ruri-v3-310m", "other-model-4d"],
        4,
    )
    .await;
    let mock_url_8d =
        spawn_mock_embedding_server_with(vec!["cl-nagoya/ruri-v3-310m"], 8).await;

    // 1. Index a document with ruri-v3-310m (dim=4)
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_4d,
            "cl-nagoya/ruri-v3-310m",
        )));
        let hybrid = Arc::new(HybridManager::new(bm25, Some(embedder)).unwrap());
        hybrid.verify_embedder_consistency().await.unwrap();
        let app = build_router(hybrid);
        let (status, _) = send_json(
            &app,
            Method::POST,
            "/articles/_doc/1?refresh=true",
            Some(json!({ "title": "関空の滑走路" })),
        )
        .await;
        assert!(status.is_success());
    }

    // 2. Restart with matching model and dim -> succeeds
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_4d,
            "cl-nagoya/ruri-v3-310m",
        )));
        let hybrid = HybridManager::new(bm25, Some(embedder)).unwrap();
        hybrid.verify_embedder_consistency().await.unwrap();
        assert_eq!(
            hybrid.vector_model("articles").as_deref(),
            Some("cl-nagoya/ruri-v3-310m")
        );
    }

    // 3. Restart with a different default TANPOPO_EMBED_MODEL while server still serves ruri -> succeeds!
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_4d,
            "other-model-4d",
        )));
        let hybrid = HybridManager::new(bm25, Some(embedder)).unwrap();
        hybrid.verify_embedder_consistency().await.unwrap();
    }

    // 3b. Restart when server no longer provides the index's stored model -> fails
    {
        let mock_url_only_other =
            spawn_mock_embedding_server_with(vec!["other-model-4d"], 4).await;
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_only_other,
            "other-model-4d",
        )));
        let hybrid = HybridManager::new(bm25, Some(embedder)).unwrap();
        let err = hybrid.verify_embedder_consistency().await.unwrap_err();
        assert!(err.to_string().contains("not available"));
    }

    // 4. Restart with same model name but different dim (8-dim) -> fails
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_8d,
            "cl-nagoya/ruri-v3-310m",
        )));
        let hybrid = HybridManager::new(bm25, Some(embedder)).unwrap();
        let err = hybrid.verify_embedder_consistency().await.unwrap_err();
        assert!(err.to_string().contains("mismatch"));
    }

    // 5. Restart with model missing from /v1/models -> fails
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &mock_url_4d,
            "not-served-model",
        )));
        let hybrid = HybridManager::new(bm25, Some(embedder)).unwrap();
        assert!(hybrid.verify_embedder_consistency().await.is_err());
    }
}

#[tokio::test]
async fn test_per_index_embedding_model_creation_restart_and_cross_search() {
    use axum::routing::get;
    use std::sync::Mutex;

    let seen_models: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = seen_models.clone();

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [
                        { "id": "cl-nagoya/ruri-v3-310m", "object": "model" },
                        { "id": "google/embeddinggemma-300m", "object": "model" }
                    ]
                }))
            }),
        )
        .route(
            "/v1/embeddings",
            post(move |Json(body): Json<Value>| {
                let seen = seen_clone.clone();
                async move {
                    let model = body["model"].as_str().unwrap().to_string();
                    seen.lock().unwrap().push(model.clone());
                    let arr = body["input"].as_array().unwrap();
                    let dim = if model == "google/embeddinggemma-300m" {
                        8
                    } else {
                        4
                    };
                    let data: Vec<Value> = arr
                        .iter()
                        .enumerate()
                        .map(|(idx, item)| {
                            let s = item.as_str().unwrap_or("");
                            let emb = if dim == 4 {
                                semantic_vector_for_text(s).to_vec()
                            } else {
                                let mut v = vec![0.05f32; 8];
                                if s.contains("関空") || s.contains("空港") {
                                    v[0] = 1.0;
                                }
                                v
                            };
                            json!({ "object": "embedding", "index": idx, "embedding": emb })
                        })
                        .collect();
                    Json(json!({ "object": "list", "data": data, "model": model }))
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let embed_url = format!("http://{addr}/v1/embeddings");
    let data_dir = TempDir::new().unwrap();

    // 1. Create two indices with different models and index docs
    {
        let dict = build_fallback_dictionary().unwrap();
        let bm25 =
            Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &embed_url,
            "cl-nagoya/ruri-v3-310m",
        )));
        let hybrid = Arc::new(HybridManager::new(bm25, Some(embedder)).unwrap());
        hybrid.verify_embedder_consistency().await.unwrap();
        let router = build_router(hybrid);

        // Index A uses default ruri (4-dim)
        let (status, _) = send_json(&router, Method::PUT, "/idx_ruri", Some(json!({}))).await;
        assert_eq!(status, StatusCode::OK);

        // Index B uses embeddinggemma (8-dim)
        let (status, _) = send_json(
            &router,
            Method::PUT,
            "/idx_gemma",
            Some(json!({
                "settings": {
                    "embedding": { "model": "google/embeddinggemma-300m" }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Creating an index with an unavailable model returns 400
        let (status, _) = send_json(
            &router,
            Method::PUT,
            "/idx_bad",
            Some(json!({
                "settings": {
                    "embedding": { "model": "non-existent/model" }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (s1, _) = send_json(
            &router,
            Method::POST,
            "/idx_ruri/_doc/1?refresh=true",
            Some(json!({ "title": "関西国際空港の案内" })),
        )
        .await;
        assert!(s1.is_success());

        let (s2, _) = send_json(
            &router,
            Method::POST,
            "/idx_gemma/_doc/1?refresh=true",
            Some(json!({ "title": "関空の最新情報" })),
        )
        .await;
        assert!(s2.is_success());
    }

    // 2. Restart and verify multi-model startup check + cross-index hybrid search
    {
        seen_models.lock().unwrap().clear();
        let dict = build_fallback_dictionary().unwrap();
        let bm25 =
            Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(HttpEmbedder::new(EmbedConfig::new(
            &embed_url,
            "cl-nagoya/ruri-v3-310m",
        )));
        let hybrid = Arc::new(HybridManager::new(bm25, Some(embedder)).unwrap());
        hybrid.verify_embedder_consistency().await.unwrap();

        assert_eq!(
            hybrid.vector_model("idx_ruri").as_deref(),
            Some("cl-nagoya/ruri-v3-310m")
        );
        assert_eq!(
            hybrid.vector_model("idx_gemma").as_deref(),
            Some("google/embeddinggemma-300m")
        );

        let router = build_router(hybrid);
        seen_models.lock().unwrap().clear();
        let (status, res) = send_json(
            &router,
            Method::POST,
            "/_search",
            Some(json!({
                "query": { "match": { "title": "関空" } },
                "hybrid": { "enabled": true }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(res["hits"]["total"]["value"], 2);

        let queried = seen_models.lock().unwrap().clone();
        assert!(queried.contains(&"cl-nagoya/ruri-v3-310m".to_string()));
        assert!(queried.contains(&"google/embeddinggemma-300m".to_string()));
    }
}
